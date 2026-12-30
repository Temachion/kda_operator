"""Strict-Triton ``hardshrink_backward`` candidate on Hygon BW1000 (DCU).

Out-of-place ``run(grad_out, self_t, lambd=0.5) -> out``:

* semantics (matching the ATen HIP kernel): ``out = grad_out`` where
  ``|self_t| > lambd`` and ``0.0`` where ``|self_t| <= lambd``; NaN / +inf /
  -inf in ``self_t`` pass the gradient through (the comparison is false); the
  exact ``|self_t| == lambd`` boundary yields 0.0;
* contiguous fast path: one fp32-staged Triton kernel, launched through the
  cached compiled Triton launcher (``run.launch`` raw entry) with integer
  addresses, so the full Python call is ~5-6 us instead of the ~60-70 us of the
  ordinary Triton metacall.  The compiled launcher is cached per
  ``(dtype, numel, address & 15)`` plus a one-slot last-used (dtype, numel,
  entry) shortcut; the current stream is re-read on every
  call via ``torch._C._cuda_getCurrentRawStream(dev)`` (0.24 us, vs 3.0 us for
  ``torch.cuda.current_stream(dev).cuda_stream``); falls back to the public
  accessor when the raw entry is unavailable; no tensor, stream or result is
  cached;
* non-contiguous inputs, misaligned/low addresses, tail-masked sizes and
  unsupported lambd values use strict-Triton fallback kernels (rank <= 8
  strided kernel with a constexpr merged shape table mapping the logical flat
  index to int32 storage offsets; rank > 8 recurses over leading dimensions);
* output is always a freshly allocated dense contiguous tensor; inputs are
  never mutated; empty inputs return an empty tensor; 0-d scalars are
  one-element contiguous tensors.
"""
import torch
import triton
import triton.language as tl

_F32 = torch.float32
_F16 = torch.float16
_BF16 = torch.bfloat16
_DT_CODE = {_F32: 1, _F16: 2, _BF16: 3}
try:
    _RAW_STREAM = torch._C._cuda_getCurrentRawStream
except AttributeError:  # pragma: no cover - fallback for stacks without the raw accessor
    _RAW_STREAM = None
_EMPTY_LIKE = torch.empty_like
_ATOM = [None, None, None]  # last-used (dtype, numel, entry)
_F32_CODE = 1
_WARPS = 4
_BLOCK = 1024
_STRIDED_BLOCK = 256
_STRIDED_WARPS = 4
_MAX_DIMS = 8
_ADDR_FLOOR = 1 << 31
_CACHE = {}


# --------------------------------------------------------------------------- device core
@triton.jit
def _hsb_default_nm(go_addr, x_addr, out_addr, DT: tl.constexpr, BLOCK: tl.constexpr):
    """Contiguous fast kernel, exact multiple of BLOCK (no tail mask), lambd=0.5.

    ``DT`` selects the pointer type at compile time: 1=float32, 2=float16,
    3=bfloat16.  ATen kernel semantics: 0.0 where ``isfinite(x) and |x| <= 0.5``,
    else grad_out; NaN and +-inf in self_t keep grad_out.  ``x + x`` is NaN for
    NaN inputs on this FP64-emulated backend, so ``(x + x) == (x + x)`` is the
    working finite test (``x != x`` alone proved unreliable there).
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if DT == 1:
        G = go_addr.to(tl.int64).to(tl.pointer_type(tl.float32))
        X = x_addr.to(tl.int64).to(tl.pointer_type(tl.float32))
        O = out_addr.to(tl.int64).to(tl.pointer_type(tl.float32))
        go = tl.load(G + offs)
        x = tl.load(X + offs)
        drop = ((x + x) == (x + x)) & (tl.abs(x) <= 0.5)
        tl.store(O + offs, tl.where(drop, 0.0, go))
    elif DT == 2:
        G = go_addr.to(tl.int64).to(tl.pointer_type(tl.float16))
        X = x_addr.to(tl.int64).to(tl.pointer_type(tl.float16))
        O = out_addr.to(tl.int64).to(tl.pointer_type(tl.float16))
        go = tl.load(G + offs).to(tl.float32)
        x = tl.load(X + offs).to(tl.float32)
        drop = ((x + x) == (x + x)) & (tl.abs(x) <= 0.5)
        y = tl.where(drop, 0.0, go)
        tl.store(O + offs, y.to(tl.float16))
    else:
        G = go_addr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        X = x_addr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        O = out_addr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        go = tl.load(G + offs).to(tl.float32)
        x = tl.load(X + offs).to(tl.float32)
        drop = ((x + x) == (x + x)) & (tl.abs(x) <= 0.5)
        y = tl.where(drop, 0.0, go)
        tl.store(O + offs, y.to(tl.bfloat16))


@triton.jit(do_not_specialize=["n", "lambd"])
def _hsb_masked(go_addr, x_addr, out_addr, n, lambd, DT: tl.constexpr, BLOCK: tl.constexpr):
    """Contiguous fallback with tail mask and runtime lambd."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    if DT == 1:
        G = go_addr.to(tl.int64).to(tl.pointer_type(tl.float32))
        X = x_addr.to(tl.int64).to(tl.pointer_type(tl.float32))
        O = out_addr.to(tl.int64).to(tl.pointer_type(tl.float32))
        go = tl.load(G + offs, mask=mask, other=0.0)
        x = tl.load(X + offs, mask=mask, other=0.0)
        tl.store(O + offs, tl.where(((x + x) == (x + x)) & (tl.abs(x) <= lambd), 0.0, go), mask=mask)
    elif DT == 2:
        G = go_addr.to(tl.int64).to(tl.pointer_type(tl.float16))
        X = x_addr.to(tl.int64).to(tl.pointer_type(tl.float16))
        O = out_addr.to(tl.int64).to(tl.pointer_type(tl.float16))
        go = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        drop = ((x + x) == (x + x)) & (tl.abs(x) <= lambd)
        y = tl.where(drop, 0.0, go)
        tl.store(O + offs, y.to(tl.float16), mask=mask)
    else:
        G = go_addr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        X = x_addr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        O = out_addr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        go = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        drop = ((x + x) == (x + x)) & (tl.abs(x) <= lambd)
        y = tl.where(drop, 0.0, go)
        tl.store(O + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["n", "lambd"])
def _hsb_strided(G, X, O, n, lambd,
                 SHAPE: tl.constexpr, GST: tl.constexpr, XST: tl.constexpr,
                 NDIM: tl.constexpr, BLOCK: tl.constexpr):
    """Rank<=8 out-of-place kernel: logical flat index -> storage offsets.

    ``SHAPE`` is the shared merged logical shape; ``GST``/``XST`` are the
    strides of ``grad_out`` and ``self_t`` for that shape.  The output is dense
    contiguous, so its offset is the logical flat index.  All index math runs in
    int32 over the logical shape (both offsets start at 0 because storage
    offsets are already folded into the tensor data pointers).  The
    table/constexpr shape form is required on this FlagTree/DCU stack: the
    runtime-scalar shape form mis-lowered into wrong offsets in probes.
    """
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    idx32 = idx.to(tl.int32)
    rem = idx32
    go_off = idx32 * 0
    x_off = idx32 * 0
    for d in tl.static_range(NDIM - 1, -1, -1):
        c = rem % SHAPE[d]
        rem = rem // SHAPE[d]
        go_off += c * GST[d]
        x_off += c * XST[d]
    go = tl.load(G + go_off, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X + x_off, mask=mask, other=0.0).to(tl.float32)
    drop = ((x + x) == (x + x)) & (tl.abs(x) <= lambd)
    y = tl.where(drop, 0.0, go)
    tl.store(O + idx32, y.to(O.dtype.element_ty), mask=mask)


# --------------------------------------------------------------------------- host helpers
def _merge_dims(logical, strides):
    """Drop size-1 dims and merge adjacent dims whose strides chain.

    ``logical`` is the shared logical shape; ``strides`` belong to one operand.
    Dimensions whose merged size is 1 are dropped; remaining adjacent dims are
    merged when that operand's strides chain.  Both operands are merged against
    the same ``logical`` list first, so the two stride tables always describe
    the same merged shape.
    """
    shape = [int(s) for s in logical]
    st = [int(t) for t in strides]
    # pass 1: drop size-1 dimensions
    kept_shape = []
    kept_st = []
    for sz, sd in zip(shape, st):
        if sz != 1:
            kept_shape.append(sz)
            kept_st.append(sd)
    if not kept_shape:
        return [1], [0]
    shape, st = kept_shape, kept_st
    # pass 2: merge chained adjacent dimensions
    i = len(shape) - 2
    while i >= 0:
        if st[i] == st[i + 1] * shape[i + 1]:
            shape[i] = shape[i] * shape[i + 1]
            st[i] = st[i + 1]
            del shape[i + 1]
            del st[i + 1]
        i -= 1
    return shape, st


def _install(cache, dt, n, sp, default):
    """Compile once for (dtype, numel, address alignment) and cache the launcher."""
    dtcode = _DT_CODE[dt]
    if default and (n % _BLOCK) == 0 and sp >= _ADDR_FLOOR:
        grid = (n // _BLOCK,)
        c = _hsb_default_nm.warmup(sp, sp, sp, DT=dtcode, BLOCK=_BLOCK,
                                   grid=(1,), num_warps=_WARPS)
        nomask = True
    else:
        grid = (triton.cdiv(n, _BLOCK),)
        c = _hsb_masked.warmup(sp, sp, sp, n, 0.5, DT=dtcode, BLOCK=_BLOCK,
                               grid=(1,), num_warps=_WARPS)
        nomask = False
    _ = cache
    exe = c.run
    raw = getattr(exe, "launch", None)
    if (getattr(c, "compile_only", False) or getattr(exe, "compile_only", False)
            or getattr(exe, "enable_msprof_register_tensor", False)
            or not callable(raw)):
        return None
    return (raw, c.function, c.packed_metadata, grid, nomask, dtcode)


def _run_fallback(grad_out, self_t, out, lambd):
    """Masked tensor-argument kernel for misaligned / low-address / odd lambd."""
    n = out.numel()
    dt = grad_out.dtype
    dtcode = _DT_CODE[dt]
    if grad_out.is_contiguous() and self_t.is_contiguous():
        grid = (triton.cdiv(n, _BLOCK),)
        _hsb_masked[grid](grad_out, self_t, out, n, float(lambd), DT=dtcode,
                          BLOCK=_BLOCK, num_warps=_WARPS)
        return out
    return _run_strided(grad_out, self_t, out, lambd)


def _launch_strided(grad_out, self_t, out, n, lambd, shape, g_strides, x_strides):
    """Dispatch the strided kernel for a merged (shared) shape/stride table."""
    rank = len(shape)
    if rank > _MAX_DIMS:
        # Split over the leading logical dimension, recomputing the merged
        # table per slice (slices keep the same logical rank<=8 structure).
        for i in range(shape[0]):
            gi = grad_out[i]
            xi = self_t[i]
            oi = out[i]
            _run_strided_table(gi, xi, oi, lambd)
        return
    grid = (triton.cdiv(n, _STRIDED_BLOCK),)
    _hsb_strided[grid](
        grad_out, self_t, out, n, float(lambd),
        tuple(shape), tuple(g_strides), tuple(x_strides),
        NDIM=rank, BLOCK=_STRIDED_BLOCK, num_warps=_STRIDED_WARPS,
    )


def _run_strided_table(grad_out, self_t, out, lambd):
    """Map a (possibly non-contiguous) case onto the strided kernel.

    Both operands share the logical shape; dimensions are dropped/merged only
    when BOTH operands' strides keep the mapping exact, so one merged table
    serves both stride lists.
    """
    logical = [int(x) for x in grad_out.shape]
    g_st = [int(x) for x in grad_out.stride()]
    x_st = [int(x) for x in self_t.stride()]
    # Drop size-1 logical dims (stride irrelevant for any operand).
    keep = [d for d in range(len(logical)) if logical[d] != 1]
    if not keep:
        # 0-d scalar or all-size-1: one element at the base pointer.
        _hsb_strided[(1,)](grad_out, self_t, out, 1, float(lambd),
                           (1,), (0,), (0,), NDIM=1, BLOCK=_STRIDED_BLOCK,
                           num_warps=_STRIDED_WARPS)
        return
    shape = [logical[d] for d in keep]
    g_st = [g_st[d] for d in keep]
    x_st = [x_st[d] for d in keep]
    i = len(shape) - 2
    while i >= 0:
        g_ok = g_st[i] == g_st[i + 1] * shape[i + 1]
        x_ok = x_st[i] == x_st[i + 1] * shape[i + 1]
        if g_ok and x_ok:
            shape[i] = shape[i] * shape[i + 1]
            g_st[i] = g_st[i + 1]
            x_st[i] = x_st[i + 1]
            del shape[i + 1]
            del g_st[i + 1]
            del x_st[i + 1]
        i -= 1
    _launch_strided(grad_out, self_t, out, out.numel(), lambd, shape, g_st, x_st)


def _run_strided(grad_out, self_t, out, lambd):
    _run_strided_table(grad_out, self_t, out, lambd)
    return out


def _validate(grad_out, self_t):
    if not isinstance(grad_out, torch.Tensor) or not isinstance(self_t, torch.Tensor):
        raise TypeError("hardshrink_backward candidate expects torch.Tensor arguments")
    if grad_out.dtype not in _DT_CODE:
        raise NotImplementedError(
            f"hardshrink_backward candidate supports float16/bfloat16/float32, got {grad_out.dtype}"
        )
    if self_t.dtype != grad_out.dtype:
        raise TypeError(
            f"Dtype mismatch: grad_out.dtype={grad_out.dtype}, self.dtype={self_t.dtype}"
        )
    if tuple(self_t.shape) != tuple(grad_out.shape):
        raise ValueError(
            f"Shape mismatch: grad_out.shape={tuple(grad_out.shape)}, self.shape={tuple(self_t.shape)}"
        )
    if self_t.device != grad_out.device:
        raise ValueError(
            f"Device mismatch: grad_out.device={grad_out.device}, self.device={self_t.device}"
        )


# --------------------------------------------------------------------------- entry
def run(grad_out, self_t, lambd=0.5, _cache=_CACHE):
    """Out-of-place hardshrink_backward in strict Triton; returns a new tensor."""
    if not isinstance(grad_out, torch.Tensor) or not isinstance(self_t, torch.Tensor):
        raise TypeError("hardshrink_backward candidate expects torch.Tensor arguments")
    dt = grad_out.dtype
    if (lambd.__class__ is float and lambd == 0.5
            and (dt is _F32 or dt is _F16 or dt is _BF16)) \
            and grad_out.is_contiguous() and self_t.is_contiguous():
        n = grad_out.numel()
        if n:
            gp = grad_out.data_ptr()
            xp = self_t.data_ptr()
            if (gp & 15) == 0 and (xp & 15) == 0 and gp >= _ADDR_FLOOR and xp >= _ADDR_FLOOR:
                atom = _ATOM
                if atom[0] is dt and atom[1] == n and atom[2] is not None:
                    entry = atom[2]
                else:
                    key = (dt, n, gp & 15)
                    entry = _cache.get(key)
                    if entry is None:
                        entry = _install(_cache, dt, n, gp, True)
                        if entry is not None:
                            if len(_cache) >= 128:
                                _cache.clear()
                            _cache[key] = entry
                    if entry is not None:
                        atom[0] = dt
                        atom[1] = n
                        atom[2] = entry
                if entry is not None:
                    out = _EMPTY_LIKE(grad_out)
                    op = out.data_ptr()
                    if (op & 15) == 0 and op >= _ADDR_FLOOR:
                        raw, func, meta, grid, nomask, code = entry
                        stream = _raw_stream(grad_out.get_device())
                        if nomask:
                            raw(False, grid[0], 1, 1, stream, func, None, meta,
                                None, None, None, gp, xp, op, code, _BLOCK)
                        else:
                            raw(False, grid[0], 1, 1, stream, func, None, meta,
                                None, None, None, gp, xp, op, n, 0.5, code, _BLOCK)
                        return out
                    # misaligned/low output pointer: masked tensor-argument path
                    out = torch.empty(tuple(grad_out.shape), dtype=dt, device=grad_out.device)
                    return _run_fallback(grad_out, self_t, out, 0.5)
                # launcher unavailable (debug/compile-only mode): strict fallback
                out = torch.empty(tuple(grad_out.shape), dtype=dt, device=grad_out.device)
                return _run_fallback(grad_out, self_t, out, 0.5)
            _validate(grad_out, self_t)
            out = torch.empty(tuple(grad_out.shape), dtype=dt, device=grad_out.device)
            return _run_fallback(grad_out, self_t, out, 0.5)
        _validate(grad_out, self_t)
        return torch.empty(tuple(grad_out.shape), dtype=dt, device=grad_out.device)
    _validate(grad_out, self_t)
    out = torch.empty(tuple(grad_out.shape), dtype=dt, device=grad_out.device)
    if out.numel() == 0:
        return out
    return _run_fallback(grad_out, self_t, out, lambd)


def _raw_stream(dev):
    """Current raw HIP stream for ``dev`` (re-read on every call)."""
    if _RAW_STREAM is not None:
        return _RAW_STREAM(dev)
    return torch.cuda.current_stream(dev).cuda_stream


hardshrink_backward = run
