"""Strict-Triton in-place ``negative_`` on Hygon BW1000 (DCU), round-2 candidate.

Contract (frozen delivered ``operators/negative_``; trusted task contract):
  * ``run(A)`` negates every logical element of ``A`` in place and returns ``A``
    (a tensor aliasing the mutated input; no allocation).
  * shape, dtype, device, strides and storage_offset of ``A`` are unchanged.
  * non-contiguous views (``base[..., 0]``, transpose/permute, gappy slices,
    offset slices, channels-last) only touch the logical elements: storage gaps
    between logical elements are never written.
  * dtypes in the frozen contract: float16, bfloat16, float32.
  * negation is an exact IEEE sign-bit flip: ``+0 <-> -0``, ``+inf <-> -inf``,
    finite values exact; NaN payloads are preserved (NaN sign bit is not
    constrained by the contract; native bf16 does not flip it either).
  * empty tensors are a no-op returning ``A``; 0-d scalars are supported; any
    storage offset / alignment is supported; the caller's current stream is
    honoured on every call; only compiled Triton launchers are cached (never
    tensors, streams or results).

Fast path: for a contiguous tensor whose base address is 4-byte aligned (and
for 16-bit dtypes whose element count is even, so total bytes are 4-byte
aligned), a single-pointer in-place Triton kernel operates on packed 32-bit
integer lanes: one XOR per lane flips all enclosed sign bits at once (one
32-bit element for float32, two 16-bit elements for float16/bfloat16).  When the
lane count is a multiple of the chosen BLOCK the kernel has no tail mask (the
host guards divisibility).  The compiled launcher is invoked through Triton's
compiled ``run.launch`` raw C entry with the current stream read on every call;
compiled launchers are cached by (dtype, element count, base-address mod 16) so
Triton's pointer-alignment specialization matches the launch address and the
byte/type inference stays valid.  Every other layout/dtype falls back to
strict-Triton element-lane or rank-generic strided kernels; no torch device
compute, copy or non-Triton fallback is used anywhere.

Round-2 host trim (from the r2 probe): the hot path binds its globals as local
default arguments, keeps the launch grid in the cached entry, and folds the
alignment/length guards into the dtype branch; the float32 4096x4096 plan uses
BLOCK 1024 with 4 warps (the r2 asm/raw probe's best HBM-ceiling config while
16-bit large shapes keep BLOCK 2048 / 8 warps).  Cache modifiers, eviction
hints, persistent grid-stride loops and int64 lanes were measured worse or
indistinguishable on the 4096x4096 cases, so the default streaming memory
accesses are kept.
"""
import torch
import triton
import triton.language as tl

_F32 = torch.float32
_F16 = torch.float16
_BF16 = torch.bfloat16
_M32 = -2147483648            # 0x80000000: one 32-bit sign bit
_M16 = -2147450880            # 0x80008000: two 16-bit sign bits in one int32 lane
_I32_LIMIT = 1 << 31
_GET_STREAM = triton.runtime.driver.active.get_current_stream
_SINGLE_DEVICE = torch.cuda.device_count() == 1
_CACHE = {}
_ELEM_BLOCK = 1024
_ELEM_WARPS = 4
_STRIDED_BLOCK = 256
_STRIDED_WARPS = 4


# --------------------------------------------------------------------------- kernels
@triton.jit
def _neg_i32_nm(addr, MASK: tl.constexpr, BLOCK: tl.constexpr):
    """Packed int32-lane sign flip for a lane count divisible by BLOCK."""
    X = addr.to(tl.int64).to(tl.pointer_type(tl.int32))
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(X + offs)
    tl.store(X + offs, v ^ MASK)


@triton.jit(do_not_specialize=["n"])
def _neg_i32(addr, n, MASK: tl.constexpr, BLOCK: tl.constexpr):
    """Packed int32-lane sign flip with a tail mask."""
    X = addr.to(tl.int64).to(tl.pointer_type(tl.int32))
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(X + offs, mask=mask)
    tl.store(X + offs, v ^ MASK, mask=mask)


@triton.jit(do_not_specialize=["n"])
def _neg_elem(X, n, MODE: tl.constexpr, BLOCK: tl.constexpr):
    """Element-lane contiguous fallback (any length, element-aligned offset)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(X + offs, mask=mask)
    if MODE == 1:
        y = (x.to(tl.uint32, bitcast=True) ^ 0x80000000).to(tl.float32, bitcast=True)
    elif MODE == 2:
        y = (x.to(tl.uint16, bitcast=True) ^ 0x8000).to(tl.float16, bitcast=True)
    else:
        y = (x.to(tl.uint16, bitcast=True) ^ 0x8000).to(tl.bfloat16, bitcast=True)
    tl.store(X + offs, y, mask=mask)


@triton.jit(do_not_specialize=["n", "base",
                               "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
                               "t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"])
def _neg_strided(X, n, base,
                 s0, s1, s2, s3, s4, s5, s6, s7,
                 t0, t1, t2, t3, t4, t5, t6, t7,
                 MODE: tl.constexpr, NDIM: tl.constexpr, BLOCK: tl.constexpr):
    """Rank<=8 strided in-place negate: logical flat index -> storage offset."""
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    rem = idx.to(tl.int64)
    off = tl.full((BLOCK,), base, tl.int64)
    if NDIM >= 1:
        c = rem % s7
        rem = rem // s7
        off += c * t7
    if NDIM >= 2:
        c = rem % s6
        rem = rem // s6
        off += c * t6
    if NDIM >= 3:
        c = rem % s5
        rem = rem // s5
        off += c * t5
    if NDIM >= 4:
        c = rem % s4
        rem = rem // s4
        off += c * t4
    if NDIM >= 5:
        c = rem % s3
        rem = rem // s3
        off += c * t3
    if NDIM >= 6:
        c = rem % s2
        rem = rem // s2
        off += c * t2
    if NDIM >= 7:
        c = rem % s1
        rem = rem // s1
        off += c * t1
    if NDIM >= 8:
        c = rem % s0
        off += c * t0
    x = tl.load(X + off, mask=mask)
    if MODE == 1:
        y = (x.to(tl.uint32, bitcast=True) ^ 0x80000000).to(tl.float32, bitcast=True)
    elif MODE == 2:
        y = (x.to(tl.uint16, bitcast=True) ^ 0x8000).to(tl.float16, bitcast=True)
    else:
        y = (x.to(tl.uint16, bitcast=True) ^ 0x8000).to(tl.bfloat16, bitcast=True)
    tl.store(X + off, y, mask=mask)


# --------------------------------------------------------------------------- install
def _install(dt, n, sp):
    """Compile once for (dtype, n, address alignment class) and cache launcher."""
    if dt is _F32:
        mask = _M32
        esize = 4
    else:
        mask = _M16
        esize = 2
    nl = (n * esize) >> 2
    if nl >= 2000000:
        block = 1024 if esize == 4 else 2048
        warps = 4 if esize == 4 else 8
    elif nl >= 2048:
        block = 2048
        warps = 8
    else:
        block = 1024
        warps = 4
    nomask = (nl % block) == 0
    try:
        if nomask:
            c = _neg_i32_nm.warmup(sp, MASK=mask, BLOCK=block, grid=(1,),
                                   num_warps=warps)
        else:
            c = _neg_i32.warmup(sp, nl, MASK=mask, BLOCK=block, grid=(1,),
                                num_warps=warps)
        exe = c.run
        md = getattr(c, "metadata", None)
        if (getattr(c, "compile_only", False)
                or getattr(exe, "compile_only", False)
                or getattr(exe, "enable_msprof_register_tensor", False)
                or getattr(md, "debug_enabled", False)
                or getattr(md, "debug", False)
                or not callable(exe)):
            return None
        raw = getattr(exe, "launch", None)
        if not callable(raw):
            return None
        grid = (nl + block - 1) // block
        return (raw, c.function, c.packed_metadata, mask, block, nomask, nl, grid)
    except Exception:
        return None


# --------------------------------------------------------------------------- slow paths
def _mode_of(dt):
    if dt is _F32:
        return 1
    if dt is _F16:
        return 2
    if dt is _BF16:
        return 3
    raise NotImplementedError(
        f"negative_ candidate supports float16/bfloat16/float32, got {dt}")


def _run_elem(A, n, dt):
    mode = _mode_of(dt)
    grid = (triton.cdiv(n, _ELEM_BLOCK),)
    _neg_elem[grid](A, n, MODE=mode, BLOCK=_ELEM_BLOCK, num_warps=_ELEM_WARPS)
    return A


def _launch_strided(A, n, shape, strides, mode, base):
    rank = len(shape)
    if rank == 0:
        _neg_elem[(1,)](A, n, MODE=mode, BLOCK=_ELEM_BLOCK, num_warps=_ELEM_WARPS)
        return
    if rank > 8:
        step_shape = shape[1:]
        step_strides = strides[1:]
        sub_n = 1
        for s in step_shape:
            sub_n *= s
        for i in range(shape[0]):
            _launch_strided(A, sub_n, step_shape, step_strides, mode,
                            base + i * strides[0])
        return
    sizes = [1] * 8
    st = [0] * 8
    for d in range(rank):
        sizes[8 - rank + d] = shape[d]
        st[8 - rank + d] = strides[d]
    grid = (triton.cdiv(n, _STRIDED_BLOCK),)
    _neg_strided[grid](
        A, n, base,
        sizes[0], sizes[1], sizes[2], sizes[3],
        sizes[4], sizes[5], sizes[6], sizes[7],
        st[0], st[1], st[2], st[3],
        st[4], st[5], st[6], st[7],
        MODE=mode, NDIM=rank, BLOCK=_STRIDED_BLOCK, num_warps=_STRIDED_WARPS,
    )


def _run_strided(A):
    dt = A.dtype
    mode = _mode_of(dt)
    n = A.numel()
    if n == 0:
        return A
    shape = []
    strides = []
    for s, st in zip(A.shape, A.stride()):
        if s != 1:
            shape.append(int(s))
            strides.append(int(st))
    i = len(shape) - 2
    while i >= 0:
        if strides[i] == strides[i + 1] * shape[i + 1]:
            shape[i] = shape[i] * shape[i + 1]
            strides[i] = strides[i + 1]
            del shape[i + 1]
            del strides[i + 1]
        i -= 1
    _launch_strided(A, n, shape, strides, mode, 0)
    return A


# --------------------------------------------------------------------------- entry
def run(A, _f32=_F32, _f16=_F16, _bf16=_BF16, _cache=_CACHE,
        _get_stream=_GET_STREAM, _single=_SINGLE_DEVICE, _limit=_I32_LIMIT,
        _install=_install, _run_elem=_run_elem, _run_strided=_run_strided):
    """In-place negation of ``A`` in strict Triton; returns ``A``."""
    if not A.is_contiguous():
        return _run_strided(A)
    n = A.numel()
    if not n:
        return A
    dt = A.dtype
    sp = A.data_ptr()
    if dt is _f32:
        if (sp & 3) or sp < _limit:
            return _run_elem(A, n, dt)
    elif dt is _f16 or dt is _bf16:
        if (sp & 3) or (n & 1) or sp < _limit:
            return _run_elem(A, n, dt)
    else:
        return _run_elem(A, n, dt)
    key = (dt, n, sp & 15)
    entry = _cache.get(key)
    if entry is None:
        entry = _install(dt, n, sp)
        if entry is None:
            return _run_elem(A, n, dt)
        if len(_cache) >= 128:
            _cache.clear()
        _cache[key] = entry
    raw, func, meta, mask, block, nomask, nl, grid = entry
    stream = _get_stream(0) if _single else _get_stream(A.get_device())
    if nomask:
        raw(False, grid, 1, 1, stream, func, None, meta, None, None, None,
            sp, mask, block)
    else:
        raw(False, grid, 1, 1, stream, func, None, meta, None, None, None,
            sp, nl, mask, block)
    return A
