"""Strict-Triton out-of-place ``hardswish`` on Hygon BW1000 DCU.

Candidate v3 (round-2): r1 raw compiled launcher host path (no-mask
dtype/size-specialized kernels, W2 metadata-before-allocation ordering,
one-entry last-plan cache, torch.empty_like output, per-call current stream,
tensor-argument masked fallback and rank-generic strided path) with the
round-2 config refinements from the micro sweeps: all [1024] plans use block
1024 / 4 warps; fp32 [4096,4096] plans use 16-warp block-2048/4096 kernels; the
mode-0 fp32-opmath formula is unchanged.  All device work is Triton; no
tensors, streams or results are cached.
"""
import torch
import triton
import triton.language as tl

_F32 = torch.float32
_F16 = torch.float16
_BF16 = torch.bfloat16
_EMPTY_LIKE = torch.empty_like
_GET_STREAM = triton.runtime.driver.active.get_current_stream
_CACHE = {}
_DUMMY_ADDR = (1 << 40) | 1  # high (int64), not 16-byte aligned: generic plan
_CG_MIN = 262144
_LARGE_N = 2_000_000


# --------------------------------------------------------------- specialized no-mask kernels
@triton.jit
def _hsw_f16_small(xp, yp):
    X = xp.to(tl.int64).to(tl.pointer_type(tl.float16))
    Y = yp.to(tl.int64).to(tl.pointer_type(tl.float16))
    offs = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    x = tl.load(X + offs).to(tl.float32)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    tl.store(Y + offs, (x * inner * 0.16666666666666666).to(tl.float16))


@triton.jit
def _hsw_f16_2048(xp, yp):
    X = xp.to(tl.int64).to(tl.pointer_type(tl.float16))
    Y = yp.to(tl.int64).to(tl.pointer_type(tl.float16))
    offs = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    x = tl.load(X + offs).to(tl.float32)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    tl.store(Y + offs, (x * inner * 0.16666666666666666).to(tl.float16))


@triton.jit
def _hsw_f16_2048_cg(xp, yp):
    X = xp.to(tl.int64).to(tl.pointer_type(tl.float16))
    Y = yp.to(tl.int64).to(tl.pointer_type(tl.float16))
    offs = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    x = tl.load(X + offs, cache_modifier=".cg").to(tl.float32)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    tl.store(Y + offs, (x * inner * 0.16666666666666666).to(tl.float16), cache_modifier=".cg")


@triton.jit
def _hsw_f16_large(xp, yp):
    X = xp.to(tl.int64).to(tl.pointer_type(tl.float16))
    Y = yp.to(tl.int64).to(tl.pointer_type(tl.float16))
    offs = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    x = tl.load(X + offs).to(tl.float32)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    tl.store(Y + offs, (x * inner * 0.16666666666666666).to(tl.float16))


@triton.jit
def _hsw_bf16_small(xp, yp):
    X = xp.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    Y = yp.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    offs = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    x = tl.load(X + offs).to(tl.float32)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    tl.store(Y + offs, (x * inner * 0.16666666666666666).to(tl.bfloat16))


@triton.jit
def _hsw_bf16_2048(xp, yp):
    X = xp.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    Y = yp.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    offs = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    x = tl.load(X + offs).to(tl.float32)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    tl.store(Y + offs, (x * inner * 0.16666666666666666).to(tl.bfloat16))


@triton.jit
def _hsw_bf16_2048_cg(xp, yp):
    X = xp.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    Y = yp.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    offs = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    x = tl.load(X + offs, cache_modifier=".cg").to(tl.float32)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    tl.store(Y + offs, (x * inner * 0.16666666666666666).to(tl.bfloat16), cache_modifier=".cg")


@triton.jit
def _hsw_bf16_large(xp, yp):
    X = xp.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    Y = yp.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    offs = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    x = tl.load(X + offs).to(tl.float32)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    tl.store(Y + offs, (x * inner * 0.16666666666666666).to(tl.bfloat16))


@triton.jit
def _hsw_f32_small(xp, yp):
    X = xp.to(tl.int64).to(tl.pointer_type(tl.float32))
    Y = yp.to(tl.int64).to(tl.pointer_type(tl.float32))
    offs = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    x = tl.load(X + offs)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    tl.store(Y + offs, x * inner * 0.16666666666666666)


@triton.jit
def _hsw_f32_1024(xp, yp):
    X = xp.to(tl.int64).to(tl.pointer_type(tl.float32))
    Y = yp.to(tl.int64).to(tl.pointer_type(tl.float32))
    offs = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    x = tl.load(X + offs)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    tl.store(Y + offs, x * inner * 0.16666666666666666)


@triton.jit
def _hsw_f32_1024_cg(xp, yp):
    X = xp.to(tl.int64).to(tl.pointer_type(tl.float32))
    Y = yp.to(tl.int64).to(tl.pointer_type(tl.float32))
    offs = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    x = tl.load(X + offs, cache_modifier=".cg")
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    tl.store(Y + offs, x * inner * 0.16666666666666666, cache_modifier=".cg")


@triton.jit
def _hsw_f32_2048(xp, yp):
    X = xp.to(tl.int64).to(tl.pointer_type(tl.float32))
    Y = yp.to(tl.int64).to(tl.pointer_type(tl.float32))
    offs = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    x = tl.load(X + offs)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    tl.store(Y + offs, x * inner * 0.16666666666666666)


@triton.jit
def _hsw_f32_2048_w16(xp, yp):
    X = xp.to(tl.int64).to(tl.pointer_type(tl.float32))
    Y = yp.to(tl.int64).to(tl.pointer_type(tl.float32))
    offs = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    x = tl.load(X + offs)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    tl.store(Y + offs, x * inner * 0.16666666666666666)


@triton.jit
def _hsw_f32_4096_w16(xp, yp):
    X = xp.to(tl.int64).to(tl.pointer_type(tl.float32))
    Y = yp.to(tl.int64).to(tl.pointer_type(tl.float32))
    offs = tl.program_id(0) * 4096 + tl.arange(0, 4096)
    x = tl.load(X + offs)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    tl.store(Y + offs, x * inner * 0.16666666666666666)


# --------------------------------------------------------------- fallbacks
@triton.jit(do_not_specialize=["n"])
def _tensor_fallback(X, Y, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other=0.0)
    v = x.to(tl.float32) if X.dtype.element_ty != tl.float32 else x
    inner = tl.minimum(tl.maximum(v + 3.0, 0.0), 6.0)
    tl.store(Y + offs, (v * inner * 0.16666666666666666).to(Y.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n"])
def _hsw_strided(X, Y, n, SHAPE: tl.constexpr, STRIDES: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    index = pid * BLOCK + tl.arange(0, BLOCK)
    mask = index < n
    rem = index.to(tl.int64)
    off = tl.zeros((BLOCK,), tl.int64)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        c = rem % SHAPE[axis]
        rem = rem // SHAPE[axis]
        off += c * STRIDES[axis]
    x = tl.load(X + off, mask=mask, other=0.0)
    v = x.to(tl.float32) if X.dtype.element_ty != tl.float32 else x
    inner = tl.minimum(tl.maximum(v + 3.0, 0.0), 6.0)
    tl.store(Y + index, (v * inner * 0.16666666666666666).to(Y.dtype.element_ty), mask=mask)


def _merge_dims(shape, strides):
    kept = [(s, st) for s, st in zip(shape, strides) if s != 1]
    shape = [k[0] for k in kept]
    strides = [k[1] for k in kept]
    i = len(shape) - 2
    while i >= 0:
        if strides[i] == strides[i + 1] * shape[i + 1]:
            shape[i] *= shape[i + 1]
            strides[i] = strides[i + 1]
            del shape[i + 1]
            del strides[i + 1]
        i -= 1
    return shape, strides


def _fallback(self, out, n, dt):
    if dt is _F32 or dt is _F16 or dt is _BF16:
        _tensor_fallback[(triton.cdiv(n, 1024),)](
            self, out, n, BLOCK=1024, num_warps=4
        )
    else:
        raise NotImplementedError(
            f"hardswish candidate supports float16/bfloat16/float32, got {dt}"
        )


def _strided(self):
    dt = self.dtype
    if dt is not _F32 and dt is not _F16 and dt is not _BF16:
        raise NotImplementedError(
            f"hardswish candidate supports float16/bfloat16/float32, got {dt}"
        )
    n = self.numel()
    out = self.new_empty(self.shape)
    if n == 0:
        return out
    shape, strides = _merge_dims(list(self.shape), list(self.stride()))
    if not shape:
        shape, strides = [1], [0]
    _hsw_strided[(triton.cdiv(n, 256),)](
        self, out, n, tuple(shape), tuple(strides), BLOCK=256, num_warps=4
    )
    return out


def _slow(self):
    dt = self.dtype
    if dt is not _F32 and dt is not _F16 and dt is not _BF16:
        raise NotImplementedError(
            f"hardswish candidate supports float16/bfloat16/float32, got {dt}"
        )
    n = self.numel()
    if n == 0:
        return self.new_empty(self.shape)
    return _strided(self)


def _build(n, dt):
    if dt is _F16:
        if n == 1024:
            kern, block, warps = _hsw_f16_small, 1024, 4
        elif n >= 2048 and n % 2048 == 0:
            if n >= _LARGE_N:
                kern, block, warps = _hsw_f16_large, 2048, 8
            elif n >= _CG_MIN:
                kern, block, warps = _hsw_f16_2048_cg, 2048, 4
            else:
                kern, block, warps = _hsw_f16_2048, 2048, 4
        else:
            return None
    elif dt is _BF16:
        if n == 1024:
            kern, block, warps = _hsw_bf16_small, 1024, 4
        elif n >= 2048 and n % 2048 == 0:
            if n >= _LARGE_N:
                kern, block, warps = _hsw_bf16_large, 2048, 8
            elif n >= _CG_MIN:
                kern, block, warps = _hsw_bf16_2048_cg, 2048, 4
            else:
                kern, block, warps = _hsw_bf16_2048, 2048, 4
        else:
            return None
    elif dt is _F32:
        if n == 1024:
            kern, block, warps = _hsw_f32_small, 1024, 4
        elif n >= _LARGE_N:
            if n % 4096 == 0:
                kern, block, warps = _hsw_f32_4096_w16, 4096, 16
            elif n % 2048 == 0:
                kern, block, warps = _hsw_f32_2048_w16, 2048, 16
            elif n % 1024 == 0:
                kern, block, warps = _hsw_f32_1024, 1024, 4
            else:
                return None
        elif n >= _CG_MIN and n % 1024 == 0:
            kern, block, warps = _hsw_f32_1024_cg, 1024, 4
        elif n >= 2048 and n % 2048 == 0:
            kern, block, warps = _hsw_f32_2048, 2048, 8
        elif n >= 1024 and n % 1024 == 0:
            kern, block, warps = _hsw_f32_1024, 1024, 4
        else:
            return None
    else:
        return None
    try:
        c = kern.warmup(_DUMMY_ADDR, _DUMMY_ADDR, grid=(1,), num_warps=warps)
        exe = c.run
        md = getattr(c, "metadata", None)
        if (getattr(c, "compile_only", False)
                or getattr(exe, "compile_only", False)
                or getattr(exe, "enable_msprof_register_tensor", False)
                or getattr(md, "debug_enabled", False)
                or getattr(md, "debug", False)):
            return None
        raw = getattr(exe, "launch", None)
        if not callable(raw):
            return None
        return (raw, c.function, c.packed_metadata, n // block)
    except Exception:
        return None


def _make_run():
    last_n = 0
    last_dt = None
    last_raw = None
    last_fn = None
    last_meta = None
    last_grid = None
    cache = _CACHE
    build = _build
    fallback = _fallback
    slow = _slow
    get_stream = _GET_STREAM
    empty_like = _EMPTY_LIKE
    f32, f16, bf16 = _F32, _F16, _BF16

    def run(self):
        nonlocal last_n, last_dt, last_raw, last_fn, last_meta, last_grid
        n = self.numel()
        if self.is_contiguous():
            dt = self.dtype
            if last_n == n and last_dt is dt:
                raw = last_raw
                fn = last_fn
                meta = last_meta
                grid = last_grid
            else:
                entry = cache.get((dt, n))
                if entry is None:
                    entry = build(n, dt)
                    if entry is None:
                        if n == 0:
                            if dt is not f32 and dt is not f16 and dt is not bf16:
                                raise NotImplementedError(
                                    f"hardswish candidate supports float16/bfloat16/float32, got {dt}"
                                )
                            return self.new_empty(self.shape)
                        out = empty_like(self)
                        fallback(self, out, n, dt)
                        return out
                    if len(cache) >= 128:
                        cache.clear()
                    cache[(dt, n)] = entry
                raw, fn, meta, grid = entry
                last_n = n
                last_dt = dt
                last_raw = raw
                last_fn = fn
                last_meta = meta
                last_grid = grid
            out = empty_like(self)
            raw(False, grid, 1, 1, get_stream(0), fn, None, meta, None, None, None,
                self.data_ptr(), out.data_ptr())
            return out
        return slow(self)

    return run


run = _make_run()
