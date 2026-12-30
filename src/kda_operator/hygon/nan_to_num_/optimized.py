"""Strict-Triton in-place ``nan_to_num_`` on Hygon BW1000 (DCU), round-1 candidate.

Contract (frozen delivered ``operators/nan_to_num_``; trusted task contract):
  * ``run(A, nan=None, posinf=None, neginf=None)`` mutates every logical element
    of ``A`` in place and returns ``A`` (a tensor aliasing the input; no
    allocation).
  * shape, dtype, device, strides and storage_offset of ``A`` are unchanged.
  * defaults: ``nan=None`` -> 0.0, ``posinf=None`` -> finfo(dtype).max,
    ``neginf=None`` -> finfo(dtype).min; an explicit ``nan``/``posinf``/``neginf``
    replaces the corresponding class only.
  * semantics: NaN -> nan, +Inf -> posinf, -Inf -> neginf; every other value
    (including -0.0 and finite denormals) passes through bit-exactly.  Signed
    zero of an explicit replacement (e.g. ``neginf=-0.0``) is preserved.
  * non-contiguous views (``base[..., 0]``, transpose/permute, gappy slices,
    negative strides, offset slices, 0-d views) only write logical elements;
    storage gaps between them are never touched.
  * dtypes in the frozen contract: float16, bfloat16, float32.  Non-floating
    tensors are a no-op returning ``A`` (native torch behaviour).
  * empty tensors are a no-op returning ``A``; 0-d scalars are supported; any
    storage offset / alignment is supported; the caller's current stream is
    honoured on every call; only compiled Triton launchers are cached (never
    tensors, streams or results).

Fast path: for a contiguous tensor with a high, element-aligned base address
(``sp >= 2**31`` and 4-byte aligned for float32 / 2-byte aligned for 16-bit),
a single-pointer in-place Triton kernel is launched through Triton's compiled
``run.launch`` raw C entry.  The default saturating request (``posinf`` and
``neginf`` omitted, ``nan`` omitted or +0.0) uses a kernel whose replacement
constants are compile-time values, so only the pointer, dtype code and block
size cross the C boundary; the launch address specialization class
(``address & 15``) is part of the launcher cache key so Triton's alignment
specialization matches the live address.  Explicit-parameter requests use the
same raw launcher with runtime scalar arguments.  Every other layout/address
falls back to strict-Triton element-lane or rank-generic strided kernels; no
torch device compute, copy or non-Triton fallback is used anywhere.
"""
import math

import torch
import triton
import triton.language as tl

_F32 = torch.float32
_F16 = torch.float16
_BF16 = torch.bfloat16

# finfo(dtype).max -- the default posinf replacement; default neginf is -max.
_F32_MAX = 3.4028234663852886e38
_F16_MAX = 65504.0
_BF16_MAX = 3.3895313892515355e38

_I32_LIMIT = 1 << 31
_COPYSIGN = math.copysign
_GET_STREAM = triton.runtime.driver.active.get_current_stream
_SINGLE_DEVICE = torch.cuda.device_count() == 1
_CACHE = {}
_ELEM_BLOCK = 1024
_ELEM_WARPS = 4
_STRIDED_BLOCK = 256
_STRIDED_WARPS = 4
_STRIDED_MAX_DIMS = 8


# --------------------------------------------------------------------------- device helpers
@triton.jit
def _ntn_replace(x, nan_v, pos_v, neg_v):
    """fp32 compare/select core: NaN -> nan, +Inf -> pos, -Inf -> neg, else x."""
    y = tl.where(x != x, nan_v, x)
    y = tl.where(x == float("inf"), pos_v, y)
    y = tl.where(x == float("-inf"), neg_v, y)
    return y


@triton.jit
def _ntn_default_f32(x):
    """fp32 default saturating core: NaN -> +0.0, +-Inf -> +-finfo.max.

    The NaN condition is evaluated first, then +Inf, then -Inf.  This exact
    order matches the probe stage kernel that measured at parity with native on
    bf16 4096x4096; the +Inf/-Inf/NaN order produced a longer bf16 instruction
    sequence (365 vs 335 amdgcn lines) and a measured ~2.5-3us large-shape loss.
    """
    y = tl.where(x != x, 0.0, x)
    y = tl.where(x == float("inf"), 3.4028234663852886e38, y)
    y = tl.where(x == float("-inf"), -3.4028234663852886e38, y)
    return y


@triton.jit
def _ntn_default_f16(x):
    """float16 default saturating core on an fp32-staged value (NaN-first order)."""
    y = tl.where(x != x, 0.0, x)
    y = tl.where(x == float("inf"), 65504.0, y)
    y = tl.where(x == float("-inf"), -65504.0, y)
    return y


@triton.jit
def _ntn_default_bf16(x):
    """bfloat16 default saturating core on an fp32-staged value (NaN-first order)."""
    y = tl.where(x != x, 0.0, x)
    y = tl.where(x == float("inf"), 3.3895313892515355e38, y)
    y = tl.where(x == float("-inf"), -3.3895313892515355e38, y)
    return y


# --------------------------------------------------------------------------- fast-path kernels
@triton.jit
def _ntn_default_nm(addr, DT: tl.constexpr, BLOCK: tl.constexpr):
    """Default saturating request, no tail mask (host guards n % BLOCK == 0)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if DT == 1:
        X = addr.to(tl.int64).to(tl.pointer_type(tl.float32))
        x = tl.load(X + offs)
        tl.store(X + offs, _ntn_default_f32(x))
    elif DT == 2:
        X = addr.to(tl.int64).to(tl.pointer_type(tl.float16))
        x = tl.load(X + offs).to(tl.float32)
        tl.store(X + offs, _ntn_default_f16(x).to(tl.float16))
    else:
        X = addr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        x = tl.load(X + offs).to(tl.float32)
        tl.store(X + offs, _ntn_default_bf16(x).to(tl.bfloat16))


@triton.jit(do_not_specialize=["n"])
def _ntn_default_m(addr, n, DT: tl.constexpr, BLOCK: tl.constexpr):
    """Default saturating request with a tail mask."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    if DT == 1:
        X = addr.to(tl.int64).to(tl.pointer_type(tl.float32))
        x = tl.load(X + offs, mask=mask, other=0.0)
        tl.store(X + offs, _ntn_default_f32(x), mask=mask)
    elif DT == 2:
        X = addr.to(tl.int64).to(tl.pointer_type(tl.float16))
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(X + offs, _ntn_default_f16(x).to(tl.float16), mask=mask)
    else:
        X = addr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(X + offs, _ntn_default_bf16(x).to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["nan_v", "pos_v", "neg_v"])
def _ntn_param_nm(addr, nan_v, pos_v, neg_v, DT: tl.constexpr, BLOCK: tl.constexpr):
    """Explicit nan/posinf/neginf request, no tail mask."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if DT == 1:
        X = addr.to(tl.int64).to(tl.pointer_type(tl.float32))
        x = tl.load(X + offs)
        tl.store(X + offs, _ntn_replace(x, nan_v, pos_v, neg_v))
    elif DT == 2:
        X = addr.to(tl.int64).to(tl.pointer_type(tl.float16))
        x = tl.load(X + offs).to(tl.float32)
        y = _ntn_replace(x, nan_v, pos_v, neg_v)
        tl.store(X + offs, y.to(tl.float16))
    else:
        X = addr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        x = tl.load(X + offs).to(tl.float32)
        y = _ntn_replace(x, nan_v, pos_v, neg_v)
        tl.store(X + offs, y.to(tl.bfloat16))


@triton.jit(do_not_specialize=["n", "nan_v", "pos_v", "neg_v"])
def _ntn_param_m(addr, n, nan_v, pos_v, neg_v, DT: tl.constexpr, BLOCK: tl.constexpr):
    """Explicit nan/posinf/neginf request with a tail mask."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    if DT == 1:
        X = addr.to(tl.int64).to(tl.pointer_type(tl.float32))
        x = tl.load(X + offs, mask=mask, other=0.0)
        tl.store(X + offs, _ntn_replace(x, nan_v, pos_v, neg_v), mask=mask)
    elif DT == 2:
        X = addr.to(tl.int64).to(tl.pointer_type(tl.float16))
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        y = _ntn_replace(x, nan_v, pos_v, neg_v)
        tl.store(X + offs, y.to(tl.float16), mask=mask)
    else:
        X = addr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        y = _ntn_replace(x, nan_v, pos_v, neg_v)
        tl.store(X + offs, y.to(tl.bfloat16), mask=mask)


# --------------------------------------------------------------------------- fallback kernels
@triton.jit(do_not_specialize=["n", "nan_v", "pos_v", "neg_v"])
def _ntn_elem(X, n, nan_v, pos_v, neg_v, BLOCK: tl.constexpr):
    """Element-lane contiguous fallback (any length/alignment, tensor arg)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    y = _ntn_replace(x, nan_v, pos_v, neg_v)
    tl.store(X + offs, y.to(X.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n", "nan_v", "pos_v", "neg_v", "base",
                               "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
                               "t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"])
def _ntn_strided(X, n, nan_v, pos_v, neg_v, base,
                 s0, s1, s2, s3, s4, s5, s6, s7,
                 t0, t1, t2, t3, t4, t5, t6, t7,
                 NDIM: tl.constexpr, BLOCK: tl.constexpr):
    """Rank<=8 strided in-place nan_to_num_: logical flat index -> storage offset."""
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
    x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
    y = _ntn_replace(x, nan_v, pos_v, neg_v)
    tl.store(X + off, y.to(X.dtype.element_ty), mask=mask)


# --------------------------------------------------------------------------- host arbitration
def _dt_code(dt):
    if dt is _F32:
        return 1
    if dt is _F16:
        return 2
    if dt is _BF16:
        return 3
    raise NotImplementedError(
        f"nan_to_num_ candidate supports float16/bfloat16/float32, got {dt}")


def _dtype_limit(dt):
    if dt is _F32:
        return _F32_MAX
    if dt is _F16:
        return _F16_MAX
    if dt is _BF16:
        return _BF16_MAX
    raise NotImplementedError(
        f"nan_to_num_ candidate supports float16/bfloat16/float32, got {dt}")


def _resolve(nan, posinf, neginf, limit):
    """Effective (nan_v, pos_v, neg_v) and whether this is the default request."""
    default = posinf is None and neginf is None and (
        nan is None or (nan == 0.0 and _COPYSIGN(1.0, nan) > 0.0))
    nan_v = 0.0 if nan is None else float(nan)
    pos_v = limit if posinf is None else float(posinf)
    neg_v = -limit if neginf is None else float(neginf)
    return default, nan_v, pos_v, neg_v


def _plan(dt, n):
    """(block, num_warps) for a contiguous fast-path launch.

    BLOCK 1024 / 4 warps is the measured best host-bound tile for every dtype
    on the small/medium sizes; 16-bit 4096x4096 uses BLOCK 2048 / 8 warps
    (~54.6us vs 58.5us at 1024/4) and float32 large uses 1024 / 4 warps
    (~104.0us).  The 2048-element 16-bit tile is only selected when n is
    divisible by it, so the no-tail-mask kernel applies.
    """
    if dt is not _F32 and n >= 4000000 and n % 2048 == 0:
        return 2048, 8
    return 1024, 4


def _install(dt, n, sp, default):
    """Compile once for (dtype, n, address alignment class) and cache launcher."""
    dtcode = _dt_code(dt)
    block, warps = _plan(dt, n)
    nomask = (n % block) == 0
    grid = (n // block) if nomask else ((n + block - 1) // block)
    try:
        if default:
            if nomask:
                c = _ntn_default_nm.warmup(sp, DT=dtcode, BLOCK=block,
                                           grid=(1,), num_warps=warps)
            else:
                c = _ntn_default_m.warmup(sp, n, DT=dtcode, BLOCK=block,
                                          grid=(1,), num_warps=warps)
        else:
            if nomask:
                c = _ntn_param_nm.warmup(sp, 0.0, 0.0, 0.0, DT=dtcode,
                                         BLOCK=block, grid=(1,), num_warps=warps)
            else:
                c = _ntn_param_m.warmup(sp, n, 0.0, 0.0, 0.0, DT=dtcode,
                                        BLOCK=block, grid=(1,), num_warps=warps)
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
        return (raw, c.function, c.packed_metadata, dtcode, block, nomask, grid)
    except Exception:
        return None


# --------------------------------------------------------------------------- slow paths
def _run_elem(A, n, nan, posinf, neginf):
    """Strict-Triton element-lane fallback for misaligned/low-address tensors."""
    dt = A.dtype
    limit = _dtype_limit(dt)
    _, nan_v, pos_v, neg_v = _resolve(nan, posinf, neginf, limit)
    grid = (triton.cdiv(n, _ELEM_BLOCK),)
    _ntn_elem[grid](A, n, nan_v, pos_v, neg_v, BLOCK=_ELEM_BLOCK,
                    num_warps=_ELEM_WARPS)
    return A


def _launch_strided(A, n, shape, strides, nan_v, pos_v, neg_v, base):
    rank = len(shape)
    if rank == 0:
        _ntn_elem[(1,)](A, n, nan_v, pos_v, neg_v, BLOCK=_ELEM_BLOCK,
                        num_warps=_ELEM_WARPS)
        return
    if rank > _STRIDED_MAX_DIMS:
        step_shape = shape[1:]
        step_strides = strides[1:]
        sub_n = 1
        for s in step_shape:
            sub_n *= s
        for i in range(shape[0]):
            _launch_strided(A, sub_n, step_shape, step_strides,
                            nan_v, pos_v, neg_v, base + i * strides[0])
        return
    sizes = [1] * _STRIDED_MAX_DIMS
    st = [0] * _STRIDED_MAX_DIMS
    for d in range(rank):
        sizes[_STRIDED_MAX_DIMS - rank + d] = shape[d]
        st[_STRIDED_MAX_DIMS - rank + d] = strides[d]
    grid = (triton.cdiv(n, _STRIDED_BLOCK),)
    _ntn_strided[grid](
        A, n, nan_v, pos_v, neg_v, base,
        sizes[0], sizes[1], sizes[2], sizes[3],
        sizes[4], sizes[5], sizes[6], sizes[7],
        st[0], st[1], st[2], st[3],
        st[4], st[5], st[6], st[7],
        NDIM=rank, BLOCK=_STRIDED_BLOCK, num_warps=_STRIDED_WARPS,
    )


def _run_strided(A, nan, posinf, neginf):
    dt = A.dtype
    if dt is not _F32 and dt is not _F16 and dt is not _BF16:
        return _run_other(A, nan, posinf, neginf)
    limit = _dtype_limit(dt)
    _, nan_v, pos_v, neg_v = _resolve(nan, posinf, neginf, limit)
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
    _launch_strided(A, n, shape, strides, nan_v, pos_v, neg_v, 0)
    return A


def _run_other(A, nan, posinf, neginf):
    """Non-floating dtypes are a no-op; unsupported floating dtypes are rejected."""
    if not A.is_floating_point():
        return A
    raise NotImplementedError(
        f"nan_to_num_ candidate supports float16/bfloat16/float32, got {A.dtype}")


# --------------------------------------------------------------------------- entry
def run(A, nan=None, posinf=None, neginf=None,
        _f32=_F32, _f16=_F16, _bf16=_BF16, _cache=_CACHE,
        _get_stream=_GET_STREAM, _single=_SINGLE_DEVICE, _limit=_I32_LIMIT,
        _copysign=_COPYSIGN, _install=_install, _run_elem=_run_elem,
        _run_strided=_run_strided):
    """In-place ``nan_to_num_`` of ``A`` in strict Triton; returns ``A``."""
    if not A.is_contiguous():
        return _run_strided(A, nan, posinf, neginf)
    n = A.numel()
    if not n:
        return A
    dt = A.dtype
    sp = A.data_ptr()
    if dt is _f32:
        if (sp & 3) or sp < _limit:
            return _run_elem(A, n, nan, posinf, neginf)
        limit = 3.4028234663852886e38
        dtcode = 1
    elif dt is _f16 or dt is _bf16:
        if (sp & 1) or sp < _limit:
            return _run_elem(A, n, nan, posinf, neginf)
        if dt is _f16:
            limit = 65504.0
            dtcode = 2
        else:
            limit = 3.3895313892515355e38
            dtcode = 3
    else:
        return _run_other(A, nan, posinf, neginf)
    default = posinf is None and neginf is None and (
        nan is None or (nan == 0.0 and _copysign(1.0, nan) > 0.0))
    key = (dt, n, sp & 15, default)
    entry = _cache.get(key)
    if entry is None:
        entry = _install(dt, n, sp, default)
        if entry is None:
            return _run_elem(A, n, nan, posinf, neginf)
        if len(_cache) >= 128:
            _cache.clear()
        _cache[key] = entry
    raw, func, meta, _dtcode, block, nomask, grid = entry
    stream = _get_stream(0) if _single else _get_stream(A.get_device())
    if default:
        if nomask:
            raw(False, grid, 1, 1, stream, func, None, meta, None, None, None,
                sp, dtcode, block)
        else:
            raw(False, grid, 1, 1, stream, func, None, meta, None, None, None,
                sp, n, dtcode, block)
    else:
        nan_v = 0.0 if nan is None else float(nan)
        pos_v = limit if posinf is None else float(posinf)
        neg_v = -limit if neginf is None else float(neginf)
        if nomask:
            raw(False, grid, 1, 1, stream, func, None, meta, None, None, None,
                sp, nan_v, pos_v, neg_v, dtcode, block)
        else:
            raw(False, grid, 1, 1, stream, func, None, meta, None, None, None,
                sp, n, nan_v, pos_v, neg_v, dtcode, block)
    return A
