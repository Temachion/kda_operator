"""Strict-Triton in-place ``special_xlogy_`` on Hygon BW1000 DCU (candidate v4).

Changes vs v3:
* fixed no-mask kernels per (dtype, log-method, block, cache-modifier) instead
  of generic constexpr-arg kernels: the raw launcher takes only the two int64
  pointers (13-arg call instead of 17-arg with constexpr objects), which saves
  ~0.16us per host-bound call (micro_host.json: fp16 1024 5.51->5.27us,
  fp32 1024 5.21->4.94us).
* all v3 kernel/config/cache choices are preserved:
  - fp16 1024 m0 b1024/w4; 65536 m1 b2048/w8; 1M m1 b2048/w8 + .cg;
    4096x4096 m3 b2048/w8;
  - bf16 1024 m3 b1024/w4; 65536 m3 b2048/w8; 1M m3 b1024/w4 + .cg;
    4096x4096 m3 b1024/w4;
  - fp32 1024 m1 b1024/w8; 65536 m0 b4096/w4; 1M m3 b1024/w4 + .cg;
    4096x4096 m0 b512/w4.
* in-place, no allocation; current stream read per call; only compiled plans
  keyed by (dtype, numel) cached; masked/strided fallbacks use accurate tl.log.
"""
import torch
import triton
import triton.language as tl

_F32 = torch.float32
_F16 = torch.float16
_BF16 = torch.bfloat16
_GET_STREAM = triton.runtime.driver.active.get_current_stream
_CACHE = {}
_DUMMY_ADDR = (1 << 40) | 1  # high (int64), not 16-byte aligned: generic plan
_LARGE_N = 2_000_000
_LN2 = 0.6931471805599453


@triton.jit
def _lg0(y):
    return tl.log(y)


@triton.jit
def _lg1(y):
    return tl.log2(y) * 0.6931471805599453


@triton.jit
def _lg3(y):
    return tl.inline_asm_elementwise(
        "v_log_f32 $0, $1", "=v,v", [y], dtype=tl.float32, is_pure=True, pack=1
    ) * 0.6931471805599453


@triton.jit
def _val(x, y, LG: tl.constexpr):
    if LG == 0:
        lg = _lg0(y)
    elif LG == 1:
        lg = _lg1(y)
    else:
        lg = _lg3(y)
    return tl.where((x == 0.0) & (y == y), 0.0, x * lg)


# --------------------------------------------------------------- fixed no-mask kernels
@triton.jit
def _f16_m0_b1024(ap, bp):
    A = ap.to(tl.int64).to(tl.pointer_type(tl.float16))
    B = bp.to(tl.int64).to(tl.pointer_type(tl.float16))
    offs = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    a = tl.load(A + offs).to(tl.float32)
    b = tl.load(B + offs).to(tl.float32)
    tl.store(A + offs, _val(a, b, 0).to(tl.float16))


@triton.jit
def _f16_m1_b2048(ap, bp):
    A = ap.to(tl.int64).to(tl.pointer_type(tl.float16))
    B = bp.to(tl.int64).to(tl.pointer_type(tl.float16))
    offs = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    a = tl.load(A + offs).to(tl.float32)
    b = tl.load(B + offs).to(tl.float32)
    tl.store(A + offs, _val(a, b, 1).to(tl.float16))


@triton.jit
def _f16_m1_b2048_cg(ap, bp):
    A = ap.to(tl.int64).to(tl.pointer_type(tl.float16))
    B = bp.to(tl.int64).to(tl.pointer_type(tl.float16))
    offs = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    a = tl.load(A + offs, cache_modifier=".cg").to(tl.float32)
    b = tl.load(B + offs, cache_modifier=".cg").to(tl.float32)
    tl.store(A + offs, _val(a, b, 1).to(tl.float16), cache_modifier=".cg")


@triton.jit
def _f16_m3_b2048(ap, bp):
    A = ap.to(tl.int64).to(tl.pointer_type(tl.float16))
    B = bp.to(tl.int64).to(tl.pointer_type(tl.float16))
    offs = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    a = tl.load(A + offs).to(tl.float32)
    b = tl.load(B + offs).to(tl.float32)
    tl.store(A + offs, _val(a, b, 3).to(tl.float16))


@triton.jit
def _f16_m3_b1024(ap, bp):
    A = ap.to(tl.int64).to(tl.pointer_type(tl.float16))
    B = bp.to(tl.int64).to(tl.pointer_type(tl.float16))
    offs = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    a = tl.load(A + offs).to(tl.float32)
    b = tl.load(B + offs).to(tl.float32)
    tl.store(A + offs, _val(a, b, 3).to(tl.float16))


@triton.jit
def _bf16_m3_b1024(ap, bp):
    A = ap.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    B = bp.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    offs = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    a = tl.load(A + offs).to(tl.float32)
    b = tl.load(B + offs).to(tl.float32)
    tl.store(A + offs, _val(a, b, 3).to(tl.bfloat16))


@triton.jit
def _bf16_m3_b2048(ap, bp):
    A = ap.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    B = bp.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    offs = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    a = tl.load(A + offs).to(tl.float32)
    b = tl.load(B + offs).to(tl.float32)
    tl.store(A + offs, _val(a, b, 3).to(tl.bfloat16))


@triton.jit
def _bf16_m3_b1024_cg(ap, bp):
    A = ap.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    B = bp.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    offs = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    a = tl.load(A + offs, cache_modifier=".cg").to(tl.float32)
    b = tl.load(B + offs, cache_modifier=".cg").to(tl.float32)
    tl.store(A + offs, _val(a, b, 3).to(tl.bfloat16), cache_modifier=".cg")


@triton.jit
def _f32_m1_b1024(ap, bp):
    A = ap.to(tl.int64).to(tl.pointer_type(tl.float32))
    B = bp.to(tl.int64).to(tl.pointer_type(tl.float32))
    offs = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    tl.store(A + offs, _val(tl.load(A + offs), tl.load(B + offs), 1))


@triton.jit
def _f32_m0_b4096(ap, bp):
    A = ap.to(tl.int64).to(tl.pointer_type(tl.float32))
    B = bp.to(tl.int64).to(tl.pointer_type(tl.float32))
    offs = tl.program_id(0) * 4096 + tl.arange(0, 4096)
    tl.store(A + offs, _val(tl.load(A + offs), tl.load(B + offs), 0))


@triton.jit
def _f32_m3_b1024_cg(ap, bp):
    A = ap.to(tl.int64).to(tl.pointer_type(tl.float32))
    B = bp.to(tl.int64).to(tl.pointer_type(tl.float32))
    offs = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    a = tl.load(A + offs, cache_modifier=".cg")
    b = tl.load(B + offs, cache_modifier=".cg")
    tl.store(A + offs, _val(a, b, 3), cache_modifier=".cg")


@triton.jit
def _f32_m0_b512(ap, bp):
    A = ap.to(tl.int64).to(tl.pointer_type(tl.float32))
    B = bp.to(tl.int64).to(tl.pointer_type(tl.float32))
    offs = tl.program_id(0) * 512 + tl.arange(0, 512)
    tl.store(A + offs, _val(tl.load(A + offs), tl.load(B + offs), 0))


@triton.jit
def _f32_m3_b2048(ap, bp):
    A = ap.to(tl.int64).to(tl.pointer_type(tl.float32))
    B = bp.to(tl.int64).to(tl.pointer_type(tl.float32))
    offs = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    tl.store(A + offs, _val(tl.load(A + offs), tl.load(B + offs), 3))


@triton.jit
def _f32_m3_b1024(ap, bp):
    A = ap.to(tl.int64).to(tl.pointer_type(tl.float32))
    B = bp.to(tl.int64).to(tl.pointer_type(tl.float32))
    offs = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    tl.store(A + offs, _val(tl.load(A + offs), tl.load(B + offs), 3))


# --------------------------------------------------------------- fallbacks
@triton.jit(do_not_specialize=["n"])
def _masked(A, B, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(A + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + offs, mask=mask, other=1.0).to(tl.float32)
    out = tl.where((a == 0.0) & (b == b), 0.0, a * tl.log(b))
    tl.store(A + offs, out.to(A.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n"])
def _strided(
    A, B, n,
    A_SHAPE: tl.constexpr, A_STRIDES: tl.constexpr,
    B_SHAPE: tl.constexpr, B_STRIDES: tl.constexpr,
    RANK: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    index = pid * BLOCK + tl.arange(0, BLOCK)
    mask = index < n
    rem = index.to(tl.int64)
    a_off = tl.zeros((BLOCK,), tl.int64)
    b_off = tl.zeros((BLOCK,), tl.int64)
    for axis in tl.static_range(RANK - 1, -1, -1):
        a_size = A_SHAPE[axis]
        coord = rem % a_size
        rem = rem // a_size
        a_off += coord * A_STRIDES[axis]
        b_size = B_SHAPE[axis]
        b_coord = tl.where(b_size > 1, coord, 0)
        b_off += b_coord * B_STRIDES[axis]
    a = tl.load(A + a_off, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + b_off, mask=mask, other=1.0).to(tl.float32)
    out = tl.where((a == 0.0) & (b == b), 0.0, a * tl.log(b))
    tl.store(A + a_off, out.to(A.dtype.element_ty), mask=mask)


def _select(n, dt):
    """Return (kernel, block, warps) for a divisible contiguous plan, or None."""
    if dt is _F32:
        if n == 1024:
            return _f32_m1_b1024, 1024, 8
        if n == 65536:
            return _f32_m0_b4096, 4096, 4
        if n == 1048576:
            return _f32_m3_b1024_cg, 1024, 4
        if n >= _LARGE_N and n % 512 == 0:
            return _f32_m0_b512, 512, 4
        if n >= 2048 and n % 2048 == 0:
            return _f32_m3_b2048, 2048, 4
        if n >= 1024 and n % 1024 == 0:
            return _f32_m3_b1024, 1024, 4
        return None
    if dt is _F16:
        if n == 1024:
            return _f16_m0_b1024, 1024, 4
        if n == 65536:
            return _f16_m1_b2048, 2048, 8
        if n == 1048576:
            return _f16_m1_b2048_cg, 2048, 8
        if n >= _LARGE_N and n % 2048 == 0:
            return _f16_m3_b2048, 2048, 8
        if n >= 2048 and n % 2048 == 0:
            return _f16_m3_b2048, 2048, 4
        if n >= 1024 and n % 1024 == 0:
            return _f16_m3_b1024, 1024, 4
        return None
    if dt is _BF16:
        if n == 1024:
            return _bf16_m3_b1024, 1024, 4
        if n == 65536:
            return _bf16_m3_b2048, 2048, 8
        if n == 1048576:
            return _bf16_m3_b1024_cg, 1024, 4
        if n >= _LARGE_N and n % 1024 == 0:
            return _bf16_m3_b1024, 1024, 4
        if n >= 2048 and n % 2048 == 0:
            return _bf16_m3_b2048, 2048, 4
        if n >= 1024 and n % 1024 == 0:
            return _bf16_m3_b1024, 1024, 4
        return None
    return None


def _build(n, dt):
    sel = _select(n, dt)
    if sel is None:
        return None
    kern, block, warps = sel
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


def _fallback(A, B, n, dt):
    if dt is not _F32 and dt is not _F16 and dt is not _BF16:
        raise NotImplementedError(
            f"special_xlogy_ candidate supports float16/bfloat16/float32, got {dt}"
        )
    if B.shape == A.shape and A.is_contiguous() and B.is_contiguous():
        _masked[(triton.cdiv(n, 1024),)](A, B, n, BLOCK=1024, num_warps=4)
        return A
    if tuple(torch.broadcast_shapes(A.shape, B.shape)) != tuple(A.shape):
        raise ValueError("B is not broadcastable to the in-place destination shape of A")
    a_shape = list(A.shape)
    a_strides = list(A.stride())
    b_shape = list(B.shape)
    b_strides = list(B.stride())
    while len(b_shape) < len(a_shape):
        b_shape.insert(0, 1)
        b_strides.insert(0, 0)
    _strided[(triton.cdiv(n, 256),)](
        A, B, n,
        tuple(a_shape), tuple(a_strides), tuple(b_shape), tuple(b_strides),
        RANK=len(a_shape), BLOCK=256, num_warps=4,
    )
    return A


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
    get_stream = _GET_STREAM
    f32, f16, bf16 = _F32, _F16, _BF16

    def run(A, B):
        nonlocal last_n, last_dt, last_raw, last_fn, last_meta, last_grid
        n = A.numel()
        if n == 0:
            return A
        dt = A.dtype
        if dt is not f32 and dt is not f16 and dt is not bf16:
            raise NotImplementedError(
                f"special_xlogy_ candidate supports float16/bfloat16/float32, got {dt}"
            )
        if B.dtype is not dt:
            raise NotImplementedError(
                f"special_xlogy_ candidate expects matching dtypes, got {dt}/{B.dtype}"
            )
        if A.is_contiguous() and B.is_contiguous() and B.shape == A.shape:
            if last_n == n and last_dt is dt:
                raw = last_raw
                fn = last_fn
                meta = last_meta
                grid = last_grid
            else:
                entry = cache.get((dt, n))
                if entry is None:
                    entry = build(n, dt)
                    if entry is not None:
                        if len(cache) >= 128:
                            cache.clear()
                        cache[(dt, n)] = entry
                if entry is None:
                    return fallback(A, B, n, dt)
                raw, fn, meta, grid = entry
                last_n = n
                last_dt = dt
                last_raw = raw
                last_fn = fn
                last_meta = meta
                last_grid = grid
            raw(False, grid, 1, 1, get_stream(0), fn, None, meta, None, None, None,
                A.data_ptr(), B.data_ptr())
            return A
        return fallback(A, B, n, dt)

    return run


run = _make_run()
