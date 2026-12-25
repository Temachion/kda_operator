#!/usr/bin/env python3
"""Strict-Triton Gcd (greatest common divisor) candidate for Hygon BW1000 (gfx936).

Contract (CANNBench official-tasks v2.1.1 Gcd):
  y = gcd(x1, x2) elementwise, x1/x2 broadcast, x1/x2/y share one dtype in
  {int16, int32, int64}; exact integer results; non-negative when representable;
  when the true gcd is 2^(bitwidth-1) the same-dtype INT_MIN bit pattern is
  returned (e.g. gcd(INT_MIN, 0) == INT_MIN, gcd(INT_MIN, 5) == 1); output is a
  new contiguous tensor on the input device; inputs are never mutated.

Design:
  * Unsigned binary (Stein) GCD on |x| viewed as a W-bit unsigned value:
    int16/int32 in uint32, int64 in uint64.  The two's-complement INT_MIN wrap
    convention follows from the bit pattern.
  * ctz is a single AMD VALU instruction (`v_ffbl_b32`, bitcast to uint32)
    masked with & 31, so ctz(0) yields 31 and every shift stays in range; the
    zero-operand result is selected afterwards.
  * The odd-part binary GCD loop runs a block-uniform bound of
    bitlength(max(u|v)) iterations (proved sufficient; worst case (2^k-1, 1)
    needs exactly k).  The bound is computed once per block from the block
    maximum, so there is no per-iteration reduction, and each iteration is a
    cheap max/min/difference update with one asm ctz.  The update is
    unconditional: a finished lane (g, 0) absorbs to (0, g) on the next
    iteration and remains fixed there, so the loop needs no active mask and no
    selects, and the result is (u | v) << sh.
  * int64 uses an in-kernel 32-bit fast path when all values in the block fit
    in 32 bits (all official int64 ranges), falling back to the full 64-bit
    loop for wide values and INT64_MIN.
  * Dispatch:
      - same-shape contiguous operands -> 1-D contiguous kernel (output
        flattened; no per-element index math);
      - x1 contiguous over the broadcast output shape:
          * x2 broadcast on axis 0 with a contiguous innermost axis ->
            row-tiled kernel (contiguous column loads, no div/mod);
          * x2 varying along axis 0 with unit stride, broadcast innermost ->
            column-tiled kernel (one scalar x2 per row, contiguous x1/out);
          * otherwise -> flat-x1 index kernel with compile-time shape/strides
            so constant div/mod fold and dead axes are eliminated; scalar x2
            skips index math entirely;
      - general broadcast / non-contiguous / permuted / offset views -> general
        index kernel over the collapsed broadcast shape (effective rank <= 8;
        effective rank > 8 raises ValueError, which is outside the Gcd contract
        of rank 1..8).
  * Hot path: metadata-only route cache keyed by (dtype, device, shapes,
    strides) plus a compiled-plan cache keyed by the route and pointer
    alignment bits; plans bind a direct compiled launcher
    (`HIPLauncher.launch`) when available, with a standard Triton JIT fallback.
    No tensor values, pointers, outputs or streams are cached; the current
    stream is queried per call.

All device computation is in Triton; torch is used only for metadata and output
allocation.
"""

import torch
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Stream getter (queried every call; never cached)
# ---------------------------------------------------------------------------
try:  # Triton 3.6 FlagTree HCU
    from triton.runtime import driver as _triton_driver

    _DRIVER_STREAM = _triton_driver.active.get_current_stream
except Exception:  # pragma: no cover
    _DRIVER_STREAM = None

_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def _torch_stream(dev):
    return torch.cuda.current_stream(dev).cuda_stream


if _DRIVER_STREAM is not None:
    _STREAM_FN = _DRIVER_STREAM
elif _RAW_STREAM is not None:
    _STREAM_FN = _RAW_STREAM
else:  # pragma: no cover
    _STREAM_FN = _torch_stream

def _pick_contig_cfg(n, is_i64, is_i16):
    """Tile/warp policy for the same-shape contiguous kernel (tuned on BW1000).

    Tuned for the absorbing fixed-point loop: latency-bound medium shapes prefer
    more warps / fewer elements per thread, while the largest full-range int16
    and int32 shapes keep or raise per-thread work.
    """
    if n < 4096:
        return 1024, 4
    if is_i64:
        if n >= 20000000:
            return 1024, 8
        if n >= 12000000:
            return 4096, 8
        if n <= 1300000:
            return 1024, 2
        return 2048, 4
    if n <= 1300000:
        # int16 blocks whose element count tiles 1024 exactly prefer 2048/4;
        # otherwise 1024/8 (8 elements/thread) is the robust small-case config.
        if is_i16 and n % 1024 == 0:
            return 2048, 4
        return 1024, 8
    if n <= 6000000:
        return 1024, 4
    if n <= 16777216:
        return 1024, 8
    if is_i16:
        return 4096, 2
    return 4096, 4


def _pick_index_cfg(n, is_i64):
    """Tile/warp policy for flat-x1 / general index kernels (tuned on BW1000)."""
    if n < 5000000:
        return 512, 4
    if is_i64:
        return 2048, 4
    return 1024, 4


# ---------------------------------------------------------------------------
# Compute core: unsigned binary GCD, AMD v_ffbl_b32 ctz, block-uniform bound
# ---------------------------------------------------------------------------
@triton.jit
def _ctz32(x):
    """Trailing zero count of a uint32 tensor; ctz(0) -> 31 (safe shift)."""
    c = tl.inline_asm_elementwise("v_ffbl_b32 $0, $1;", "=v,v", [x],
                                  dtype=tl.uint32, is_pure=True, pack=1)
    return c & 31


@triton.jit
def _ctz64(x):
    """Trailing zero count of a uint64 tensor; ctz(0) -> 63 (safe shift)."""
    lo = x.to(tl.uint32)
    hi = (x >> 32).to(tl.uint32)
    clo = _ctz32(lo)
    chi = _ctz32(hi)
    return tl.where(lo == 0, (chi + 32).to(tl.uint64), clo.to(tl.uint64))


@triton.jit
def _bitlen32_max(m):
    """Scalar uint32 -> int32 upper bound on bitlength(m), exact for <2^24.

    float32(m) rounds to nearest; for >24-bit values it can only round up to
    the next power of two, so the bound is never an underestimate.
    """
    f = m.to(tl.float32)
    e = (f.to(tl.uint32, bitcast=True) >> 23).to(tl.int32) - 126
    return tl.maximum(e, 0)


@triton.jit
def _bitlen64_max(m):
    """Scalar uint64 -> int32 upper bound on bitlength(m); never underestimates."""
    f = m.to(tl.float64)
    e = (f.to(tl.uint64, bitcast=True) >> 52).to(tl.int32) - 1022
    return tl.maximum(e, 0)


@triton.jit
def _gcd_u32(a, b):
    """Binary gcd of two uint32 tensors (exact for INT_MIN bit patterns).

    Loop bound: the odd-part binary GCD takes at most bitlength(max(u|v))
    iterations for every input (worst case (2^k-1, 1) takes k); the bound is
    computed once per block from the block maximum, so there is no per-step
    reduction or active-mask carry.  Invariant after normalization: u is odd,
    v is even or zero.  Inside the loop vs is v's odd part, (u, vs) are replaced
    by (min, max-min) unconditionally; a finished lane (u=g, v=0) absorbs to
    (0, g) on the next iteration and stays there, so the result is u | v.
    """
    u = a
    v = b
    m = u | v
    bl = _bitlen32_max(tl.max(m))
    sh = _ctz32(m)
    u = u >> sh
    v = v >> sh
    swap = u == 0
    u_new = tl.where(swap, v, u)
    v = tl.where(swap, u, v)
    u = u_new
    u = u >> _ctz32(u)
    for _ in range(0, bl):
        vs = v >> _ctz32(v)
        hi = tl.maximum(u, vs)
        lo = tl.minimum(u, vs)
        u = lo
        v = hi - lo
    return (u | v) << sh


@triton.jit
def _gcd_u64(a, b):
    """Binary gcd of two uint64 tensors (full 64-bit slow path)."""
    u = a
    v = b
    m = u | v
    bl = _bitlen64_max(tl.max(m))
    sh = _ctz64(m)
    u = u >> sh
    v = v >> sh
    swap = u == 0
    u_new = tl.where(swap, v, u)
    v = tl.where(swap, u, v)
    u = u_new
    u = u >> _ctz64(u)
    for _ in range(0, bl):
        vs = v >> _ctz64(v)
        hi = tl.maximum(u, vs)
        lo = tl.minimum(u, vs)
        u = lo
        v = hi - lo
    return (u | v) << sh


@triton.jit
def _gcd_u64_auto(a, b):
    """Use the 32-bit core when every value in the block fits in 32 bits."""
    hi = (a | b) >> 32
    small = tl.max(hi.to(tl.uint32)) == 0
    if small:
        r = _gcd_u32(a.to(tl.uint32), b.to(tl.uint32)).to(tl.uint64)
    else:
        r = _gcd_u64(a, b)
    return r


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
@triton.jit
def _kgcd_contig_kernel(x1_ptr, x2_ptr, out_ptr, n,
                        IS_I64: tl.constexpr, IS_I16: tl.constexpr,
                        BLOCK: tl.constexpr, EVEN: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        a = tl.load(x1_ptr + offs)
        b = tl.load(x2_ptr + offs)
    else:
        mask = offs < n
        a = tl.load(x1_ptr + offs, mask=mask, other=0)
        b = tl.load(x2_ptr + offs, mask=mask, other=0)
    if IS_I64:
        ua = tl.where(a < 0, -a, a).to(tl.uint64, bitcast=True)
        ub = tl.where(b < 0, -b, b).to(tl.uint64, bitcast=True)
        r = _gcd_u64_auto(ua, ub)
        r_out = r.to(tl.int64, bitcast=True)
        if EVEN:
            tl.store(out_ptr + offs, r_out)
        else:
            tl.store(out_ptr + offs, r_out, mask=mask)
    else:
        a32 = a.to(tl.int32)
        b32 = b.to(tl.int32)
        ua = tl.where(a32 < 0, -a32, a32).to(tl.uint32, bitcast=True)
        ub = tl.where(b32 < 0, -b32, b32).to(tl.uint32, bitcast=True)
        r = _gcd_u32(ua, ub)
        r32 = r.to(tl.int32, bitcast=True)
        r_out = r32.to(tl.int16) if IS_I16 else r32
        if EVEN:
            tl.store(out_ptr + offs, r_out)
        else:
            tl.store(out_ptr + offs, r_out, mask=mask)


@triton.jit
def _kgcd_flatx1_kernel(
    x1_ptr, x2_ptr, out_ptr, n,
    NDIM: tl.constexpr, IS_I64: tl.constexpr, IS_I16: tl.constexpr,
    BLOCK: tl.constexpr, EVEN: tl.constexpr, X2_CONST: tl.constexpr,
    D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
    D4: tl.constexpr, D5: tl.constexpr, D6: tl.constexpr, D7: tl.constexpr,
    S20: tl.constexpr, S21: tl.constexpr, S22: tl.constexpr, S23: tl.constexpr,
    S24: tl.constexpr, S25: tl.constexpr, S26: tl.constexpr, S27: tl.constexpr,
):
    """x1 contiguous over the broadcast output shape; x2 has broadcast strides."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        mask = None
    else:
        mask = offs < n
    if X2_CONST:
        off2 = tl.zeros_like(offs)
    else:
        rem = offs
        off2 = tl.zeros_like(offs)
        if NDIM >= 1:
            c = rem % D7
            rem = rem // D7
            if S27 != 0:
                off2 += c * S27
        if NDIM >= 2:
            c = rem % D6
            rem = rem // D6
            if S26 != 0:
                off2 += c * S26
        if NDIM >= 3:
            c = rem % D5
            rem = rem // D5
            if S25 != 0:
                off2 += c * S25
        if NDIM >= 4:
            c = rem % D4
            rem = rem // D4
            if S24 != 0:
                off2 += c * S24
        if NDIM >= 5:
            c = rem % D3
            rem = rem // D3
            if S23 != 0:
                off2 += c * S23
        if NDIM >= 6:
            c = rem % D2
            rem = rem // D2
            if S22 != 0:
                off2 += c * S22
        if NDIM >= 7:
            c = rem % D1
            rem = rem // D1
            if S21 != 0:
                off2 += c * S21
        if NDIM >= 8:
            c = rem % D0
            rem = rem // D0
            if S20 != 0:
                off2 += c * S20

    if EVEN:
        a = tl.load(x1_ptr + offs)
        b = tl.load(x2_ptr + off2)
    else:
        a = tl.load(x1_ptr + offs, mask=mask, other=0)
        b = tl.load(x2_ptr + off2, mask=mask, other=0)

    if IS_I64:
        ua = tl.where(a < 0, -a, a).to(tl.uint64, bitcast=True)
        ub = tl.where(b < 0, -b, b).to(tl.uint64, bitcast=True)
        r = _gcd_u64_auto(ua, ub)
        r_out = r.to(tl.int64, bitcast=True)
    else:
        a32 = a.to(tl.int32)
        b32 = b.to(tl.int32)
        ua = tl.where(a32 < 0, -a32, a32).to(tl.uint32, bitcast=True)
        ub = tl.where(b32 < 0, -b32, b32).to(tl.uint32, bitcast=True)
        r = _gcd_u32(ua, ub)
        r32 = r.to(tl.int32, bitcast=True)
        r_out = r32.to(tl.int16) if IS_I16 else r32
    if EVEN:
        tl.store(out_ptr + offs, r_out)
    else:
        tl.store(out_ptr + offs, r_out, mask=mask)


@triton.jit
def _kgcd_rowtile_kernel(x1_ptr, x2_ptr, out_ptr, R, T,
                         IS_I64: tl.constexpr, IS_I16: tl.constexpr,
                         BLOCK_T: tl.constexpr, ROW_TILE: tl.constexpr):
    """Row-tiled kernel: x1 contiguous [R, T]; x2 broadcast along axis 0.

    x2 has broadcast strides [0, 1] (varies only on the innermost axis), so
    each row loads the same T-element x2 tile contiguously.  Column indices
    are contiguous per tile, letting both x1 and x2 loads vectorize and
    removing per-element div/mod entirely.
    """
    px = tl.program_id(0)
    py = tl.program_id(1)
    cols = px * BLOCK_T + tl.arange(0, BLOCK_T)
    cmask = cols < T
    b = tl.load(x2_ptr + cols, mask=cmask, other=0)
    if IS_I64:
        ub = tl.where(b < 0, -b, b).to(tl.uint64, bitcast=True)
    else:
        b32 = b.to(tl.int32)
        ub = tl.where(b32 < 0, -b32, b32).to(tl.uint32, bitcast=True)
    for r in range(0, ROW_TILE):
        row = py * ROW_TILE + r
        mask = cmask & (row < R)
        off = row * T + cols
        a = tl.load(x1_ptr + off, mask=mask, other=0)
        if IS_I64:
            ua = tl.where(a < 0, -a, a).to(tl.uint64, bitcast=True)
            res = _gcd_u64_auto(ua, ub).to(tl.int64, bitcast=True)
        else:
            a32 = a.to(tl.int32)
            ua = tl.where(a32 < 0, -a32, a32).to(tl.uint32, bitcast=True)
            r32 = _gcd_u32(ua, ub).to(tl.int32, bitcast=True)
            res = r32.to(tl.int16) if IS_I16 else r32
        tl.store(out_ptr + off, res, mask=mask)


@triton.jit
def _kgcd_coltile_kernel(x1_ptr, x2_ptr, out_ptr, R, T,
                         IS_I64: tl.constexpr, IS_I16: tl.constexpr,
                         BLOCK_T: tl.constexpr, ROW_TILE: tl.constexpr):
    """Column-tiled kernel: x1 contiguous [R, T]; x2 varies along axis 0.

    x2 has broadcast strides [1, 0] (one scalar per row, broadcast across the
    innermost axis).  Each row loads x2[row] once and reads x1 / writes out
    contiguously, removing per-element div/mod (case 19).
    """
    px = tl.program_id(0)
    py = tl.program_id(1)
    cols = px * BLOCK_T + tl.arange(0, BLOCK_T)
    cmask = cols < T
    for r in range(0, ROW_TILE):
        row = py * ROW_TILE + r
        active = row < R
        mask = cmask & active
        off = row * T + cols
        a = tl.load(x1_ptr + off, mask=mask, other=0)
        rb = tl.minimum(row, R - 1)
        b = tl.load(x2_ptr + rb)
        if IS_I64:
            ua = tl.where(a < 0, -a, a).to(tl.uint64, bitcast=True)
            ub = tl.where(b < 0, -b, b).to(tl.uint64, bitcast=True)
            res = _gcd_u64_auto(ua, ub).to(tl.int64, bitcast=True)
        else:
            a32 = a.to(tl.int32)
            b32 = b.to(tl.int32)
            ua = tl.where(a32 < 0, -a32, a32).to(tl.uint32, bitcast=True)
            ub = tl.where(b32 < 0, -b32, b32).to(tl.uint32, bitcast=True)
            r32 = _gcd_u32(ua, ub).to(tl.int32, bitcast=True)
            res = r32.to(tl.int16) if IS_I16 else r32
        tl.store(out_ptr + off, res, mask=mask)


@triton.jit
def _kgcd_general_kernel(
    x1_ptr, x2_ptr, out_ptr, n,
    NDIM: tl.constexpr, X1_CONST: tl.constexpr, X2_CONST: tl.constexpr,
    IS_I64: tl.constexpr, IS_I16: tl.constexpr,
    BLOCK: tl.constexpr, EVEN: tl.constexpr,
    D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, D3: tl.constexpr,
    D4: tl.constexpr, D5: tl.constexpr, D6: tl.constexpr, D7: tl.constexpr,
    S10: tl.constexpr, S11: tl.constexpr, S12: tl.constexpr, S13: tl.constexpr,
    S14: tl.constexpr, S15: tl.constexpr, S16: tl.constexpr, S17: tl.constexpr,
    S20: tl.constexpr, S21: tl.constexpr, S22: tl.constexpr, S23: tl.constexpr,
    S24: tl.constexpr, S25: tl.constexpr, S26: tl.constexpr, S27: tl.constexpr,
):
    """General broadcast/strided index kernel (ranks 0..8 after collapse)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        mask = None
    else:
        mask = offs < n
    if X1_CONST:
        off1 = tl.zeros_like(offs)
    else:
        off1 = tl.zeros_like(offs)
    if X2_CONST:
        off2 = tl.zeros_like(offs)
    else:
        off2 = tl.zeros_like(offs)
    if not X1_CONST or not X2_CONST:
        rem = offs
        if NDIM >= 1:
            c = rem % D7
            rem = rem // D7
            if not X1_CONST and S17 != 0:
                off1 += c * S17
            if not X2_CONST and S27 != 0:
                off2 += c * S27
        if NDIM >= 2:
            c = rem % D6
            rem = rem // D6
            if not X1_CONST and S16 != 0:
                off1 += c * S16
            if not X2_CONST and S26 != 0:
                off2 += c * S26
        if NDIM >= 3:
            c = rem % D5
            rem = rem // D5
            if not X1_CONST and S15 != 0:
                off1 += c * S15
            if not X2_CONST and S25 != 0:
                off2 += c * S25
        if NDIM >= 4:
            c = rem % D4
            rem = rem // D4
            if not X1_CONST and S14 != 0:
                off1 += c * S14
            if not X2_CONST and S24 != 0:
                off2 += c * S24
        if NDIM >= 5:
            c = rem % D3
            rem = rem // D3
            if not X1_CONST and S13 != 0:
                off1 += c * S13
            if not X2_CONST and S23 != 0:
                off2 += c * S23
        if NDIM >= 6:
            c = rem % D2
            rem = rem // D2
            if not X1_CONST and S12 != 0:
                off1 += c * S12
            if not X2_CONST and S22 != 0:
                off2 += c * S22
        if NDIM >= 7:
            c = rem % D1
            rem = rem // D1
            if not X1_CONST and S11 != 0:
                off1 += c * S11
            if not X2_CONST and S21 != 0:
                off2 += c * S21
        if NDIM >= 8:
            c = rem % D0
            rem = rem // D0
            if not X1_CONST and S10 != 0:
                off1 += c * S10
            if not X2_CONST and S20 != 0:
                off2 += c * S20

    if EVEN:
        a = tl.load(x1_ptr + off1)
        b = tl.load(x2_ptr + off2)
    else:
        a = tl.load(x1_ptr + off1, mask=mask, other=0)
        b = tl.load(x2_ptr + off2, mask=mask, other=0)

    if IS_I64:
        ua = tl.where(a < 0, -a, a).to(tl.uint64, bitcast=True)
        ub = tl.where(b < 0, -b, b).to(tl.uint64, bitcast=True)
        r = _gcd_u64_auto(ua, ub)
        r_out = r.to(tl.int64, bitcast=True)
    else:
        a32 = a.to(tl.int32)
        b32 = b.to(tl.int32)
        ua = tl.where(a32 < 0, -a32, a32).to(tl.uint32, bitcast=True)
        ub = tl.where(b32 < 0, -b32, b32).to(tl.uint32, bitcast=True)
        r = _gcd_u32(ua, ub)
        r32 = r.to(tl.int32, bitcast=True)
        r_out = r32.to(tl.int16) if IS_I16 else r32
    if EVEN:
        tl.store(out_ptr + offs, r_out)
    else:
        tl.store(out_ptr + offs, r_out, mask=mask)


# ---------------------------------------------------------------------------
# Launcher binding (direct compiled launcher with JIT fallback)
# ---------------------------------------------------------------------------
_M_RAW = 1
_M_PY = 2
_M_JIT = 3

_DTYPE_CODES = {torch.int16: 0, torch.int32: 1, torch.int64: 2}


def _bind_launcher(kernel, ptr_args, kargs, grid, constexprs, num_warps):
    """Compile the kernel and bind the fastest available launcher."""
    ck = kernel.warmup(*(ptr_args + kargs), grid=grid, num_warps=num_warps, **constexprs)
    launcher = ck.run  # property: initializes handles
    fn = ck.function
    pm = ck.packed_metadata
    fallback = (kernel, kargs, constexprs, grid, num_warps)
    if (hasattr(launcher, "launch")
            and hasattr(launcher, "launch_cooperative_grid")
            and hasattr(ck, "packed_metadata")
            and getattr(launcher, "profile_scratch_size", 0) == 0):
        return _M_RAW, {
            "launch": launcher.launch,
            "fn": fn,
            "pm": pm,
            "coop": bool(launcher.launch_cooperative_grid),
        }, fallback
    if callable(launcher):
        return _M_PY, {"launcher": launcher, "fn": fn, "pm": pm}, fallback
    return _M_JIT, {}, fallback


def _make_plan(mode, payload, fallback, tail, grid):
    gx = grid[0]
    gy = grid[1] if len(grid) > 1 else 1
    gz = grid[2] if len(grid) > 2 else 1
    if mode == _M_RAW:
        launch = payload["launch"]
        fn = payload["fn"]
        pm = payload["pm"]
        coop = payload["coop"]

        def plan(x1p, x2p, op, stream,
                 _l=launch, _fn=fn, _pm=pm, _coop=coop,
                 _gx=gx, _gy=gy, _gz=gz, _tail=tail):
            _l(_coop, _gx, _gy, _gz, stream, _fn, None, _pm,
               None, None, None, x1p, x2p, op, *_tail)
    elif mode == _M_PY:
        launcher = payload["launcher"]
        fn = payload["fn"]
        pm = payload["pm"]

        def plan(x1p, x2p, op, stream,
                 _l=launcher, _fn=fn, _pm=pm,
                 _gx=gx, _gy=gy, _gz=gz, _tail=tail):
            _l(_gx, _gy, _gz, stream, _fn, _pm, None, None, None,
               x1p, x2p, op, *_tail)
    else:
        kernel, kargs, constexprs, grid_, num_warps = fallback

        def plan(x1, x2, out, stream=None,
                 _k=kernel, _ka=kargs, _ce=constexprs, _g=grid_, _nw=num_warps):
            _k[_g](x1, x2, out, *_ka, **_ce, num_warps=_nw)
    return plan, mode, fallback


def _build_entry(key, plans, kernel, ptr_args, kargs, grid, constexprs, tail, warps):
    mode = _M_JIT
    payload = {}
    fallback = (kernel, kargs, constexprs, grid, warps)
    try:
        mode, payload, fallback = _bind_launcher(
            kernel, ptr_args, kargs, grid, constexprs, warps)
    except Exception:
        mode = _M_JIT
    plan, mode, fallback = _make_plan(mode, payload, fallback, tail, grid)
    entry = (plan, mode, fallback, tail, grid)
    if len(plans) > 4096:
        plans.clear()
    plans[key] = entry
    return entry


def _jit_entry(key, plans, kernel, kargs, grid, constexprs, tail, warps):
    def jit_plan(x1, x2, out, _k=kernel, _g=grid, _ka=kargs, _ce=constexprs,
                 _nw=warps):
        _k[_g](x1, x2, out, *_ka, **_ce, num_warps=_nw)
    entry = (jit_plan, _M_JIT, (kernel, kargs, constexprs, grid, warps), tail, grid)
    plans[key] = entry
    return entry


# ---------------------------------------------------------------------------
# Metadata helpers (cold path only) and dispatch route cache
# ---------------------------------------------------------------------------
def _broadcast_shape(a, b):
    """Pure-Python broadcast shape (matches torch.broadcast_shapes semantics)."""
    if a == b:
        return a
    ra = len(a)
    rb = len(b)
    if ra < rb:
        a, b = b, a
        ra, rb = rb, ra
    out = list(a)
    off = ra - rb
    for i in range(rb):
        x = a[off + i]
        y = b[i]
        if x == y:
            continue
        if x == 1:
            out[off + i] = y
        elif y != 1:
            raise ValueError(f"shapes {tuple(a)} and {tuple(b)} are not broadcastable")
    return tuple(out)


def _broadcast_strides(shape, strides, out_shape):
    rank = len(out_shape)
    offset = rank - len(shape)
    result = [0] * rank
    for d in range(rank):
        sd = d - offset
        if sd < 0:
            continue
        dim = shape[sd]
        odim = out_shape[d]
        if dim == odim:
            result[d] = strides[sd] if odim != 1 else 0
        elif dim == 1:
            result[d] = 0
        else:  # pragma: no cover - _broadcast_shape already validated
            raise ValueError(f"shapes {tuple(shape)} and {tuple(out_shape)} are not broadcastable")
    return result


def _collapse(shape, s1, s2):
    """Drop size-1 axes and merge adjacent axes whose strides compose exactly."""
    axes = []
    for d in range(len(shape)):
        if shape[d] == 1:
            continue
        axes.append([shape[d], s1[d], s2[d]])
    i = len(axes) - 1
    while i > 0:
        cur = axes[i]
        prev = axes[i - 1]
        if prev[1] == cur[1] * cur[0] and prev[2] == cur[2] * cur[0]:
            prev[0] *= cur[0]
            prev[1] = cur[1]
            prev[2] = cur[2]
            del axes[i]
        i -= 1
    return axes


def _contiguous_strides(shape):
    rank = len(shape)
    strides = [0] * rank
    acc = 1
    for d in range(rank - 1, -1, -1):
        strides[d] = acc
        acc *= shape[d]
    return strides


_LAST_CONTIG = [None, None]
_LAST_BC = [None, None]
_LAST_ROW = [None, None]
_LAST_COL = [None, None]
_LAST_GEN = [None, None]
_CONTIG_PLANS = {}
_BC_PLANS = {}
_ROW_PLANS = {}
_COL_PLANS = {}
_GEN_PLANS = {}
_ROUTES = {}
_LAST_ROUTE_KEY = None
_LAST_ROUTE = None


def _pack_dims(axes, rank, which):
    """Right-align collapsed axes into 8 slots: returns (dims[8], strides[8])."""
    dims = [1] * 8
    strides = [0] * 8
    for d in range(rank):
        dims[8 - rank + d] = axes[d][0]
        strides[8 - rank + d] = axes[d][which]
    return dims, strides


def _build_route(x1, x2, dt, dtc, dev):
    """Cold-path metadata analysis: returns a dispatch route tuple.

    Route tuple:
      (out_shape, n, kernel, kargs, grid, constexprs, tail, warps,
       plans, last, base_key)
    All entries are derived from shapes/strides/dtype/device only; base_key
    plus the three pointer-alignment bits identifies a compiled plan.
    """
    is_i64 = 1 if dt == torch.int64 else 0
    is_i16 = 1 if dt == torch.int16 else 0
    sh1 = x1.shape
    sh2 = x2.shape
    s1 = x1.stride()
    s2 = x2.stride()
    out_shape = sh1 if sh1 == sh2 else _broadcast_shape(sh1, sh2)
    n = 1
    for d in out_shape:
        n *= d
    if n == 0:
        return (out_shape, 0, None, None, None, None, None, None, None, None, None)

    # ---- contiguous same-shape operands: 1-D flat kernel ---------------------
    if sh1 == sh2 and x1.is_contiguous() and x2.is_contiguous():
        block, warps = _pick_contig_cfg(n, is_i64, is_i16)
        even = 1 if (n % block == 0) else 0
        grid = ((n + block - 1) // block,)
        return (out_shape, n, _kgcd_contig_kernel, (n,), grid,
                dict(IS_I64=is_i64, IS_I16=is_i16, BLOCK=block, EVEN=even),
                (n, is_i64, is_i16, block, even), warps,
                _CONTIG_PLANS, _LAST_CONTIG, (dtc, dev, n, block, warps, even))

    # ---- x1 contiguous over the broadcast output shape -----------------------
    if sh1 == out_shape and x1.is_contiguous():
        s2b = _broadcast_strides(sh2, s2, out_shape)
        axes = _collapse(out_shape, _contiguous_strides(out_shape), s2b)
        rank = len(axes)
        if rank > 8:
            raise ValueError("gcd supports effective broadcast rank <= 8")
        if (rank == 2 and axes[0][2] == 0 and axes[1][2] == 1
                and axes[1][1] == 1 and axes[0][1] == axes[1][0]
                and axes[1][0] >= 512):
            # x2 broadcast along axis 0, contiguous along the innermost axis.
            T = axes[1][0]
            R = axes[0][0]
            block_t = 1024
            row_tile, warps = (1, 2) if T <= 1024 else (4, 4)
            grid = ((T + block_t - 1) // block_t, (R + row_tile - 1) // row_tile, 1)
            return (out_shape, n, _kgcd_rowtile_kernel, (R, T), grid,
                    dict(IS_I64=is_i64, IS_I16=is_i16,
                         BLOCK_T=block_t, ROW_TILE=row_tile),
                    (R, T, is_i64, is_i16, block_t, row_tile), warps,
                    _ROW_PLANS, _LAST_ROW,
                    (dtc, dev, R, T, block_t, row_tile, warps))
        if (rank == 2 and axes[0][2] == 1 and axes[1][2] == 0
                and axes[1][1] == 1 and axes[0][1] == axes[1][0]
                and axes[1][0] >= 256):
            # x2 varies along axis 0 with unit stride, broadcast innermost.
            T = axes[1][0]
            R = axes[0][0]
            block_t = 512 if T <= 512 else 1024
            row_tile, warps = 1, 2
            grid = ((T + block_t - 1) // block_t, (R + row_tile - 1) // row_tile, 1)
            return (out_shape, n, _kgcd_coltile_kernel, (R, T), grid,
                    dict(IS_I64=is_i64, IS_I16=is_i16,
                         BLOCK_T=block_t, ROW_TILE=row_tile),
                    (R, T, is_i64, is_i16, block_t, row_tile), warps,
                    _COL_PLANS, _LAST_COL,
                    (dtc, dev, R, T, block_t, row_tile, warps))
        const2 = 1 if all(s == 0 for s in s2b) else 0
        block, warps = _pick_index_cfg(n, is_i64)
        even = 1 if (n % block == 0) else 0
        grid = ((n + block - 1) // block,)
        dims, p2 = _pack_dims(axes, rank, 2)
        return (out_shape, n, _kgcd_flatx1_kernel, (n,), grid,
                dict(NDIM=rank, IS_I64=is_i64, IS_I16=is_i16,
                     BLOCK=block, EVEN=even, X2_CONST=const2,
                     D0=dims[0], D1=dims[1], D2=dims[2], D3=dims[3],
                     D4=dims[4], D5=dims[5], D6=dims[6], D7=dims[7],
                     S20=p2[0], S21=p2[1], S22=p2[2], S23=p2[3],
                     S24=p2[4], S25=p2[5], S26=p2[6], S27=p2[7]),
                (n, rank, is_i64, is_i16, block, even, const2,
                 dims[0], dims[1], dims[2], dims[3], dims[4], dims[5], dims[6], dims[7],
                 p2[0], p2[1], p2[2], p2[3], p2[4], p2[5], p2[6], p2[7]),
                warps, _BC_PLANS, _LAST_BC,
                (dtc, dev, out_shape, tuple(p2), block, warps, even, const2))

    # ---- general broadcast / strided operands --------------------------------
    s1b = _broadcast_strides(sh1, s1, out_shape)
    s2b = _broadcast_strides(sh2, s2, out_shape)
    axes = _collapse(out_shape, s1b, s2b)
    rank = len(axes)
    if rank > 8:
        raise ValueError("gcd supports effective broadcast rank <= 8")
    const1 = 1 if all(s == 0 for s in s1b) else 0
    const2 = 1 if all(s == 0 for s in s2b) else 0
    block, warps = _pick_index_cfg(n, is_i64)
    even = 1 if (n % block == 0) else 0
    grid = ((n + block - 1) // block,)
    dims, p1 = _pack_dims(axes, rank, 1)
    _, p2 = _pack_dims(axes, rank, 2)
    return (out_shape, n, _kgcd_general_kernel, (n,), grid,
            dict(NDIM=rank, X1_CONST=const1, X2_CONST=const2,
                 IS_I64=is_i64, IS_I16=is_i16, BLOCK=block, EVEN=even,
                 D0=dims[0], D1=dims[1], D2=dims[2], D3=dims[3],
                 D4=dims[4], D5=dims[5], D6=dims[6], D7=dims[7],
                 S10=p1[0], S11=p1[1], S12=p1[2], S13=p1[3],
                 S14=p1[4], S15=p1[5], S16=p1[6], S17=p1[7],
                 S20=p2[0], S21=p2[1], S22=p2[2], S23=p2[3],
                 S24=p2[4], S25=p2[5], S26=p2[6], S27=p2[7]),
            (n, rank, const1, const2, is_i64, is_i16, block, even,
             dims[0], dims[1], dims[2], dims[3], dims[4], dims[5], dims[6], dims[7],
             p1[0], p1[1], p1[2], p1[3], p1[4], p1[5], p1[6], p1[7],
             p2[0], p2[1], p2[2], p2[3], p2[4], p2[5], p2[6], p2[7]),
            warps, _GEN_PLANS, _LAST_GEN,
            (dtc, dev, out_shape, tuple(p1), tuple(p2), block, warps, even,
             const1, const2))


def gcd(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    if not isinstance(x1, torch.Tensor) or not isinstance(x2, torch.Tensor):
        raise TypeError("gcd expects two torch.Tensor operands")
    dt = x1.dtype
    if dt != x2.dtype:
        raise ValueError("gcd requires x1 and x2 to share a dtype")
    dtc = _DTYPE_CODES.get(dt)
    if dtc is None:
        raise TypeError(f"gcd supports int16/int32/int64, got {dt}")
    if not x1.is_cuda or not x2.is_cuda or x1.device != x2.device:
        raise ValueError("gcd expects both operands on the same CUDA device")
    dev = x1.get_device()

    global _LAST_ROUTE_KEY, _LAST_ROUTE
    rkey = (dt, dev, x1.shape, x1.stride(), x2.shape, x2.stride())
    if rkey == _LAST_ROUTE_KEY:
        route = _LAST_ROUTE
    else:
        route = _ROUTES.get(rkey)
        if route is None:
            route = _build_route(x1, x2, dt, dtc, dev)
            if len(_ROUTES) > 2048:
                _ROUTES.clear()
            _ROUTES[rkey] = route
        _LAST_ROUTE_KEY = rkey
        _LAST_ROUTE = route

    out = x1.new_empty(route[0])
    n = route[1]
    if n == 0:
        return out
    (out_shape, _, kernel, kargs, grid, constexprs, tail, warps,
     plans, last, base_key) = route
    xp = x1.data_ptr()
    x2p = x2.data_ptr()
    op = out.data_ptr()
    key = base_key + (xp & 15, x2p & 15, op & 15)
    if key == last[0]:
        entry = last[1]
    else:
        entry = plans.get(key)
        if entry is None:
            entry = _build_entry(key, plans, kernel, (x1, x2, out), kargs,
                                 grid, constexprs, tail, warps)
        last[0] = key
        last[1] = entry
    plan = entry[0]
    mode = entry[1]
    try:
        if mode == _M_JIT:
            plan(x1, x2, out)
        else:
            plan(xp, x2p, op, _STREAM_FN(dev))
        return out
    except Exception:
        entry = _jit_entry(key, plans, kernel, kargs, grid, constexprs, tail, warps)
        last[0] = key
        last[1] = entry
        entry[0](x1, x2, out)
        return out
