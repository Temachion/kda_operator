"""SelectiveScan strict-Triton prototypes: register-local N-tuple design.

Key idea (from lead proto4): for N <= 32 keep each state entry as a separate 1D
[BLOCK_D] fp32 tensor (a Python tuple unrolled with tl.static_range(N)); B/C are
scalar uniform loads per n.  This avoids 2D 1D->2D broadcasts, shared-memory
layout conversions and barriers inside the L loop.

Algorithms:
  single   : 1 kernel, each program scans full L for one (b, d-block).  1x exp.
  chunked2 : summary(P,Q) + output(lookback over chunks).               2x exp.
  chunked3 : summary(P,Q) + chunk prefix(H in-place over P) + output.   2x exp.
             Default for shapes where the O(nc^2) lookback dominates; the
             prefix kernel is transposed over (b,n,d-block) and unrolled so it
             costs 2-12us instead of 38-60us.  L2 eviction hints keep P/Q/H in
             L2 between kernels and stream u/delta/z/y with evict_first.

Accuracy modes for dA = exp(delta*A):
  ACCURATE=0 : tl.exp2(delta * (A*log2e))              fast, ~2 ulp
  ACCURATE=1 : range-reduced degree-6 2^f polynomial   ~0.7 ulp, any x
  ACCURATE=2 : degree-6 Taylor exp(x) in x             ~0.6 ulp, |x| <= ~0.2
  P = exp(A*sum(delta)) uses range-reduced poly (ACCURATE!=0) or exp2 (0).

Non-contiguous inputs, N > 32, or >int32 offsets fall back to a generic strided
single-pass 2D kernel (correctness first; accurate exp for fp32).
"""
import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634
_INT32_MAX = (1 << 31) - 1


# ---------------------------------------------------------------------------
# accurate exp helpers (fp32)
# ---------------------------------------------------------------------------


@triton.jit
def _exp_rr(x):
    """Accurate fp32 exp(x) via range-reduced degree-6 2^f polynomial."""
    z = x * 1.4426950408889634
    n = tl.floor(z + 0.5)
    f = z - n
    p = 1.0 + f * (
        0.6931471805599453
        + f * (
            0.2402265069591007
            + f * (
                0.05550410866482158
                + f * (0.009618129107628477 + f * (0.0013333558146428443 + f * 1.5403530393381606e-4))
            )
        )
    )
    n_i = tl.minimum(tl.maximum(n.to(tl.int32), -126), 127)
    scale = ((n_i + 127) << 23).to(tl.float32, bitcast=True)
    return p * scale


@triton.jit
def _exp_taylor6(x):
    """Accurate fp32 exp(x) for |x| <= ~0.2 (contract: |delta*A| <= 0.1)."""
    return 1.0 + x * (
        1.0 + x * (0.5 + x * (0.16666666666666666 + x * (0.041666666666666664 + x * (0.008333333333333333 + x * 0.001388888888888889))))
    )


@triton.jit
def _dA(delta, a, ACCURATE: tl.constexpr):
    """dA = exp(delta * A); a is A*log2e when ACCURATE==0 else A."""
    x = delta * a
    if ACCURATE == 0:
        return tl.exp2(x)
    elif ACCURATE == 1:
        return _exp_rr(x)
    else:
        return _exp_taylor6(x)


@triton.jit
def _laneid(x):
    return tl.inline_asm_elementwise("mov.u32 $0, %laneid;", "=r,r", [x],
                                     dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _shfl_f32(v, src):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=r,r,r", [v, src],
        dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _shfl_u32(v, src):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=r,r,r", [v, src],
        dtype=tl.uint32, is_pure=True, pack=1)


@triton.jit
def _lo16(w, IS_BF16: tl.constexpr):
    # bf16 is the high 16 bits of fp32: bit ops only (no cvt / XU pipe).
    if IS_BF16:
        return (w << 16).to(tl.float32, bitcast=True)
    else:
        return (w & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _hi16(w, IS_BF16: tl.constexpr):
    if IS_BF16:
        return (w & 0xFFFF0000).to(tl.float32, bitcast=True)
    else:
        return (w >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _pack16(b, c):
    return ((c.to(tl.uint16, bitcast=True).to(tl.uint32) << 16)
            | b.to(tl.uint16, bitcast=True).to(tl.uint32))


@triton.jit
def _silu_mul(y, z, ACCURATE: tl.constexpr):
    """Golden order: y * (z * sigmoid(z))."""
    if ACCURATE == 0:
        return y * (z / (1.0 + tl.exp2(-z * 1.4426950408889634)))
    else:
        return y * (z * (1.0 / (1.0 + _exp_rr(-z))))


# ---------------------------------------------------------------------------
# masked / unmasked 1D load helpers (contiguous fast path)
# ---------------------------------------------------------------------------


@triton.jit
def _ld(ptr, off, valid, MASK: tl.constexpr, EVICT: tl.constexpr = 0):
    if MASK:
        if EVICT == 1:
            return tl.load(ptr + off, mask=valid, other=0.0,
                           eviction_policy="evict_first").to(tl.float32)
        elif EVICT == 2:
            return tl.load(ptr + off, mask=valid, other=0.0,
                           eviction_policy="evict_last").to(tl.float32)
        else:
            return tl.load(ptr + off, mask=valid, other=0.0).to(tl.float32)
    else:
        if EVICT == 1:
            return tl.load(ptr + off, eviction_policy="evict_first").to(tl.float32)
        elif EVICT == 2:
            return tl.load(ptr + off, eviction_policy="evict_last").to(tl.float32)
        else:
            return tl.load(ptr + off).to(tl.float32)


@triton.jit
def _st(ptr, off, val, valid, MASK: tl.constexpr, EVICT: tl.constexpr = 0):
    if MASK:
        if EVICT == 1:
            tl.store(ptr + off, val, mask=valid, eviction_policy="evict_first")
        elif EVICT == 2:
            tl.store(ptr + off, val, mask=valid, eviction_policy="evict_last")
        else:
            tl.store(ptr + off, val, mask=valid)
    else:
        if EVICT == 1:
            tl.store(ptr + off, val, eviction_policy="evict_first")
        elif EVICT == 2:
            tl.store(ptr + off, val, eviction_policy="evict_last")
        else:
            tl.store(ptr + off, val)


# ---------------------------------------------------------------------------
# single-pass tuple kernel
# ---------------------------------------------------------------------------


@triton.jit
def _ss_single_tuple(
    u_ptr, delta_ptr, A_ptr, Bm_ptr, Cm_ptr, Dskip_ptr, z_ptr, y_ptr,
    L, D,
    N: tl.constexpr, BLOCK_D: tl.constexpr, MASK_D: tl.constexpr,
    ACCURATE: tl.constexpr, UF: tl.constexpr, BC_SHFL: tl.constexpr,
):
    pid_d = tl.program_id(0)
    b = tl.program_id(1)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    md = d < D

    A = ()
    for n in tl.static_range(N):
        a = _ld(A_ptr, d * N + n, md, MASK_D)
        if ACCURATE == 0:
            a = a * 1.4426950408889634
        A = A + (a,)
    ds = _ld(Dskip_ptr, d, md, MASK_D)

    h = ()
    for n in tl.static_range(N):
        h = h + (tl.zeros([BLOCK_D], tl.float32),)

    base_u = u_ptr + b * L * D
    base_delta = delta_ptr + b * L * D
    base_z = z_ptr + b * L * D
    base_y = y_ptr + b * L * D
    base_B = Bm_ptr + b * L * N
    base_C = Cm_ptr + b * L * N
    if BC_SHFL:
        lane = _laneid(d)
        bidx = lane % N

    if UF > 1:
        l_main = (L // UF) * UF
        for t in tl.range(0, l_main, UF):
            us = ()
            dls = ()
            zs = ()
            for j in tl.static_range(UF):
                lo = (t + j) * D
                us = us + (_ld(base_u, lo + d, md, MASK_D),)
                dls = dls + (_ld(base_delta, lo + d, md, MASK_D),)
                zs = zs + (_ld(base_z, lo + d, md, MASK_D),)
            for j in tl.static_range(UF):
                lj = t + j
                u = us[j]
                dl = dls[j]
                zz = zs[j]
                dlu = dl * u
                dot = tl.zeros([BLOCK_D], tl.float32)
                nh = ()
                if BC_SHFL:
                    b_lane = tl.load(base_B + lj * N + bidx).to(tl.float32)
                    c_lane = tl.load(base_C + lj * N + bidx).to(tl.float32)
                for n in tl.static_range(N):
                    if BC_SHFL:
                        src = bidx * 0 + n
                        bv = _shfl_f32(b_lane, src)
                        cv = _shfl_f32(c_lane, src)
                    else:
                        bv = tl.load(base_B + lj * N + n).to(tl.float32)
                        cv = tl.load(base_C + lj * N + n).to(tl.float32)
                    dA = _dA(dl, A[n], ACCURATE)
                    hn = dA * h[n] + dlu * bv
                    nh = nh + (hn,)
                    dot = dot + hn * cv
                h = nh
                y = dot + ds * u
                y = _silu_mul(y, zz, ACCURATE)
                _st(base_y, lj * D + d, y, md, MASK_D)
        for l in range(l_main, L):
            lo = l * D
            u = _ld(base_u, lo + d, md, MASK_D)
            dl = _ld(base_delta, lo + d, md, MASK_D)
            zz = _ld(base_z, lo + d, md, MASK_D)
            dlu = dl * u
            dot = tl.zeros([BLOCK_D], tl.float32)
            nh = ()
            if BC_SHFL:
                b_lane = tl.load(base_B + l * N + bidx).to(tl.float32)
                c_lane = tl.load(base_C + l * N + bidx).to(tl.float32)
            for n in tl.static_range(N):
                if BC_SHFL:
                    src = bidx * 0 + n
                    bv = _shfl_f32(b_lane, src)
                    cv = _shfl_f32(c_lane, src)
                else:
                    bv = tl.load(base_B + l * N + n).to(tl.float32)
                    cv = tl.load(base_C + l * N + n).to(tl.float32)
                dA = _dA(dl, A[n], ACCURATE)
                hn = dA * h[n] + dlu * bv
                nh = nh + (hn,)
                dot = dot + hn * cv
            h = nh
            y = dot + ds * u
            y = _silu_mul(y, zz, ACCURATE)
            _st(base_y, lo + d, y, md, MASK_D)
    else:
        for l in tl.range(0, L):
            lo = l * D
            u = _ld(base_u, lo + d, md, MASK_D)
            dl = _ld(base_delta, lo + d, md, MASK_D)
            zz = _ld(base_z, lo + d, md, MASK_D)
            dlu = dl * u
            dot = tl.zeros([BLOCK_D], tl.float32)
            nh = ()
            if BC_SHFL:
                b_lane = tl.load(base_B + l * N + bidx).to(tl.float32)
                c_lane = tl.load(base_C + l * N + bidx).to(tl.float32)
            for n in tl.static_range(N):
                if BC_SHFL:
                    src = bidx * 0 + n
                    bv = _shfl_f32(b_lane, src)
                    cv = _shfl_f32(c_lane, src)
                else:
                    bv = tl.load(base_B + l * N + n).to(tl.float32)
                    cv = tl.load(base_C + l * N + n).to(tl.float32)
                dA = _dA(dl, A[n], ACCURATE)
                hn = dA * h[n] + dlu * bv
                nh = nh + (hn,)
                dot = dot + hn * cv
            h = nh
            y = dot + ds * u
            y = _silu_mul(y, zz, ACCURATE)
            _st(base_y, lo + d, y, md, MASK_D)


# ---------------------------------------------------------------------------
# chunked: summary kernel (P = exp(A*sum(delta)), Q = zero-start chunk state)
# P/Q layout: [B, num_chunks, N, D] (single allocation, Q at offset `plane`)
# ---------------------------------------------------------------------------


@triton.jit
def _ss_summary_tuple(
    u_ptr, delta_ptr, A_ptr, Bm_ptr, PQ_ptr,
    L, D,
    N: tl.constexpr, BLOCK_D: tl.constexpr, CHUNK: tl.constexpr,
    MASK_D: tl.constexpr, EVEN_CHUNK: tl.constexpr,
    ACCURATE: tl.constexpr, UF: tl.constexpr, BC_SHFL: tl.constexpr,
    PACK_B: tl.constexpr, IS_BF16: tl.constexpr,
    EVS: tl.constexpr = 0, EVK: tl.constexpr = 0,
):
    pid_c = tl.program_id(0)
    pid_d = tl.program_id(1)
    b = tl.program_id(2)
    nc = (L + CHUNK - 1) // CHUNK
    plane = tl.num_programs(2) * nc * (N * D)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    md = d < D

    A = ()
    for n in tl.static_range(N):
        a = _ld(A_ptr, d * N + n, md, MASK_D)
        if ACCURATE == 0:
            a = a * 1.4426950408889634
        A = A + (a,)

    Q = ()
    for n in tl.static_range(N):
        Q = Q + (tl.zeros([BLOCK_D], tl.float32),)
    dsum = tl.zeros([BLOCK_D], tl.float32)

    base_u = u_ptr + b * L * D
    base_delta = delta_ptr + b * L * D
    base_B = Bm_ptr + b * L * N
    if BC_SHFL:
        lane = _laneid(d)
        bidx = lane % N

    l0 = pid_c * CHUNK
    if EVEN_CHUNK:
        # double-buffered prefetch: issue the next UF-step group's loads before
        # computing the current group so global-load latency overlaps compute.
        us = ()
        dls = ()
        bws = ()
        for j in tl.static_range(UF):
            lo = (l0 + j) * D
            us = us + (_ld(base_u, lo + d, md, MASK_D, EVS),)
            dls = dls + (_ld(base_delta, lo + d, md, MASK_D, EVS),)
            if BC_SHFL:
                bws = bws + (tl.load(base_B + (l0 + j) * N + bidx).to(tl.float32),)
        for t in tl.range(0, CHUNK - UF, UF):
            nus = ()
            ndls = ()
            nbws = ()
            for j in tl.static_range(UF):
                lo = (l0 + t + UF + j) * D
                nus = nus + (_ld(base_u, lo + d, md, MASK_D, EVS),)
                ndls = ndls + (_ld(base_delta, lo + d, md, MASK_D, EVS),)
                if BC_SHFL:
                    nbws = nbws + (tl.load(base_B + (l0 + t + UF + j) * N + bidx).to(tl.float32),)
            for j in tl.static_range(UF):
                lj = l0 + t + j
                u = us[j]
                dl = dls[j]
                dlu = dl * u
                dsum = dsum + dl
                nq = ()
                if BC_SHFL:
                    for n in tl.static_range(N):
                        bv = _shfl_f32(bws[j], bidx * 0 + n)
                        dA = _dA(dl, A[n], ACCURATE)
                        nq = nq + (dA * Q[n] + dlu * bv,)
                else:
                    for n in tl.static_range(N):
                        bv = tl.load(base_B + lj * N + n).to(tl.float32)
                        dA = _dA(dl, A[n], ACCURATE)
                        nq = nq + (dA * Q[n] + dlu * bv,)
                Q = nq
            us = nus
            dls = ndls
            bws = nbws
        for j in tl.static_range(UF):
            lj = l0 + CHUNK - UF + j
            u = us[j]
            dl = dls[j]
            dlu = dl * u
            dsum = dsum + dl
            nq = ()
            if BC_SHFL:
                for n in tl.static_range(N):
                    bv = _shfl_f32(bws[j], bidx * 0 + n)
                    dA = _dA(dl, A[n], ACCURATE)
                    nq = nq + (dA * Q[n] + dlu * bv,)
            else:
                for n in tl.static_range(N):
                    bv = tl.load(base_B + lj * N + n).to(tl.float32)
                    dA = _dA(dl, A[n], ACCURATE)
                    nq = nq + (dA * Q[n] + dlu * bv,)
            Q = nq
    else:
        l1 = tl.minimum(l0 + CHUNK, L)
        for l in range(l0, l1):
            lo = l * D
            u = _ld(base_u, lo + d, md, MASK_D, EVS)
            dl = _ld(base_delta, lo + d, md, MASK_D, EVS)
            dlu = dl * u
            dsum = dsum + dl
            nq = ()
            if BC_SHFL:
                b_lane = tl.load(base_B + l * N + bidx).to(tl.float32)
            for n in tl.static_range(N):
                if BC_SHFL:
                    bv = _shfl_f32(b_lane, bidx * 0 + n)
                else:
                    bv = tl.load(base_B + l * N + n).to(tl.float32)
                dA = _dA(dl, A[n], ACCURATE)
                nq = nq + (dA * Q[n] + dlu * bv,)
            Q = nq

    pbase = (b * nc + pid_c) * (N * D)
    for n in tl.static_range(N):
        if ACCURATE == 0:
            p = tl.exp2(dsum * A[n])
        else:
            p = _exp_rr(dsum * A[n])
        off = pbase + n * D + d
        _st(PQ_ptr, off, p, md, MASK_D, EVK)
        _st(PQ_ptr, plane + off, Q[n], md, MASK_D, EVK)


# ---------------------------------------------------------------------------
# chunked: prefix scan over chunk summaries (H written in place over P plane)
# ---------------------------------------------------------------------------


@triton.jit
def _ss_prefix_tuple(
    PQ_ptr, D, num_chunks, plane,
    N: tl.constexpr, BLOCK_D: tl.constexpr, MASK_D: tl.constexpr,
):
    pid_d = tl.program_id(0)
    b = tl.program_id(1)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    md = d < D
    h = ()
    for n in tl.static_range(N):
        h = h + (tl.zeros([BLOCK_D], tl.float32),)
    bbase = b * num_chunks * (N * D)
    for c in range(0, num_chunks):
        base = bbase + c * (N * D)
        nh = ()
        for n in tl.static_range(N):
            off = base + n * D + d
            pc = _ld(PQ_ptr, off, md, MASK_D)
            qc = _ld(PQ_ptr, plane + off, md, MASK_D)
            _st(PQ_ptr, off, h[n], md, MASK_D)
            nh = nh + (pc * h[n] + qc,)
        h = nh


@triton.jit
def _ss_prefix_scan_tuple(
    PQ_ptr, D, num_chunks, plane,
    N: tl.constexpr, BLOCK_D: tl.constexpr, MASK_D: tl.constexpr,
    UF: tl.constexpr, EVS: tl.constexpr = 0, EVK: tl.constexpr = 0,
):
    """Transposed chunk prefix: one program per (b, n, d-block), serial over c.

    Parallelizes over N (grid y) instead of scanning N inside the serial chunk
    loop; each iteration is 2 coalesced loads + 1 store + 1 FMA.  H (state at
    chunk start) is written in place over the P plane.
    """
    pid_d = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    md = d < D
    bbase = b * num_chunks * (N * D)
    off0 = bbase + pid_n * D + d
    step = N * D
    h = tl.zeros([BLOCK_D], tl.float32)
    if UF > 1:
        # double-buffered prefetch of next chunk's P/Q
        p = _ld(PQ_ptr, off0, md, MASK_D, EVS)
        q = _ld(PQ_ptr, plane + off0, md, MASK_D, EVS)
        for c in range(0, num_chunks - 1):
            off = off0 + c * step
            pn = _ld(PQ_ptr, off + step, md, MASK_D, EVS)
            qn = _ld(PQ_ptr, plane + off + step, md, MASK_D, EVS)
            _st(PQ_ptr, off, h, md, MASK_D, EVK)
            h = p * h + q
            p = pn
            q = qn
        _st(PQ_ptr, off0 + (num_chunks - 1) * step, h, md, MASK_D, EVK)
    else:
        for c in range(0, num_chunks):
            off = off0 + c * step
            p = _ld(PQ_ptr, off, md, MASK_D, EVS)
            q = _ld(PQ_ptr, plane + off, md, MASK_D, EVS)
            _st(PQ_ptr, off, h, md, MASK_D, EVK)
            h = p * h + q


@triton.jit
def _ss_prefix_unroll_tuple(
    PQ_ptr, D, num_chunks, plane,
    N: tl.constexpr, BLOCK_D: tl.constexpr, MASK_D: tl.constexpr,
    NC: tl.constexpr, EVS: tl.constexpr = 0, EVK: tl.constexpr = 0,
):
    """Transposed prefix, statically unrolled over NC chunks.

    All P/Q loads are issued before the first H store, so under cold L2 the
    memory pipeline stays full instead of serializing load -> store -> load.
    H (state at chunk start) is written in place over the P plane.
    """
    pid_d = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    md = d < D
    bbase = b * num_chunks * (N * D)
    off0 = bbase + pid_n * D + d
    step = N * D
    ps = ()
    qs = ()
    for c in tl.static_range(NC):
        off = off0 + c * step
        ps = ps + (_ld(PQ_ptr, off, md, MASK_D, EVS),)
        qs = qs + (_ld(PQ_ptr, plane + off, md, MASK_D, EVS),)
    h = tl.zeros([BLOCK_D], tl.float32)
    for c in tl.static_range(NC):
        off = off0 + c * step
        _st(PQ_ptr, off, h, md, MASK_D, EVK)
        h = ps[c] * h + qs[c]


@triton.jit
def _ss_prefix_group_tuple(
    PQ_ptr, D, num_chunks, plane,
    N: tl.constexpr, BLOCK_D: tl.constexpr, MASK_D: tl.constexpr,
    NC: tl.constexpr, G: tl.constexpr, EVS: tl.constexpr = 0, EVK: tl.constexpr = 0,
):
    """Transposed prefix over NC chunks, unrolled in groups of G chunks.

    Each group issues G chunks' P/Q loads before its G H stores, keeping the
    memory pipeline full for large chunk counts without holding all NC chunks
    in registers.  Requires NC % G == 0.
    """
    pid_d = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    md = d < D
    bbase = b * num_chunks * (N * D)
    off0 = bbase + pid_n * D + d
    step = N * D
    h = tl.zeros([BLOCK_D], tl.float32)
    for g in tl.static_range(NC // G):
        ps = ()
        qs = ()
        for j in tl.static_range(G):
            off = off0 + (g * G + j) * step
            ps = ps + (_ld(PQ_ptr, off, md, MASK_D, EVS),)
            qs = qs + (_ld(PQ_ptr, plane + off, md, MASK_D, EVS),)
        for j in tl.static_range(G):
            off = off0 + (g * G + j) * step
            _st(PQ_ptr, off, h, md, MASK_D, EVK)
            h = ps[j] * h + qs[j]


# ---------------------------------------------------------------------------
# chunked: output kernel (lookback or h_init from H in P plane)
# ---------------------------------------------------------------------------


@triton.jit
def _ss_output_tuple(
    u_ptr, delta_ptr, A_ptr, Bm_ptr, Cm_ptr, Dskip_ptr, z_ptr, y_ptr, PQ_ptr,
    L, D,
    N: tl.constexpr, BLOCK_D: tl.constexpr, CHUNK: tl.constexpr,
    MASK_D: tl.constexpr, EVEN_CHUNK: tl.constexpr,
    ACCURATE: tl.constexpr, FROM_H: tl.constexpr, UF: tl.constexpr,
    BC_SHFL: tl.constexpr, PACK_BC: tl.constexpr, IS_BF16: tl.constexpr,
    DBUF_O: tl.constexpr, EVS: tl.constexpr = 0, EVK: tl.constexpr = 0,
):
    pid_c = tl.program_id(0)
    pid_d = tl.program_id(1)
    b = tl.program_id(2)
    nc = (L + CHUNK - 1) // CHUNK
    plane = tl.num_programs(2) * nc * (N * D)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    md = d < D

    A = ()
    for n in tl.static_range(N):
        a = _ld(A_ptr, d * N + n, md, MASK_D)
        if ACCURATE == 0:
            a = a * 1.4426950408889634
        A = A + (a,)
    ds = _ld(Dskip_ptr, d, md, MASK_D)

    h = ()
    for n in tl.static_range(N):
        h = h + (tl.zeros([BLOCK_D], tl.float32),)

    bbase = b * nc * (N * D)
    if FROM_H:
        base = bbase + pid_c * (N * D)
        nh = ()
        for n in tl.static_range(N):
            nh = nh + (_ld(PQ_ptr, base + n * D + d, md, MASK_D, EVS),)
        h = nh
    else:
        for c in range(0, pid_c):
            base = bbase + c * (N * D)
            nh = ()
            for n in tl.static_range(N):
                off = base + n * D + d
                pc = _ld(PQ_ptr, off, md, MASK_D, EVK)
                qc = _ld(PQ_ptr, plane + off, md, MASK_D, EVK)
                nh = nh + (pc * h[n] + qc,)
            h = nh

    base_u = u_ptr + b * L * D
    base_delta = delta_ptr + b * L * D
    base_z = z_ptr + b * L * D
    base_y = y_ptr + b * L * D
    base_B = Bm_ptr + b * L * N
    base_C = Cm_ptr + b * L * N
    if BC_SHFL:
        lane = _laneid(d)
        bidx = lane % N

    l0 = pid_c * CHUNK
    if EVEN_CHUNK:
        if DBUF_O:
            # double-buffered prefetch across UF-step groups
            us = ()
            dls = ()
            zs = ()
            pks = ()
            for j in tl.static_range(UF):
                lo = (l0 + j) * D
                us = us + (_ld(base_u, lo + d, md, MASK_D, EVS),)
                dls = dls + (_ld(base_delta, lo + d, md, MASK_D, EVS),)
                zs = zs + (_ld(base_z, lo + d, md, MASK_D, EVS),)
                if PACK_BC:
                    bj = tl.load(base_B + (l0 + j) * N + bidx)
                    cj = tl.load(base_C + (l0 + j) * N + bidx)
                    pks = pks + (_pack16(bj, cj),)
                elif BC_SHFL:
                    bj = tl.load(base_B + (l0 + j) * N + bidx).to(tl.float32)
                    cj = tl.load(base_C + (l0 + j) * N + bidx).to(tl.float32)
                    pks = pks + ((bj, cj),)
            for t in tl.range(0, CHUNK - UF, UF):
                nus = ()
                ndls = ()
                nzs = ()
                npks = ()
                for j in tl.static_range(UF):
                    lo = (l0 + t + UF + j) * D
                    nus = nus + (_ld(base_u, lo + d, md, MASK_D, EVS),)
                    ndls = ndls + (_ld(base_delta, lo + d, md, MASK_D, EVS),)
                    nzs = nzs + (_ld(base_z, lo + d, md, MASK_D, EVS),)
                    if PACK_BC:
                        bj = tl.load(base_B + (l0 + t + UF + j) * N + bidx)
                        cj = tl.load(base_C + (l0 + t + UF + j) * N + bidx)
                        npks = npks + (_pack16(bj, cj),)
                    elif BC_SHFL:
                        bj = tl.load(base_B + (l0 + t + UF + j) * N + bidx).to(tl.float32)
                        cj = tl.load(base_C + (l0 + t + UF + j) * N + bidx).to(tl.float32)
                        npks = npks + ((bj, cj),)
                for j in tl.static_range(UF):
                    lj = l0 + t + j
                    u = us[j]
                    dl = dls[j]
                    zz = zs[j]
                    dlu = dl * u
                    dot = tl.zeros([BLOCK_D], tl.float32)
                    nh = ()
                    if PACK_BC:
                        for n in tl.static_range(N):
                            w = _shfl_u32(pks[j], bidx * 0 + n)
                            bv = _lo16(w, IS_BF16)
                            cv = _hi16(w, IS_BF16)
                            dA = _dA(dl, A[n], ACCURATE)
                            hn = dA * h[n] + dlu * bv
                            nh = nh + (hn,)
                            dot = dot + hn * cv
                    elif BC_SHFL:
                        b_lane = pks[j][0]
                        c_lane = pks[j][1]
                        for n in tl.static_range(N):
                            src_l = bidx * 0 + n
                            bv = _shfl_f32(b_lane, src_l)
                            cv = _shfl_f32(c_lane, src_l)
                            dA = _dA(dl, A[n], ACCURATE)
                            hn = dA * h[n] + dlu * bv
                            nh = nh + (hn,)
                            dot = dot + hn * cv
                    else:
                        for n in tl.static_range(N):
                            bv = tl.load(base_B + lj * N + n).to(tl.float32)
                            cv = tl.load(base_C + lj * N + n).to(tl.float32)
                            dA = _dA(dl, A[n], ACCURATE)
                            hn = dA * h[n] + dlu * bv
                            nh = nh + (hn,)
                            dot = dot + hn * cv
                    h = nh
                    y = dot + ds * u
                    y = _silu_mul(y, zz, ACCURATE)
                    _st(base_y, (lj) * D + d, y, md, MASK_D, EVS)
                us = nus
                dls = ndls
                zs = nzs
                pks = npks
            for j in tl.static_range(UF):
                lj = l0 + CHUNK - UF + j
                u = us[j]
                dl = dls[j]
                zz = zs[j]
                dlu = dl * u
                dot = tl.zeros([BLOCK_D], tl.float32)
                nh = ()
                if PACK_BC:
                    for n in tl.static_range(N):
                        w = _shfl_u32(pks[j], bidx * 0 + n)
                        bv = _lo16(w, IS_BF16)
                        cv = _hi16(w, IS_BF16)
                        dA = _dA(dl, A[n], ACCURATE)
                        hn = dA * h[n] + dlu * bv
                        nh = nh + (hn,)
                        dot = dot + hn * cv
                elif BC_SHFL:
                    b_lane = pks[j][0]
                    c_lane = pks[j][1]
                    for n in tl.static_range(N):
                        src_l = bidx * 0 + n
                        bv = _shfl_f32(b_lane, src_l)
                        cv = _shfl_f32(c_lane, src_l)
                        dA = _dA(dl, A[n], ACCURATE)
                        hn = dA * h[n] + dlu * bv
                        nh = nh + (hn,)
                        dot = dot + hn * cv
                else:
                    for n in tl.static_range(N):
                        bv = tl.load(base_B + lj * N + n).to(tl.float32)
                        cv = tl.load(base_C + lj * N + n).to(tl.float32)
                        dA = _dA(dl, A[n], ACCURATE)
                        hn = dA * h[n] + dlu * bv
                        nh = nh + (hn,)
                        dot = dot + hn * cv
                h = nh
                y = dot + ds * u
                y = _silu_mul(y, zz, ACCURATE)
                _st(base_y, (lj) * D + d, y, md, MASK_D, EVS)
        else:
            for t in tl.range(0, CHUNK, UF):
                us = ()
                dls = ()
                zs = ()
                pks = ()
                for j in tl.static_range(UF):
                    lo = (l0 + t + j) * D
                    us = us + (_ld(base_u, lo + d, md, MASK_D, EVS),)
                    dls = dls + (_ld(base_delta, lo + d, md, MASK_D, EVS),)
                    zs = zs + (_ld(base_z, lo + d, md, MASK_D, EVS),)
                    if PACK_BC:
                        bj = tl.load(base_B + (l0 + t + j) * N + bidx)
                        cj = tl.load(base_C + (l0 + t + j) * N + bidx)
                        pks = pks + (_pack16(bj, cj),)
                    elif BC_SHFL:
                        bj = tl.load(base_B + (l0 + t + j) * N + bidx).to(tl.float32)
                        cj = tl.load(base_C + (l0 + t + j) * N + bidx).to(tl.float32)
                        pks = pks + ((bj, cj),)
                for j in tl.static_range(UF):
                    lj = l0 + t + j
                    u = us[j]
                    dl = dls[j]
                    zz = zs[j]
                    dlu = dl * u
                    dot = tl.zeros([BLOCK_D], tl.float32)
                    nh = ()
                    if PACK_BC:
                        for n in tl.static_range(N):
                            w = _shfl_u32(pks[j], bidx * 0 + n)
                            bv = _lo16(w, IS_BF16)
                            cv = _hi16(w, IS_BF16)
                            dA = _dA(dl, A[n], ACCURATE)
                            hn = dA * h[n] + dlu * bv
                            nh = nh + (hn,)
                            dot = dot + hn * cv
                    elif BC_SHFL:
                        b_lane = pks[j][0]
                        c_lane = pks[j][1]
                        for n in tl.static_range(N):
                            src = bidx * 0 + n
                            bv = _shfl_f32(b_lane, src)
                            cv = _shfl_f32(c_lane, src)
                            dA = _dA(dl, A[n], ACCURATE)
                            hn = dA * h[n] + dlu * bv
                            nh = nh + (hn,)
                            dot = dot + hn * cv
                    else:
                        for n in tl.static_range(N):
                            bv = tl.load(base_B + lj * N + n).to(tl.float32)
                            cv = tl.load(base_C + lj * N + n).to(tl.float32)
                            dA = _dA(dl, A[n], ACCURATE)
                            hn = dA * h[n] + dlu * bv
                            nh = nh + (hn,)
                            dot = dot + hn * cv
                    h = nh
                    y = dot + ds * u
                    y = _silu_mul(y, zz, ACCURATE)
                    _st(base_y, (lj) * D + d, y, md, MASK_D, EVS)
    else:
        l1 = tl.minimum(l0 + CHUNK, L)
        for l in range(l0, l1):
            lo = l * D
            u = _ld(base_u, lo + d, md, MASK_D, EVS)
            dl = _ld(base_delta, lo + d, md, MASK_D, EVS)
            zz = _ld(base_z, lo + d, md, MASK_D, EVS)
            dlu = dl * u
            dot = tl.zeros([BLOCK_D], tl.float32)
            nh = ()
            for n in tl.static_range(N):
                bv = tl.load(base_B + l * N + n).to(tl.float32)
                cv = tl.load(base_C + l * N + n).to(tl.float32)
                dA = _dA(dl, A[n], ACCURATE)
                hn = dA * h[n] + dlu * bv
                nh = nh + (hn,)
                dot = dot + hn * cv
            h = nh
            y = dot + ds * u
            y = _silu_mul(y, zz, ACCURATE)
            _st(base_y, lo + d, y, md, MASK_D, EVS)


# ---------------------------------------------------------------------------
# Generic strided fallback (2D, int64, always masked, works for any N/strides)
# ---------------------------------------------------------------------------


@triton.jit
def _ss_strided_fallback(
    u_ptr, delta_ptr, A_ptr, Bm_ptr, Cm_ptr, Dskip_ptr, z_ptr, y_ptr,
    L, D, N,
    s_ub, s_ul, s_ud,
    s_db, s_dl, s_dd,
    s_ad, s_an,
    s_bb, s_bl, s_bn,
    s_cb, s_cl, s_cn,
    s_zb, s_zl, s_zd,
    s_dsb,
    BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr, ACCURATE: tl.constexpr,
):
    pid_d = tl.program_id(0)
    pid_b = tl.program_id(1)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    n_offs = tl.arange(0, BLOCK_N)
    d_mask = d_offs < D
    n_mask = n_offs < N
    d64 = d_offs.to(tl.int64)
    n64 = n_offs.to(tl.int64)
    b64 = pid_b.to(tl.int64)
    L64 = tl.cast(L, tl.int64)
    D64 = tl.cast(D, tl.int64)

    a_ptrs = A_ptr + d64[:, None] * s_ad + n64[None, :] * s_an
    a = tl.load(a_ptrs, mask=d_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
    if ACCURATE == 0:
        a = a * 1.4426950408889634
    dskip = tl.load(Dskip_ptr + d64 * s_dsb, mask=d_mask, other=0.0).to(tl.float32)

    h = tl.zeros([BLOCK_D, BLOCK_N], dtype=tl.float32)
    base_u = u_ptr + b64 * s_ub
    base_delta = delta_ptr + b64 * s_db
    base_B = Bm_ptr + b64 * s_bb
    base_C = Cm_ptr + b64 * s_cb
    base_z = z_ptr + b64 * s_zb
    base_y = y_ptr + b64 * (L64 * D64)

    for l in range(0, L):
        l64 = l.to(tl.int64)
        u = tl.load(base_u + l64 * s_ul + d64 * s_ud, mask=d_mask, other=0.0).to(tl.float32)
        dl = tl.load(base_delta + l64 * s_dl + d64 * s_dd, mask=d_mask, other=0.0).to(tl.float32)
        b_t = tl.load(base_B + l64 * s_bl + n64 * s_bn, mask=n_mask, other=0.0).to(tl.float32)
        c_t = tl.load(base_C + l64 * s_cl + n64 * s_cn, mask=n_mask, other=0.0).to(tl.float32)
        dlu = dl * u
        if ACCURATE == 0:
            dA = tl.exp2(dl[:, None] * a)
        elif ACCURATE == 1:
            dA = _exp_rr(dl[:, None] * a)
        else:
            dA = _exp_taylor6(dl[:, None] * a)
        h = dA * h + dlu[:, None] * b_t[None, :]
        dot = tl.sum(h * c_t[None, :], axis=1)
        y = dot + dskip * u
        z = tl.load(base_z + l64 * s_zl + d64 * s_zd, mask=d_mask, other=0.0).to(tl.float32)
        y = _silu_mul(y, z, ACCURATE)
        tl.store(base_y + l64 * D64 + d64, y, mask=d_mask)


# ---------------------------------------------------------------------------
# Host side: validation + config + cached direct C launcher (Triton 3.8 ABI)
# + RSI exp1/h2 generic host fast path (metadata-only caches; 1-3 launches).
# Built for candidate_a3: default resolution comes from the candidate's own
# pure `_default_cfg`; supports chunked2 (2 launches) and chunked3 (summary +
# unroll/group/dbuf-scan prefix + output) with EVS/EVK hint constexprs.
# ---------------------------------------------------------------------------
#
# Fast path contract (host-only; kernels byte-identical to the imported
# extended-kernel source):
#   * Active only for the all-tuning-kwargs-None call on contiguous inputs with
#     N <= 32, max_off <= INT32, scratch <= 512 MiB, block_d*num_warps <= 1024
#     and default algo in {"chunked2", "chunked3"}.
#   * Caches only metadata: the resolved default cfg per (dtype,dev,B,L,D,N)
#     and the compiled direct-C-launcher plans per
#     (cfg_key, 9 pointer-alignment nibbles).  Output/scratch tensors, all
#     data_ptr values and the current CUDA stream are created/read fresh on
#     every call; nothing is cached across calls except metadata.
#   * Anything else (explicit tuning kwargs, non-contiguous / offset / N > 32 /
#     huge-offset / unsupported-launcher cases) falls through to the unchanged
#     general path below.

_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_FAST_OK = _RAW_STREAM is not None
_PLANS = {}
_STD = object()
_SUPPORTED = (torch.float16, torch.bfloat16, torch.float32)
_INT32 = (1 << 31) - 1
_FAST_CFGS = {}    # (dtype, dev, B, L, D, N) -> resolved default cfg
_FAST_PLANS = {}   # (cfg_key, 9 alignment nibbles) -> (plan_s, plan_p|None, plan_o) | _STD
_FAST_MAX = 4096


def _next_pow2(x):
    return 1 << (int(x) - 1).bit_length() if x > 1 else 1


def _build_plan(kernel, tensors, scalars, constexprs, grid, num_warps):
    """Compile via Triton warmup and return direct C launcher metadata, or None."""
    if not _FAST_OK:
        return None
    try:
        kw = dict(constexprs)
        kw["num_warps"] = num_warps
        kw["grid"] = grid
        ck = kernel.warmup(*tensors, *scalars, **kw)
        launcher = ck.run
        if (launcher.gsan_enabled or launcher.global_scratch_size != 0
                or launcher.profile_scratch_size != 0):
            return None
        gx = int(grid[0])
        gy = int(grid[1]) if len(grid) > 1 else 1
        gz = int(grid[2]) if len(grid) > 2 else 1
        return (launcher.launch, ck.function, ck.packed_metadata,
                launcher.arg_annotations, launcher.kernel_signature,
                launcher.launch_cooperative_grid, launcher.launch_pdl,
                tuple(scalars) + tuple(v for _, v in constexprs),
                tensors[0].get_device(), gx, gy, gz)
    except Exception:
        return None


def _do_launch(kernel, key, tensors, ptrs, scalars, constexprs, grid, num_warps):
    """Try cached direct C launcher; return False if caller should use standard JIT."""
    plan = _PLANS.get(key)
    if plan is not None:
        if plan is _STD:
            return False
        try:
            c_launch, fn, pm, ann, ksig, coop, pdl, tail, dev, gx, gy, gz = plan
            c_launch(gx, gy, gz, _RAW_STREAM(dev), fn, coop, pdl, pm,
                     None, None, None, None, None, ann, ksig, ptrs + tail)
            return True
        except Exception:
            _PLANS.pop(key, None)
            return False
    if not _FAST_OK:
        return False
    plan = _build_plan(kernel, tensors, scalars, constexprs, grid, num_warps)
    if plan is None:
        _PLANS[key] = _STD
        return False
    if len(_PLANS) > 8192:
        _PLANS.clear()
    _PLANS[key] = plan
    try:
        c_launch, fn, pm, ann, ksig, coop, pdl, tail, dev, gx, gy, gz = plan
        c_launch(gx, gy, gz, _RAW_STREAM(dev), fn, coop, pdl, pm,
                 None, None, None, None, None, ann, ksig, ptrs + tail)
        return True
    except Exception:
        _PLANS.pop(key, None)
        return False


def _launch(kernel, key, tensors, ptrs, scalars, constexprs, grid, num_warps):
    if not _do_launch(kernel, key, tensors, ptrs, scalars, constexprs, grid, num_warps):
        kernel[grid](*tensors, *scalars, **dict(constexprs), num_warps=num_warps)


_DEF_CFG_CACHE = {}


def _default_cfg(B, L, D, N, dtype):
    """Pure metadata-only default config (algorithm + tiling + hints).

    Cached by (dtype, B, L, D, N); the returned dict must not be mutated.

    chunked3 (summary -> prefix -> output) replaces the O(nc^2) lookback with an
    O(nc) prefix kernel plus one launch.  It is selected when:
      * L >= 2048 (long sequences: lookback traffic/latency dominates), or
      * L >= 1024 and (B*D <= 4096 or B*D >= 8192): small B*D needs more chunks
        to fill the GPU, large B*D makes the lookback traffic significant.
    Otherwise chunked2 keeps the baseline tiling (the extra launch is not
    amortised on small/host-bound shapes).
    chunked3 chunking is chosen to fill SMs (grid * warps ~ 2.5k-8k) while
    keeping chunk >= 64 except for the L=1024, B*D in [3072,4096] regime
    (chunk=32), and larger chunks for very large B*D/L (chunk=128/256) to limit
    P/Q traffic.
    """
    key = (dtype, B, L, D, N)
    cached = _DEF_CFG_CACHE.get(key)
    if cached is not None:
        return cached
    bd = B * D
    accurate = 2 if dtype == torch.float32 else 0
    use_c3 = (L >= 2048) or (L >= 1024 and (bd <= 4096 or bd >= 8192))
    if not use_c3:
        block_d, chunk, num_warps, uf, bc_shfl = _default_tiling(B, L, D)
        cfg = {"algo": "chunked2", "block_d": block_d, "num_warps": num_warps,
               "chunk": chunk, "uf": uf, "bc_shfl": bc_shfl, "accurate": accurate,
               "hint": 0, "pre_style": None}
        _DEF_CFG_CACHE[key] = cfg
        return cfg
    if L >= 4096 and bd >= 10240:
        block_d, num_warps, chunk = 128, 2, 256
    elif L >= 4096 and bd <= 2048:
        block_d, num_warps, chunk = 32, 1, 64
    elif L >= 4096 and bd >= 5120:
        block_d, num_warps, chunk = 64, 2, 128
    elif L >= 2048 and bd >= 8192:
        block_d, num_warps, chunk = 64, 2, (64 if bd <= 8192 else 128)
    elif L >= 2048:
        block_d, num_warps, chunk = 32, 1, 128
    elif bd >= 16384:
        block_d, num_warps, chunk = 64, 2, 128
    elif 3072 <= bd <= 4096:
        block_d, num_warps, chunk = 32, 1, 32
    else:
        block_d, num_warps, chunk = 32, 1, 64
    cfg = {"algo": "chunked3", "block_d": block_d, "num_warps": num_warps,
           "chunk": min(chunk, L), "uf": 4, "bc_shfl": True,
           "accurate": accurate, "hint": 1, "pre_style": "unroll"}
    _DEF_CFG_CACHE[key] = cfg
    return cfg


def _pick_cfg(B, L, D, N, dtype, algo, block_d, chunk, num_warps, accurate,
              uf, bc_shfl, chunks, hint, pre_style):
    """Resolve config: default heuristic plus explicit kwargs overrides."""
    base = _default_cfg(B, L, D, N, dtype)
    if (algo is None and block_d is None and chunk is None and num_warps is None
            and accurate is None and uf is None and bc_shfl is None
            and chunks is None and hint is None and pre_style is None):
        return base
    cfg = dict(base)
    if algo is not None and algo != cfg["algo"]:
        cfg["algo"] = algo
        if block_d is None and chunk is None and chunks is None and num_warps is None:
            # explicit algorithm override with no tiling: use that algorithm's
            # own default tiling rather than the other algorithm's config.
            if algo == "chunked2":
                bd2, ch2, nw2, uf2, sh2 = _default_tiling(B, L, D)
                cfg.update(block_d=bd2, chunk=ch2, num_warps=nw2, uf=uf2, bc_shfl=sh2)
            elif algo == "chunked3":
                cfg.update(block_d=32, chunk=max(1, (L + 15) // 16), num_warps=1,
                           uf=4, bc_shfl=True)
    if chunks is not None and chunk is None:
        chunk = max(1, (L + int(chunks) - 1) // int(chunks))
    if block_d is not None:
        cfg["block_d"] = int(block_d)
    if num_warps is not None:
        cfg["num_warps"] = int(num_warps)
    if chunk is not None:
        cfg["chunk"] = int(chunk)
    if accurate is not None:
        cfg["accurate"] = int(accurate)
    if hint is not None:
        cfg["hint"] = int(bool(hint))
    if pre_style is not None:
        cfg["pre_style"] = pre_style
    if uf is not None:
        cfg["uf"] = int(uf)
    if bc_shfl is not None:
        cfg["bc_shfl"] = bool(bc_shfl)
    if cfg["algo"] == "single":
        cfg["uf"] = 1
        cfg["bc_shfl"] = False
    return cfg


def _default_tiling(B, L, D):
    """chunked2 tiling heuristic tuned on RTX 5090 official shapes.

    C = number of chunks (L/chunk).  Rules derived from sweeps:
      * small B*D (<=1024) with L>=2048, or <=2048 when L>=4096: latency-bound,
        C=32 fills SMs (d32/w1).
      * L<=1024 with large B*D (>=5120): C=8 reduces lookback; d64/w2 when
        B*D>=8192 and L>=1024 (fewer, larger programs at same warp count).
      * L>=4096 with B*D>=10240: d64/w2, C=16.
      * otherwise d32/w1, C=16.
    UF=4 unroll+prefetch and BC_SHFL broadcast for all chunked2 tuple configs.
    """
    bd = B * D
    if L >= 2048 and (bd <= 1024 or (L >= 4096 and bd <= 2048)):
        return 32, max(1, (L + 31) // 32), 1, 4, True
    if L <= 1024 and bd >= 5120:
        if bd >= 8192 and L >= 1024:
            return 64, max(1, (L + 7) // 8), 2, 4, True
        return 32, max(1, (L + 7) // 8), 1, 4, True
    if L >= 4096 and bd >= 10240:
        return 64, max(1, (L + 15) // 16), 2, 4, True
    return 32, max(1, (L + 15) // 16), 1, 4, True


# ---------------------------------------------------------------------------
# Generic fast path (default all-kwargs-None chunked2/chunked3 calls)
# ---------------------------------------------------------------------------


def _resolve_fast_cfg(dtype, dev, B, L, D, N):
    """Resolve the all-kwargs-None default config once per (dtype,dev,B,L,D,N).

    Calls the candidate's pure metadata `_default_cfg` (single source of truth
    for the default algorithm/tiling/hints) and mirrors the general path's
    post-resolution fixups.  Returns (pq_len, gate_ok, dev_obj, params); params
    is unpacked only when a launch plan is built (first call / new alignment).
    """
    cfg = _default_cfg(B, L, D, N, dtype)
    algo = cfg["algo"]
    block_d = cfg["block_d"]
    chunk = cfg["chunk"]
    num_warps = cfg["num_warps"]
    accurate = cfg["accurate"]
    uf = cfg["uf"]
    bc_shfl = cfg["bc_shfl"]
    hint = cfg["hint"]
    pre_style = cfg["pre_style"]
    if uf < 1:
        uf = 1
    if ((L % chunk) != 0) or (chunk % uf != 0):
        uf = 1
    if N > 32:
        bc_shfl = False
    if hint is None:
        hint = 0
    evs = 1 if hint else 0
    evk = 2 if hint else 0
    if algo == "single":
        nc = 1
        scratch_bytes = 0
    else:
        nc = (L + chunk - 1) // chunk
        scratch_bytes = 2 * B * nc * N * D * 4
    max_off = max(B * L * D, B * L * N, D * N, B * nc * N * D)
    from_h = algo == "chunked3"
    pre_warps = 1 if block_d <= 32 else (block_d // 32)
    pre_kind = -1          # -1 none, 0 unroll, 1 group(G=8), 2 scan
    ufp = 1
    if from_h:
        if pre_style is None:
            pre_style = "unroll" if nc <= 32 else "dbuf"
        if pre_style == "unroll" and nc <= 32:
            pre_kind = 0
        elif pre_style == "unroll" and (nc % 8) == 0:
            pre_kind = 1
        else:
            pre_kind = 2
            ufp = 2 if pre_style == "dbuf" else 1
    ndb = (D + block_d - 1) // block_d
    mask_d = (D % block_d) != 0
    plane = B * nc * N * D
    pq_len = 2 * plane
    even_chunk = (L % chunk) == 0
    is16 = dtype != torch.float32
    is_bf16 = dtype == torch.bfloat16
    pack_bc = bool(is16 and bc_shfl and even_chunk)
    dbuf_o = bool(is16 and bc_shfl and even_chunk and uf > 1
                  and block_d == 32 and chunk <= 128)
    grid3 = (nc, ndb, B)
    gate_ok = (algo in ("chunked2", "chunked3") and N <= 32
               and max_off <= _INT32 and scratch_bytes <= (512 << 20)
               and block_d * num_warps <= 1024)
    params = (algo, block_d, chunk, num_warps, accurate, uf, bc_shfl, mask_d,
              even_chunk, is16, is_bf16, pack_bc, dbuf_o, grid3, evs, evk,
              from_h, pre_warps, pre_kind, ufp, nc, ndb, plane)
    return pq_len, gate_ok, torch.device("cuda", dev), params


def _build_fast_plan(cfg, u, A, delta, Bm, Cm, Dskip, z, y, pq):
    """Warm up and capture direct-launch metadata for the default 2/3 launches."""
    (algo, block_d, chunk, num_warps, accurate, uf, bc_shfl, mask_d,
     even_chunk, is16, is_bf16, pack_bc, dbuf_o, grid3, evs, evk,
     from_h, pre_warps, pre_kind, ufp, nc, ndb, plane) = cfg[3]
    B = u.shape[0]
    L = u.shape[1]
    D = u.shape[2]
    N = A.shape[1]
    cx_s = (("N", N), ("BLOCK_D", block_d), ("CHUNK", chunk), ("MASK_D", mask_d),
            ("EVEN_CHUNK", even_chunk), ("ACCURATE", accurate), ("UF", uf),
            ("BC_SHFL", bc_shfl), ("PACK_B", False), ("IS_BF16", is_bf16),
            ("EVS", evs), ("EVK", evk))
    plan_s = _build_plan(_ss_summary_tuple, (u, delta, A, Bm, pq),
                         (L, D), cx_s, grid3, num_warps)
    if plan_s is None:
        return None
    plan_p = None
    if from_h:
        if pre_kind == 0:
            cx_p = (("N", N), ("BLOCK_D", block_d), ("MASK_D", mask_d),
                    ("NC", nc), ("EVS", evs), ("EVK", evk))
            plan_p = _build_plan(_ss_prefix_unroll_tuple, (pq,), (D, nc, plane),
                                 cx_p, (ndb, N, B), pre_warps)
        elif pre_kind == 1:
            cx_p = (("N", N), ("BLOCK_D", block_d), ("MASK_D", mask_d),
                    ("NC", nc), ("G", 8), ("EVS", evs), ("EVK", evk))
            plan_p = _build_plan(_ss_prefix_group_tuple, (pq,), (D, nc, plane),
                                 cx_p, (ndb, N, B), pre_warps)
        else:
            cx_p = (("N", N), ("BLOCK_D", block_d), ("MASK_D", mask_d),
                    ("UF", ufp), ("EVS", evs), ("EVK", evk))
            plan_p = _build_plan(_ss_prefix_scan_tuple, (pq,), (D, nc, plane),
                                 cx_p, (ndb, N, B), pre_warps)
        if plan_p is None:
            return None
    cx_o = (("N", N), ("BLOCK_D", block_d), ("CHUNK", chunk), ("MASK_D", mask_d),
            ("EVEN_CHUNK", even_chunk), ("ACCURATE", accurate),
            ("FROM_H", from_h), ("UF", uf), ("BC_SHFL", bc_shfl),
            ("PACK_BC", pack_bc), ("IS_BF16", is_bf16), ("DBUF_O", dbuf_o),
            ("EVS", evs), ("EVK", evk))
    plan_o = _build_plan(_ss_output_tuple, (u, delta, A, Bm, Cm, Dskip, z, y, pq),
                         (L, D), cx_o, grid3, num_warps)
    if plan_o is None:
        return None
    return plan_s, plan_p, plan_o


def _fast_scan(u, delta, A, Bm, Cm, Dskip, z, B, L, D, N, dtype, dev):
    """Default-call host fast path; returns y, or None to delegate to general path."""
    if not (B and L and D):
        return u.new_empty((B, L, D))
    cfg_key = (dtype, dev, B, L, D, N)
    cfg = _FAST_CFGS.get(cfg_key)
    if cfg is None:
        cfg = _resolve_fast_cfg(dtype, dev, B, L, D, N)
        if len(_FAST_CFGS) > 1024:
            _FAST_CFGS.clear()
        _FAST_CFGS[cfg_key] = cfg
    pq_len, gate_ok, dev_obj, _params = cfg
    if not gate_ok:
        return None
    if not (u.is_contiguous() and delta.is_contiguous() and A.is_contiguous()
            and Bm.is_contiguous() and Cm.is_contiguous() and Dskip.is_contiguous()
            and z.is_contiguous()):
        return None
    y = u.new_empty((B, L, D))
    pq = torch.empty(pq_len, dtype=torch.float32, device=dev_obj)
    p0 = u.data_ptr()
    p1 = delta.data_ptr()
    p2 = A.data_ptr()
    p3 = Bm.data_ptr()
    p4 = Cm.data_ptr()
    p5 = Dskip.data_ptr()
    p6 = z.data_ptr()
    yptr = y.data_ptr()
    pqptr = pq.data_ptr()
    pkey = (cfg_key, p0 & 15, p1 & 15, p2 & 15, p3 & 15, p4 & 15, p5 & 15,
            p6 & 15, yptr & 15, pqptr & 15)
    plan = _FAST_PLANS.get(pkey)
    if plan is None:
        plan = _build_fast_plan(cfg, u, A, delta, Bm, Cm, Dskip, z, y, pq)
        if plan is None:
            if len(_FAST_PLANS) > _FAST_MAX:
                _FAST_PLANS.clear()
            _FAST_PLANS[pkey] = _STD
            return None
        if len(_FAST_PLANS) > _FAST_MAX:
            _FAST_PLANS.clear()
        _FAST_PLANS[pkey] = plan
    elif plan is _STD:
        return None
    plan_s, plan_p, plan_o = plan
    try:
        stream = _RAW_STREAM(dev)
        c_launch, fn, pm, ann, ksig, coop, pdl, tail, pdev, gx, gy, gz = plan_s
        c_launch(gx, gy, gz, stream, fn, coop, pdl, pm, None, None, None, None, None,
                 ann, ksig, (p0, p1, p2, p3, pqptr) + tail)
        if plan_p is not None:
            c_launch, fn, pm, ann, ksig, coop, pdl, tail, pdev, gx, gy, gz = plan_p
            c_launch(gx, gy, gz, stream, fn, coop, pdl, pm, None, None, None, None, None,
                     ann, ksig, (pqptr,) + tail)
        c_launch, fn, pm, ann, ksig, coop, pdl, tail, pdev, gx, gy, gz = plan_o
        c_launch(gx, gy, gz, stream, fn, coop, pdl, pm, None, None, None, None, None,
                 ann, ksig, (p0, p1, p2, p3, p4, p5, p6, yptr, pqptr) + tail)
    except Exception:
        _FAST_PLANS.pop(pkey, None)
        return None
    return y


def selective_scan(u, delta, A, Bm, Cm, Dskip, z,
                   algo=None, block_d=None, chunk=None, num_warps=None,
                   accurate=None, uf=None, bc_shfl=None, chunks=None,
                   pack_b=None, pack_bc=None, hint=None, pre_style=None):
    """SelectiveScan strict-Triton candidate: returns new contiguous [B,L,D] y."""
    if not (isinstance(u, torch.Tensor) and isinstance(delta, torch.Tensor)
            and isinstance(A, torch.Tensor) and isinstance(Bm, torch.Tensor)
            and isinstance(Cm, torch.Tensor) and isinstance(Dskip, torch.Tensor)
            and isinstance(z, torch.Tensor)):
        raise TypeError("all inputs must be torch.Tensor")
    us = u.shape
    a_s = A.shape
    b_s = Bm.shape
    c_s = Cm.shape
    d_s = Dskip.shape
    if len(us) != 3 or len(a_s) != 2 or len(b_s) != 3 or len(c_s) != 3 or len(d_s) != 1:
        raise ValueError("bad input ranks")
    B, L, D = us
    N = a_s[1]
    if delta.shape != us or z.shape != us:
        raise ValueError("u/delta/z shapes must match")
    if a_s != (D, N) or b_s != (B, L, N) or c_s != (B, L, N) or d_s != (D,):
        raise ValueError("shape mismatch")
    dtype = u.dtype
    if dtype not in _SUPPORTED:
        raise TypeError("unsupported dtype (need fp16/bf16/fp32)")
    if not (delta.dtype is dtype and A.dtype is dtype and Bm.dtype is dtype
            and Cm.dtype is dtype and Dskip.dtype is dtype and z.dtype is dtype):
        raise TypeError("all inputs must share u.dtype")
    dev = u.get_device()
    if dev < 0:
        raise ValueError("inputs must be CUDA tensors")
    if not (delta.get_device() == dev and A.get_device() == dev
            and Bm.get_device() == dev and Cm.get_device() == dev
            and Dskip.get_device() == dev and z.get_device() == dev):
        raise ValueError("all inputs must be on the same CUDA device")

    # Fast path only for the default tuning call (all tuning kwargs None).
    if (algo is None and block_d is None and chunk is None and num_warps is None
            and accurate is None and uf is None and bc_shfl is None
            and chunks is None and pack_b is None and pack_bc is None
            and hint is None and pre_style is None):
        y = _fast_scan(u, delta, A, Bm, Cm, Dskip, z, B, L, D, N, dtype, dev)
        if y is not None:
            return y

    y = u.new_empty((B, L, D))
    if B == 0 or L == 0 or D == 0:
        return y

    cfg = _pick_cfg(B, L, D, N, dtype, algo, block_d, chunk, num_warps,
                    accurate, uf, bc_shfl, chunks, hint, pre_style)
    algo = cfg["algo"]
    block_d = cfg["block_d"]
    chunk = cfg["chunk"]
    num_warps = cfg["num_warps"]
    accurate = cfg["accurate"]
    uf = cfg["uf"]
    bc_shfl = cfg["bc_shfl"]
    hint = cfg["hint"]
    pre_style = cfg["pre_style"]
    if uf < 1:
        uf = 1
    if ((L % chunk) != 0) or (chunk % uf != 0):
        uf = 1
    if N > 32:
        bc_shfl = False

    tensors = (u, delta, A, Bm, Cm, Dskip, z)
    contiguous = all(t.is_contiguous() for t in tensors)
    if algo == "single":
        nc = 1
        scratch_bytes = 0
    else:
        nc = (L + chunk - 1) // chunk
        scratch_bytes = 2 * B * nc * N * D * 4
    max_off = max(B * L * D, B * L * N, D * N, B * nc * N * D)
    use_fast = (contiguous and N <= 32 and max_off <= _INT32
                and scratch_bytes <= (512 << 20) and block_d * num_warps <= 1024)

    if not use_fast:
        bn = _next_pow2(max(N, 2))
        bd = 16 if bn <= 32 else (8 if bn <= 64 else (4 if bn <= 128 else 2))
        grid = ((D + bd - 1) // bd, B)
        acc = 1 if dtype == torch.float32 else 0
        _ss_strided_fallback[grid](
            u, delta, A, Bm, Cm, Dskip, z, y, L, D, N,
            u.stride(0), u.stride(1), u.stride(2),
            delta.stride(0), delta.stride(1), delta.stride(2),
            A.stride(0), A.stride(1),
            Bm.stride(0), Bm.stride(1), Bm.stride(2),
            Cm.stride(0), Cm.stride(1), Cm.stride(2),
            z.stride(0), z.stride(1), z.stride(2),
            Dskip.stride(0),
            BLOCK_D=bd, BLOCK_N=bn, ACCURATE=acc, num_warps=4,
        )
        return y

    ndb = (D + block_d - 1) // block_d
    mask_d = (D % block_d) != 0
    ptrs7 = tuple(t.data_ptr() for t in tensors)
    al7 = tuple(p & 15 for p in ptrs7)
    yptr = y.data_ptr()
    common = (dtype, dev, B, L, D, N, block_d)

    if algo == "single":
        grid = (ndb, B)
        key = ("s",) + common + (accurate, uf, bc_shfl, num_warps, al7, yptr & 15)
        constexprs = (("N", N), ("BLOCK_D", block_d), ("MASK_D", mask_d),
                      ("ACCURATE", accurate), ("UF", uf), ("BC_SHFL", bc_shfl))
        _launch(_ss_single_tuple, key, tensors + (y,), ptrs7 + (yptr,),
                (L, D), constexprs, grid, num_warps)
        return y

    plane = B * nc * N * D
    pq = torch.empty(2 * plane, dtype=torch.float32, device=u.device)
    pqptr = pq.data_ptr()
    even_chunk = (L % chunk) == 0
    is16 = dtype != torch.float32
    is_bf16 = dtype == torch.bfloat16
    if pack_bc is None:
        pack_bc = bool(is16 and bc_shfl and even_chunk)
    else:
        pack_bc = bool(pack_bc and is16 and bc_shfl and even_chunk)
    if pack_b is None:
        # PACK_B (summary) measured slower on bd64/w2 (extra ALU chain on the
        # latency-bound chunk recurrence); keep it available but off by default.
        pack_b = False
    else:
        pack_b = bool(pack_b and is16 and bc_shfl and even_chunk and (N % 2 == 0)
                      and ((al7[3] & 3) == 0))
    grid3 = (nc, ndb, B)
    if hint is None:
        hint = 0
    evs = 1 if hint else 0
    evk = 2 if hint else 0
    key_s = ("sum",) + common + (chunk, accurate, uf, bc_shfl, pack_b, is_bf16,
                                 num_warps, even_chunk, al7[:4], pqptr & 15, evs, evk)
    cx_s = (("N", N), ("BLOCK_D", block_d), ("CHUNK", chunk), ("MASK_D", mask_d),
            ("EVEN_CHUNK", even_chunk), ("ACCURATE", accurate), ("UF", uf),
            ("BC_SHFL", bc_shfl), ("PACK_B", pack_b), ("IS_BF16", is_bf16),
            ("EVS", evs), ("EVK", evk))
    _launch(_ss_summary_tuple, key_s, (u, delta, A, Bm, pq),
            ptrs7[:4] + (pqptr,), (L, D), cx_s, grid3, num_warps)
    if algo == "chunked3":
        pre_warps = 1 if block_d <= 32 else (block_d // 32)
        if pre_style is None:
            pre_style = "unroll" if nc <= 32 else "dbuf"
        if pre_style == "unroll" and nc <= 32:
            key_p = ("preu",) + common + (nc, plane, pre_warps, pqptr & 15, evs, evk)
            cx_p = (("N", N), ("BLOCK_D", block_d), ("MASK_D", mask_d),
                    ("NC", nc), ("EVS", evs), ("EVK", evk))
            _launch(_ss_prefix_unroll_tuple, key_p, (pq,), (pqptr,), (D, nc, plane),
                    cx_p, (ndb, N, B), pre_warps)
        elif pre_style == "unroll" and (nc % 8) == 0:
            key_p = ("preg",) + common + (nc, plane, pre_warps, pqptr & 15, evs, evk)
            cx_p = (("N", N), ("BLOCK_D", block_d), ("MASK_D", mask_d),
                    ("NC", nc), ("G", 8), ("EVS", evs), ("EVK", evk))
            _launch(_ss_prefix_group_tuple, key_p, (pq,), (pqptr,), (D, nc, plane),
                    cx_p, (ndb, N, B), pre_warps)
        else:
            ufp = 2 if pre_style == "dbuf" else 1
            key_p = ("pre",) + common + (nc, plane, pre_warps, pqptr & 15, ufp, evs, evk)
            cx_p = (("N", N), ("BLOCK_D", block_d), ("MASK_D", mask_d),
                    ("UF", ufp), ("EVS", evs), ("EVK", evk))
            _launch(_ss_prefix_scan_tuple, key_p, (pq,), (pqptr,), (D, nc, plane),
                    cx_p, (ndb, N, B), pre_warps)
        from_h = True
    else:
        from_h = False
    dbuf_o = bool(is16 and bc_shfl and even_chunk and uf > 1
                  and block_d == 32 and chunk <= 128)
    key_o = ("out",) + common + (chunk, accurate, uf, bc_shfl, pack_bc, is_bf16,
                                 dbuf_o, num_warps, even_chunk, from_h, al7,
                                 yptr & 15, pqptr & 15, evs, evk)
    cx_o = (("N", N), ("BLOCK_D", block_d), ("CHUNK", chunk), ("MASK_D", mask_d),
            ("EVEN_CHUNK", even_chunk), ("ACCURATE", accurate),
            ("FROM_H", from_h), ("UF", uf), ("BC_SHFL", bc_shfl),
            ("PACK_BC", pack_bc), ("IS_BF16", is_bf16), ("DBUF_O", dbuf_o),
            ("EVS", evs), ("EVK", evk))
    _launch(_ss_output_tuple, key_o,
            (u, delta, A, Bm, Cm, Dskip, z, y, pq), ptrs7 + (yptr, pqptr),
            (L, D), cx_o, grid3, num_warps)
    return y
