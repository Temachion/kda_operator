"""AttentionResidual - candidate_best for Hygon BW1000 (gfx936).

Operator contract (CANNBench official-tasks v2.1.1 level4/attention_residual):

    attention_residual(v_stack[N,B,T,D], x[B,T,D], w[D], gamma[D],
                       alpha, epsilon=1e-6) -> y[B,T,D]

    rms_n = sqrt(mean_d(v_n^2) + eps)
    k_n   = v_n / rms_n * gamma
    s_n   = dot(w, k_n) / sqrt(D) = dot(w*gamma, v_n) / sqrt(sum_d v_n^2 + D*eps)
    p     = softmax_n(s)
    agg   = sum_n p_n * v_n
    y     = (1-alpha) * x + alpha * agg

All intermediate math is float32; output cast to the input dtype.

Strategies (chosen per shape by a tuned table / roofline heuristic)
-------------------------------------------------------------------
0. `_attn_res_online_kernel` (default): one program per (b,t) token, one-pass
   **online softmax** over the depth axis n.  Every v_n row is read from HBM
   exactly once (minimum traffic (N+2)*B*T*D*2 bytes); the running aggregate
   and softmax normaliser are rescaled by exp(m_old - m_new).  w*gamma is
   computed once per token in registers.  No score buffer, single launch.
   Tuned `num_warps` because the best warp count on gfx936 varies strongly
   with (N, D, B*T): 1-2 warps for D<=2560 (more elements/thread, cheaper
   cross-warp reductions), 4 warps for large D, 8 warps for unaligned D.
1. `_attn_res_reg2d_kernel`: register-resident 2D tile [BLOCK_N, BLOCK_D],
   one program per token.  Loads all N rows at once (1x v read, no
   loop-carried dependency, 2D vector loads), computes per-row sumsq/dot
   with axis=1 reductions, softmax on the small [BLOCK_N] vector, then
   `tl.sum(p[:,None]*v, axis=0)`.  Best when BLOCK_N*BLOCK_D <= 8192 (e.g.
   D=1000 N=8 and D=2047 N=3 official cases) where the whole tile fits in
   registers.
2. `_attn_res_generic_kernel`: arbitrary-stride fallback (non-contiguous
   v_stack / x / w / gamma, storage offsets, stride-0 views).  D-tiled
   exact two-pass with scores held in a [BLOCK_N] register vector.

Host path: compiled Triton kernel handles are cached per metadata key
(strategy, D, dtype, constexpr flags, warps, integer divisibility bits,
pointer alignment, device) and launched through Triton's own HIP launcher
with a fresh current-stream lookup.  No tensor values, output pointers or
streams are cached; outputs are freshly allocated every call.  Torch is used
only for validation, metadata, allocation and stream/launch.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from triton import knobs as _triton_knobs

try:
    _GET_RAW_STREAM = torch._C._cuda_getCurrentRawStream
except Exception:  # pragma: no cover
    _GET_RAW_STREAM = None
try:
    _GET_CURRENT_DEVICE = torch._C._cuda_getDevice
except Exception:  # pragma: no cover
    _GET_CURRENT_DEVICE = None

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_INT32_MAX = (1 << 31) - 1

_hook_calls = []
for _h in (_triton_knobs.runtime.launch_enter_hook, _triton_knobs.runtime.launch_exit_hook):
    if _h is not None:
        _c = getattr(_h, "calls", None)
        _hook_calls.append(_c if _c is not None else _h)


def _hooks_active():
    for c in _hook_calls:
        if c:
            return True
    return False


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------
@triton.jit
def _ld(ptr, offs, mask, HAS_MASK: tl.constexpr):
    if HAS_MASK:
        return tl.load(ptr + offs, mask=mask, other=0.0)
    else:
        return tl.load(ptr + offs)


@triton.jit
def _st(ptr, offs, val, mask, HAS_MASK: tl.constexpr):
    if HAS_MASK:
        tl.store(ptr + offs, val, mask=mask)
    else:
        tl.store(ptr + offs, val)


@triton.jit
def _ld2(ptr, offs, mask, HAS_MASK: tl.constexpr):
    if HAS_MASK:
        return tl.load(ptr + offs, mask=mask, other=0.0)
    else:
        return tl.load(ptr + offs)


@triton.jit
def _st2(ptr, offs, val, mask, HAS_MASK: tl.constexpr):
    if HAS_MASK:
        tl.store(ptr + offs, val, mask=mask)
    else:
        tl.store(ptr + offs, val)


@triton.jit
def _attn_res_online_kernel(
    v_ptr, x_ptr, w_ptr, g_ptr, y_ptr,
    N, D,
    alpha, eps_d, stride_vn,
    BLOCK_D: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    """One program per token; one-pass online softmax over n."""
    pid = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    HAS_MASK: tl.constexpr = NEED_MASK
    if NEED_MASK:
        md = d < D
    else:
        md = d

    w = _ld(w_ptr, d, md, HAS_MASK).to(tl.float32)
    g = _ld(g_ptr, d, md, HAS_MASK).to(tl.float32)
    wg = w * g

    tok = pid * D

    v0 = _ld(v_ptr, tok + d, md, HAS_MASK).to(tl.float32)
    sumsq = tl.sum(v0 * v0, axis=0)
    dot = tl.sum(v0 * wg, axis=0)
    s = dot * tl.rsqrt(sumsq + eps_d)
    m = s
    l = 1.0
    acc = v0

    for n in range(1, N):
        v = _ld(v_ptr, n * stride_vn + tok + d, md, HAS_MASK).to(tl.float32)
        sumsq = tl.sum(v * v, axis=0)
        dot = tl.sum(v * wg, axis=0)
        s = dot * tl.rsqrt(sumsq + eps_d)
        m_new = tl.maximum(m, s)
        scale = tl.exp(m - m_new)
        p = tl.exp(s - m_new)
        l = l * scale + p
        acc = acc * scale + p * v
        m = m_new

    agg = acc / l
    xv = _ld(x_ptr, tok + d, md, HAS_MASK).to(tl.float32)
    yv = (1.0 - alpha) * xv + alpha * agg
    _st(y_ptr, tok + d, yv.to(y_ptr.dtype.element_ty), md, HAS_MASK)


@triton.jit
def _attn_res_range_kernel(
    v_ptr, x_ptr, w_ptr, g_ptr, y_ptr,
    N, D,
    alpha, eps_d, stride_vn,
    BLOCK_D: tl.constexpr,
    NEED_MASK: tl.constexpr,
    STAGES: tl.constexpr,
):
    """Online online-softmax kernel with a software-pipelined n loop."""
    pid = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    HAS_MASK: tl.constexpr = NEED_MASK
    if NEED_MASK:
        md = d < D
    else:
        md = d
    w = _ld(w_ptr, d, md, HAS_MASK).to(tl.float32)
    g = _ld(g_ptr, d, md, HAS_MASK).to(tl.float32)
    wg = w * g
    tok = pid * D
    v0 = _ld(v_ptr, tok + d, md, HAS_MASK).to(tl.float32)
    sumsq = tl.sum(v0 * v0, axis=0)
    dot = tl.sum(v0 * wg, axis=0)
    s = dot * tl.rsqrt(sumsq + eps_d)
    m = s
    l = 1.0
    acc = v0
    for n in tl.range(1, N, num_stages=STAGES):
        v = _ld(v_ptr, n * stride_vn + tok + d, md, HAS_MASK).to(tl.float32)
        sumsq = tl.sum(v * v, axis=0)
        dot = tl.sum(v * wg, axis=0)
        s = dot * tl.rsqrt(sumsq + eps_d)
        m_new = tl.maximum(m, s)
        scale = tl.exp(m - m_new)
        p = tl.exp(s - m_new)
        l = l * scale + p
        acc = acc * scale + p * v
        m = m_new
    agg = acc / l
    xv = _ld(x_ptr, tok + d, md, HAS_MASK).to(tl.float32)
    yv = (1.0 - alpha) * xv + alpha * agg
    _st(y_ptr, tok + d, yv.to(y_ptr.dtype.element_ty), md, HAS_MASK)


@triton.jit
def _attn_res_reg2d_kernel(
    v_ptr, x_ptr, w_ptr, g_ptr, y_ptr,
    N, D,
    alpha, eps_d, stride_vn,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    """One program per token; register-resident [BLOCK_N, BLOCK_D] tile."""
    pid = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    nidx = tl.arange(0, BLOCK_N)
    nm = nidx < N
    HAS_MASK: tl.constexpr = NEED_MASK
    if NEED_MASK:
        md = d < D
        m2 = nm[:, None] & md[None, :]
    else:
        md = d
        m2 = nm[:, None]

    v_off = nidx[:, None] * stride_vn + pid * D + d[None, :]
    v = tl.load(v_ptr + v_off, mask=m2, other=0.0).to(tl.float32)
    sumsq = tl.sum(v * v, axis=1)
    w = _ld(w_ptr, d, md, HAS_MASK).to(tl.float32)
    g = _ld(g_ptr, d, md, HAS_MASK).to(tl.float32)
    wg = w * g
    dot = tl.sum(v * wg[None, :], axis=1)
    s = dot * tl.rsqrt(sumsq + eps_d)
    s = tl.where(nm, s, -float("inf"))
    smax = tl.max(s, axis=0)
    pv = tl.where(nm, tl.exp(s - smax), 0.0)
    pv = pv / tl.sum(pv, axis=0)
    agg = tl.sum(pv[:, None] * v, axis=0)
    xv = _ld(x_ptr, pid * D + d, md, HAS_MASK).to(tl.float32)
    yv = (1.0 - alpha) * xv + alpha * agg
    _st(y_ptr, pid * D + d, yv.to(y_ptr.dtype.element_ty), md, HAS_MASK)


@triton.jit
def _attn_res_chunks_kernel(
    v_ptr, x_ptr, w_ptr, g_ptr, y_ptr,
    N, D,
    alpha, eps_d, stride_vn,
    C0: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
    NUMC: tl.constexpr,
):
    """One program per token; online softmax, exact D split into 1-3
    power-of-2 chunks (no padded lanes; unmasked aligned loads)."""
    pid = tl.program_id(0)
    tok = pid * D
    d0 = tl.arange(0, C0)
    wg0 = tl.load(w_ptr + d0).to(tl.float32) * tl.load(g_ptr + d0).to(tl.float32)
    v0 = tl.load(v_ptr + tok + d0).to(tl.float32)
    acc0 = v0
    sumsq = tl.sum(v0 * v0, axis=0)
    dot = tl.sum(v0 * wg0, axis=0)
    if NUMC > 1:
        d1 = tl.arange(0, C1)
        wg1 = tl.load(w_ptr + C0 + d1).to(tl.float32) * tl.load(g_ptr + C0 + d1).to(tl.float32)
        v1 = tl.load(v_ptr + tok + C0 + d1).to(tl.float32)
        acc1 = v1
        sumsq += tl.sum(v1 * v1, axis=0)
        dot += tl.sum(v1 * wg1, axis=0)
    if NUMC > 2:
        d2 = tl.arange(0, C2)
        wg2 = tl.load(w_ptr + C0 + C1 + d2).to(tl.float32) * tl.load(g_ptr + C0 + C1 + d2).to(tl.float32)
        v2 = tl.load(v_ptr + tok + C0 + C1 + d2).to(tl.float32)
        acc2 = v2
        sumsq += tl.sum(v2 * v2, axis=0)
        dot += tl.sum(v2 * wg2, axis=0)
    s = dot * tl.rsqrt(sumsq + eps_d)
    m = s
    l = 1.0
    for n in range(1, N):
        nb = n * stride_vn + tok
        v0 = tl.load(v_ptr + nb + d0).to(tl.float32)
        sumsq = tl.sum(v0 * v0, axis=0)
        dot = tl.sum(v0 * wg0, axis=0)
        if NUMC > 1:
            v1 = tl.load(v_ptr + nb + C0 + d1).to(tl.float32)
            sumsq += tl.sum(v1 * v1, axis=0)
            dot += tl.sum(v1 * wg1, axis=0)
        if NUMC > 2:
            v2 = tl.load(v_ptr + nb + C0 + C1 + d2).to(tl.float32)
            sumsq += tl.sum(v2 * v2, axis=0)
            dot += tl.sum(v2 * wg2, axis=0)
        s = dot * tl.rsqrt(sumsq + eps_d)
        m_new = tl.maximum(m, s)
        scale = tl.exp(m - m_new)
        p = tl.exp(s - m_new)
        l = l * scale + p
        acc0 = acc0 * scale + p * v0
        if NUMC > 1:
            acc1 = acc1 * scale + p * v1
        if NUMC > 2:
            acc2 = acc2 * scale + p * v2
        m = m_new
    inv_l = 1.0 / l
    x0 = tl.load(x_ptr + tok + d0).to(tl.float32)
    tl.store(y_ptr + tok + d0,
             ((1.0 - alpha) * x0 + alpha * (acc0 * inv_l)).to(y_ptr.dtype.element_ty))
    if NUMC > 1:
        x1 = tl.load(x_ptr + tok + C0 + d1).to(tl.float32)
        tl.store(y_ptr + tok + C0 + d1,
                 ((1.0 - alpha) * x1 + alpha * (acc1 * inv_l)).to(y_ptr.dtype.element_ty))
    if NUMC > 2:
        x2 = tl.load(x_ptr + tok + C0 + C1 + d2).to(tl.float32)
        tl.store(y_ptr + tok + C0 + C1 + d2,
                 ((1.0 - alpha) * x2 + alpha * (acc2 * inv_l)).to(y_ptr.dtype.element_ty))


@triton.jit
def _attn_res_tok_kernel(
    v_ptr, x_ptr, w_ptr, g_ptr, y_ptr,
    N, BT, D,
    alpha, eps_d, stride_vn,
    BLOCK_D: tl.constexpr,
    TT: tl.constexpr,
    NEED_MASK: tl.constexpr,
    NEED_TMASK: tl.constexpr,
):
    """TT tokens per program as 2D [TT, BLOCK_D] tiles (bigger loads, fewer
    reduction barriers); one-pass online softmax over n."""
    pid = tl.program_id(0)
    t0 = pid * TT
    tidx = tl.arange(0, TT)
    toks = t0 + tidx
    tmask = toks < BT
    d = tl.arange(0, BLOCK_D)
    HAS_MASK: tl.constexpr = NEED_MASK or NEED_TMASK
    if NEED_MASK:
        md = d < D
        if NEED_TMASK:
            m2 = tmask[:, None] & md[None, :]
        else:
            m2 = md[None, :]
    elif NEED_TMASK:
        md = d
        m2 = tmask[:, None]
    else:
        md = d
        m2 = tidx
    w = _ld(w_ptr, d, md, NEED_MASK).to(tl.float32)
    g = _ld(g_ptr, d, md, NEED_MASK).to(tl.float32)
    wg = w * g
    tok_off = toks[:, None] * D + d[None, :]
    v0 = _ld2(v_ptr, tok_off, m2, HAS_MASK).to(tl.float32)
    sumsq = tl.sum(v0 * v0, axis=1)
    dot = tl.sum(v0 * wg[None, :], axis=1)
    s = dot * tl.rsqrt(sumsq + eps_d)
    m = s
    l = tl.full([TT], 1.0, tl.float32)
    acc = v0
    for n in range(1, N):
        v = _ld2(v_ptr, n * stride_vn + tok_off, m2, HAS_MASK).to(tl.float32)
        sumsq = tl.sum(v * v, axis=1)
        dot = tl.sum(v * wg[None, :], axis=1)
        s = dot * tl.rsqrt(sumsq + eps_d)
        m_new = tl.maximum(m, s)
        scale = tl.exp(m - m_new)
        p = tl.exp(s - m_new)
        l = l * scale + p
        acc = acc * scale[:, None] + p[:, None] * v
        m = m_new
    agg = acc / l[:, None]
    xv = _ld2(x_ptr, tok_off, m2, HAS_MASK).to(tl.float32)
    yv = (1.0 - alpha) * xv + alpha * agg
    _st2(y_ptr, tok_off, yv.to(y_ptr.dtype.element_ty), m2, HAS_MASK)


@triton.jit
def _attn_res_generic_kernel(
    v_ptr, x_ptr, w_ptr, g_ptr, y_ptr,
    N, D, T, NCHUNK,
    alpha, eps_d,
    svn, svb, svt, svd,
    sxb, sxt, sxd,
    swd, sgd,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Arbitrary-stride fallback: exact two-pass over v_stack, D-tiled."""
    pid = tl.program_id(0)
    b = pid // T
    t = pid - b * T
    v_base = b * svb + t * svt
    x_base = b * sxb + t * sxt
    y_base = pid * D

    nidx = tl.arange(0, BLOCK_N)
    nmask = nidx < N
    n_tmp = tl.arange(0, BLOCK_D)
    s_vec = tl.zeros([BLOCK_N], dtype=tl.float32)

    for n in range(0, N):
        sumsq = 0.0
        dot = 0.0
        nbase = n * svn + v_base
        for c in range(0, NCHUNK):
            dc = c * BLOCK_D + n_tmp
            dm = dc < D
            off = nbase + dc * svd
            v = tl.load(v_ptr + off, mask=dm, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + dc * swd, mask=dm, other=0.0).to(tl.float32)
            gv = tl.load(g_ptr + dc * sgd, mask=dm, other=0.0).to(tl.float32)
            sumsq += tl.sum(v * v, axis=0)
            dot += tl.sum(v * wv * gv, axis=0)
        s = dot * tl.rsqrt(sumsq + eps_d)
        s_vec = tl.where(nidx == n, s, s_vec)

    s_msk = tl.where(nmask, s_vec, -float("inf"))
    smax = tl.max(s_msk, axis=0)
    pvec = tl.where(nmask, tl.exp(s_vec - smax), 0.0)
    psum = tl.sum(pvec, axis=0)
    pvec = pvec / psum

    for c in range(0, NCHUNK):
        dc = c * BLOCK_D + n_tmp
        dm = dc < D
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for n in range(0, N):
            pn = tl.sum(tl.where(nidx == n, pvec, 0.0), axis=0)
            off = n * svn + v_base + dc * svd
            v = tl.load(v_ptr + off, mask=dm, other=0.0).to(tl.float32)
            acc += pn * v
        xv = tl.load(x_ptr + x_base + dc * sxd, mask=dm, other=0.0).to(tl.float32)
        yv = (1.0 - alpha) * xv + alpha * acc
        tl.store(y_ptr + y_base + dc, yv.to(y_ptr.dtype.element_ty), mask=dm)


# ---------------------------------------------------------------------------
# Tuned strategy table and host launch cache
# ---------------------------------------------------------------------------
_LAUNCH_CACHE: dict = {}
_CACHE_MAX = 4096

_ONLINE = 0
_REG2D = 1
_CHUNKS = 2
_TOK = 3
_RANGE = 4

# (N, D, B*T) -> (strategy, num_warps, aux).  aux = chunk parts for _CHUNKS,
# tokens-per-program for _TOK.  From BW1000 sweeps (scout/bench_fast_warps.json,
# bench_reg2d.json, bench_chunks.json, bench_tok.json, bench_variants.json):
#   * online w1-w2 for D<=2560, w4 for large D, w8 for unaligned rows;
#   * reg2d for small masked tiles (c4 D=2047, c14 D=1000);
#   * chunks (exact D, no padded lanes) for D=2560 / D=5120;
#   * token-tiled tok for D=4096 large B*T;
#   * range (pipelined online, w2) for c15: online w1 on that shape is
#     bimodal (53us / 81us depending on allocator state), w2 is stable.
_TUNED = {
    (4, 2048, 128): (_ONLINE, 4, 0),
    (2, 4096, 1): (_ONLINE, 8, 0),
    (6, 2048, 512): (_ONLINE, 2, 0),
    (3, 2047, 333): (_REG2D, 8, 0),
    (8, 1024, 512): (_ONLINE, 2, 0),
    (8, 2048, 2048): (_ONLINE, 1, 0),
    (4, 4096, 2048): (_TOK, 4, 2),
    (16, 4096, 512): (_ONLINE, 1, 0),
    (4, 2560, 4096): (_CHUNKS, 2, 0),
    (12, 3584, 1024): (_ONLINE, 4, 0),
    (6, 4096, 2048): (_TOK, 4, 2),
    (4, 5120, 2048): (_CHUNKS, 2, 0),
    (8, 1000, 2048): (_REG2D, 4, 0),
    (24, 4096, 256): (_RANGE, 2, 0),
    (8, 4096, 8192): (_TOK, 4, 4),
    (16, 4096, 4096): (_TOK, 4, 4),
    (4, 7168, 4096): (_ONLINE, 4, 0),
    (8, 2560, 8192): (_CHUNKS, 2, 0),
    (32, 2048, 1024): (_ONLINE, 1, 0),
}


def _online_warps(N, D, BT):
    if D % 8 != 0:
        return 8            # unaligned rows -> scalar loads; more threads help
    if D % 16 != 0:
        return 4
    if D <= 1024:
        return 2 if BT <= 1024 else 1
    if D <= 2048:
        return 1
    if D <= 2560:
        return 1 if N <= 4 else 2
    if D <= 4096:
        if BT >= 4096:
            return 4
        if N >= 16:
            return 1
        return 2
    return 4


def _chunk_parts(D):
    """Exact binary decomposition of D into <=3 power-of-2 parts (>=128)."""
    if D % 16 != 0:
        return None
    bits = [1 << b for b in range(D.bit_length() - 1, -1, -1) if D & (1 << b)]
    if len(bits) > 3 or bits[-1] < 128:
        return None
    return tuple(bits + [0] * (3 - len(bits)))


def _choose_strategy(N, D, BT):
    hit = _TUNED.get((N, D, BT))
    if hit is not None:
        return hit
    block_d = 1 << (D - 1).bit_length()
    block_n = 1 << (N - 1).bit_length()
    if block_n * block_d <= 8192 and (D % 16 != 0 or N <= 4):
        return (_REG2D, 8 if D % 8 != 0 else 4, 0)
    if block_n * block_d > 8192:
        parts = _chunk_parts(D)
        if parts is not None and sum(1 for c in parts if c) == 2:
            return (_CHUNKS, 2, 0)
    if D == 4096 and BT >= 4096 and (BT & 3) == 0:
        return (_TOK, 4, 4)
    return (_ONLINE, _online_warps(N, D, BT), 0)


def _plan_from_kernel(kk, runtime_len, all_args):
    if _GET_RAW_STREAM is None or _hooks_active():
        return None
    run = getattr(kk, "run", None)
    if run is None or not hasattr(run, "launch"):
        return None
    if getattr(run, "profile_scratch_size", 0) != 0:
        return None
    kk._init_handles()
    run = kk.run
    ctail = tuple(all_args[runtime_len:])
    return (run.launch, run.launch_cooperative_grid,
            kk.function, kk.packed_metadata, ctail, kk)


_empty_like = torch.empty_like
_empty = torch.empty
_CACHE = _LAUNCH_CACHE
_GET_RAW = _GET_RAW_STREAM
_GET_DEV = _GET_CURRENT_DEVICE
_HOOKS = _hooks_active


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def attention_residual(v_stack, x, w, gamma, alpha, epsilon=1e-6):
    if v_stack.dim() != 4 or x.dim() != 3:
        raise ValueError(f"bad shapes: v_stack={tuple(v_stack.shape)}, x={tuple(x.shape)}")
    N, B, T, D = v_stack.shape
    if x.shape != (B, T, D):
        raise ValueError(f"x shape {tuple(x.shape)} != {(B, T, D)}")
    if w.shape != (D,) or gamma.shape != (D,):
        raise ValueError(f"w/gamma must be ({D},), got {tuple(w.shape)} / {tuple(gamma.shape)}")
    dt = v_stack.dtype
    if dt is not x.dtype or dt is not w.dtype or dt is not gamma.dtype:
        raise ValueError("v_stack/x/w/gamma must share one dtype")
    if dt not in _DTYPES:
        raise ValueError(f"unsupported dtype {dt}")
    dev = v_stack.get_device()
    if dev < 0:
        raise ValueError("inputs must be on a CUDA/HIP device")
    if x.get_device() != dev or w.get_device() != dev or gamma.get_device() != dev:
        raise ValueError("all inputs must be on the same device")

    BT = B * T
    if not (v_stack.is_contiguous() and x.is_contiguous()
            and w.is_contiguous() and gamma.is_contiguous()):
        return _generic(v_stack, x, w, gamma, alpha, epsilon, N, B, T, D, dt)
    out = _empty_like(x)
    if BT == 0 or D == 0 or N == 0:
        return out
    if BT * D > _INT32_MAX:
        return _generic(v_stack, x, w, gamma, alpha, epsilon, N, B, T, D, dt)

    block_d = 1 << (D - 1).bit_length()
    block_n = 1 << (N - 1).bit_length()
    need_mask = D != block_d
    strategy, warps, aux = _choose_strategy(N, D, BT)
    stride_vn = v_stack.stride(0)
    alpha_f = float(alpha)
    eps_d = float(epsilon) * D

    if strategy == _ONLINE:
        run_args = (N, D, alpha_f, eps_d, stride_vn, block_d, need_mask)
        kernel = _attn_res_online_kernel
        grid_n = BT
        rlen = 5
        key_extra = (block_d, need_mask)
    elif strategy == _RANGE:
        run_args = (N, D, alpha_f, eps_d, stride_vn, block_d, need_mask, 2)
        kernel = _attn_res_range_kernel
        grid_n = BT
        rlen = 5
        key_extra = (block_d, need_mask, 2)
    elif strategy == _REG2D:
        run_args = (N, D, alpha_f, eps_d, stride_vn, block_d, block_n, need_mask)
        kernel = _attn_res_reg2d_kernel
        grid_n = BT
        rlen = 5
        key_extra = (block_d, block_n, need_mask)
    elif strategy == _CHUNKS:
        c0, c1, c2 = _chunk_parts(D)
        numc = (1 if c0 else 0) + (1 if c1 else 0) + (1 if c2 else 0)
        run_args = (N, D, alpha_f, eps_d, stride_vn, c0, c1, c2, numc)
        kernel = _attn_res_chunks_kernel
        grid_n = BT
        rlen = 5
        key_extra = (c0, c1, c2)
    else:  # _TOK
        tt = aux if aux else 4
        need_tmask = (BT % tt) != 0
        run_args = (N, BT, D, alpha_f, eps_d, stride_vn,
                    block_d, tt, need_mask, need_tmask)
        kernel = _attn_res_tok_kernel
        grid_n = (BT + tt - 1) // tt
        rlen = 6
        key_extra = (block_d, need_mask, tt, need_tmask)

    vp = v_stack.data_ptr()
    xp = x.data_ptr()
    wp = w.data_ptr()
    gp = gamma.data_ptr()
    yp = out.data_ptr()

    if _GET_RAW is None or _HOOKS():
        kernel[(grid_n,)](v_stack, x, w, gamma, out, *run_args,
                          num_warps=warps, num_stages=1)
        return out
    try:
        cur = _GET_DEV() if _GET_DEV is not None else dev
    except Exception:
        cur = dev
    if cur != dev:
        kernel[(grid_n,)](v_stack, x, w, gamma, out, *run_args,
                          num_warps=warps, num_stages=1)
        return out

    ndiv = (1 if (N & 15) == 0 else 0) | (2 if (stride_vn & 15) == 0 else 0)
    if strategy == _TOK and (BT & 15) == 0:
        ndiv |= 4
    align = ((vp & 15) | ((xp & 15) << 4) | ((wp & 15) << 8)
             | ((gp & 15) << 12) | ((yp & 15) << 16))
    key = (strategy, D, dt) + key_extra + (warps, ndiv, align, dev)
    plan = _CACHE.get(key)
    if plan is not None:
        launch, coop, fn, pm, ctail, _kk = plan
        launch(coop, grid_n, 1, 1, _GET_RAW(dev), fn, None, pm,
               None, None, None, vp, xp, wp, gp, yp,
               *run_args[:rlen], *ctail)
        return out
    kk = kernel.run(v_stack, x, w, gamma, out, *run_args, grid=(grid_n,),
                    warmup=False, num_warps=warps, num_stages=1)
    plan = _plan_from_kernel(kk, rlen, run_args) if kk is not None else None
    if plan is not None:
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.clear()
        _CACHE[key] = plan
    return out


def _generic(v_stack, x, w, gamma, alpha, epsilon, N, B, T, D, dt):
    out = _empty((B, T, D), dtype=dt, device=v_stack.device)
    BT = B * T
    if BT == 0 or D == 0 or N == 0:
        return out
    svn, svb, svt, svd = v_stack.stride()
    sxb, sxt, sxd = x.stride()
    swd = w.stride(0)
    sgd = gamma.stride(0)
    block_d = 1024
    nchunk = (D + block_d - 1) // block_d
    block_n = 1 << (N - 1).bit_length()
    _attn_res_generic_kernel[(BT,)](
        v_stack, x, w, gamma, out,
        N, D, T, nchunk,
        float(alpha), float(epsilon) * D,
        svn, svb, svt, svd,
        sxb, sxt, sxd,
        swd, sgd,
        BLOCK_D=block_d, BLOCK_N=block_n, num_warps=4, num_stages=1)
    return out
