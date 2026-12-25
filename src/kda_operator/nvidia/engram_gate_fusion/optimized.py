#!/usr/bin/env python3
"""Strict-Triton EngramGateFusion (RTX 5090, sm_120) -- hybrid candidate.

Starts from R2 tuner candidate_best.py (sha b83a93eb) and adds the mega-author
single-kernel fused streaming mode as a THIRD mode:
  * fused-row single kernel (R2):   D<=1024, R<=1024, R*D<=900k, K<=4 or
                                    K<=8 & R<=64;
  * mega fused streaming (new):     otherwise if R*D <= 4_000_000 and D<=2048
                                    (c5, c15, c17, S03, S13 in the harness);
  * 2-kernel residue streaming (R2): remaining large shapes (c6/c7/c8).
R2's fused-row and K1/K2 stream paths, plans, allocation (carve for stream,
2 fresh allocations for fused), raw launcher and standard-launch fallback are
preserved unchanged.  Mega has its own raw entry and its own standard-launch
fallback (`_mega_kernel[grid](...)` with fresh outputs, fresh state_out and the
caller's current inputs/tensors).

Host: raw Triton 3.8/CUDA launcher (`CompiledKernel.run.launch`), plan cache
keyed by geometry/dtype/eps/alignment; `torch._C._cuda_getCurrentRawStream(0)`
is the only stream bridge; allocations are `torch.empty`/`empty_like`/
`new_empty`/`as_strided` only.  Strict-Triton: all device math, loads, stores
and casts are inside @triton.jit kernels (generated mega source is registered
in linecache for audit); no torch device compute/copies, no input mutation, no
result caching.
"""
import linecache
import math

import torch
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Tunables (module-level; dev sweep scripts may override before first call).
# ---------------------------------------------------------------------------
_K1_WARPS = 4
_K1_WARPS_LARGE = 1
_K1_LARGE_R = 1024
_K1_CAP = 1024
_STREAM_BD_SMALL = 256
_STREAM_BD_BIG = 256
_STREAM_BIG_ELEMS = 4_000_000
_STREAM_WARPS = 4
_STREAM_SEG_MAX = 16
_STREAM_UNROLL = 4
_FUSED_BD_CAP = 1024
_FUSED_MAX_R = 1024
_FUSED_MAX_RD = 900_000
_FUSED_MAX_K = 4
_FUSED_MAX_K_SMALL = 8
_FUSED_SMALL_R = 64
_FUSED_WARPS = {1024: 8, 512: 8, 256: 4, 128: 2, 64: 1}
# Optional exact per-geometry overrides (B,L,HC,D,K,DIL) -> dict(...)
_CFG = {}
_MODE = {}
_DEBUG = False
_DBG = {}
_CARVE = True
_MEGA_MAX_RD = 4_000_000
_MEGA_MAX_D = 2048


# ---------------------------------------------------------------------------
# K1: dual-RMSNorm gate reduction
# ---------------------------------------------------------------------------
@triton.jit
def _gate_rms_kernel(
    keys_ptr, hidden_ptr, value_ptr, w1_ptr, w2_ptr, scratch_ptr,
    R, D, HC, n_blocks, eps, inv_D, inv_sqrt_D,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    hc = row % HC
    bl = row // HC
    row64 = row.to(tl.int64)
    bl64 = bl.to(tl.int64)
    hc64 = hc.to(tl.int64)

    k_base = keys_ptr + row64 * D
    h_base = hidden_ptr + row64 * D
    v_base = value_ptr + bl64 * D
    w1_base = w1_ptr + hc64 * D
    w2_base = w2_ptr + hc64 * D

    acc_k2 = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc_q2 = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc_kq = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc_v2 = tl.zeros([BLOCK_D], dtype=tl.float32)

    for i in range(0, n_blocks):
        offs = i * BLOCK_D + tl.arange(0, BLOCK_D)
        m = offs < D
        k = tl.load(k_base + offs, mask=m, other=0.0).to(tl.float32)
        acc_k2 += k * k
        h = tl.load(h_base + offs, mask=m, other=0.0).to(tl.float32)
        acc_q2 += h * h
        w1 = tl.load(w1_base + offs, mask=m, other=0.0).to(tl.float32)
        w2 = tl.load(w2_base + offs, mask=m, other=0.0).to(tl.float32)
        acc_kq += k * h * w1 * w2
        v = tl.load(v_base + offs, mask=m, other=0.0).to(tl.float32)
        acc_v2 += v * v

    mean_k2 = tl.sum(acc_k2, axis=0) * inv_D
    mean_q2 = tl.sum(acc_q2, axis=0) * inv_D
    mean_v2 = tl.sum(acc_v2, axis=0) * inv_D
    s_kq = tl.sum(acc_kq, axis=0)

    rms_k = tl.sqrt(mean_k2 + eps)
    rms_q = tl.sqrt(mean_q2 + eps)
    raw = s_kq * inv_sqrt_D / (rms_k * rms_q)

    sgn = tl.where(raw > 0.0, 1.0, tl.where(raw < 0.0, -1.0, 0.0))
    safe = tl.maximum(tl.abs(raw), 1e-6)
    gate = tl.sigmoid(tl.sqrt(safe) * sgn)
    inv_rms = 1.0 / tl.sqrt(gate * gate * mean_v2 + eps)

    tl.store(scratch_ptr + row64, gate)
    tl.store(scratch_ptr + row64 + R, inv_rms)


# ---------------------------------------------------------------------------
# K2 streaming kernel (generated source per K / DIL / HAS_STATE / BD / UNROLL)
# ---------------------------------------------------------------------------
_STREAM_SRC = {}


def _gen_stream_src(K, DIL, HAS_STATE, BD, UNROLL):
    K = int(K)
    DIL = int(DIL)
    BD = int(BD)
    UNROLL = int(UNROLL)
    S = (K - 1) * DIL
    L = []
    A = L.append
    A("@triton.jit")
    A("def _stream_kernel(value_ptr, cnw_ptr, conv_w_ptr, state_ptr, scratch_ptr,")
    A("                  output_ptr, state_out_ptr,")
    A("                  B, L, HC, D, R, SEG_MAX):")
    A("    pid_db = tl.program_id(0)")
    A("    pid_l = tl.program_id(1)")
    A("    pid_bh = tl.program_id(2)")
    A(f"    r = pid_l % {DIL}")
    A(f"    lseg = pid_l // {DIL}")
    A("    b = pid_bh // HC")
    A("    hc = pid_bh % HC")
    A(f"    d0 = pid_db * {BD}")
    A(f"    cols = d0 + tl.arange(0, {BD})")
    A("    cm = cols < D")
    A("    b64 = b.to(tl.int64)")
    A("    hc64 = hc.to(tl.int64)")
    A("    C = HC * D")
    A("    hstride = HC * D")
    A("    v_base = value_ptr + b64 * (L * D) + cols")
    A("    scr_base = scratch_ptr + b64 * (L * HC) + hc")
    A("    st_col = state_ptr + (b64 * C + hc64 * D) * %d + cols * %d" % (S, S))
    A("    sout_col = state_out_ptr + (b64 * C + hc64 * D) * %d + cols * %d" % (S, S))
    A("    out_base = output_ptr + (b64 * (L * HC) + hc64) * D + cols")
    A("    cnw = tl.load(cnw_ptr + hc64 * D + cols, mask=cm, other=0.0).to(tl.float32)")
    A("    cw_base = conv_w_ptr + (hc64 * D + cols) * %d" % K)
    for i in range(K):
        A("    w%d = tl.load(cw_base + %d, mask=cm, other=0.0).to(tl.float32)" % (i, i))
    A("    j0 = lseg * SEG_MAX")
    A(f"    l_start = r + j0 * {DIL}")
    # Prime rolling history h1..h{K-1}: h_b = x at row l_start - b*DIL.
    for b in range(1, K):
        A("    rb%d = l_start - %d" % (b, b * DIL))
        A("    rbk%d = (rb%d >= 0) & (rb%d < L)" % (b, b, b))
        A("    vb%d = tl.load(v_base + rb%d * D, mask=cm & rbk%d, other=0.0).to(tl.float32)" % (b, b, b))
        A("    gb%d = tl.load(scr_base + rb%d * HC, mask=rbk%d, other=0.0)" % (b, b, b))
        A("    ib%d = tl.load(scr_base + R + rb%d * HC, mask=rbk%d, other=0.0)" % (b, b, b))
        if HAS_STATE:
            A("    sb%d = tl.load(st_col + (%d + rb%d), mask=cm & (rb%d < 0), other=0.0).to(tl.float32)" % (b, S, b, b))
    for b in range(1, K):
        A("    hb%d = (gb%d * vb%d) * ib%d * cnw" % (b, b, b, b))
        if HAS_STATE:
            A("    h%d = hb%d + sb%d" % (b, b, b))
        else:
            A("    h%d = hb%d" % (b, b))
    A(f"    n_r = (L - r + {DIL - 1}) // {DIL}")
    A("    n_steps = tl.minimum(SEG_MAX, n_r - j0)")
    A("    n_steps = tl.maximum(0, n_steps)")
    A("    n_groups = (n_steps + %d) // %d" % (UNROLL - 1, UNROLL))
    A("    for grp in range(0, n_groups):")
    for u in range(UNROLL):
        A(f"        j{u} = grp * {UNROLL} + {u}")
        A(f"        l{u} = l_start + j{u} * {DIL}")
        A(f"        lv{u} = (l{u} < L) & (j{u} < n_steps)")
        A(f"        v{u} = tl.load(v_base + l{u} * D, mask=cm & lv{u}, other=0.0).to(tl.float32)")
        A(f"        g{u} = tl.load(scr_base + l{u} * HC, mask=lv{u}, other=0.0)")
        A(f"        iv{u} = tl.load(scr_base + R + l{u} * HC, mask=lv{u}, other=0.0)")
    for u in range(UNROLL):
        A(f"        vg{u} = g{u} * v{u}")
        A(f"        x{u} = vg{u} * iv{u} * cnw")
    for u in range(UNROLL):
        terms = ["w%d * x%d" % (K - 1, u)]
        for b in range(1, K):
            terms.append("w%d * h%d" % (K - 1 - b, b))
        A(f"        y{u} = " + " + ".join(terms))
        A(f"        o{u} = vg{u} + y{u} * tl.sigmoid(y{u})")
        A(f"        tl.store(out_base + l{u} * hstride, o{u}.to(output_ptr.dtype.element_ty), mask=cm & lv{u})")
        for b in range(K - 1, 1, -1):
            A(f"        h{b} = h{b - 1}")
        if K > 1:
            A(f"        h1 = x{u}")
    if S > 0:
        # x-row columns for the last S rows of each residue: only the segment
        # that owns l_last (unique) writes them, avoiding redundant stores.
        A(f"    l_last = r + (n_r - 1) * {DIL}")
        A(f"    if (r < L) & (l_last >= l_start) & (l_last < l_start + SEG_MAX * {DIL}):")
        for b in range(0, K - 1):
            A(f"        rt{b} = l_last - {b * DIL}")
            A(f"        rtm{b} = (rt{b} >= 0) & (rt{b} < L)")
            A(f"        vv{b} = tl.load(v_base + rt{b} * D, mask=cm & rtm{b}, other=0.0).to(tl.float32)")
            A(f"        gg{b} = tl.load(scr_base + rt{b} * HC, mask=rtm{b}, other=0.0)")
            A(f"        ii{b} = tl.load(scr_base + R + rt{b} * HC, mask=rtm{b}, other=0.0)")
        for b in range(0, K - 1):
            A(f"        xx{b} = (gg{b} * vv{b}) * ii{b} * cnw")
            A(f"        tt{b} = rt{b} + {S} - L")
            A(f"        tl.store(sout_col + tt{b}, xx{b}.to(state_out_ptr.dtype.element_ty), mask=cm & rtm{b} & (tt{b} >= 0) & (tt{b} < {S}))")
    if S > 0:
        # oldest state columns t in [0, max(0, S-L)): state[L+t] or zeros.
        A("    if lseg == 0:")
        A(f"        nc = {S} - L")
        A("        nc = tl.maximum(0, nc)")
        for jj in range(0, K - 1):
            A(f"        t{jj} = r + {jj * DIL}")
            A(f"        mt{jj} = cm & (t{jj} < nc)")
            if HAS_STATE:
                A(f"        sv{jj} = tl.load(st_col + (L + t{jj}), mask=mt{jj}, other=0.0).to(tl.float32)")
            else:
                A(f"        sv{jj} = tl.zeros([{BD}], dtype=tl.float32)")
            A(f"        tl.store(sout_col + t{jj}, sv{jj}.to(state_out_ptr.dtype.element_ty), mask=mt{jj})")
    return "\n".join(L) + "\n"


def _get_stream_kern(K, DIL, HAS_STATE, BD, UNROLL):
    key = (K, DIL, HAS_STATE, BD, UNROLL)
    kern = _STREAM_SRC.get(key)
    if kern is not None:
        return kern
    src = _gen_stream_src(K, DIL, HAS_STATE, BD, UNROLL)
    fname = "<engram_t_stream_%d_%d_%d_%d_%d>" % (K, DIL, int(HAS_STATE), BD, UNROLL)
    linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
    ns = {"triton": triton, "tl": tl}
    exec(compile(src, fname, "exec"), ns)
    kern = ns["_stream_kernel"]
    _STREAM_SRC[key] = kern
    return kern


# ---------------------------------------------------------------------------
# 1-kernel fused-row (small shapes)
# ---------------------------------------------------------------------------
@triton.jit
def _fused_row_kernel(
    keys_ptr, hidden_ptr, value_ptr, w1_ptr, w2_ptr, cnw_ptr, cw_ptr,
    state_ptr, output_ptr, state_out_ptr,
    B, L, HC, D, S, ncopy, inv_D, inv_sqrt_D, eps,
    K: tl.constexpr, DIL: tl.constexpr, BD: tl.constexpr, HAS_STATE: tl.constexpr,
):
    row = tl.program_id(0)
    lhc = L * HC
    b = row // lhc
    rem = row - b * lhc
    l = rem // HC
    hc = rem - l * HC
    cols = tl.arange(0, BD)
    cm = cols < D
    b64 = b.to(tl.int64)
    hc64 = hc.to(tl.int64)
    C = HC * D

    w1v = tl.load(w1_ptr + hc64 * D + cols, mask=cm, other=0.0).to(tl.float32)
    w2v = tl.load(w2_ptr + hc64 * D + cols, mask=cm, other=0.0).to(tl.float32)
    cnw = tl.load(cnw_ptr + hc64 * D + cols, mask=cm, other=0.0).to(tl.float32)

    cur_row = (b64 * L + l) * HC + hc64
    k = tl.load(keys_ptr + cur_row * D + cols, mask=cm, other=0.0).to(tl.float32)
    h = tl.load(hidden_ptr + cur_row * D + cols, mask=cm, other=0.0).to(tl.float32)
    v = tl.load(value_ptr + (b64 * L + l) * D + cols, mask=cm, other=0.0).to(tl.float32)

    k2 = tl.sum(k * k, axis=0)
    q2 = tl.sum(h * h, axis=0)
    kq = tl.sum(k * h * w1v * w2v, axis=0)
    v2 = tl.sum(v * v, axis=0)
    rms_k = tl.sqrt(k2 * inv_D + eps)
    rms_q = tl.sqrt(q2 * inv_D + eps)
    raw = kq * inv_sqrt_D / (rms_k * rms_q)
    sgn = tl.where(raw > 0.0, 1.0, tl.where(raw < 0.0, -1.0, 0.0))
    safe = tl.maximum(tl.abs(raw), 1e-6)
    gate = tl.sigmoid(tl.sqrt(safe) * sgn)
    inv_rms = 1.0 / tl.sqrt(gate * gate * v2 * inv_D + eps)
    vg = gate * v
    x_cur = vg * inv_rms * cnw

    w_last = tl.load(cw_ptr + (hc64 * D + cols) * K + (K - 1), mask=cm, other=0.0).to(tl.float32)
    y = w_last * x_cur

    for kk in tl.static_range(1, K):
        p = l - kk * DIL
        if p >= 0:
            pr = (b64 * L + p) * HC + hc64
            kk_ = tl.load(keys_ptr + pr * D + cols, mask=cm, other=0.0).to(tl.float32)
            hh_ = tl.load(hidden_ptr + pr * D + cols, mask=cm, other=0.0).to(tl.float32)
            vv_ = tl.load(value_ptr + (b64 * L + p) * D + cols, mask=cm, other=0.0).to(tl.float32)
            k2_ = tl.sum(kk_ * kk_, axis=0)
            q2_ = tl.sum(hh_ * hh_, axis=0)
            kq_ = tl.sum(kk_ * hh_ * w1v * w2v, axis=0)
            v2_ = tl.sum(vv_ * vv_, axis=0)
            rk_ = tl.sqrt(k2_ * inv_D + eps)
            rq_ = tl.sqrt(q2_ * inv_D + eps)
            raw_ = kq_ * inv_sqrt_D / (rk_ * rq_)
            sg_ = tl.where(raw_ > 0.0, 1.0, tl.where(raw_ < 0.0, -1.0, 0.0))
            sf_ = tl.maximum(tl.abs(raw_), 1e-6)
            gt_ = tl.sigmoid(tl.sqrt(sf_) * sg_)
            iv_ = 1.0 / tl.sqrt(gt_ * gt_ * v2_ * inv_D + eps)
            xp = (gt_ * vv_) * iv_ * cnw
        else:
            if HAS_STATE:
                xp = tl.load(state_ptr + (b64 * C + hc64 * D + cols) * S + (S + p),
                             mask=cm, other=0.0).to(tl.float32)
            else:
                xp = tl.zeros([BD], dtype=tl.float32)
        wk = tl.load(cw_ptr + (hc64 * D + cols) * K + (K - 1 - kk), mask=cm, other=0.0).to(tl.float32)
        y += wk * xp

    out = vg + y * tl.sigmoid(y)
    tl.store(output_ptr + cur_row * D + cols, out.to(output_ptr.dtype.element_ty), mask=cm)

    if S > 0:
        t = l + S - L
        if t >= 0:
            tl.store(state_out_ptr + (b64 * C + hc64 * D + cols) * S + t,
                     x_cur.to(state_out_ptr.dtype.element_ty), mask=cm)
        if l == 0:
            for tt in range(0, ncopy):
                if HAS_STATE:
                    sv = tl.load(state_ptr + (b64 * C + hc64 * D + cols) * S + (L + tt),
                                 mask=cm, other=0.0).to(tl.float32)
                else:
                    sv = tl.zeros([BD], dtype=tl.float32)
                tl.store(state_out_ptr + (b64 * C + hc64 * D + cols) * S + tt,
                         sv.to(state_out_ptr.dtype.element_ty), mask=cm)


# ---------------------------------------------------------------------------
# MEGA: single-kernel fused streaming mode (mega-author)
#
# One program per (b, hc, residue r, L-segment); full D (BD=next_pow2(D)<=2048),
# rolling K-history, generalized segment priming.  Used only for geometries
# that would take the 2-kernel stream path with R*D <= 4_000_000 (e.g. c5,
# c15, c17, S03, S13); R2's fused-row and 2-kernel stream paths are unchanged.
# ---------------------------------------------------------------------------
_MEGA_SRC = {}
_MEGA_CFG = {}


def _gen_mega_src(K, DIL, HAS_STATE, BD, U, ORDER):
    S = (K - 1) * DIL
    out = []
    A = out.append
    A("@triton.jit")
    A("def _mega_kernel(keys_ptr, hidden_ptr, value_ptr, w1_ptr, w2_ptr, cnw_ptr, cw_ptr,")
    A("                 state_ptr, out_ptr, sout_ptr,")
    A("                 L, HC, D, eps, inv_D, inv_sqrt_D, SEG_MAX):")
    if ORDER == 0:
        A("    bh = tl.program_id(0)")
        A("    pl = tl.program_id(1)")
    else:
        A("    pl = tl.program_id(0)")
        A("    bh = tl.program_id(1)")
    A("    b = bh // HC")
    A("    hc = bh - b * HC")
    A(f"    r = pl % {DIL}")
    A(f"    lseg = pl // {DIL}")
    A(f"    cols = tl.arange(0, {BD})")
    A("    cm = cols < D")
    A("    b64 = b.to(tl.int64)")
    A("    hc64 = hc.to(tl.int64)")
    A("    CD = HC * D")
    A("    k_base = keys_ptr + (b64 * L * HC + hc64) * D")
    A("    h_base = hidden_ptr + (b64 * L * HC + hc64) * D")
    A("    v_base = value_ptr + b64 * (L * D)")
    A("    o_base = out_ptr + (b64 * L * HC + hc64) * D")
    A(f"    l_start = r + lseg * SEG_MAX * {DIL}")
    A("    n_r = (L - r + %d) // %d" % (DIL - 1, DIL))
    A("    j0 = lseg * SEG_MAX")
    A("    n_steps = n_r - j0")
    A("    n_steps = tl.minimum(n_steps, SEG_MAX)")
    A("    n_steps = tl.maximum(n_steps, 0)")

    if S > 0:
        A(f"    so_b = sout_ptr + (b64 * CD + hc64 * D + cols) * {S}")
        if HAS_STATE:
            A(f"    st_b = state_ptr + (b64 * CD + hc64 * D + cols) * {S}")
        # oldest state columns t in [0, max(0, S-L)) from conv_state / zeros.
        A("    if lseg == 0:")
        A(f"        nc = {S} - L")
        A("        nc = tl.maximum(nc, 0)")
        for jj in range(K - 1):
            A(f"        t{jj} = r + {jj * DIL}")
            A(f"        m{jj} = cm & (t{jj} < nc)")
            if HAS_STATE:
                A(f"        sv{jj} = tl.load(st_b + (L + t{jj}), mask=m{jj}, other=0.0).to(tl.float32)")
            else:
                A(f"        sv{jj} = tl.zeros([{BD}], dtype=tl.float32)")
            A(f"        tl.store(so_b + t{jj}, sv{jj}.to(sout_ptr.dtype.element_ty), mask=m{jj})")

    # ---- streaming rows of this segment --------------------------------
    A("    if n_steps > 0:")
    A("        w1v = tl.load(w1_ptr + hc64 * D + cols, mask=cm, other=0.0).to(tl.float32)")
    A("        w2v = tl.load(w2_ptr + hc64 * D + cols, mask=cm, other=0.0).to(tl.float32)")
    A("        cnw = tl.load(cnw_ptr + hc64 * D + cols, mask=cm, other=0.0).to(tl.float32)")
    A(f"        cw_b = cw_ptr + (hc64 * D + cols) * {K}")
    for kk in range(K):
        A(f"        w{kk} = tl.load(cw_b + {kk}, mask=cm, other=0.0).to(tl.float32)")

    if K > 1:
        # ---- prime rolling history h1..h{K-1} ---------------------------
        # lseg == 0: every lag row is < 0 -> conv_state[S+lag] or zero.
        # lseg >  0: lag row rb = l_start - b*DIL is recomputed once with the
        # same gate/RMSNorm math when >= 0, else reads state/zero (short segs).
        A("        if lseg == 0:")
        if HAS_STATE:
            for b in range(1, K):
                A(f"            h{b} = tl.load(st_b + {(K - 1 - b) * DIL} + r, mask=cm, other=0.0).to(tl.float32)")
        else:
            for b in range(1, K):
                A(f"            h{b} = tl.zeros([{BD}], dtype=tl.float32)")
        A("        else:")
        for b in range(1, K):
            A(f"            rb = l_start - {b * DIL}")
            A("            if rb >= 0:")
            A("                kk_ = tl.load(k_base + rb * CD + cols, mask=cm, other=0.0).to(tl.float32)")
            A("                hh_ = tl.load(h_base + rb * CD + cols, mask=cm, other=0.0).to(tl.float32)")
            A("                vv_ = tl.load(v_base + rb * D + cols, mask=cm, other=0.0).to(tl.float32)")
            A("                k2_ = tl.sum(kk_ * kk_, axis=0)")
            A("                q2_ = tl.sum(hh_ * hh_, axis=0)")
            A("                kq_ = tl.sum(kk_ * hh_ * w1v * w2v, axis=0)")
            A("                v2_ = tl.sum(vv_ * vv_, axis=0)")
            A("                rk_ = tl.sqrt(k2_ * inv_D + eps)")
            A("                rq_ = tl.sqrt(q2_ * inv_D + eps)")
            A("                raw_ = kq_ * inv_sqrt_D / (rk_ * rq_)")
            A("                sg_ = tl.where(raw_ > 0.0, 1.0, tl.where(raw_ < 0.0, -1.0, 0.0))")
            A("                sf_ = tl.maximum(tl.abs(raw_), 1e-6)")
            A("                gt_ = tl.sigmoid(tl.sqrt(sf_) * sg_)")
            A("                iv_ = 1.0 / tl.sqrt(gt_ * gt_ * v2_ * inv_D + eps)")
            A(f"                h{b} = (gt_ * vv_) * iv_ * cnw")
            A("            else:")
            if HAS_STATE:
                A(f"                h{b} = tl.load(st_b + ({S} + rb), mask=cm, other=0.0).to(tl.float32)")
            else:
                A(f"                h{b} = tl.zeros([{BD}], dtype=tl.float32)")

    # ---- unrolled streaming loop ---------------------------------------
    A(f"        n_groups = (n_steps + {U - 1}) // {U}")
    A("        for grp in range(0, n_groups):")
    A(f"            jb = grp * {U}")
    for u in range(U):
        A(f"            j{u} = jb + {u}")
        A(f"            l{u} = l_start + j{u} * {DIL}")
        A(f"            lv{u} = j{u} < n_steps")
        A(f"            k{u} = tl.load(k_base + l{u} * CD + cols, mask=cm & lv{u}, other=0.0).to(tl.float32)")
        A(f"            hh{u} = tl.load(h_base + l{u} * CD + cols, mask=cm & lv{u}, other=0.0).to(tl.float32)")
        A(f"            v{u} = tl.load(v_base + l{u} * D + cols, mask=cm & lv{u}, other=0.0).to(tl.float32)")
    for u in range(U):
        A(f"            k2_{u} = tl.sum(k{u} * k{u}, axis=0)")
        A(f"            q2_{u} = tl.sum(hh{u} * hh{u}, axis=0)")
        A(f"            kq_{u} = tl.sum(k{u} * hh{u} * w1v * w2v, axis=0)")
        A(f"            v2_{u} = tl.sum(v{u} * v{u}, axis=0)")
        A(f"            rk_{u} = tl.sqrt(k2_{u} * inv_D + eps)")
        A(f"            rq_{u} = tl.sqrt(q2_{u} * inv_D + eps)")
        A(f"            raw_{u} = kq_{u} * inv_sqrt_D / (rk_{u} * rq_{u})")
        A(f"            sg_{u} = tl.where(raw_{u} > 0.0, 1.0, tl.where(raw_{u} < 0.0, -1.0, 0.0))")
        A(f"            sf_{u} = tl.maximum(tl.abs(raw_{u}), 1e-6)")
        A(f"            gt_{u} = tl.sigmoid(tl.sqrt(sf_{u}) * sg_{u})")
        A(f"            iv_{u} = 1.0 / tl.sqrt(gt_{u} * gt_{u} * v2_{u} * inv_D + eps)")
        A(f"            vg{u} = gt_{u} * v{u}")
        A(f"            x{u} = (vg{u} * iv_{u}) * cnw")
    for u in range(U):
        terms = [f"w{K - 1} * x{u}"]
        for b in range(1, K):
            hp = f"x{u - b}" if b <= u else f"h{b - u}"
            terms.append(f"w{K - 1 - b} * {hp}")
        A(f"            y{u} = " + " + ".join(terms))
        A(f"            o{u} = vg{u} + y{u} * tl.sigmoid(y{u})")
        A(f"            tl.store(o_base + l{u} * CD + cols, o{u}.to(out_ptr.dtype.element_ty), mask=cm & lv{u})")
        if S > 0:
            A(f"            ts{u} = l{u} + {S} - L")
            A(f"            tl.store(so_b + ts{u}, x{u}.to(sout_ptr.dtype.element_ty), mask=cm & lv{u} & (ts{u} >= 0) & (ts{u} < {S}))")
    if K > 1:
        for b in range(K - 1, 0, -1):
            rhs = f"x{U - b}" if b <= U else f"h{b - U}"
            A(f"            h{b} = {rhs}")
    return "\n".join(out) + "\n"


def _get_mega_kernel(K, DIL, HAS_STATE, BD, U, ORDER):
    key = (K, DIL, HAS_STATE, BD, U, ORDER)
    kern = _MEGA_SRC.get(key)
    if kern is not None:
        return kern
    src = _gen_mega_src(K, DIL, HAS_STATE, BD, U, ORDER)
    fname = "<engram_mega_%d_%d_%d_%d_%d_%d>" % (
        K, DIL, int(HAS_STATE), BD, U, ORDER)
    linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
    ns = {"triton": triton, "tl": tl}
    exec(compile(src, fname, "exec"), ns)
    kern = ns["_mega_kernel"]
    _MEGA_SRC[key] = kern
    return kern


def _mega_cfg(B, L, HC, D, K, DIL):
    """Tuned mega config: (BD, num_warps, U, grid order, SEG_MAX).

    Derived from CUPTI sweeps on RTX 5090 (c5 seg16/U4/nw4/order1,
    c15 seg8/U4/nw4/order1, c17 seg4/U4/nw4/order1) with a generic target-grid
    rule for arbitrary contract shapes:
      BD<=256: nw4/U1/ord0; BD<=512: nw4/U2/ord0; BD>=1024: (K>=8 or
      total>=700k) nw4/U4/ord1, total>=400k nw8/U4(U2 if dil1)/ord1, else
      nw8/U2/ord1; BD>=2048 nw8/U1.
      target blocks: total>=4M 336; K>=8 132; odd D 264; n_steps<=32 168;
      else 144; n_lseg=max(1,target//(B*HC*DIL)) capped by n_steps.
    """
    BD = min(_MEGA_MAX_D, triton.next_power_of_2(D))
    n_steps = (L + DIL - 1) // DIL
    base = B * HC * DIL
    total = B * L * HC * D
    if BD <= 256:
        nw, U, order = 4, 1, 0
    elif BD <= 512:
        nw, U, order = 4, 2, 0
    else:
        if K >= 8 or total >= 700_000:
            nw, U, order = 4, 4, 1
        elif total >= 400_000:
            nw, U, order = 8, (2 if DIL == 1 else 4), 1
        else:
            nw, U, order = 8, 2, 1
        if BD >= 2048:
            nw, U = 8, 1
    if total >= 4_000_000:
        target = 336
    elif K >= 8:
        target = 132
    elif D < BD:
        target = 264
    elif n_steps <= 32:
        target = 168
    else:
        target = 144
    n_lseg = max(1, target // base)
    n_lseg = min(n_lseg, n_steps)
    seg = (n_steps + n_lseg - 1) // n_lseg
    if seg < 1:
        seg = 1
    # Prefer a segment size that is a multiple of U when it keeps the same
    # segment count and the grid is a single block/SM wave (tuned: c5 15->16).
    if n_lseg * base <= 170 and U > 1 and (seg % U):
        seg_up = seg + (U - seg % U)
        if (n_steps + seg_up - 1) // seg_up == n_lseg:
            seg = seg_up
    ov = _MEGA_CFG.get((B, L, HC, D, K, DIL))
    if ov:
        BD = ov.get("BD", BD)
        nw = ov.get("nw", nw)
        U = ov.get("U", U)
        order = ov.get("order", order)
        seg = ov.get("seg", seg)
    return BD, nw, U, order, seg


def _use_mega(B, L, HC, D, K, DIL):
    """Mega single-kernel mode: only geometries R2 would send to 2-kernel
    streaming, with R*D <= 4M and D within the BD cap (<=2048)."""
    if _use_fused(B, L, HC, D, K, DIL):
        return False
    R = B * L * HC
    return R * D <= _MEGA_MAX_RD and D <= _MEGA_MAX_D


# ---------------------------------------------------------------------------
# Host launch infrastructure (raw Triton C launcher + minimal allocations)
# ---------------------------------------------------------------------------
_PLAN = {}
_STD = {}
_RAW_STREAM = torch._C._cuda_getCurrentRawStream
_EMPTY = torch.empty
_EL = torch.empty_like
_AS = torch.as_strided


def _round_up(v, m):
    return (v + m - 1) // m * m


def _extract_entry(ck):
    run = ck.run
    if getattr(run, "gsan_enabled", False):
        return None
    if getattr(run, "profile_scratch_size", 0) or getattr(run, "global_scratch_size", 0):
        return None
    launch = getattr(run, "launch", None)
    if launch is None:
        return None
    return (launch, bool(run.launch_cooperative_grid), bool(run.launch_pdl),
            ck.function, ck.packed_metadata,
            run.arg_annotations, run.kernel_signature)


def _k1_cfg(D, R):
    nw = _K1_WARPS_LARGE if R >= _K1_LARGE_R else _K1_WARPS
    return min(_K1_CAP, triton.next_power_of_2(D)), nw


def _k2_cfg(B, L, HC, D, K, DIL):
    np2 = triton.next_power_of_2(D)
    total = B * L * HC * D
    if D >= 1024 and total >= _STREAM_BIG_ELEMS:
        bd = min(_STREAM_BD_BIG, np2)
    else:
        bd = min(_STREAM_BD_SMALL, np2)
    nw = _STREAM_WARPS if bd >= 256 else max(1, min(4, bd // 64))
    return bd, nw, _STREAM_SEG_MAX, _STREAM_UNROLL


def _fused_cfg(D):
    bd = min(_FUSED_BD_CAP, triton.next_power_of_2(D))
    if bd >= 512 and D != bd:
        # non-power-of-two D at BD>=512: masked lanes favour fewer warps
        nw = 2
    else:
        nw = _FUSED_WARPS.get(bd, 4)
    return bd, nw


def _use_fused(B, L, HC, D, K, DIL):
    R = B * L * HC
    if D > 1024 or R > _FUSED_MAX_R or R * D > _FUSED_MAX_RD:
        return False
    return K <= _FUSED_MAX_K or (K <= _FUSED_MAX_K_SMALL and R <= _FUSED_SMALL_R)


def _build_plan(pkey, keys, hidden, value, w1, w2, cnw, cw, conv_state):
    B, L, HC, D, K, DIL, has_state, dt, eps, amask = pkey
    K = int(K)
    DIL = int(DIL)
    eps = float(eps)
    C = HC * D
    S = (K - 1) * DIL
    R = B * L * HC
    device = keys.device
    inv_D = 1.0 / D
    inv_sqrt_D = 1.0 / math.sqrt(D)
    state_t = conv_state if has_state else None
    mode = _MODE.get((B, L, HC, D, K, DIL))
    if mode is None:
        if _use_fused(B, L, HC, D, K, DIL):
            mode = "fused"
        elif _use_mega(B, L, HC, D, K, DIL):
            mode = "mega"
        else:
            mode = "stream"
    override = _CFG.get((B, L, HC, D, K, DIL), {})

    if mode == "fused":
        bd, nw = _fused_cfg(D)
        if override.get("fbd") is not None:
            bd = override["fbd"]
        if override.get("fnw") is not None:
            nw = override["fnw"]
        output = _EMPTY((B, L, HC, D), dtype=dt, device=device)
        sout = _EMPTY((B, C, S), dtype=dt, device=device)
        st = state_t if has_state else sout
        grid = (R, 1, 1)
        ncopy = S - L if S > L else 0
        warm = (keys, hidden, value, w1, w2, cnw, cw, st, output, sout,
                B, L, HC, D, S, ncopy, inv_D, inv_sqrt_D, eps,
                K, DIL, bd, has_state)
        ck = _fused_row_kernel.warmup(*warm, grid=grid, num_warps=nw)
        if _DEBUG:
            _DBG[pkey] = ck
        ent = _extract_entry(ck)
        tail = (B, L, HC, D, S, ncopy, inv_D, inv_sqrt_D, eps,
                K, DIL, bd, has_state)
        if ent is None:
            _STD[pkey] = {
                "mode": 0,
                "args": (B, L, HC, D, S, ncopy, inv_D, inv_sqrt_D, eps,
                         K, DIL, bd, has_state),
                "grid": grid, "nw": nw,
            }
            return (0, None, grid[0], grid[1], grid[2], tail)
        return (0, ent, grid[0], grid[1], grid[2], tail)

    if mode == "mega":
        # mega single-kernel fused streaming (no scratch; 2 fresh outputs)
        bd, nw, unroll, order, seg = _mega_cfg(B, L, HC, D, K, DIL)
        HAS_STATE = bool(has_state and S > 0)
        n_steps = (L + DIL - 1) // DIL
        n_lseg = (n_steps + seg - 1) // seg
        n_l = n_lseg * DIL
        if order == 0:
            grid = (B * HC, n_l, 1)
        else:
            grid = (n_l, B * HC, 1)
        tail = (L, HC, D, eps, inv_D, inv_sqrt_D, seg)
        out_t = _EMPTY((B, L, HC, D), dtype=dt, device=device)
        so_t = _EMPTY((B, C, S), dtype=dt, device=device)
        st_t = state_t if HAS_STATE else so_t
        kern = _get_mega_kernel(K, DIL, HAS_STATE, bd, unroll, order)
        warm = (keys, hidden, value, w1, w2, cnw, cw, st_t, out_t, so_t) + tail
        ck = kern.warmup(*warm, grid=grid, num_warps=nw)
        if _DEBUG:
            _DBG[pkey] = ck
        ent = _extract_entry(ck)
        if ent is None:
            _STD[pkey] = {
                "mode": 2,
                "args": (B, L, HC, D, S, C, eps, inv_D, inv_sqrt_D, seg,
                         HAS_STATE),
                "tail": tail, "grid": grid, "nw": nw, "kern": kern,
            }
            return (2, None, grid[0], grid[1], grid[2], tail)
        return (2, ent, grid[0], grid[1], grid[2], tail)

    # 2-kernel streaming mode
    bd1, nw1 = _k1_cfg(D, R)
    if override.get("k1bd") is not None:
        bd1 = override["k1bd"]
    if override.get("k1nw") is not None:
        nw1 = override["k1nw"]
    bd2, nw2, seg, unroll = _k2_cfg(B, L, HC, D, K, DIL)
    if override.get("bd") is not None:
        bd2 = override["bd"]
    if override.get("nw") is not None:
        nw2 = override["nw"]
    if override.get("seg") is not None:
        seg = override["seg"]
    if override.get("unroll") is not None:
        unroll = override["unroll"]

    n_out = B * L * HC * D
    n_state = B * C * S
    off_state = _round_up(n_out, 8)
    off_scratch = _round_up(off_state + n_state, 8)
    total = off_scratch + 4 * R
    off_state_b = off_state * 2
    off_scratch_b = off_scratch * 2

    scratch = _EMPTY((2 * R,), dtype=torch.float32, device=device)
    output = _EMPTY((B, L, HC, D), dtype=dt, device=device)
    sout = _EMPTY((B, C, S), dtype=dt, device=device)
    st = state_t if has_state else sout

    n_blocks1 = (D + bd1 - 1) // bd1
    g1 = (R, 1, 1)
    warm1 = (keys, hidden, value, w1, w2, scratch, R, D, HC, n_blocks1,
             eps, inv_D, inv_sqrt_D, bd1)
    ck1 = _gate_rms_kernel.warmup(*warm1, grid=g1, num_warps=nw1)
    ent1 = _extract_entry(ck1)

    n_db = (D + bd2 - 1) // bd2
    n_steps = (L + DIL - 1) // DIL
    n_lseg = (n_steps + seg - 1) // seg
    n_l = n_lseg * DIL
    g2 = (n_db, n_l, B * HC)
    kern2 = _get_stream_kern(K, DIL, has_state, bd2, unroll)
    warm2 = (value, cnw, cw, st, scratch, output, sout, B, L, HC, D, R, seg)
    ck2 = kern2.warmup(*warm2, grid=g2, num_warps=nw2)
    if _DEBUG:
        _DBG[pkey] = (ck1, ck2)
    ent2 = _extract_entry(ck2)

    alloc = (n_out, n_state, off_state, off_state_b, off_scratch_b, total, C, S)
    tail1 = (R, D, HC, n_blocks1, eps, inv_D, inv_sqrt_D, bd1)
    tail2 = (B, L, HC, D, R, seg)
    if ent1 is None or ent2 is None:
        _STD[pkey] = {
            "mode": 1,
            "k1": (B, L, HC, D, R, S, C, K, DIL, has_state, eps,
                   inv_D, inv_sqrt_D, bd1, nw1, n_blocks1, g1),
            "k2": (bd2, nw2, seg, unroll, g2, n_db, n_l),
        }
        return (1, None, g1, tail1, None, g2, tail2, alloc)
    return (1, ent1, g1, tail1, ent2, g2, tail2, alloc)


def _std_call(pkey, keys, hidden_states, value, norm1_weight, norm2_weight,
              conv_norm_weight, conv_weight, conv_state):
    """Standard Triton launch fallback.  Always allocates fresh outputs and
    scratch per call and uses the caller's current input tensors; the warmup
    tensors used to compile the plan are never stored or returned."""
    st = _STD[pkey]
    dt = keys.dtype
    if st["mode"] == 0:
        B, L, HC, D, S, ncopy, inv_D, inv_sqrt_D, eps, K, DIL, bd, has_state = st["args"]
        C = HC * D
        output = _EMPTY((B, L, HC, D), dtype=dt, device=keys.device)
        if conv_state is not None:
            sout = _EL(conv_state)
            state_t = conv_state
        else:
            sout = keys.new_empty((B, C, S))
            state_t = sout
        _fused_row_kernel[st["grid"]](
            keys, hidden_states, value, norm1_weight, norm2_weight,
            conv_norm_weight, conv_weight, state_t, output, sout,
            B, L, HC, D, S, ncopy, inv_D, inv_sqrt_D, eps,
            K, DIL, bd, has_state, num_warps=st["nw"])
        return output, sout
    if st["mode"] == 2:
        # mega standard-launch fallback: fresh outputs/state_out, current inputs
        (B, L, HC, D, S, C, eps, inv_D, inv_sqrt_D, seg, HAS_STATE) = st["args"]
        output = _EMPTY((B, L, HC, D), dtype=dt, device=keys.device)
        if conv_state is not None:
            if conv_state.is_contiguous():
                sout = _EL(conv_state)
            else:
                sout = keys.new_empty((B, C, S))
        else:
            sout = keys.new_empty((B, C, S))
        state_t = conv_state if HAS_STATE else sout
        st["kern"][st["grid"]](
            keys, hidden_states, value, norm1_weight, norm2_weight,
            conv_norm_weight, conv_weight, state_t, output, sout,
            *st["tail"], num_warps=st["nw"])
        return output, sout
    (B, L, HC, D, R, S, C, K, DIL, has_state, eps, inv_D, inv_sqrt_D,
     bd1, nw1, n_blocks1, g1) = st["k1"]
    bd2, nw2, seg, unroll, g2, n_db, n_l = st["k2"]
    output = _EMPTY((B, L, HC, D), dtype=dt, device=keys.device)
    if conv_state is not None:
        sout = _EL(conv_state)
        state_t = conv_state
    else:
        sout = keys.new_empty((B, C, S))
        state_t = sout
    scratch = _EMPTY((2 * R,), dtype=torch.float32, device=keys.device)
    _gate_rms_kernel[g1](
        keys, hidden_states, value, norm1_weight, norm2_weight, scratch,
        R, D, HC, n_blocks1, eps, inv_D, inv_sqrt_D,
        BLOCK_D=bd1, num_warps=nw1)
    kern2 = _get_stream_kern(K, DIL, has_state, bd2, unroll)
    kern2[g2](
        value, conv_norm_weight, conv_weight, state_t, scratch, output, sout,
        B, L, HC, D, R, seg, num_warps=nw2)
    return output, sout


def engram_gate_fusion(
    keys,
    hidden_states,
    value,
    norm1_weight,
    norm2_weight,
    conv_norm_weight,
    conv_weight,
    conv_state=None,
    hc_mult=4,
    hidden_size=1024,
    kernel_size=4,
    dilation=3,
    norm_eps=1e-5,
):
    B, L, HC, D = keys.shape
    has_state = conv_state is not None
    kp = keys.data_ptr()
    hp = hidden_states.data_ptr()
    vp = value.data_ptr()
    w1p = norm1_weight.data_ptr()
    w2p = norm2_weight.data_ptr()
    cnp = conv_norm_weight.data_ptr()
    cwp = conv_weight.data_ptr()
    sp = conv_state.data_ptr() if has_state else 0
    amask = (kp | hp | vp | w1p | w2p | cnp | cwp | sp) & 15
    pkey = (B, L, HC, D, kernel_size, dilation, has_state, keys.dtype,
            norm_eps, amask)
    plan = _PLAN.get(pkey)
    if plan is None:
        plan = _build_plan(pkey, keys, hidden_states, value, norm1_weight,
                           norm2_weight, conv_norm_weight, conv_weight,
                           conv_state)
        _PLAN[pkey] = plan

    if plan[0] == 0:
        ent = plan[1]
        if ent is None:
            return _std_call(pkey, keys, hidden_states, value, norm1_weight,
                             norm2_weight, conv_norm_weight, conv_weight,
                             conv_state)
        output = _EL(keys)
        if has_state:
            sout = _EL(conv_state)
        else:
            sout = keys.new_empty((B, HC * D, (kernel_size - 1) * dilation))
        launch, coop, pdl, f, pm, ann, sig = ent
        launch(plan[2], plan[3], plan[4], _RAW_STREAM(0), f, coop, pdl, pm,
               None, None, None, None, None, ann, sig,
               (kp, hp, vp, w1p, w2p, cnp, cwp,
                sp if has_state else sout.data_ptr(),
                output.data_ptr(), sout.data_ptr()) + plan[5])
        return output, sout

    if plan[0] == 2:
        # mega single-kernel fused streaming: 2 fresh outputs + raw launch
        ent = plan[1]
        if ent is None:
            return _std_call(pkey, keys, hidden_states, value, norm1_weight,
                             norm2_weight, conv_norm_weight, conv_weight,
                             conv_state)
        C = HC * D
        S = (kernel_size - 1) * dilation
        if keys.is_contiguous():
            output = _EL(keys)
        else:
            output = _EMPTY((B, L, HC, D), dtype=keys.dtype, device=keys.device)
        if has_state:
            if conv_state.is_contiguous():
                sout = _EL(conv_state)
            else:
                sout = keys.new_empty((B, C, S))
        else:
            sout = keys.new_empty((B, C, S))
        launch, coop, pdl, f, pm, ann, sig = ent
        launch(plan[2], plan[3], plan[4], _RAW_STREAM(0), f, coop, pdl, pm,
               None, None, None, None, None, ann, sig,
               (kp, hp, vp, w1p, w2p, cnp, cwp, sp,
                output.data_ptr(), sout.data_ptr()) + plan[5])
        return output, sout

    ent1 = plan[1]
    if ent1 is None:
        return _std_call(pkey, keys, hidden_states, value, norm1_weight,
                         norm2_weight, conv_norm_weight, conv_weight,
                         conv_state)
    alloc = plan[7]
    if _CARVE:
        buf = keys.new_empty((alloc[5],))
        output = buf.as_strided((B, L, HC, D), (L * HC * D, HC * D, D, 1), 0)
        base = buf.data_ptr()
        out_p = base
        if alloc[7] == 0:
            sout = keys.new_empty((B, alloc[6], 0))
            sout_p = sout.data_ptr()
            scratch_p = base + alloc[4]
        else:
            sout = buf.as_strided((B, alloc[6], alloc[7]),
                                  (alloc[6] * alloc[7], alloc[7], 1), alloc[2])
            sout_p = base + alloc[3]
            scratch_p = base + alloc[4]
    else:
        S = (kernel_size - 1) * dilation
        C = HC * D
        output = _EL(keys) if keys.is_contiguous() else _EMPTY(
            (B, L, HC, D), dtype=keys.dtype, device=keys.device)
        if has_state:
            sout = _EL(conv_state) if conv_state.is_contiguous() else _EMPTY(
                (B, C, S), dtype=keys.dtype, device=keys.device)
        else:
            sout = keys.new_empty((B, C, S))
        scratch = norm1_weight.new_empty((2 * B * L * HC,))
        out_p = output.data_ptr()
        sout_p = sout.data_ptr()
        scratch_p = scratch.data_ptr()
    state_p = sp if has_state else sout_p
    stream = _RAW_STREAM(0)
    launch1, coop1, pdl1, f1, pm1, ann1, sig1 = ent1
    launch1(plan[2][0], plan[2][1], plan[2][2], stream, f1, coop1, pdl1, pm1,
            None, None, None, None, None, ann1, sig1,
            (kp, hp, vp, w1p, w2p, scratch_p) + plan[3])
    launch2, coop2, pdl2, f2, pm2, ann2, sig2 = plan[4]
    launch2(plan[5][0], plan[5][1], plan[5][2], stream, f2, coop2, pdl2, pm2,
            None, None, None, None, None, ann2, sig2,
            (vp, cnp, cwp, state_p, scratch_p, out_p, sout_p) + plan[6])
    return output, sout
