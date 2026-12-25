#!/usr/bin/env python3
"""Strict-Triton EngramGateFusion for Hygon BW1000 (gfx936) -- v3 streaming.

Two kernels:
  K1 `_gate_rms_kernel`: per-row (b,l,hc) fp32 reduction over D:
        rms_k, rms_q, raw_gate = sum(k*h*w1*w2)/(rms_k*rms_q*sqrt(D)),
        gate = sigmoid(sqrt(clamp_min(|raw_gate|,1e-6))*sign(raw_gate)),
        inv_rms_vg = 1/sqrt(gate^2*mean(v^2)+eps);
     writes fp32 gate[R], inv_rms_vg[R] into one scratch [2*R].
  K2 `_stream_kernel` (source-generated per K/DIL/HAS_STATE/BLOCK_D): residue-
     class streaming conv+silu+residual+state_out.  Program owns
     (b, hc, D-block, residue r in 0..dil-1, L-segment of SEG_MAX steps); rows
     are l = r + (lseg*SEG_MAX + j)*dil.  It streams j=0..n_steps-1:
        x_j = value*gate*inv_rms*conv_norm_w   (fp32, computed once per element)
        y_j = w[K-1]*x_j + sum_{k'=1..K-1} w[K-1-k']*h[k']   (rolling history)
        output = value*gate + silu(y_j)
        conv_state_out[t] = x row / old state (chronological, L+t indexing)
     where the rolling history h[1..K-1] is primed at the segment start from
     either recomputed input x rows (row >= 0) or conv_state rows (row < 0).
     Conv semantics: PyTorch F.conv1d is cross-correlation on
     x_cat=[state(S), x(L)]:
        y[l] = sum_k w[k]*x_cat[l+k*dil] = sum_k' w[K-1-k']*h_ext[l-k'*dil],
     conv_state_out[t] = state[L+t] if L+t < S else x[L+t-S].

Host: same lean path as cand_v2: one fresh carved allocation for output +
conv_state_out + scratch; compiled Triton kernels launched through Triton's
generated HIP launcher; plan cache holds only compiled handles + launch
metadata + grids/constants keyed by geometry/dtype/eps/alignment.  No result,
output or stream caching; current raw stream queried every call.

All device math/loads/stores/casts live in Triton kernels.
"""
import linecache
import math

import torch
import triton
import triton.language as tl

# Tunables (overridable by dev tuning scripts before first call).
_BD_K2 = 256            # fallback K2 D-block
_WARPS2 = 4
_SEG_MAX = 16
_UNROLL = 4
_K1_CAP = 1024
_WARPS1 = 1
_K2_BIG_BD = 512
_K2_BIG_ELEMS = 4_000_000
# Single-kernel fused-row path for small shapes (host-launch-bound regime).
_FUSED_MAX_ELEMS = 200_000
_FUSED_MAX_ROWS = 256
_FUSED_NW_LARGE = 4

_EMPTY = torch.empty
_AS_STRIDED = torch.as_strided
_GET_RAW_STREAM = torch._C._cuda_getCurrentRawStream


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
# Single-kernel fused-row path for small shapes (one program per output row)
# ---------------------------------------------------------------------------
@triton.jit
def _fused_row_kernel(
    keys_ptr, hidden_ptr, value_ptr, w1_ptr, w2_ptr, cnw_ptr, conv_w_ptr,
    state_ptr, output_ptr, state_out_ptr,
    B, L, HC, D, C, S, eps, inv_sqrt_D, inv_D,
    HAS_STATE: tl.constexpr, K: tl.constexpr, DIL: tl.constexpr,
    K_POW2: tl.constexpr, BD: tl.constexpr, DMASK: tl.constexpr,
):
    pid = tl.program_id(0)              # row = (b*L + l)*HC + hc
    b = pid // (L * HC)
    rem = pid % (L * HC)
    l = rem // HC
    hc = rem % HC

    k_off = tl.arange(0, K_POW2)
    km = k_off < K
    d = tl.arange(0, BD)
    if DMASK:
        dm = d < D
    else:
        dm = d >= 0

    # Golden conv: y[l] = sum_k w[k]*x_cat[l + k*dil] = sum_{k'} w[K-1-k']*x(l - k'*dil)
    # with x(row) = conv_state for row < 0.  pos = l - S + k*DIL for k=0..K-1
    # covers lags (K-1)*DIL .. 0; k=K-1 is the current row l.
    pos = l - S + k_off * DIL             # [K_POW2]
    valid = (pos >= 0) & km
    pos_c = tl.maximum(pos, 0)
    bl_c = b * L + pos_c
    kh_base = (bl_c * HC + hc) * D
    v_base = bl_c * D
    kmask = valid[:, None] & dm[None, :]

    k_tile = tl.load(keys_ptr + kh_base[:, None] + d[None, :], mask=kmask, other=0.0).to(tl.float32)
    h_tile = tl.load(hidden_ptr + kh_base[:, None] + d[None, :], mask=kmask, other=0.0).to(tl.float32)
    v_tile = tl.load(value_ptr + v_base[:, None] + d[None, :], mask=kmask, other=0.0).to(tl.float32)
    w1 = tl.load(w1_ptr + hc * D + d, mask=dm, other=0.0).to(tl.float32)
    w2 = tl.load(w2_ptr + hc * D + d, mask=dm, other=0.0).to(tl.float32)
    cwn = tl.load(cnw_ptr + hc * D + d, mask=dm, other=0.0).to(tl.float32)
    w_tile = tl.load(conv_w_ptr + (hc * D + d[None, :]) * K + k_off[:, None],
                     mask=km[:, None] & dm[None, :], other=0.0).to(tl.float32)

    sk2 = tl.sum(k_tile * k_tile, axis=1)
    sq2 = tl.sum(h_tile * h_tile, axis=1)
    skq = tl.sum(k_tile * h_tile * w1[None, :] * w2[None, :], axis=1)
    sv2 = tl.sum(v_tile * v_tile, axis=1)
    rms_k = tl.sqrt(sk2 * inv_D + eps)
    rms_q = tl.sqrt(sq2 * inv_D + eps)
    raw = skq * inv_sqrt_D / (rms_k * rms_q)
    sgn = tl.where(raw > 0.0, 1.0, tl.where(raw < 0.0, -1.0, 0.0))
    gate = tl.sigmoid(tl.sqrt(tl.maximum(tl.abs(raw), 1e-6)) * sgn)
    invrms = 1.0 / tl.sqrt(gate * gate * (sv2 * inv_D) + eps)
    vg_tile = gate[:, None] * v_tile
    x_val = vg_tile * invrms[:, None] * cwn[None, :]

    if HAS_STATE:
        s_pos = S + pos
        s_addr = (b * C + hc * D + d[None, :]) * S + s_pos[:, None]
        sm = (km & (pos < 0))[:, None] & dm[None, :]
        st = tl.load(state_ptr + s_addr, mask=sm, other=0.0).to(tl.float32)
        x = tl.where(valid[:, None], x_val, st)
    else:
        x = tl.where(valid[:, None], x_val, 0.0)

    y = tl.sum(x * w_tile, axis=0)
    sel = (k_off == K - 1)
    vg0 = tl.sum(tl.where(sel[:, None], vg_tile, 0.0), axis=0)
    out = vg0 + y * tl.sigmoid(y)
    out_addr = pid.to(tl.int64) * D + d
    if DMASK:
        tl.store(output_ptr + out_addr, out.to(output_ptr.dtype.element_ty), mask=dm)
    else:
        tl.store(output_ptr + out_addr, out.to(output_ptr.dtype.element_ty))

    if S > 0:
        cbase = b * C + hc * D + d
        t = l + S - L
        if (t >= 0) & (t < S):
            x_cur = tl.sum(tl.where(sel[:, None], x, 0.0), axis=0)
            if DMASK:
                tl.store(state_out_ptr + cbase * S + t,
                         x_cur.to(state_out_ptr.dtype.element_ty), mask=dm)
            else:
                tl.store(state_out_ptr + cbase * S + t,
                         x_cur.to(state_out_ptr.dtype.element_ty))
        nc = tl.maximum(0, S - L)
        if l == 0:
            for t2 in range(0, nc):
                if HAS_STATE:
                    stv = tl.load(state_ptr + cbase * S + (L + t2), mask=dm, other=0.0)
                else:
                    stv = tl.zeros([BD], dtype=tl.bfloat16)
                if DMASK:
                    tl.store(state_out_ptr + cbase * S + t2,
                             stv.to(state_out_ptr.dtype.element_ty), mask=dm)
                else:
                    tl.store(state_out_ptr + cbase * S + t2,
                             stv.to(state_out_ptr.dtype.element_ty))


# ---------------------------------------------------------------------------
# K2 streaming kernel (generated source per K / DIL / HAS_STATE / BD / UNROLL)
# ---------------------------------------------------------------------------
_KSRC = {}


def _gen_stream_src(K, DIL, HAS_STATE, BD, UNROLL=4):
    K = int(K)
    DIL = int(DIL)
    BD = int(BD)
    UNROLL = int(UNROLL)
    S = (K - 1) * DIL
    lines = []
    A = lines.append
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
    # Prime rolling history h1..h{K-1}: h{b} = x at row l_start - b*DIL.
    # Issue all boundary loads first for ILP, then compute.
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
    # Issue all UNROLL row loads before any dependent math / store (ILP);
    # compute all x first, then y/out/store sequentially (history chain).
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
    # state_out columns coming from current x rows: only the last S rows of
    # each residue (l in [L-S, L)).  Handling them in a tail block after the
    # streaming loop avoids a masked vector store + address calc per step.
    if S > 0:
        A("    l_last = r + (n_r - 1) * %d" % DIL)
        A("    if (r < L) & (l_last >= l_start):")
        for b in range(0, K - 1):
            A(f"        rt{b} = l_last - {b * DIL}")
            A(f"        vv{b} = tl.load(v_base + rt{b} * D, mask=cm & (rt{b} >= 0) & (rt{b} < L), other=0.0).to(tl.float32)")
            A(f"        gg{b} = tl.load(scr_base + rt{b} * HC, mask=(rt{b} >= 0) & (rt{b} < L), other=0.0)")
            A(f"        ii{b} = tl.load(scr_base + R + rt{b} * HC, mask=(rt{b} >= 0) & (rt{b} < L), other=0.0)")
        for b in range(0, K - 1):
            A(f"        xx{b} = (gg{b} * vv{b}) * ii{b} * cnw")
            A(f"        tt{b} = rt{b} + {S} - L")
            A(f"        tl.store(sout_col + tt{b}, xx{b}.to(state_out_ptr.dtype.element_ty), mask=cm & (rt{b} >= 0) & (tt{b} >= 0) & (tt{b} < {S}))")
    # state_out oldest columns t in [0, S-L): state[L+t] (or zeros), lseg==0 only
    if S > 0:
        A("    if lseg == 0:")
        A(f"        nc = {S} - L")
        A("        nc = tl.maximum(0, nc)")
        A(f"        ncs = (nc + {DIL - 1}) // {DIL}")
        A("        nb = (ncs + SEG_MAX - 1) // SEG_MAX")
        A("        for bb in range(0, nb):")
        A("            for jj in range(0, SEG_MAX):")
        A(f"                t = r + (bb * SEG_MAX + jj) * {DIL}")
        A("                mt = cm & (t < nc)")
        if HAS_STATE:
            A("                stv = tl.load(st_col + (L + t), mask=mt, other=0.0).to(tl.float32)")
        else:
            A(f"                stv = tl.zeros([{BD}], dtype=tl.float32)")
        A("                tl.store(sout_col + t, stv.to(state_out_ptr.dtype.element_ty), mask=mt)")
    return "\n".join(lines) + "\n"


def _get_stream_kern(K, DIL, HAS_STATE, BD, UNROLL):
    key = (K, DIL, HAS_STATE, BD, UNROLL)
    kern = _KSRC.get(key)
    if kern is not None:
        return kern
    src = _gen_stream_src(K, DIL, HAS_STATE, BD, UNROLL)
    fname = f"<engram_stream_{K}_{DIL}_{int(HAS_STATE)}_{BD}_{UNROLL}>"
    linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
    ns = {"triton": triton, "tl": tl}
    exec(compile(src, fname, "exec"), ns)
    kern = ns["_stream_kernel"]
    _KSRC[key] = kern
    return kern


# ---------------------------------------------------------------------------
# Host launch infrastructure
# ---------------------------------------------------------------------------
_PCACHE = {}


def _round_up(v, m):
    return (v + m - 1) // m * m


def _extract_entry(ck):
    run = ck.run
    if getattr(run, "profile_scratch_size", 0):
        return None
    launch = getattr(run, "launch", None)
    if launch is None:
        return None
    return (launch, bool(run.launch_cooperative_grid), ck.function, ck.packed_metadata)


def _k1_cfg(D):
    block_d1 = min(_K1_CAP, triton.next_power_of_2(D))
    return block_d1, _WARPS1


def _k2_cfg(B, L, HC, D, K, DIL):
    total = B * L * HC * D
    if D >= 1024 and total >= _K2_BIG_ELEMS:
        bd = _K2_BIG_BD
    else:
        bd = min(_BD_K2, triton.next_power_of_2(D))
    if bd >= 256:
        nw = _WARPS2
    else:
        nw = max(1, min(_WARPS2, bd // 64))
    return bd, nw


def _use_fused(B, L, HC, D):
    R = B * L * HC
    return (D <= 1024) and (R <= _FUSED_MAX_ROWS) and (R * D <= _FUSED_MAX_ELEMS)


def _fused_cfg(B, L, HC, D, K):
    BD = triton.next_power_of_2(D)
    DMASK = (D % BD) != 0
    K_POW2 = triton.next_power_of_2(K)
    if BD == 512:
        nw = 8
    elif BD >= 512:
        nw = _FUSED_NW_LARGE
    elif BD >= 256:
        nw = 4
    elif BD >= 128:
        nw = 2
    else:
        nw = 1
    return BD, DMASK, K_POW2, nw


def _seg_max_for(L, DIL):
    # Larger segments reduce boundary recompute; keep enough programs for
    # parallelism on tiny L by not exceeding the residue step count.
    steps = (L + DIL - 1) // DIL
    sm = _SEG_MAX
    if steps < sm:
        # round steps up to a small power of two (keeps scalar specialization tidy)
        p = 1
        while p < steps:
            p *= 2
        sm = p
    return sm


def _build_plan(pkey, B, L, HC, D, K, DIL, has_state, dt, eps, tensors):
    keys, hidden, value, w1, w2, cnw, cw, conv_state = tensors
    C = HC * D
    S = (K - 1) * DIL
    R = B * L * HC
    device = keys.device

    if _use_fused(B, L, HC, D):
        hs_eff = bool(has_state and S > 0)
        BD, DMASK, K_POW2, nw = _fused_cfg(B, L, HC, D, K)
        inv_D = 1.0 / D
        inv_sqrt_D = 1.0 / math.sqrt(D)
        out_t = _EMPTY((B, L, HC, D), dtype=dt, device=device)
        so_t = _EMPTY((B, C, S), dtype=dt, device=device)
        state_arg = conv_state if hs_eff else out_t
        ck = _fused_row_kernel[(R,)](
            keys, hidden, value, w1, w2, cnw, cw, state_arg, out_t, so_t,
            B, L, HC, D, C, S, eps, inv_sqrt_D, inv_D,
            HAS_STATE=hs_eff, K=K, DIL=DIL, K_POW2=K_POW2, BD=BD, DMASK=DMASK,
            num_warps=nw,
        )
        ent = _extract_entry(ck) if ck is not None else None
        plan = {
            "mode": 1, "raw_ok": ent is not None, "ent": ent, "g": (R, 1, 1),
            "s": (B, L, HC, D, C, S, eps, inv_sqrt_D, inv_D,
                  hs_eff, K, DIL, K_POW2, BD, DMASK),
            "BD": BD, "nw": nw, "K_POW2": K_POW2, "DMASK": DMASK,
        }
        _PCACHE[pkey] = plan
        return plan

    n_out = B * L * HC * D
    n_state = B * C * S
    off_state = _round_up(n_out, 8)
    off_scratch = _round_up(off_state + n_state, 8)
    total = off_scratch + 4 * R
    off_state_b = off_state * 2
    off_scratch_b = off_scratch * 2

    # one-time standard-launch path to compile & fetch compiled kernel handles
    scratch = torch.empty((2 * R,), dtype=torch.float32, device=device)
    output = torch.empty((B, L, HC, D), dtype=dt, device=device)
    conv_state_out = torch.empty((B, C, S), dtype=dt, device=device)

    block_d1, nw1 = _k1_cfg(D)
    n_blocks1 = (D + block_d1 - 1) // block_d1
    inv_D = 1.0 / D
    inv_sqrt_D = 1.0 / math.sqrt(D)
    ck1 = _gate_rms_kernel[(R,)](
        keys, hidden, value, w1, w2, scratch,
        R, D, HC, n_blocks1, eps, inv_D, inv_sqrt_D,
        BLOCK_D=block_d1, num_warps=nw1,
    )

    BD, nw2 = _k2_cfg(B, L, HC, D, K, DIL)
    SEG_MAX = _seg_max_for(L, DIL)
    n_db = (D + BD - 1) // BD
    n_steps = (L + DIL - 1) // DIL
    n_lseg = (n_steps + SEG_MAX - 1) // SEG_MAX
    n_l = n_lseg * DIL
    state_arg = conv_state if has_state else conv_state_out
    kern2 = _get_stream_kern(K, DIL, has_state, BD, _UNROLL)
    ck2 = kern2[(n_db, n_l, B * HC)](
        value, cnw, cw, state_arg, scratch, output, conv_state_out,
        B, L, HC, D, R, SEG_MAX, num_warps=nw2,
    )

    ent1 = _extract_entry(ck1) if ck1 is not None else None
    ent2 = _extract_entry(ck2) if ck2 is not None else None
    raw_ok = ent1 is not None and ent2 is not None

    plan = {
        "mode": 2,
        "raw_ok": raw_ok,
        "ent1": ent1, "ent2": ent2,
        "g1": (R, 1, 1),
        "g2": (n_db, n_l, B * HC),
        "s1": (R, D, HC, n_blocks1, eps, inv_D, inv_sqrt_D, block_d1),
        "s2": (B, L, HC, D, R, SEG_MAX),
        "alloc": (n_out, n_state, off_state, off_state_b, off_scratch_b, total),
        "block_d1": block_d1, "n_blocks1": n_blocks1,
        "BD": BD, "SEG_MAX": SEG_MAX, "UNROLL": _UNROLL, "nw1": nw1, "nw2": nw2,
    }
    _PCACHE[pkey] = plan
    return plan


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
    K = int(kernel_size)
    DIL = int(dilation)
    eps = float(norm_eps)
    C = HC * D
    S = (K - 1) * DIL
    has_state = conv_state is not None
    dt = keys.dtype

    kp = keys.data_ptr()
    hp = hidden_states.data_ptr()
    vp = value.data_ptr()
    w1p = norm1_weight.data_ptr()
    w2p = norm2_weight.data_ptr()
    cnp = conv_norm_weight.data_ptr()
    cwp = conv_weight.data_ptr()
    sp = conv_state.data_ptr() if has_state else 0
    amask = (kp | hp | vp | w1p | w2p | cnp | cwp | sp) & 15

    pkey = (B, L, HC, D, K, DIL, has_state, dt, eps, amask)
    plan = _PCACHE.get(pkey)
    if plan is None:
        plan = _build_plan(
            pkey, B, L, HC, D, K, DIL, has_state, dt, eps,
            (keys, hidden_states, value, norm1_weight, norm2_weight,
             conv_norm_weight, conv_weight, conv_state))

    if plan["mode"] == 1:
        output = _EMPTY((B, L, HC, D), dtype=dt, device=keys.device)
        conv_state_out = _EMPTY((B, C, S), dtype=dt, device=keys.device)
        out_p = output.data_ptr()
        sout_p = conv_state_out.data_ptr()
        sp_eff = plan["s"][9]
        state_p = sp if sp_eff else out_p
        if plan["raw_ok"]:
            launch, coop, f, pm = plan["ent"]
            stream = _GET_RAW_STREAM(0)
            launch(coop, plan["g"][0], 1, 1, stream, f, None, pm, None, None, None,
                   kp, hp, vp, w1p, w2p, cnp, cwp, state_p, out_p, sout_p, *plan["s"])
            return output, conv_state_out
        _fused_row_kernel[(B * L * HC,)](
            keys, hidden_states, value, norm1_weight, norm2_weight,
            conv_norm_weight, conv_weight,
            conv_state if sp_eff else output, output, conv_state_out,
            B, L, HC, D, C, S, eps, 1.0 / math.sqrt(D), 1.0 / D,
            HAS_STATE=sp_eff, K=K, DIL=DIL, K_POW2=plan["K_POW2"], BD=plan["BD"],
            DMASK=plan["DMASK"], num_warps=plan["nw"])
        return output, conv_state_out

    n_out, n_state, off_state, off_state_b, off_scratch_b, total = plan["alloc"]
    buf = _EMPTY((total,), dtype=dt, device=keys.device)
    output = _AS_STRIDED(buf, (B, L, HC, D), (L * HC * D, HC * D, D, 1), 0)
    conv_state_out = _AS_STRIDED(buf, (B, C, S), (C * S, S, 1), off_state)
    base = buf.data_ptr()
    out_p = base
    sout_p = base + off_state_b
    scratch_p = base + off_scratch_b
    state_p = sp if has_state else sout_p

    if plan["raw_ok"]:
        launch1, coop1, f1, pm1 = plan["ent1"]
        launch2, coop2, f2, pm2 = plan["ent2"]
        stream = _GET_RAW_STREAM(0)
        g0, g1, g2 = plan["g1"]
        launch1(coop1, g0, g1, g2, stream, f1, None, pm1, None, None, None,
                kp, hp, vp, w1p, w2p, scratch_p, *plan["s1"])
        g0, g1, g2 = plan["g2"]
        launch2(coop2, g0, g1, g2, stream, f2, None, pm2, None, None, None,
                vp, cnp, cwp, state_p, scratch_p, out_p, sout_p, *plan["s2"])
        return output, conv_state_out

    # Fallback: standard Triton launches (e.g. if Triton internals change)
    scratch = torch.empty((2 * B * L * HC,), dtype=torch.float32, device=keys.device)
    _gate_rms_kernel[(B * L * HC,)](
        keys, hidden_states, value, norm1_weight, norm2_weight, scratch,
        B * L * HC, D, HC, plan["n_blocks1"], eps, 1.0 / D, 1.0 / math.sqrt(D),
        BLOCK_D=plan["block_d1"], num_warps=plan["nw1"],
    )
    kern2 = _get_stream_kern(K, DIL, has_state, plan["BD"], plan["UNROLL"])
    kern2[plan["g2"]](
        value, conv_norm_weight, conv_weight, state_p, scratch,
        output, conv_state_out,
        *plan["s2"], num_warps=plan["nw2"],
    )
    return output, conv_state_out
