#!/usr/bin/env python3
"""Strict-Triton Conv3DBackpropFilter candidate v3.

Device work is entirely Triton; host only parses metadata, allocates with
torch.empty and launches kernels. Kernels are direct-launched from cached
CompiledKernel handles to minimize host overhead.

Pipeline (per call):
  1. `_prep_x_tile`  : x -> xp [N,CIN,DP,HP,WSTRIDE] zero padded; WSTRIDE covers
                       every BK-wide row chunk so the main kernel loads unmasked.
  2. `_prep_g_tile`  : grad -> gp [Cout, R*WC, BK] zero padded rows (only when
                       Wo != WC*BK or grad is not contiguous).
  3. `_wgrad_kernel` : implicit GEMM per group:
        Y[co, ci, kd,kh,kw] =
            sum_{n,do,ho,wo} grad[n,co,do,ho,wo] *
                              xp[n, g*Cin_g+ci, do*sd+kd*dd, ho*sh+kh*dh,
                                 wo*sw+kw*dw]
     fp32 accumulation; split-K over flattened rows into fp32 partials.
  4. `_splitk_reduce`: sum partials and cast to x.dtype.
  For tiny outputs (e.g. groups=64, 1x1x1) a direct per-output reduction kernel
  avoids padded-tile waste.
"""
import torch
import triton
import triton.language as tl
from triton.runtime import driver as _triton_driver

_RAW_STREAM = _triton_driver.active.get_current_stream
_LAUNCH_CACHE = {}


def _run(kernel, grid, ptrs, rts, cexprs, warps, stages, dtypes, dev_index):
    """Launch `kernel` with direct cached launcher.

    ptrs    : list of torch tensors (kept alive by caller) for pointer args
    rts     : list of runtime scalar args
    cexprs  : list of constexpr args in signature order
    dtypes  : list of dtype key strings for pointer args
    """
    grid = tuple(int(g) for g in grid)
    pt = tuple(ptrs)
    rt = tuple(rts)
    cx = tuple(cexprs)
    key = (id(kernel), grid, tuple(dtypes), tuple((t.data_ptr() & 15) for t in pt),
           rt, cx, int(warps), int(stages))
    ent = _LAUNCH_CACHE.get(key)
    if ent is None:
        full = tuple(t for t in pt) + rt + cx
        ck = kernel.warmup(*full, grid=grid, num_warps=warps, num_stages=stages)
        ck._init_handles()
        run = ck.run
        ent = (ck, run.launch, run.launch_cooperative_grid,
               run.profile_scratch_size or None, ck.function, ck.packed_metadata)
        _LAUNCH_CACHE[key] = ent
    _, launch, coop, scratch, fn, md = ent
    n = len(grid)
    gx = grid[0]
    gy = grid[1] if n > 1 else 1
    gz = grid[2] if n > 2 else 1
    args = tuple(t.data_ptr() for t in pt) + rt + cx
    launch(coop, gx, gy, gz, _RAW_STREAM(dev_index), fn, scratch, md,
           None, None, None, *args)


# ============================================================================
# Prep kernels
# ============================================================================
@triton.jit
def _prep_x_tile(
    x_ptr, xp_ptr,
    N, CIN, D, H, W, DP, HP, WSTRIDE, PAD_F, PAD_T, PAD_L,
    sN, sC, sD, sH,
    SW: tl.constexpr, BW: tl.constexpr, BR: tl.constexpr, NCHUNK,
):
    """grid = (CIN*N*DP, cdiv(HP, BR)); 2D [BR rows x BW cols] tiles."""
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    ci = pid0 % CIN
    t = pid0 // CIN
    n = t % N
    id_ = t // N
    in_d = (id_ >= PAD_F) & (id_ < PAD_F + D)
    base_src = n * sN + ci * sC + (id_ - PAD_F) * sD
    base_dst = ((n * CIN + ci) * DP + id_) * HP * WSTRIDE
    ih = pid1 * BR + tl.arange(0, BR)
    hmask = ih < HP
    in_row = in_d & (ih >= PAD_T) & (ih < PAD_T + H) & hmask
    srow = base_src + (ih - PAD_T) * sH
    drow = base_dst + ih * WSTRIDE
    for c in range(0, NCHUNK):
        iw = c * BW + tl.arange(0, BW)
        wm = iw < WSTRIDE
        valid = in_row[:, None] & wm[None, :] & (iw[None, :] >= PAD_L) & (iw[None, :] < PAD_L + W)
        src = srow[:, None] + (iw[None, :] - PAD_L) * SW
        v = tl.load(x_ptr + src, mask=valid, other=0.0)
        tl.store(xp_ptr + drow[:, None] + iw[None, :], v.to(xp_ptr.dtype.element_ty), mask=wm[None, :] & hmask[:, None])


@triton.jit
def _prep_g_tile(
    g_ptr, gp_ptr,
    N, COUT, DO, HO, WO, R, sN, sC, sD, sH,
    SW: tl.constexpr, WC: tl.constexpr, BK: tl.constexpr, BR: tl.constexpr,
):
    """grid = (COUT, cdiv(R*WC, BR)); grad -> gp [Cout, R*WC, BK]."""
    co = tl.program_id(0)
    rows = tl.program_id(1) * BR + tl.arange(0, BR)
    rwc = R * WC
    rmask = rows < rwc
    r = rows // WC
    wc = rows - r * WC
    ho = r % HO
    t = r // HO
    do = t % DO
    n = t // DO
    srow = n * sN + co * sC + do * sD + ho * sH
    iw = tl.arange(0, BK)
    wo = wc[:, None] * BK + iw[None, :]
    valid = rmask[:, None] & (wo < WO)
    v = tl.load(g_ptr + srow[:, None] + wo * SW, mask=valid, other=0.0)
    RWC_BK = R * WC * BK
    drow = co * RWC_BK + rows * BK
    tl.store(gp_ptr + drow[:, None] + iw[None, :], v, mask=rmask[:, None])


@triton.jit
def _prep_xg_tile(
    x_ptr, xp_ptr, g_ptr, gp_ptr,
    N, CIN, D, H, W, DP, HP, WSTRIDE, PAD_F, PAD_T, PAD_L,
    xsN, xsC, xsD, xsH,
    COUT, DO, HO, WO, R, gsN, gsC, gsD, gsH,
    NX0, NX1, NG1,
    SWX: tl.constexpr, BW: tl.constexpr, BRX: tl.constexpr, NCHUNK,
    SWG: tl.constexpr, WC: tl.constexpr, BK: tl.constexpr, BRG: tl.constexpr,
):
    """Single launch doing x prepad + grad prepad (grid = PX + PG)."""
    pid = tl.program_id(0)
    PX = NX0 * NX1
    if pid < PX:
        pid0 = pid // NX1
        pid1 = pid - pid0 * NX1
        ci = pid0 % CIN
        t = pid0 // CIN
        n = t % N
        id_ = t // N
        in_d = (id_ >= PAD_F) & (id_ < PAD_F + D)
        base_src = n * xsN + ci * xsC + (id_ - PAD_F) * xsD
        base_dst = ((n * CIN + ci) * DP + id_) * HP * WSTRIDE
        ih = pid1 * BRX + tl.arange(0, BRX)
        hmask = ih < HP
        in_row = in_d & (ih >= PAD_T) & (ih < PAD_T + H) & hmask
        srow = base_src + (ih - PAD_T) * xsH
        drow = base_dst + ih * WSTRIDE
        for c in range(0, NCHUNK):
            iw = c * BW + tl.arange(0, BW)
            wm = iw < WSTRIDE
            valid = in_row[:, None] & wm[None, :] & (iw[None, :] >= PAD_L) & (iw[None, :] < PAD_L + W)
            src = srow[:, None] + (iw[None, :] - PAD_L) * SWX
            v = tl.load(x_ptr + src, mask=valid, other=0.0)
            tl.store(xp_ptr + drow[:, None] + iw[None, :], v, mask=wm[None, :] & hmask[:, None])
    else:
        gp_pid = pid - PX
        g_co = gp_pid // NG1
        gpid1 = gp_pid - g_co * NG1
        grows = gpid1 * BRG + tl.arange(0, BRG)
        grwc = R * WC
        grmask = grows < grwc
        gr = grows // WC
        gwc = grows - gr * WC
        gho = gr % HO
        gt = gr // HO
        gdo = gt % DO
        gn = gt // DO
        gsrow = gn * gsN + g_co * gsC + gdo * gsD + gho * gsH
        gciw = tl.arange(0, BK)
        gwo = gwc[:, None] * BK + gciw[None, :]
        gvalid = grmask[:, None] & (gwo < WO)
        gv = tl.load(g_ptr + gsrow[:, None] + gwo * SWG, mask=gvalid, other=0.0)
        gRWC_BK = R * WC * BK
        gdrow = g_co * gRWC_BK + grows * BK
        tl.store(gp_ptr + gdrow[:, None] + gciw[None, :],
                 gv.to(gp_ptr.dtype.element_ty), mask=grmask[:, None])


# ============================================================================
# Main implicit GEMM (single flat loop over rows, loop-carried coordinates)
# ============================================================================
@triton.jit
def _wgrad_kernel(
    xp_ptr, g_ptr, gp_ptr, y_ptr, partial_ptr,
    N, CIN, CIN_G, COUT_G,
    D, H, W, DP, HP, WSTRIDE,
    DO, HO, WO,
    SD, SH, DD, DH, DW,
    KD, KH, KW, KVOL, NDIM, R,
    GROUPS, RWC_BK, RPS, PST,
    NUM_N, NUM_M, NUM_SK,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, WC: tl.constexpr,
    SW: tl.constexpr, USE_GPAD: tl.constexpr, SPLIT: tl.constexpr,
):
    pid = tl.program_id(0)
    n_tile = pid % NUM_N
    t = pid // NUM_N
    m_tile = t % NUM_M
    t = t // NUM_M
    g = t % GROUPS
    sk = t // GROUPS

    m_idx = m_tile * BM + tl.arange(0, BM)
    n_idx = n_tile * BN + tl.arange(0, BN)
    m_ok = m_idx < COUT_G
    n_ok = n_idx < NDIM
    m_cl = tl.minimum(m_idx, COUT_G - 1)
    n_cl = tl.minimum(n_idx, NDIM - 1)

    ci = n_cl // KVOL
    kv = n_cl % KVOL
    kd = kv // (KH * KW)
    rem_kv = kv % (KH * KW)
    kh = rem_kv // KW
    kw = rem_kv % KW
    sH_x = WSTRIDE
    sD_x = HP * WSTRIDE
    sC_x = DP * HP * WSTRIDE
    sN_x = CIN * DP * HP * WSTRIDE
    ncol_off = (g * CIN_G + ci) * sC_x + (kd * DD) * sD_x + (kh * DH) * sH_x + kw * DW

    co_base = g * COUT_G
    sC_g = DO * HO * WO
    sN_g = GROUPS * COUT_G * DO * HO * WO
    gpad_co_base = co_base * RWC_BK

    if SPLIT:
        r_start = sk * RPS
        r_end = tl.minimum(r_start + RPS, R)
    else:
        r_start = 0
        r_end = R
    r = r_start
    n = r // (DO * HO)
    rem = r - n * (DO * HO)
    do = rem // HO
    ho = rem - do * HO

    rk = tl.arange(0, BK)
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for r_loop in range(r_start, r_end):
        xr = n * sN_x + (do * SD) * sD_x + (ho * SH) * sH_x
        if USE_GPAD:
            gr = gpad_co_base + r * (WC * BK)
        else:
            gr = n * sN_g + co_base * sC_g + (do * HO + ho) * WO
        for wc in tl.static_range(WC):
            wos = wc * BK
            if USE_GPAD:
                a_ptrs = gp_ptr + gr + wos + m_cl[:, None] * RWC_BK + rk[None, :]
            else:
                a_ptrs = g_ptr + gr + m_cl[:, None] * sC_g + (wos + rk)[None, :]
            b_ptrs = xp_ptr + xr + ncol_off[None, :] + ((wos + rk) * SW)[:, None]
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc)
        r += 1
        ho += 1
        wrap_h = ho == HO
        ho = tl.where(wrap_h, 0, ho)
        do += tl.where(wrap_h, 1, 0)
        wrap_d = do == DO
        do = tl.where(wrap_d, 0, do)
        n += tl.where(wrap_d, 1, 0)

    if SPLIT:
        p_base = partial_ptr + sk * PST
        out_ptrs = p_base + (co_base + m_idx)[:, None] * NDIM + n_idx[None, :]
        tl.store(out_ptrs, acc, mask=m_ok[:, None] & n_ok[None, :])
    else:
        out_ptrs = y_ptr + (co_base + m_idx)[:, None] * NDIM + n_idx[None, :]
        tl.store(out_ptrs, acc.to(y_ptr.dtype.element_ty), mask=m_ok[:, None] & n_ok[None, :])


@triton.jit
def _splitk_reduce(partial_ptr, y_ptr, total, PST, SPLITS, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for s in range(0, SPLITS):
        acc += tl.load(partial_ptr + s * PST + offs, mask=mask, other=0.0)
    tl.store(y_ptr + offs, acc.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _tiny_output_kernel(
    xp_ptr, g_ptr, gp_ptr, y_ptr,
    N, CIN, CIN_G, COUT_G, DO, HO, WO,
    DP, HP, WSTRIDE, SD, SH, DD, DH, DW, KD, KH, KW, KVOL, NDIM, R,
    GROUPS, RWC_BK,
    BK: tl.constexpr, WC: tl.constexpr, SW: tl.constexpr, USE_GPAD: tl.constexpr,
):
    """One program per output element (co, ncol); vector accumulation over rows."""
    pid = tl.program_id(0)
    out_col = pid % NDIM
    co = pid // NDIM
    g = co // COUT_G
    ci = out_col // KVOL
    kv = out_col % KVOL
    kd = kv // (KH * KW)
    rem_kv = kv % (KH * KW)
    kh = rem_kv // KW
    kw = rem_kv % KW
    sH_x = WSTRIDE
    sD_x = HP * WSTRIDE
    sC_x = DP * HP * WSTRIDE
    sN_x = CIN * DP * HP * WSTRIDE
    ncol_off = (g * CIN_G + ci) * sC_x + (kd * DD) * sD_x + (kh * DH) * sH_x + kw * DW
    sC_g = DO * HO * WO
    sN_g = GROUPS * COUT_G * DO * HO * WO
    rk = tl.arange(0, BK)
    acc = tl.zeros([BK], dtype=tl.float32)
    for r in range(0, R):
        n = r // (DO * HO)
        rem = r - n * (DO * HO)
        do = rem // HO
        ho = rem - do * HO
        xr = n * sN_x + (do * SD) * sD_x + (ho * SH) * sH_x
        for wc in tl.static_range(WC):
            wos = wc * BK
            if USE_GPAD:
                a = tl.load(gp_ptr + co * RWC_BK + (r * WC + wc) * BK + rk)
            else:
                a = tl.load(g_ptr + n * sN_g + co * sC_g + (do * HO + ho) * WO + wos + rk)
            b = tl.load(xp_ptr + xr + ncol_off + (wos + rk) * SW)
            acc += a.to(tl.float32) * b.to(tl.float32)
    tl.store(y_ptr + co * NDIM + out_col, tl.sum(acc).to(y_ptr.dtype.element_ty))


@triton.jit
def _k1_reduce_kernel(
    x_ptr, g_ptr, y_ptr,
    N, CIN, COUT, CIN_G, COUT_G, GROUPS, SPATIAL,
    BLOCK: tl.constexpr,
):
    """For 1x1x1, stride 1, no pad, dilation 1: y[co, ci] = sum_{n,s} g[n,co,s]*x[n,ci,s]."""
    pid = tl.program_id(0)
    ci = pid % CIN_G
    co = pid // CIN_G
    g = co // COUT_G
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    xs = CIN * SPATIAL
    gs = COUT * SPATIAL
    x_base = (g * CIN_G + ci) * SPATIAL
    g_base = co * SPATIAL
    for n in range(0, N):
        for s0 in range(0, SPATIAL, BLOCK):
            i = s0 + tl.arange(0, BLOCK)
            m = i < SPATIAL
            a = tl.load(g_ptr + n * gs + g_base + i, mask=m, other=0.0)
            b = tl.load(x_ptr + n * xs + x_base + i, mask=m, other=0.0)
            acc += a.to(tl.float32) * b.to(tl.float32)
    tl.store(y_ptr + co * CIN_G + ci, tl.sum(acc).to(y_ptr.dtype.element_ty))


# ============================================================================
# Config selection
# ============================================================================
def _next_pow2(x):
    p = 1
    while p < x:
        p *= 2
    return p


_CFG_OVERRIDE = {}
_CFG_CACHE = {}
_TUNED = {
    (2, 32, 16, 32, 32, 64, 14, 30, 30, (1, 1, 1), (0, 0, 0, 0, 0, 0), (1, 1, 1), 1, (64, 32, 3, 3, 3), 'torch.float16'): dict(BM=64, BN=64, BK=32, warps=4, stages=2, SPLITS=20),
    (3, 32, 16, 32, 32, 64, 16, 32, 32, (1, 1, 1), (1, 1, 1, 1, 1, 1), (1, 1, 1), 1, (64, 32, 3, 3, 3), 'torch.float16'): dict(BM=64, BN=128, BK=32, warps=8, stages=2, SPLITS=20),
    (2, 64, 8, 64, 64, 128, 8, 64, 64, (1, 1, 1), (2, 2, 2, 2, 2, 2), (1, 1, 1), 1, (128, 64, 5, 5, 5), 'torch.bfloat16'): dict(BM=128, BN=64, BK=64, warps=4, stages=2, SPLITS=5),
    (4, 64, 16, 32, 32, 128, 8, 16, 16, (2, 2, 2), (1, 1, 1, 1, 1, 1), (1, 1, 1), 1, (128, 64, 3, 3, 3), 'torch.float16'): dict(BM=128, BN=64, BK=16, warps=8, stages=3, SPLITS=5),
    (2, 64, 8, 32, 32, 128, 6, 30, 30, (1, 1, 1), (1, 1, 1, 1, 1, 1), (2, 2, 2), 1, (128, 64, 3, 3, 3), 'torch.bfloat16'): dict(BM=128, BN=64, BK=32, warps=8, stages=2, SPLITS=5),
    (2, 128, 4, 16, 16, 256, 4, 16, 16, (1, 1, 1), (0, 0, 0, 0, 0, 0), (1, 1, 1), 1, (256, 128, 1, 1, 1), 'torch.bfloat16'): dict(BM=128, BN=64, BK=16, warps=4, stages=2, SPLITS=22),
    (3, 31, 15, 31, 31, 63, 15, 31, 31, (1, 1, 1), (1, 1, 1, 1, 1, 1), (1, 1, 1), 1, (63, 31, 3, 3, 3), 'torch.float16'): dict(BM=64, BN=128, BK=32, warps=8, stages=2, SPLITS=20),
    (2, 63, 7, 61, 61, 127, 7, 61, 61, (1, 1, 1), (1, 1, 1, 1, 1, 1), (1, 1, 1), 1, (127, 63, 3, 3, 3), 'torch.float16'): dict(BM=128, BN=64, BK=64, warps=8, stages=2, SPLITS=5),
    (3, 47, 5, 23, 23, 95, 3, 12, 12, (2, 2, 2), (1, 1, 1, 1, 1, 1), (1, 1, 1), 1, (95, 47, 3, 3, 3), 'torch.bfloat16'): dict(BM=128, BN=64, BK=16, warps=4, stages=2, SPLITS=8),
    (5, 97, 7, 43, 43, 195, 5, 41, 41, (1, 1, 1), (1, 1, 1, 1, 1, 1), (2, 2, 2), 1, (195, 97, 3, 3, 3), 'torch.float16'): dict(BM=256, BN=128, BK=64, warps=8, stages=2, SPLITS=11),
    (2, 33, 17, 33, 33, 65, 17, 33, 33, (1, 1, 1), (1, 1, 1, 1, 1, 1), (1, 1, 1), 1, (65, 33, 3, 3, 3), 'torch.float16'): dict(BM=128, BN=64, BK=64, warps=4, stages=2, SPLITS=11),
    (3, 7, 13, 13, 13, 14, 13, 13, 13, (1, 1, 1), (1, 1, 1, 1, 1, 1), (1, 1, 1), 1, (14, 7, 3, 3, 3), 'torch.bfloat16'): dict(BM=32, BN=64, BK=16, warps=4, stages=2, SPLITS=32),
    (2, 31, 15, 31, 31, 63, 15, 31, 31, (1, 1, 1), (1, 1, 1, 1, 1, 1), (1, 1, 1), 1, (63, 31, 3, 3, 3), 'torch.bfloat16'): dict(BM=64, BN=128, BK=32, warps=8, stages=2, SPLITS=20),
    (2, 11, 5, 13, 17, 22, 5, 13, 17, (1, 1, 1), (1, 1, 1, 1, 1, 1), (1, 1, 1), 1, (22, 11, 3, 3, 3), 'torch.float16'): dict(BM=32, BN=64, BK=32, warps=4, stages=3, SPLITS=12),
    (4, 63, 7, 31, 31, 127, 7, 31, 31, (1, 1, 1), (1, 1, 1, 1, 1, 1), (1, 1, 1), 1, (127, 63, 3, 3, 3), 'torch.bfloat16'): dict(BM=128, BN=64, BK=32, warps=8, stages=2, SPLITS=5),
    (2, 32, 8, 16, 16, 32, 8, 16, 16, (1, 1, 1), (1, 1, 1, 1, 1, 1), (1, 1, 1), 2, (32, 16, 3, 3, 3), 'torch.float16'): dict(BM=32, BN=128, BK=16, warps=4, stages=2, SPLITS=20),
    (2, 128, 8, 64, 64, 256, 8, 64, 64, (1, 1, 1), (2, 2, 2, 2, 2, 2), (1, 1, 1), 1, (256, 128, 5, 5, 5), 'torch.bfloat16'): dict(BM=256, BN=128, BK=64, warps=8, stages=2, SPLITS=5),
    (2, 64, 16, 128, 128, 128, 16, 128, 128, (1, 1, 1), (1, 1, 1, 1, 1, 1), (1, 1, 1), 1, (128, 64, 3, 3, 3), 'torch.float16'): dict(BM=128, BN=128, BK=128, warps=8, stages=2, SPLITS=11),
    (2, 128, 16, 64, 64, 256, 14, 62, 62, (1, 1, 1), (1, 1, 1, 1, 1, 1), (2, 2, 2), 1, (256, 128, 3, 3, 3), 'torch.float16'): dict(BM=256, BN=128, BK=64, warps=8, stages=2, SPLITS=11),
}


def _shape_key(N, CIN, D, H, W, COUT, DO, HO, WO, attrs, dtype):
    a = attrs
    return (N, CIN, D, H, W, COUT, DO, HO, WO,
            tuple(a["strides"]), tuple(a["pads"]), tuple(a["dilations"]),
            int(a["groups"]), tuple(a["filter_size"]), str(dtype))


def _select_cfg(N, CIN, D, H, W, COUT, DO, HO, WO, KD, KH, KW, SD, SH, SW,
                pads, DD, DH, DW, GROUPS, dtype):
    CIN_G = CIN // GROUPS
    COUT_G = COUT // GROUPS
    KVOL = KD * KH * KW
    NDIM = CIN_G * KVOL
    R = N * DO * HO
    BK = max(16, min(128, _next_pow2(WO)))
    WC = (WO + BK - 1) // BK
    if COUT_G <= 16:
        BM = 16
    elif COUT_G <= 32:
        BM = 32
    elif COUT_G <= 64:
        BM = 64
    elif COUT_G <= 128:
        BM = 128
    else:
        BM = 256
    if NDIM <= 16:
        BN = 16
    elif NDIM <= 32:
        BN = 32
    elif NDIM <= 64:
        BN = 64
    else:
        BN = 128
    if BM >= 128 and BK >= 64:
        warps = 8
    else:
        warps = 4
    stages = 2
    num_n = (NDIM + BN - 1) // BN
    num_m = (COUT_G + BM - 1) // BM
    base = GROUPS * num_m * num_n
    # split-K over rows
    out_els = COUT * NDIM
    P = R
    best = (1e18, 1, R)
    peak_cu = 2.2e12
    bw = 1.2e12
    for S in range(1, min(P, 64) + 1):
        blocks = base * S
        waves = (blocks + 79) // 80
        rps = (R + S - 1) // S
        S_eff = (R + rps - 1) // rps
        flops_blk = 2.0 * (num_m * BM) * (num_n * BN) * (rps * WC * BK)
        t = waves * (flops_blk / peak_cu + 0.7e-6)
        if S_eff > 1:
            t += (2.0 * S_eff * out_els * 4) / bw + 2.0e-6 + 0.22e-6 * S_eff
        if t < best[0]:
            best = (t, S_eff, rps)
    splits, rps = best[1], best[2]
    return dict(BM=BM, BN=BN, BK=BK, WC=WC, warps=warps, stages=stages,
                SPLITS=splits, rps=rps, num_n=num_n, num_m=num_m)


# ============================================================================
# Public API (cached launch plans; no result caching)
# ============================================================================
_PLAN_CACHE = {}


def _as3(v):
    return (int(v[0]), int(v[1]), int(v[2]))


def _as6(v):
    return (int(v[0]), int(v[1]), int(v[2]), int(v[3]), int(v[4]), int(v[5]))


def _make_launcher(kernel, grid, ptr_tensors, rts, cexprs, warps, stages, dtypes, dev_index):
    """Compile (once) and return a closure launching `kernel` with given ptr tensors."""
    grid = tuple(int(g) for g in grid)
    pt = tuple(ptr_tensors)
    rt = tuple(rts)
    cx = tuple(cexprs)
    key = (id(kernel), grid, tuple(dtypes), tuple((t.data_ptr() & 15) for t in pt),
           rt, cx, int(warps), int(stages))
    ent = _LAUNCH_CACHE.get(key)
    if ent is None:
        full = pt + rt + cx
        ck = kernel.warmup(*full, grid=grid, num_warps=warps, num_stages=stages)
        ck._init_handles()
        run = ck.run
        ent = (ck, run.launch, run.launch_cooperative_grid,
               run.profile_scratch_size or None, ck.function, ck.packed_metadata)
        _LAUNCH_CACHE[key] = ent
    ck, launch, coop, scratch, fn, md = ent
    n = len(grid)
    gx = grid[0]
    gy = grid[1] if n > 1 else 1
    gz = grid[2] if n > 2 else 1

    def call(*ptrs_now):
        launch(coop, gx, gy, gz, _RAW_STREAM(dev_index), fn, scratch, md,
               None, None, None, *[t.data_ptr() for t in ptrs_now], *rt, *cx)
    return call


def _build_plan(x, grad, N, CIN, D, H, W, COUT, DO, HO, WO,
                SD, SH, SW, PAD_F, PAD_B, PAD_T, PAD_BOT, PAD_L, PAD_R,
                DD, DH, DW, GROUPS, COUT_F, CIN_G, KD, KH, KW):
    KVOL = KD * KH * KW
    NDIM = CIN_G * KVOL
    R = N * DO * HO
    COUT_G = COUT_F // GROUPS
    BO = x.dtype
    dev = x.device
    dev_index = dev.index if dev.index is not None else 0
    xc = x.is_contiguous()
    gc = grad.is_contiguous()
    dx = str(x.dtype)
    dg = str(grad.dtype)

    tkey = (N, CIN, D, H, W, COUT, DO, HO, WO,
            (SD, SH, SW), (PAD_F, PAD_B, PAD_T, PAD_BOT, PAD_L, PAD_R),
            (DD, DH, DW), GROUPS, (COUT_F, CIN_G, KD, KH, KW), str(BO))
    ov = _TUNED.get(tkey)
    if ov is None:
        cfg = _select_cfg(N, CIN, D, H, W, COUT, DO, HO, WO, KD, KH, KW,
                          SD, SH, SW, None, DD, DH, DW, GROUPS, BO)
    else:
        cfg = dict(ov)
        cfg.setdefault("num_n", (NDIM + cfg["BN"] - 1) // cfg["BN"])
        cfg.setdefault("num_m", (COUT_G + cfg["BM"] - 1) // cfg["BM"])
        if "rps" not in cfg:
            rps = (R + cfg["SPLITS"] - 1) // cfg["SPLITS"]
            cfg["rps"] = rps
            cfg["SPLITS"] = (R + rps - 1) // rps
    BM, BN, BK = cfg["BM"], cfg["BN"], cfg["BK"]
    WC = cfg.get("WC", (WO + BK - 1) // BK)
    SPLITS = cfg["SPLITS"]
    rps = cfg["rps"]
    warps, stages = cfg["warps"], cfg["stages"]

    DP = max(D + PAD_F + PAD_B, (DO - 1) * SD + (KD - 1) * DD + 1)
    HP = max(H + PAD_T + PAD_BOT, (HO - 1) * SH + (KH - 1) * DH + 1)
    WNEED = max(W + PAD_L + PAD_R, (WC * BK - 1) * SW + (KW - 1) * DW + 1)
    WSTRIDE = WNEED

    RWC_BK = R * WC * BK
    total_out = COUT * NDIM
    PST = ((total_out + 7) // 8) * 8

    # ---- fast path 1: 1x1x1 stride-1 zero-pad small output -> pure reduction ----
    k1_path = (KVOL == 1 and SD == 1 and SH == 1 and SW == 1 and DD == 1 and DH == 1 and DW == 1
               and PAD_F == 0 and PAD_B == 0 and PAD_T == 0 and PAD_BOT == 0
               and PAD_L == 0 and PAD_R == 0 and xc and gc
               and COUT * NDIM <= 256 and N * DO * HO * WO >= 1024)
    if k1_path:
        SPATIAL = DO * HO * WO
        y0 = torch.empty((COUT, CIN_G, KD, KH, KW), dtype=BO, device=dev)
        k1_call = _make_launcher(
            _k1_reduce_kernel, (COUT * NDIM,), [x, grad, y0],
            [N, CIN, COUT, CIN_G, COUT_G, GROUPS, SPATIAL], [1024],
            4, 2, [dx, dg, dx], dev_index)
        def plan_k1(x, grad):
            y = torch.empty((COUT, CIN_G, KD, KH, KW), dtype=BO, device=dev)
            k1_call(x, grad, y)
            return y
        return plan_k1

    # ---- prepad flags / shapes ----
    use_gpad = (WO != WC * BK) or (not gc) or (x.dtype != grad.dtype)
    need_xpad = not (xc and DP == D and HP == H and WSTRIDE == W
                     and PAD_F == 0 and PAD_T == 0 and PAD_L == 0)
    xp_shape = (N, CIN, DP, HP, WSTRIDE)
    gp_shape = (COUT, R * WC, BK)

    if WSTRIDE > 96:
        pBR, pBW, pNW = 16, 128, 8
    elif WSTRIDE <= 64:
        pBR, pBW, pNW = 16, 64, 4
    else:
        pBR, pBW, pNW = 16, 32, 4
    pNCH = (WSTRIDE + pBW - 1) // pBW
    gBR, gNW = 32, 4
    NX0 = CIN * N * DP
    NX1 = (HP + pBR - 1) // pBR
    NG1 = (R * WC + gBR - 1) // gBR

    # dummy allocations for kernel compilation (kept in closure-free plan build)
    xp0 = torch.empty(xp_shape, dtype=BO, device=dev) if need_xpad else x
    gp0 = torch.empty(gp_shape, dtype=BO, device=dev) if use_gpad else grad
    y0 = torch.empty((COUT, CIN_G, KD, KH, KW), dtype=BO, device=dev)

    xs = x.stride()
    gs = grad.stride()
    prep_call = None
    if need_xpad and use_gpad:
        prep_call = _make_launcher(
            _prep_xg_tile, (NX0 * NX1 + COUT * NG1,), [x, xp0, grad, gp0],
            [N, CIN, D, H, W, DP, HP, WSTRIDE, PAD_F, PAD_T, PAD_L,
             xs[0], xs[1], xs[2], xs[3],
             COUT, DO, HO, WO, R, gs[0], gs[1], gs[2], gs[3],
             NX0, NX1, NG1],
            [xs[4], pBW, pBR, pNCH, gs[4], WC, BK, gBR],
            pNW, 2, [dx, dx, dg, dx], dev_index)

        def prep(x, grad, xp, gp):
            prep_call(x, xp, grad, gp)
    elif need_xpad:
        prep_call = _make_launcher(
            _prep_x_tile, (NX0, NX1), [x, xp0],
            [N, CIN, D, H, W, DP, HP, WSTRIDE, PAD_F, PAD_T, PAD_L,
             xs[0], xs[1], xs[2], xs[3]],
            [xs[4], pBW, pBR, pNCH],
            pNW, 2, [dx, dx], dev_index)

        def prep(x, grad, xp, gp):
            prep_call(x, xp)
    elif use_gpad:
        prep_call = _make_launcher(
            _prep_g_tile, (COUT, NG1), [grad, gp0],
            [N, COUT, DO, HO, WO, R, gs[0], gs[1], gs[2], gs[3]],
            [gs[4], WC, BK, gBR],
            gNW, 2, [dg, dx], dev_index)

        def prep(x, grad, xp, gp):
            prep_call(grad, gp)
    else:
        def prep(x, grad, xp, gp):
            pass

    # ---- tiny output path ----
    tiny_path = total_out <= 128 and R * WC * BK >= 512
    if tiny_path:
        tiny_call = _make_launcher(
            _tiny_output_kernel, (total_out,), [xp0, grad, gp0, y0],
            [N, CIN, CIN_G, COUT_G, DO, HO, WO,
             DP, HP, WSTRIDE, SD, SH, DD, DH, DW, KD, KH, KW, KVOL, NDIM, R,
             GROUPS, RWC_BK],
            [BK, WC, SW, use_gpad],
            4, 2, [dx, dg, dx, dx], dev_index)

        def plan_tiny(x, grad):
            xp = torch.empty(xp_shape, dtype=BO, device=dev) if need_xpad else x
            gp = torch.empty(gp_shape, dtype=BO, device=dev) if use_gpad else grad
            prep(x, grad, xp, gp)
            y = torch.empty((COUT, CIN_G, KD, KH, KW), dtype=BO, device=dev)
            tiny_call(xp, grad, gp, y)
            return y
        return plan_tiny

    # ---- general path ----
    partial0 = torch.empty((SPLITS, PST), dtype=torch.float32, device=dev) if SPLITS > 1         else torch.empty(1, dtype=torch.float32, device=dev)
    wg_call = _make_launcher(
        _wgrad_kernel, (GROUPS * cfg["num_m"] * cfg["num_n"] * SPLITS,),
        [xp0, grad, gp0, y0, partial0],
        [N, CIN, CIN_G, COUT_G,
         D, H, W, DP, HP, WSTRIDE,
         DO, HO, WO,
         SD, SH, DD, DH, DW,
         KD, KH, KW, KVOL, NDIM, R,
         GROUPS, RWC_BK, rps, PST,
         cfg["num_n"], cfg["num_m"], SPLITS],
        [BM, BN, BK, WC, SW, use_gpad, SPLITS > 1],
        warps, stages, [dx, dg, dx, dx, "torch.float32"], dev_index)
    red_call = None
    if SPLITS > 1:
        BLOCK = 256
        if total_out >= 8192:
            BLOCK = 1024
        if total_out >= 131072:
            BLOCK = 2048
        red_warps = max(1, min(8, BLOCK // 256))
        red_call = _make_launcher(
            _splitk_reduce, ((total_out + BLOCK - 1) // BLOCK,), [partial0, y0],
            [total_out, PST, SPLITS], [BLOCK],
            red_warps, 2, ["torch.float32", dx], dev_index)

    def plan_general(x, grad):
        xp = torch.empty(xp_shape, dtype=BO, device=dev) if need_xpad else x
        gp = torch.empty(gp_shape, dtype=BO, device=dev) if use_gpad else grad
        prep(x, grad, xp, gp)
        y = torch.empty((COUT, CIN_G, KD, KH, KW), dtype=BO, device=dev)
        if SPLITS > 1:
            partial = torch.empty((SPLITS, PST), dtype=torch.float32, device=dev)
        else:
            partial = torch.empty(1, dtype=torch.float32, device=dev)
        wg_call(xp, grad, gp, y, partial)
        if red_call is not None:
            red_call(partial, y)
        return y
    return plan_general


def conv_3d_backprop_filter(x, grad, strides, pads, dilations, groups=1, filter_size=None):
    if filter_size is None:
        raise ValueError("filter_size is required")
    N, CIN, D, H, W = x.shape
    _, COUT, DO, HO, WO = grad.shape
    SD, SH, SW = int(strides[0]), int(strides[1]), int(strides[2])
    PAD_F, PAD_B, PAD_T, PAD_BOT, PAD_L, PAD_R = (int(pads[0]), int(pads[1]), int(pads[2]),
                                                  int(pads[3]), int(pads[4]), int(pads[5]))
    DD, DH, DW = int(dilations[0]), int(dilations[1]), int(dilations[2])
    GROUPS = int(groups)
    COUT_F, CIN_G, KD, KH, KW = (int(filter_size[0]), int(filter_size[1]), int(filter_size[2]),
                                 int(filter_size[3]), int(filter_size[4]))
    dev = x.device
    dev_index = dev.index if dev.index is not None else 0
    xc = x.is_contiguous()
    gc = grad.is_contiguous()
    if xc and gc:
        sk = None
    elif xc:
        sk = (None, grad.stride())
    elif gc:
        sk = (x.stride(), None)
    else:
        sk = (x.stride(), grad.stride())
    pkey = (N, CIN, D, H, W, COUT, DO, HO, WO,
            SD, SH, SW, PAD_F, PAD_B, PAD_T, PAD_BOT, PAD_L, PAD_R, DD, DH, DW,
            GROUPS, COUT_F, CIN_G, KD, KH, KW, x.dtype, grad.dtype,
            xc, gc, sk, x.data_ptr() & 15, grad.data_ptr() & 15, dev_index)
    plan = _PLAN_CACHE.get(pkey)
    if plan is None:
        plan = _build_plan(x, grad, N, CIN, D, H, W, COUT, DO, HO, WO,
                           SD, SH, SW, PAD_F, PAD_B, PAD_T, PAD_BOT, PAD_L, PAD_R,
                           DD, DH, DW, GROUPS, COUT_F, CIN_G, KD, KH, KW)
        _PLAN_CACHE[pkey] = plan
    return plan(x, grad)
