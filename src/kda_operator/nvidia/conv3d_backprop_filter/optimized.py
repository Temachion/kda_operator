#!/usr/bin/env python3
"""Strict-Triton Conv3DBackpropFilter candidate v2 for local NVIDIA RTX 5090.

Key changes vs v1:
  * xp channel-last padded layout now pads CP_G to a whole multiple of BN
    (CP_G = NSUB*BN), so the main kernel's B loads are ALWAYS unmasked.
  * grad is either read directly (only when wo is an exact multiple of BK,
    COUT_G is a multiple of BM and last-dim stride is 1) or pre-padded into
    gp [G*COUT_PAD_G, ROWS*WC*BK] so the main kernel's A loads are ALWAYS
    unmasked.  Unmasked loads let Triton emit cp.async / pipelined loads and
    vectorized accesses.
  * compensated (Kahan) fp32 accumulation is a per-config flag KAHAN; the
    split-K reduction always uses Kahan.
"""
import torch
import triton
import triton.language as tl
from triton.runtime import driver as _triton_driver
import weakref

_RAW_STREAM = _triton_driver.active.get_current_stream
_PLAN_CACHE = {}
_SCRATCH = {}
_LAST = [None]


def _scratch(slot, stream, dev_index, dev, dtype, elems):
    key = (slot, stream, dev_index, dtype, elems)
    buf = _SCRATCH.get(key)
    if buf is None:
        buf = torch.empty((elems,), dtype=dtype, device=dev)
        if len(_SCRATCH) >= 64:
            _SCRATCH.pop(next(iter(_SCRATCH)))
        _SCRATCH[key] = buf
    return buf


# ============================================================================
# Prep kernels
# ============================================================================
@triton.jit
def _prep_x_cl(
    x_ptr, xp_ptr,
    D, H, W, DP, HP, WSTRIDE, PAD_F, PAD_T, PAD_L,
    xs0, xs1, xs2, xs3, xs4,
    GROUPS, CIN_G, CP_G,
    BW: tl.constexpr, BC: tl.constexpr,
):
    row = tl.program_id(0)
    nw = tl.program_id(1)
    nc = tl.program_id(2)
    ih = row % HP
    t = row // HP
    id_ = t % DP
    t = t // DP
    g = t % GROUPS
    n = t // GROUPS
    iw = nw * BW + tl.arange(0, BW)
    cg = nc * BC + tl.arange(0, BC)
    src_id = id_ - PAD_F
    src_ih = ih - PAD_T
    src_iw = iw - PAD_L
    ok_dh = (src_id >= 0) & (src_id < D) & (src_ih >= 0) & (src_ih < H)
    ok_w = (iw < WSTRIDE) & (src_iw >= 0) & (src_iw < W)
    ok_c = cg < CIN_G
    mask_ld = (ok_w & ok_dh)[:, None] & ok_c[None, :]
    src = (x_ptr + n * xs0 + g * CIN_G * xs1
           + cg[None, :] * xs1
           + src_id * xs2 + src_ih * xs3
           + src_iw[:, None] * xs4)
    val = tl.load(src, mask=mask_ld, other=0.0)
    dst = xp_ptr + row * (WSTRIDE * CP_G) + iw[:, None] * CP_G + cg[None, :]
    tl.store(dst, val, mask=(iw < WSTRIDE)[:, None] & (cg < CP_G)[None, :])


@triton.jit
def _prep_g(
    g_ptr, gp_ptr,
    ROWS, WC, DO, HO, WO, COUT_G, COUT_PAD_G,
    gs0, gs1, gs2, gs3, gs4,
    BK: tl.constexpr, BR: tl.constexpr,
):
    co_pad = tl.program_id(0)
    g = co_pad // COUT_PAD_G
    co_l = co_pad - g * COUT_PAD_G
    nchunks = ROWS * WC
    c0 = tl.program_id(1) * BR + tl.arange(0, BR)
    cmask = c0 < nchunks
    r = c0 // WC
    wc = c0 - r * WC
    r = tl.where(cmask, r, 0)
    n = r // (DO * HO)
    rem = r - n * (DO * HO)
    do = rem // HO
    ho = rem - do * HO
    rk = tl.arange(0, BK)
    wo = wc[:, None] * BK + rk[None, :]
    valid = cmask[:, None] & (co_l < COUT_G) & (wo < WO)
    src = (g_ptr + n[:, None] * gs0 + (g * COUT_G + co_l) * gs1
           + do[:, None] * gs2 + ho[:, None] * gs3 + wo * gs4)
    v = tl.load(src, mask=valid, other=0.0)
    dst = gp_ptr + (co_pad * ROWS * WC + c0[:, None]) * BK + rk[None, :]
    tl.store(dst, v, mask=cmask[:, None])


# ============================================================================
# Main implicit-GEMM wgrad kernel (unmasked loads, optional Kahan)
# ============================================================================
@triton.jit
def _wgrad_kernel(
    xp_ptr, g_ptr, gp_ptr, y_ptr, partial_ptr,
    CIN_G, COUT_G, DO, HO, WO,
    ROWS, RPS, NDIM_OUT, PST,
    KVOL, KH, KW, GROUPS,
    SD, SH, SW, DD, DH, DW,
    sN_x, sG_x, sD_x, sH_x, sW_x,
    gs0, gs1, gs2, gs3, gs4,
    A_STRIDE,
    NUM_M, NSUB,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, WC: tl.constexpr,
    SPLIT: tl.constexpr, USE_GPAD: tl.constexpr, KAHAN: tl.constexpr,
):
    pid = tl.program_id(0)
    n_tile = pid % (KVOL * NSUB)
    t = pid // (KVOL * NSUB)
    m_tile = t % NUM_M
    t = t // NUM_M
    g = t % GROUPS
    sk = t // GROUPS

    tap = n_tile // NSUB
    nsub = n_tile - tap * NSUB
    kd = tap // (KH * KW)
    rem = tap - kd * (KH * KW)
    kh = rem // KW
    kw = rem - kh * KW

    m_idx = m_tile * BM + tl.arange(0, BM)
    col = nsub * BN + tl.arange(0, BN)
    co_g = g * COUT_G + m_idx
    m_ok = m_idx < COUT_G
    n_ok = col < CIN_G
    rk = tl.arange(0, BK)

    if SPLIT:
        r_start = sk * RPS
        r_end = tl.minimum(r_start + RPS, ROWS)
    else:
        r_start = 0
        r_end = ROWS

    r = r_start
    n = r // (DO * HO)
    remr = r - n * (DO * HO)
    do = remr // HO
    ho = remr - do * HO

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if KAHAN:
        comp = tl.zeros((BM, BN), dtype=tl.float32)

    xg_base = g * sG_x + (kd * DD) * sD_x + (kh * DH) * sH_x + (kw * DW) * sW_x
    co_pad = m_tile * BM + tl.arange(0, BM)
    gp_base = (g * (NUM_M * BM) + co_pad[:, None]) * A_STRIDE

    for r in range(r_start, r_end):
        x_row = xp_ptr + xg_base + n * sN_x + (do * SD) * sD_x + (ho * SH) * sH_x
        if USE_GPAD:
            a_row = gp_ptr + gp_base + (r * WC) * BK
        else:
            a_row = g_ptr + n * gs0 + do * gs2 + ho * gs3
        for wc in tl.static_range(WC):
            if USE_GPAD:
                a_ptrs = a_row + wc * BK + rk[None, :]
            else:
                a_ptrs = a_row + co_g[:, None] * gs1 + (wc * BK + rk)[None, :] * gs4
            b_ptrs = (x_row + (wc * BK * SW) * sW_x
                      + rk[:, None] * (SW * sW_x) + col[None, :])
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            if KAHAN:
                p = tl.dot(a, b)
                yk = p - comp
                sk_ = acc + yk
                comp = (sk_ - acc) - yk
                acc = sk_
            else:
                acc = tl.dot(a, b, acc)
        ho += 1
        wrap_h = ho == HO
        ho = tl.where(wrap_h, 0, ho)
        do += tl.where(wrap_h, 1, 0)
        wrap_d = do == DO
        do = tl.where(wrap_d, 0, do)
        n += tl.where(wrap_d, 1, 0)

    out_off = co_g[:, None] * NDIM_OUT + col[None, :] * KVOL + tap
    out_mask = m_ok[:, None] & n_ok[None, :]
    if SPLIT:
        tl.store(partial_ptr + sk * PST + out_off, acc, mask=out_mask)
    else:
        tl.store(y_ptr + out_off, acc.to(y_ptr.dtype.element_ty), mask=out_mask)


@triton.jit
def _wgrad_direct_kernel(
    x_ptr, g_ptr, y_ptr, partial_ptr,
    CIN_G, COUT_G, D, H, W, DO, HO, WO,
    ROWS, RPS, NDIM_OUT, PST,
    KVOL, KH, KW, GROUPS,
    SD, SH, SW, DD, DH, DW, PAD_F, PAD_T, PAD_L,
    xs0, xs1, xs2, xs3, xs4,
    gs0, gs1, gs2, gs3, gs4,
    NUM_M, NSUB,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, WC: tl.constexpr,
    SPLIT: tl.constexpr, KAHAN: tl.constexpr,
    A_FULL_M: tl.constexpr, A_FULL_K: tl.constexpr, B_FULL: tl.constexpr,
):
    pid = tl.program_id(0)
    n_tile = pid % (KVOL * NSUB)
    t = pid // (KVOL * NSUB)
    m_tile = t % NUM_M
    t = t // NUM_M
    g = t % GROUPS
    sk = t // GROUPS
    tap = n_tile // NSUB
    nsub = n_tile - tap * NSUB
    kd = tap // (KH * KW)
    rem = tap - kd * (KH * KW)
    kh = rem // KW
    kw = rem - kh * KW

    m_idx = m_tile * BM + tl.arange(0, BM)
    col = nsub * BN + tl.arange(0, BN)
    co_g = g * COUT_G + m_idx
    x_chan = g * CIN_G + col
    m_ok = m_idx < COUT_G
    n_ok = col < CIN_G
    rk = tl.arange(0, BK)

    if SPLIT:
        r_start = sk * RPS
        r_end = tl.minimum(r_start + RPS, ROWS)
    else:
        r_start = 0
        r_end = ROWS
    r = r_start
    n = r // (DO * HO)
    remr = r - n * (DO * HO)
    do = remr // HO
    ho = remr - do * HO

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if KAHAN:
        comp = tl.zeros((BM, BN), dtype=tl.float32)

    for _r in range(r_start, r_end):
        id_ = do * SD + kd * DD - PAD_F
        ih = ho * SH + kh * DH - PAD_T
        row_ok = (id_ >= 0) & (id_ < D) & (ih >= 0) & (ih < H)
        x_row = x_ptr + n * xs0 + id_ * xs2 + ih * xs3
        g_row = g_ptr + n * gs0 + do * gs2 + ho * gs3
        for wc in tl.static_range(WC):
            wo = wc * BK + rk
            iw = wo * SW + kw * DW - PAD_L
            a_ptrs = g_row + co_g[:, None] * gs1 + wo[None, :] * gs4
            b_ptrs = x_row + x_chan[None, :] * xs1 + iw[:, None] * xs4
            if A_FULL_M and A_FULL_K:
                a = tl.load(a_ptrs)
            elif A_FULL_M:
                a = tl.load(a_ptrs, mask=(wo < WO)[None, :], other=0.0)
            elif A_FULL_K:
                a = tl.load(a_ptrs, mask=m_ok[:, None], other=0.0)
            else:
                a = tl.load(a_ptrs, mask=m_ok[:, None] & (wo < WO)[None, :],
                            other=0.0)
            if B_FULL:
                b = tl.load(b_ptrs)
            else:
                bm = ((row_ok & (iw >= 0) & (iw < W) & (wo < WO))[:, None]
                      & n_ok[None, :])
                b = tl.load(b_ptrs, mask=bm, other=0.0)
            if KAHAN:
                p = tl.dot(a, b)
                yk = p - comp
                sk_ = acc + yk
                comp = (sk_ - acc) - yk
                acc = sk_
            else:
                acc = tl.dot(a, b, acc)
        ho += 1
        wrap_h = ho == HO
        ho = tl.where(wrap_h, 0, ho)
        do += tl.where(wrap_h, 1, 0)
        wrap_d = do == DO
        do = tl.where(wrap_d, 0, do)
        n += tl.where(wrap_d, 1, 0)

    out_off = co_g[:, None] * NDIM_OUT + col[None, :] * KVOL + tap
    out_mask = m_ok[:, None] & n_ok[None, :]
    if SPLIT:
        tl.store(partial_ptr + sk * PST + out_off, acc, mask=out_mask)
    else:
        tl.store(y_ptr + out_off, acc.to(y_ptr.dtype.element_ty), mask=out_mask)


@triton.jit
def _reduce_kahan(partial_ptr, y_ptr, total, PST, SPLITS,
                  BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    comp = tl.zeros([BLOCK], dtype=tl.float32)
    for s in range(0, SPLITS):
        v = tl.load(partial_ptr + s * PST + offs, mask=mask, other=0.0)
        yk = v - comp
        sk = acc + yk
        comp = (sk - acc) - yk
        acc = sk
    tl.store(y_ptr + offs, acc.to(y_ptr.dtype.element_ty), mask=mask)


# ============================================================================
# 1x1x1 / stride1 / pads0 / dilation1 / tiny-output reduction
# ============================================================================
@triton.jit
def _k1_kernel(
    x_ptr, g_ptr, y_ptr,
    N, D, H, W, CIN_G, COUT_G, GROUPS,
    xs0, xs1, xs2, xs3, xs4,
    gs0, gs1, gs2, gs3, gs4,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    ci = pid % CIN_G
    co = pid // CIN_G
    g = co // COUT_G
    xc = g * CIN_G + ci
    x_base = x_ptr + xc * xs1
    g_base = g_ptr + co * gs1
    acc = tl.zeros([BLOCK_W], dtype=tl.float32)
    comp = tl.zeros([BLOCK_W], dtype=tl.float32)
    for n in range(0, N):
        for d in range(0, D):
            for h in range(0, H):
                for w0 in range(0, W, BLOCK_W):
                    wo = w0 + tl.arange(0, BLOCK_W)
                    m = wo < W
                    a = tl.load(g_base + n * gs0 + d * gs2 + h * gs3 + wo * gs4,
                                mask=m, other=0.0)
                    b = tl.load(x_base + n * xs0 + d * xs2 + h * xs3 + wo * xs4,
                                mask=m, other=0.0)
                    p = a.to(tl.float32) * b.to(tl.float32)
                    yk = p - comp
                    sk = acc + yk
                    comp = (sk - acc) - yk
                    acc = sk
    tl.store(y_ptr + pid, tl.sum(acc).to(y_ptr.dtype.element_ty))


@triton.jit
def _k1_flat_kernel(
    x_ptr, g_ptr, y_ptr,
    N, S, CIN_G, COUT_G,
    xs0, xs1, gs0, gs1,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    ci = pid % CIN_G
    co = pid // CIN_G
    g = co // COUT_G
    xc = g * CIN_G + ci
    x_base = x_ptr + xc * xs1
    g_base = g_ptr + co * gs1
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    comp = tl.zeros([BLOCK], dtype=tl.float32)
    for n in range(0, N):
        xr = x_base + n * xs0
        gr = g_base + n * gs0
        for s0 in range(0, S, BLOCK):
            i = s0 + offs
            m = i < S
            a = tl.load(gr + i, mask=m, other=0.0)
            b = tl.load(xr + i, mask=m, other=0.0)
            p = a.to(tl.float32) * b.to(tl.float32)
            yk = p - comp
            sk = acc + yk
            comp = (sk - acc) - yk
            acc = sk
    tl.store(y_ptr + pid, tl.sum(acc).to(y_ptr.dtype.element_ty))


# ============================================================================
# Config / plan
# ============================================================================
def _next_pow2(x):
    p = 1
    while p < x:
        p *= 2
    return p


_TUNED = {
    (2, 32, 16, 32, 32, 64, 14, 30, 30, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 64, 32, 3, 3, 3, 'torch.float16'): {'BM': 64, 'BN': 32, 'BK': 32, 'warps': 4, 'stages': 3, 'SPLITS': 7, 'KAHAN': True, 'DIRECT': False},
    (3, 32, 16, 32, 32, 64, 16, 32, 32, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 64, 32, 3, 3, 3, 'torch.float16'): {'BM': 64, 'BN': 32, 'BK': 32, 'warps': 4, 'stages': 3, 'SPLITS': 12, 'KAHAN': True, 'DIRECT': False},
    (2, 64, 8, 64, 64, 128, 8, 64, 64, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 128, 64, 5, 5, 5, 'torch.bfloat16'): {'BM': 64, 'BN': 64, 'BK': 64, 'warps': 4, 'stages': 4, 'SPLITS': 4, 'KAHAN': True, 'DIRECT': False},
    (4, 64, 16, 32, 32, 128, 8, 16, 16, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 128, 64, 3, 3, 3, 'torch.float16'): {'BM': 64, 'BN': 64, 'BK': 16, 'warps': 8, 'stages': 3, 'SPLITS': 6, 'KAHAN': True, 'DIRECT': False},
    (2, 64, 8, 32, 32, 128, 6, 30, 30, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 128, 64, 3, 3, 3, 'torch.bfloat16'): {'BM': 128, 'BN': 64, 'BK': 32, 'warps': 8, 'stages': 3, 'SPLITS': 6, 'KAHAN': True, 'DIRECT': False},
    (2, 128, 4, 16, 16, 256, 4, 16, 16, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 256, 128, 1, 1, 1, 'torch.bfloat16'): {'BM': 16, 'BN': 16, 'BK': 16, 'warps': 4, 'stages': 3, 'SPLITS': 4, 'KAHAN': False, 'DIRECT': True},
    (3, 31, 15, 31, 31, 63, 15, 31, 31, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 63, 31, 3, 3, 3, 'torch.float16'): {'BM': 64, 'BN': 32, 'BK': 32, 'warps': 4, 'stages': 3, 'SPLITS': 12, 'KAHAN': False, 'DIRECT': False},
    (2, 63, 7, 61, 61, 127, 7, 61, 61, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 127, 63, 3, 3, 3, 'torch.float16'): {'BM': 128, 'BN': 64, 'BK': 64, 'warps': 8, 'stages': 3, 'SPLITS': 6, 'KAHAN': False, 'DIRECT': False},
    (3, 47, 5, 23, 23, 95, 3, 12, 12, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 95, 47, 3, 3, 3, 'torch.bfloat16'): {'BM': 64, 'BN': 32, 'BK': 16, 'warps': 4, 'stages': 3, 'SPLITS': 2, 'KAHAN': False, 'DIRECT': True},
    (5, 97, 7, 43, 43, 195, 5, 41, 41, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 195, 97, 3, 3, 3, 'torch.float16'): {'BM': 64, 'BN': 128, 'BK': 16, 'warps': 4, 'stages': 3, 'SPLITS': 3, 'KAHAN': False, 'DIRECT': False},
    (2, 33, 17, 33, 33, 65, 17, 33, 33, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 65, 33, 3, 3, 3, 'torch.float16'): {'BM': 32, 'BN': 64, 'BK': 16, 'warps': 4, 'stages': 3, 'SPLITS': 8, 'KAHAN': False, 'DIRECT': False},
    (3, 7, 13, 13, 13, 14, 13, 13, 13, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 14, 7, 3, 3, 3, 'torch.bfloat16'): {'BM': 16, 'BN': 16, 'BK': 16, 'warps': 4, 'stages': 3, 'SPLITS': 8, 'KAHAN': False, 'DIRECT': True},
    (2, 31, 15, 31, 31, 63, 15, 31, 31, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 63, 31, 3, 3, 3, 'torch.bfloat16'): {'BM': 64, 'BN': 32, 'BK': 32, 'warps': 4, 'stages': 3, 'SPLITS': 8, 'KAHAN': False, 'DIRECT': False},
    (2, 11, 5, 13, 17, 22, 5, 13, 17, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 22, 11, 3, 3, 3, 'torch.float16'): {'BM': 32, 'BN': 16, 'BK': 32, 'warps': 4, 'stages': 3, 'SPLITS': 2, 'KAHAN': False, 'DIRECT': True},
    (4, 63, 7, 31, 31, 127, 7, 31, 31, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 127, 63, 3, 3, 3, 'torch.bfloat16'): {'BM': 128, 'BN': 64, 'BK': 32, 'warps': 8, 'stages': 3, 'SPLITS': 6, 'KAHAN': False, 'DIRECT': False},
    (2, 32, 8, 16, 16, 32, 8, 16, 16, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 32, 16, 3, 3, 3, 'torch.float16'): {'BM': 16, 'BN': 16, 'BK': 16, 'warps': 4, 'stages': 3, 'SPLITS': 4, 'KAHAN': False, 'DIRECT': True},
    (2, 128, 8, 64, 64, 256, 8, 64, 64, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 256, 128, 5, 5, 5, 'torch.bfloat16'): {'BM': 64, 'BN': 128, 'BK': 64, 'warps': 4, 'stages': 3, 'SPLITS': 2, 'KAHAN': True, 'DIRECT': False},
    (2, 64, 16, 128, 128, 128, 16, 128, 128, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 128, 64, 3, 3, 3, 'torch.float16'): {'BM': 128, 'BN': 64, 'BK': 128, 'warps': 8, 'stages': 3, 'SPLITS': 12, 'KAHAN': True, 'DIRECT': False},
    (2, 128, 16, 64, 64, 256, 14, 62, 62, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 256, 128, 3, 3, 3, 'torch.float16'): {'BM': 64, 'BN': 128, 'BK': 64, 'warps': 4, 'stages': 3, 'SPLITS': 3, 'KAHAN': False, 'DIRECT': False},
}


def _shape_key(N, CIN, D, H, W, COUT, DO, HO, WO,
               SD, SH, SW, pf, pb, ht, hb, wl, wr, dd, dh, dw, groups,
               COUT_F, CIN_G, KD, KH, KW, dtype):
    return (N, CIN, D, H, W, COUT, DO, HO, WO,
            SD, SH, SW, pf, pb, ht, hb, wl, wr, dd, dh, dw, groups,
            COUT_F, CIN_G, KD, KH, KW, str(dtype))


def _default_cfg(N, CIN, D, H, W, COUT, DO, HO, WO,
                 SD, SH, SW, pf, pb, ht, hb, wl, wr, dd, dh, dw, groups,
                 COUT_F, CIN_G, KD, KH, KW, dtype):
    KVOL = KD * KH * KW
    COUT_G = COUT_F // groups
    if CIN_G >= 96:
        BN = 128
    elif CIN_G >= 48:
        BN = 64
    elif CIN_G >= 24:
        BN = 32
    else:
        BN = 16
    if COUT_G <= 16:
        BM = 16
    elif COUT_G <= 32:
        BM = 32
    elif COUT_G <= 64:
        BM = 64
    else:
        BM = 64
    BK = max(16, min(128, _next_pow2(WO)))
    WC = (WO + BK - 1) // BK
    warps = 8 if BM * BN >= 4096 else 4
    stages = 3
    ROWS = N * DO * HO
    NUM_M = (COUT_G + BM - 1) // BM
    NSUB = (CIN_G + BN - 1) // BN
    base = groups * NUM_M * KVOL * NSUB
    if base >= 170:
        splits = 1
    else:
        splits = (170 + base - 1) // base
        splits = min(splits, 32, max(1, ROWS // 8))
    rps = (ROWS + splits - 1) // splits
    splits = (ROWS + rps - 1) // rps
    return dict(BM=BM, BN=BN, BK=BK, WC=WC, warps=warps, stages=stages,
                splits=splits, rps=rps, CP_G=NSUB * BN, NSUB=NSUB,
                NUM_M=NUM_M, ROWS=ROWS, KVOL=KVOL, COUT_G=COUT_G,
                KAHAN=True)


def _select_cfg(*args):
    key = _shape_key(*args)
    ov = _TUNED.get(key)
    if ov is None:
        return key, _default_cfg(*args)
    cfg = _default_cfg(*args)
    cfg.update(ov)
    CIN_G = args[23]
    cfg["WC"] = (args[8] + cfg["BK"] - 1) // cfg["BK"]
    cfg["NSUB"] = (CIN_G + cfg["BN"] - 1) // cfg["BN"]
    cfg["CP_G"] = cfg["NSUB"] * cfg["BN"]
    cfg["NUM_M"] = (cfg["COUT_G"] + cfg["BM"] - 1) // cfg["BM"]
    if "SPLITS" in ov:
        cfg["splits"] = int(ov["SPLITS"])
    ROWS = cfg["ROWS"]
    rps = (ROWS + cfg["splits"] - 1) // cfg["splits"]
    cfg["rps"] = rps
    cfg["splits"] = (ROWS + rps - 1) // rps
    return key, cfg


class _Step:
    __slots__ = ("fn", "grid", "ce", "ce_vals", "warps", "stages", "entry", "tail")

    def __init__(self, fn, grid, ce, warps, stages):
        self.fn = fn
        self.grid = grid
        self.ce = ce
        self.ce_vals = tuple(ce.values())
        self.warps = warps
        self.stages = stages
        self.entry = None
        self.tail = None


def _launch_step(step, args, stream):
    ent = step.entry
    g = step.grid
    if ent is None:
        k = step.fn[g](*args, **step.ce, num_warps=step.warps,
                       num_stages=step.stages)
        launcher = k.run
        raw = getattr(launcher, "launch", None)
        ann = getattr(launcher, "arg_annotations", None)
        sig = getattr(launcher, "kernel_signature", None)
        ok = (
            raw is not None and ann is not None and sig is not None
            and not getattr(launcher, "gsan_enabled", False)
            and int(getattr(launcher, "global_scratch_size", 0) or 0) == 0
            and int(getattr(launcher, "profile_scratch_size", 0) or 0) == 0
        )
        if ok:
            step.entry = (raw, bool(launcher.launch_cooperative_grid),
                          bool(launcher.launch_pdl), k.function,
                          k.packed_metadata, ann, sig, k, step.ce_vals)
        else:
            step.entry = ("run", launcher, k.function, k.packed_metadata,
                          k, step.ce_vals)
        return
    if ent[0] == "run":
        _, run, f, pm, _k, cvals = ent
        run(g[0], g[1], g[2], stream, f, pm, None, None, None,
            *(tuple(args) + cvals))
        return
    raw, coop, pdl, f, pm, ann, sig, _k, cvals = ent
    raw(g[0], g[1], g[2], stream, f, coop, pdl, pm, None, None, None,
        None, None, ann, sig, list(args) + list(cvals))


def _make_fast(specs, need_gpad, xp_elems, gp_elems, partial_elems,
               out_shape, BO, dev, dev_index):
    """Build a fast launcher for repeated calls with the same plan/inputs.

    `specs` is a list of (step, tensor_slot_names, tail) in execution order.
    Returns None whenever a required kernel entry is not yet a native raw
    launcher (first call / fallback launcher), so the caller falls back to the
    slow plan path.
    """
    loc = {"st": None, "xp": None, "gp": None, "partial": None}

    def fast(x, grad):
        entries = []
        for step, slots, tail in specs:
            ent = step.entry
            if ent is None or ent[0] == "run":
                return None
            entries.append(ent)
        st = _RAW_STREAM(dev_index)
        if loc["st"] != st:
            loc["xp"] = _scratch("xp", st, dev_index, dev, BO, xp_elems)
            loc["gp"] = (_scratch("gp", st, dev_index, dev, BO, gp_elems)
                         if need_gpad else None)
            loc["partial"] = (_scratch("partial", st, dev_index, dev,
                                       torch.float32, partial_elems)
                              if partial_elems else None)
            loc["st"] = st
        xp = loc["xp"]
        gp_t = loc["gp"] if need_gpad else grad
        partial = loc["partial"] if partial_elems else None
        y = torch.empty(out_shape, dtype=BO, device=dev)
        vals = {"x": x, "grad": grad, "y": y, "xp": xp, "gp": gp_t,
                "partial": partial if partial is not None else y}
        for (step, slots, tail), ent in zip(specs, entries):
            raw, coop, pdl, f, pm, ann, sig, _k, _cv = ent
            g = step.grid
            args = [vals[s] for s in slots]
            args.extend(tail)
            raw(g[0], g[1], g[2], st, f, coop, pdl, pm, None, None, None,
                None, None, ann, sig, args)
        return y
    return fast


def _build_plan(x, grad, N, CIN, D, H, W, COUT, DO, HO, WO,
                SD, SH, SW, pad_args, DD, DH, DW, groups,
                COUT_F, CIN_G, KD, KH, KW, cfg):
    pf, pb, ht, hb, wl, wr = pad_args
    KVOL = cfg["KVOL"]
    CP_G = cfg["CP_G"]
    COUT_G = cfg["COUT_G"]
    BO = x.dtype
    dev = x.device
    dev_index = dev.index if dev.index is not None else 0
    xs = x.stride()
    gs = grad.stride()

    k1_path = (
        KVOL == 1 and SD == 1 and SH == 1 and SW == 1
        and DD == 1 and DH == 1 and DW == 1
        and pf == 0 and pb == 0 and ht == 0 and hb == 0 and wl == 0 and wr == 0
        and COUT * CIN_G <= 1024
    )
    if k1_path:
        x_flat = (xs[4] == 1 and xs[3] == W and xs[2] == H * W)
        g_flat = (gs[4] == 1 and gs[3] == WO and gs[2] == HO * WO)
        if x_flat and g_flat:
            S = D * H * W
            BLOCK = min(1024, max(16, _next_pow2(S)))
            if BLOCK >= 512:
                kw = 4
            elif BLOCK >= 128:
                kw = 2
            else:
                kw = 1
            grid = (COUT * CIN_G, 1, 1)
            step = _Step(_k1_flat_kernel, grid, dict(BLOCK=BLOCK), kw, 2)
            sargs = (N, S, CIN_G, COUT_G,
                     xs[0], xs[1], gs[0], gs[1])
            step.tail = tuple(sargs) + step.ce_vals
            out_shape = (COUT, CIN_G, KD, KH, KW)

            def plan_k1(x, grad):
                y = torch.empty(out_shape, dtype=BO, device=dev)
                _launch_step(step, (x, grad, y) + sargs, _RAW_STREAM(dev_index))
                return y
            plan_k1._fast = _make_fast(
                [(step, ("x", "grad", "y"), step.tail)], False, 0, 0, 0,
                out_shape, BO, dev, dev_index)
            return plan_k1
        BW = max(16, min(256, _next_pow2(W)))
        grid = (COUT * CIN_G, 1, 1)
        step = _Step(_k1_kernel, grid, dict(BLOCK_W=BW), 4, 2)
        sargs = (N, D, H, W, CIN_G, COUT_G, groups,
                 xs[0], xs[1], xs[2], xs[3], xs[4],
                 gs[0], gs[1], gs[2], gs[3], gs[4])
        step.tail = tuple(sargs) + step.ce_vals
        out_shape = (COUT, CIN_G, KD, KH, KW)

        def plan_k1(x, grad):
            y = torch.empty(out_shape, dtype=BO, device=dev)
            _launch_step(step, (x, grad, y) + sargs, _RAW_STREAM(dev_index))
            return y
        plan_k1._fast = _make_fast(
            [(step, ("x", "grad", "y"), step.tail)], False, 0, 0, 0,
            out_shape, BO, dev, dev_index)
        return plan_k1

    if cfg.get("DIRECT", False):
        BM = cfg["BM"]
        BN = cfg["BN"]
        BK = cfg["BK"]
        WC = cfg["WC"]
        NSUB = cfg["NSUB"]
        NUM_M = cfg["NUM_M"]
        warps = cfg["warps"]
        stages = cfg["stages"]
        ROWS = cfg["ROWS"]
        RPS = cfg["rps"]
        SPLITS = cfg["splits"]
        KAHAN = cfg.get("KAHAN", True)
        total_out = COUT * CIN_G * KVOL
        PST = ((total_out + 127) // 128) * 128
        FULL_M = (COUT_G % BM == 0)
        FULL_K = (WO == WC * BK)
        pads_zero = (pf == 0 and pb == 0 and ht == 0 and hb == 0
                     and wl == 0 and wr == 0)
        B_FULL = pads_zero and FULL_K and (NSUB * BN == CIN_G)
        grid_blocks = groups * NUM_M * KVOL * NSUB * SPLITS
        wg_grid = (grid_blocks, 1, 1)
        wg_ce = dict(BM=BM, BN=BN, BK=BK, WC=WC, SPLIT=(SPLITS > 1),
                     KAHAN=KAHAN, A_FULL_M=FULL_M, A_FULL_K=FULL_K,
                     B_FULL=B_FULL)
        wg_rts = (CIN_G, COUT_G, D, H, W, DO, HO, WO,
                  ROWS, RPS, CIN_G * KVOL, PST,
                  KVOL, KH, KW, groups,
                  SD, SH, SW, DD, DH, DW, pf, ht, wl,
                  xs[0], xs[1], xs[2], xs[3], xs[4],
                  gs[0], gs[1], gs[2], gs[3], gs[4],
                  NUM_M, NSUB)
        wg_step = _Step(_wgrad_direct_kernel, wg_grid, wg_ce, warps, stages)
        wg_step.tail = tuple(wg_rts) + wg_step.ce_vals
        red_step = None
        red_rts = None
        if SPLITS > 1:
            BLOCK = 1024 if total_out >= 8192 else 256
            red_grid = ((total_out + BLOCK - 1) // BLOCK, 1, 1)
            red_step = _Step(_reduce_kahan, red_grid, dict(BLOCK=BLOCK), 4, 2)
            red_rts = (total_out, PST, SPLITS)
            red_step.tail = tuple(red_rts) + red_step.ce_vals
        out_shape = (COUT, CIN_G, KD, KH, KW)
        specs = [(wg_step, ("x", "grad", "y", "partial"), wg_step.tail)]
        if SPLITS > 1:
            specs.append((red_step, ("partial", "y"), red_step.tail))

        def plan_direct(x, grad):
            st = _RAW_STREAM(dev_index)
            y = torch.empty(out_shape, dtype=BO, device=dev)
            if SPLITS > 1:
                partial = _scratch("partial", st, dev_index, dev, torch.float32,
                                   SPLITS * PST)
                _launch_step(wg_step, (x, grad, y, partial) + wg_rts, st)
                _launch_step(red_step, (partial, y) + red_rts, st)
            else:
                _launch_step(wg_step, (x, grad, y, y) + wg_rts, st)
            return y
        plan_direct._fast = _make_fast(
            specs, False, 0, 0, SPLITS * PST if SPLITS > 1 else 0,
            out_shape, BO, dev, dev_index)
        return plan_direct

    DP = max(D + pf + pb, (DO - 1) * SD + (KD - 1) * DD + 1)
    HP = max(H + ht + hb, (HO - 1) * SH + (KH - 1) * DH + 1)
    WNEED = max(W + wl + wr, (cfg["WC"] * cfg["BK"] - 1) * SW + (KW - 1) * DW + 1)
    WSTRIDE = WNEED
    ROWS = cfg["ROWS"]
    RPS = cfg["rps"]
    SPLITS = cfg["splits"]
    BM = cfg["BM"]
    BN = cfg["BN"]
    BK = cfg["BK"]
    WC = cfg["WC"]
    NSUB = cfg["NSUB"]
    NUM_M = cfg["NUM_M"]
    warps = cfg["warps"]
    stages = cfg["stages"]
    KAHAN = cfg.get("KAHAN", True)

    COUT_PAD_G = NUM_M * BM
    total_out = COUT * CIN_G * KVOL
    PST = ((total_out + 127) // 128) * 128
    FULL_M = (COUT_G % BM == 0)
    FULL_K = (WO == WC * BK)
    need_gpad = (not FULL_K) or (not FULL_M) or (gs[4] != 1)

    sW_x = CP_G
    sH_x = WSTRIDE * CP_G
    sD_x = HP * sH_x
    sG_x = DP * sD_x
    sN_x = groups * sG_x
    xp_elems = N * groups * DP * HP * WSTRIDE * CP_G

    BC = min(64, _next_pow2(CP_G))
    BWp = 64
    prep_grid = (N * groups * DP * HP,
                 (WSTRIDE + BWp - 1) // BWp,
                 (CP_G + BC - 1) // BC)
    prep_step = _Step(_prep_x_cl, prep_grid, dict(BW=BWp, BC=BC), 4, 2)
    prep_rts = (D, H, W, DP, HP, WSTRIDE, pf, ht, wl,
                xs[0], xs[1], xs[2], xs[3], xs[4],
                groups, CIN_G, CP_G)

    gpad_step = None
    gp_elems = 0
    A_STRIDE = 0
    if need_gpad:
        A_STRIDE = ROWS * WC * BK
        gp_elems = groups * COUT_PAD_G * A_STRIDE
        gBR = 32
        gpad_grid = (groups * COUT_PAD_G, (ROWS * WC + gBR - 1) // gBR, 1)
        gpad_step = _Step(_prep_g, gpad_grid, dict(BK=BK, BR=gBR), 4, 2)
        gpad_rts = (ROWS, WC, DO, HO, WO, COUT_G, COUT_PAD_G,
                    gs[0], gs[1], gs[2], gs[3], gs[4])

    grid_blocks = groups * NUM_M * KVOL * NSUB * SPLITS
    wg_grid = (grid_blocks, 1, 1)
    wg_ce = dict(BM=BM, BN=BN, BK=BK, WC=WC, SPLIT=(SPLITS > 1),
                 USE_GPAD=need_gpad, KAHAN=KAHAN)
    wg_rts = (CIN_G, COUT_G, DO, HO, WO,
              ROWS, RPS, CIN_G * KVOL, PST,
              KVOL, KH, KW, groups,
              SD, SH, SW, DD, DH, DW,
              sN_x, sG_x, sD_x, sH_x, sW_x,
              gs[0], gs[1], gs[2], gs[3], gs[4],
              A_STRIDE,
              NUM_M, NSUB)
    wg_step = _Step(_wgrad_kernel, wg_grid, wg_ce, warps, stages)

    red_step = None
    if SPLITS > 1:
        BLOCK = 1024 if total_out >= 8192 else 256
        red_grid = ((total_out + BLOCK - 1) // BLOCK, 1, 1)
        red_step = _Step(_reduce_kahan, red_grid, dict(BLOCK=BLOCK), 4, 2)
        red_rts = (total_out, PST, SPLITS)

    out_shape = (COUT, CIN_G, KD, KH, KW)
    prep_step.tail = tuple(prep_rts) + prep_step.ce_vals
    specs = [(prep_step, ("x", "xp"), prep_step.tail)]
    if need_gpad:
        gpad_step.tail = tuple(gpad_rts) + gpad_step.ce_vals
        specs.append((gpad_step, ("grad", "gp"), gpad_step.tail))
    wg_step.tail = tuple(wg_rts) + wg_step.ce_vals
    if SPLITS > 1:
        red_step.tail = tuple(red_rts) + red_step.ce_vals
        specs.append((wg_step, ("xp", "grad", "gp", "y", "partial"),
                      wg_step.tail))
        specs.append((red_step, ("partial", "y"), red_step.tail))
    else:
        specs.append((wg_step, ("xp", "grad", "gp", "y", "y"), wg_step.tail))

    def plan_general(x, grad):
        st = _RAW_STREAM(dev_index)
        xp = _scratch("xp", st, dev_index, dev, BO, xp_elems)
        y = torch.empty(out_shape, dtype=BO, device=dev)
        _launch_step(prep_step, (x, xp) + prep_rts, st)
        if need_gpad:
            gp = _scratch("gp", st, dev_index, dev, BO, gp_elems)
            _launch_step(gpad_step, (grad, gp) + gpad_rts, st)
        else:
            gp = grad
        if SPLITS > 1:
            partial = _scratch("partial", st, dev_index, dev, torch.float32, SPLITS * PST)
            _launch_step(wg_step, (xp, grad, gp, y, partial) + wg_rts, st)
            _launch_step(red_step, (partial, y) + red_rts, st)
        else:
            _launch_step(wg_step, (xp, grad, gp, y, y) + wg_rts, st)
        return y
    plan_general._fast = _make_fast(
        specs, need_gpad, xp_elems, gp_elems,
        SPLITS * PST if SPLITS > 1 else 0,
        out_shape, BO, dev, dev_index)
    return plan_general


def conv_3d_backprop_filter(
    x: torch.Tensor,
    grad: torch.Tensor,
    strides: list,
    pads: list,
    dilations: list,
    groups: int = 1,
    filter_size: list = None,
) -> torch.Tensor:
    last = _LAST[0]
    if last is not None:
        lx, lg, lattrs, lfast, lxal, lgal, lshape, lgshape = last
        if (lx() is x and lg() is grad
                and x.shape == lshape and grad.shape == lgshape
                and (x.data_ptr() & 15) == lxal
                and (grad.data_ptr() & 15) == lgal
                and strides == lattrs[0] and pads == lattrs[1]
                and dilations == lattrs[2] and groups == lattrs[3]
                and filter_size == lattrs[4]):
            y = lfast(x, grad)
            if y is not None:
                return y
    if filter_size is None:
        raise ValueError("filter_size is required (proto.yaml declares it as a required attr)")
    if not (isinstance(x, torch.Tensor) and isinstance(grad, torch.Tensor)):
        raise TypeError("x and grad must be torch.Tensor")
    if x.dim() != 5 or grad.dim() != 5:
        raise ValueError("x and grad must be 5-D tensors")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"unsupported dtype {x.dtype}")
    if grad.dtype != x.dtype:
        raise ValueError("grad dtype must equal x dtype")
    if not x.is_cuda or grad.device != x.device:
        raise ValueError("x and grad must be on the same CUDA device")
    if len(strides) != 3 or len(pads) != 6 or len(dilations) != 3 or len(filter_size) != 5:
        raise ValueError("invalid attrs")

    N, CIN, D, H, W = x.shape
    _, COUT, DO, HO, WO = grad.shape
    SD, SH, SW = int(strides[0]), int(strides[1]), int(strides[2])
    pf, pb, ht, hb, wl, wr = (int(pads[0]), int(pads[1]), int(pads[2]),
                              int(pads[3]), int(pads[4]), int(pads[5]))
    DD, DH, DW = int(dilations[0]), int(dilations[1]), int(dilations[2])
    groups = int(groups)
    COUT_F, CIN_G, KD, KH, KW = (int(filter_size[0]), int(filter_size[1]),
                                 int(filter_size[2]), int(filter_size[3]),
                                 int(filter_size[4]))
    dev = x.device
    dev_index = dev.index if dev.index is not None else 0
    xs = x.stride()
    gs = grad.stride()
    pkey = (N, CIN, D, H, W, COUT, DO, HO, WO,
            SD, SH, SW, pf, pb, ht, hb, wl, wr, DD, DH, DW, groups,
            COUT_F, CIN_G, KD, KH, KW, x.dtype,
            xs, gs, x.data_ptr() & 15, grad.data_ptr() & 15, dev_index)
    plan = _PLAN_CACHE.get(pkey)
    if plan is None:
        key, cfg = _select_cfg(N, CIN, D, H, W, COUT, DO, HO, WO,
                               SD, SH, SW, pf, pb, ht, hb, wl, wr,
                               DD, DH, DW, groups, COUT_F, CIN_G, KD, KH, KW,
                               x.dtype)
        plan = _build_plan(x, grad, N, CIN, D, H, W, COUT, DO, HO, WO,
                           SD, SH, SW, (pf, pb, ht, hb, wl, wr), DD, DH, DW,
                           groups, COUT_F, CIN_G, KD, KH, KW, cfg)
        _PLAN_CACHE[pkey] = plan
    y = plan(x, grad)
    fast = getattr(plan, "_fast", None)
    if fast is not None:
        _LAST[0] = (weakref.ref(x), weakref.ref(grad),
                    (list(strides), list(pads), list(dilations), int(groups),
                     list(filter_size)), fast,
                    x.data_ptr() & 15, grad.data_ptr() & 15,
                    x.shape, grad.shape)
    return y
