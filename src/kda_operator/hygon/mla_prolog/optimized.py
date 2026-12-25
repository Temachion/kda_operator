"""Optimized strict-Triton MlaProlog for Hygon BW1000 (gfx936, FlagTree 3.6).

All device math is Triton:
  * x @ w_dq, x @ w_dkv_kr : bf16 tensor-core dot with fp32 accumulation
  * c_q RMSNorm             : fp32 math; pre-splits c_q into fp16 hi/mid
                              (scaled 2-part) and bf16 3-part buffers
  * q_c = c_q @ W_uq_qc     : fp16 2-part scaled dot (2 tensor dots)
  * query_rope              : bf16 3-part dot + fused RoPE epilogue
  * query = q_c @ W_uk      : fp16 hi/lo dot (2 tensor dots)
  * c_kv RMSNorm + k_rope   : one fused fp32 row kernel

The compiled kernels are launched through their pre-bound FlagTree HIP
launchers (metadata cached per specialization key) so per-launch host cost
drops from ~28 us to ~4 us.  Only compiled launch metadata is cached: no
tensor results, no input-derived tensors and no stream handles are cached.
"""

from typing import Tuple

import torch
import triton
import triton.language as tl
from triton.runtime import driver as _triton_driver

_GET_STREAM = _triton_driver.active.get_current_stream
_LAUNCH_CACHE = {}


# ---------------------------------------------------------------------------
# Raw launcher binding
# ---------------------------------------------------------------------------
def _bind(kernel, key, args, grid, num_warps, num_stages, opts=None):
    entry = _LAUNCH_CACHE.get(key)
    if entry is None:
        kwargs = {} if opts is None else dict(opts)
        ck = kernel.warmup(*args, grid=grid, num_warps=num_warps,
                           num_stages=num_stages, **kwargs)
        ck._init_handles()
        run = ck.run
        entry = (run.launch, run.launch_cooperative_grid,
                 run.profile_scratch_size or None, ck.function,
                 ck.packed_metadata, ck)
        _LAUNCH_CACHE[key] = entry
    return entry


def _launch(kernel, key, args, grid, num_warps, num_stages, dev, aligned, opts=None):
    if not aligned:
        kwargs = {} if opts is None else dict(opts)
        kernel[grid](*args, num_warps=num_warps, num_stages=num_stages, **kwargs)
        return
    entry = _LAUNCH_CACHE.get(key)
    if entry is None:
        entry = _bind(kernel, key, args, grid, num_warps, num_stages, opts)
    launch, coop, scratch, fn, md, _ck = entry
    gx, gy, gz = grid[0], (grid[1] if len(grid) > 1 else 1), (grid[2] if len(grid) > 2 else 1)
    launch(coop, gx, gy, gz, _GET_STREAM(dev), fn, scratch, md,
           None, None, None, *args)


def _aligned16(*tensors):
    for t in tensors:
        if (t.data_ptr() & 15) != 0:
            return False
    return True


def _icat(value):
    """Mirror Triton's integer specialization: 1 is constexpr, %16==0 is D, else i32."""
    if value == 1:
        return 1
    if value % 16 == 0:
        return 2
    return 0


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
@triton.jit
def _gemm_bf16_kernel(
    A, B, C, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """C[M,N] fp32 = A[M,K] bf16 @ B[K,N] bf16 (contiguous row-major)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_idx = k0 + offs_k
        km = k_idx < K
        a = tl.load(A + offs_m[:, None] * K + k_idx[None, :],
                    mask=mask_m[:, None] & km[None, :], other=0.0)
        b = tl.load(B + k_idx[:, None] * N + offs_n[None, :],
                    mask=km[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _rmsnorm_cq_split_kernel(
    X, G, HI16, MID16, B0, B1, B2,
    M, K, eps, BLOCK_K: tl.constexpr,
):
    """c_q = gamma*x/sqrt(mean(x^2)+eps) in fp32, then split for fp16x2/bf16x3 dots."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_K)
    mask = cols < K
    off = row * K + cols
    x = tl.load(X + off, mask=mask, other=0.0)
    g = tl.load(G + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / K
    rms = tl.sqrt(mean_sq + eps)
    y = tl.div_rn(g * x, rms)

    hi = y.to(tl.float16)
    r = y - hi.to(tl.float32)
    mid = (r * 2048.0).to(tl.float16)

    b0 = y.to(tl.bfloat16)
    r1 = y - b0.to(tl.float32)
    b1 = r1.to(tl.bfloat16)
    r2 = r1 - b1.to(tl.float32)
    b2 = r2.to(tl.bfloat16)

    tl.store(HI16 + off, hi, mask=mask)
    tl.store(MID16 + off, mid, mask=mask)
    tl.store(B0 + off, b0, mask=mask)
    tl.store(B1 + off, b1, mask=mask)
    tl.store(B2 + off, b2, mask=mask)


@triton.jit
def _gemm_qc_kernel(
    AH, AL, W, C, M, NH, K,
    BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, DR: tl.constexpr,
):
    """q_c[M,NH,D] fp32 = c_q[M,K] @ W_uq_qc(head columns), fp16x2 scaled dot."""
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, D)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    row_stride = NH * (D + DR)
    w_col = h * (D + DR) + offs_n
    acc1 = tl.zeros((BM, D), dtype=tl.float32)
    acc2 = tl.zeros((BM, D), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_idx = k0 + offs_k
        km = k_idx < K
        ah = tl.load(AH + offs_m[:, None] * K + k_idx[None, :],
                     mask=mask_m[:, None] & km[None, :], other=0.0)
        al = tl.load(AL + offs_m[:, None] * K + k_idx[None, :],
                     mask=mask_m[:, None] & km[None, :], other=0.0)
        b = tl.load(W + k_idx[:, None] * row_stride + w_col[None, :],
                    mask=km[:, None], other=0.0).to(tl.float16)
        acc1 = tl.dot(ah, b, acc1)
        acc2 = tl.dot(al, b, acc2)
    out = acc1 + acc2 * (1.0 / 2048.0)
    tl.store(C + offs_m[:, None] * (NH * D) + h * D + offs_n[None, :], out,
             mask=mask_m[:, None])


@triton.jit
def _gemm_qc2_kernel(
    AH, AL, W, C, M, NH, K,
    BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, DR: tl.constexpr,
):
    """Two heads per tile: q_c[M,NH,D] = c_q @ W_uq_qc, fp16x2 scaled dot."""
    pid_m = tl.program_id(0)
    hh = tl.program_id(1)
    h0 = hh * 2
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, 2 * D)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    row_stride = NH * (D + DR)
    head_off = offs_n // D
    d_off = offs_n % D
    w_col = (h0 + head_off) * (D + DR) + d_off
    acc1 = tl.zeros((BM, 2 * D), dtype=tl.float32)
    acc2 = tl.zeros((BM, 2 * D), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_idx = k0 + offs_k
        km = k_idx < K
        ah = tl.load(AH + offs_m[:, None] * K + k_idx[None, :],
                     mask=mask_m[:, None] & km[None, :], other=0.0)
        al = tl.load(AL + offs_m[:, None] * K + k_idx[None, :],
                     mask=mask_m[:, None] & km[None, :], other=0.0)
        b = tl.load(W + k_idx[:, None] * row_stride + w_col[None, :],
                    mask=km[:, None], other=0.0).to(tl.float16)
        acc1 = tl.dot(ah, b, acc1)
        acc2 = tl.dot(al, b, acc2)
    out = acc1 + acc2 * (1.0 / 2048.0)
    tl.store(C + offs_m[:, None] * (NH * D) + (h0 + head_off)[None, :] * D + d_off[None, :],
             out, mask=mask_m[:, None])


@triton.jit
def _gemm_rope_kernel(
    A0, A1, A2, W, COS, SIN, OUT, M, NH, K,
    BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, DR: tl.constexpr,
    HALF: tl.constexpr,
):
    """query_rope = RoPE(c_q @ W_uq_qr_rope), bf16x3 dot + fused epilogue."""
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    cols = tl.arange(0, DR)
    j = tl.arange(0, HALF)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    row_stride = NH * (D + DR)
    w_col = h * (D + DR) + D + cols
    # Leading term with Kahan compensation, residual terms in a separate
    # fp32 accumulator (measured raw dot error 4e-5 vs 3.4e-4 plain fp32).
    acc = tl.zeros((BM, DR), dtype=tl.float32)
    comp = tl.zeros((BM, DR), dtype=tl.float32)
    lo = tl.zeros((BM, DR), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_idx = k0 + offs_k
        km = k_idx < K
        a0 = tl.load(A0 + offs_m[:, None] * K + k_idx[None, :],
                     mask=mask_m[:, None] & km[None, :], other=0.0)
        a1 = tl.load(A1 + offs_m[:, None] * K + k_idx[None, :],
                     mask=mask_m[:, None] & km[None, :], other=0.0)
        a2 = tl.load(A2 + offs_m[:, None] * K + k_idx[None, :],
                     mask=mask_m[:, None] & km[None, :], other=0.0)
        b = tl.load(W + k_idx[:, None] * row_stride + w_col[None, :],
                    mask=km[:, None], other=0.0)
        p0 = tl.dot(a0, b)
        y = p0 - comp
        t = acc + y
        comp = (t - acc) - y
        acc = t
        lo = tl.dot(a1, b, lo)
        lo = tl.dot(a2, b, lo)
    acc = acc + lo

    acc3 = tl.reshape(acc, (BM, 2, HALF))
    accp = tl.permute(acc3, (0, 2, 1))
    x1, x2 = tl.split(accp)
    cs = offs_m[:, None] * DR + j[None, :]
    cos1 = tl.load(COS + cs, mask=mask_m[:, None], other=0.0).to(tl.float32)
    cos2 = tl.load(COS + cs + HALF, mask=mask_m[:, None], other=0.0).to(tl.float32)
    sin1 = tl.load(SIN + cs, mask=mask_m[:, None], other=0.0).to(tl.float32)
    sin2 = tl.load(SIN + cs + HALF, mask=mask_m[:, None], other=0.0).to(tl.float32)
    y1 = x1 * cos1 - x2 * sin1
    y2 = x2 * cos2 + x1 * sin2
    yj = tl.join(y1, y2)
    yp = tl.permute(yj, (0, 2, 1))
    y = tl.reshape(yp, (BM, DR))
    tl.store(OUT + offs_m[:, None] * (NH * DR) + h * DR + cols[None, :],
             y.to(tl.bfloat16), mask=mask_m[:, None])


@triton.jit
def _gemm_rope2_kernel(
    A0, A1, A2, W, COS, SIN, OUT, M, NH, K,
    BM: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, DR: tl.constexpr,
    HALF: tl.constexpr,
):
    """Two heads per tile: RoPE(c_q @ W_uq_qr_rope), Kahan bf16x3 dot + fused epilogue."""
    pid_m = tl.program_id(0)
    hh = tl.program_id(1)
    h0 = hh * 2
    offs_m = pid_m * BM + tl.arange(0, BM)
    ncols = tl.arange(0, 2 * DR)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    row_stride = NH * (D + DR)
    hoff = ncols // DR
    doff = ncols % DR
    w_col = (h0 + hoff) * (D + DR) + D + doff
    acc = tl.zeros((BM, 2 * DR), dtype=tl.float32)
    comp = tl.zeros((BM, 2 * DR), dtype=tl.float32)
    lo = tl.zeros((BM, 2 * DR), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_idx = k0 + offs_k
        km = k_idx < K
        a0 = tl.load(A0 + offs_m[:, None] * K + k_idx[None, :],
                     mask=mask_m[:, None] & km[None, :], other=0.0)
        a1 = tl.load(A1 + offs_m[:, None] * K + k_idx[None, :],
                     mask=mask_m[:, None] & km[None, :], other=0.0)
        a2 = tl.load(A2 + offs_m[:, None] * K + k_idx[None, :],
                     mask=mask_m[:, None] & km[None, :], other=0.0)
        b = tl.load(W + k_idx[:, None] * row_stride + w_col[None, :],
                    mask=km[:, None], other=0.0)
        p0 = tl.dot(a0, b)
        y = p0 - comp
        t = acc + y
        comp = (t - acc) - y
        acc = t
        lo = tl.dot(a1, b, lo)
        lo = tl.dot(a2, b, lo)
    acc = acc + lo
    acc4 = tl.reshape(acc, (BM, 2, 2, HALF))
    accp = tl.permute(acc4, (0, 1, 3, 2))
    x1, x2 = tl.split(accp)
    j = tl.arange(0, HALF)
    cs = offs_m[:, None] * DR + j[None, :]
    cos1 = tl.load(COS + cs, mask=mask_m[:, None], other=0.0).to(tl.float32)[:, None, :]
    cos2 = tl.load(COS + cs + HALF, mask=mask_m[:, None], other=0.0).to(tl.float32)[:, None, :]
    sin1 = tl.load(SIN + cs, mask=mask_m[:, None], other=0.0).to(tl.float32)[:, None, :]
    sin2 = tl.load(SIN + cs + HALF, mask=mask_m[:, None], other=0.0).to(tl.float32)[:, None, :]
    y1 = x1 * cos1 - x2 * sin1
    y2 = x2 * cos2 + x1 * sin2
    yj = tl.join(y1, y2)
    yp = tl.permute(yj, (0, 1, 3, 2))
    y = tl.reshape(yp, (BM, 2 * DR))
    tl.store(OUT + offs_m[:, None] * (NH * DR) + (h0 + hoff)[None, :] * DR + doff[None, :],
             y.to(tl.bfloat16), mask=mask_m[:, None])


@triton.jit
def _gemm_wuk_kernel(
    QC, W, OUT, M, NH,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    D: tl.constexpr, HCKV: tl.constexpr,
):
    """query[M,NH,HCKV] bf16 = q_c[M,NH,D] @ W_uk[NH,D,HCKV], fp16 hi/lo dot."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    h = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < HCKV
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, D, BK):
        k_idx = k0 + offs_k
        km = k_idx < D
        q = tl.load(QC + offs_m[:, None] * (NH * D) + h * D + k_idx[None, :],
                    mask=mask_m[:, None] & km[None, :], other=0.0).to(tl.float32)
        hi = q.to(tl.float16)
        lo = (q - hi.to(tl.float32)).to(tl.float16)
        b = tl.load(W + h * (D * HCKV) + k_idx[:, None] * HCKV + offs_n[None, :],
                    mask=km[:, None] & mask_n[None, :], other=0.0).to(tl.float16)
        acc = tl.dot(hi, b, acc)
        acc = tl.dot(lo, b, acc)
    tl.store(OUT + offs_m[:, None] * (NH * HCKV) + h * HCKV + offs_n[None, :],
             acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _rmsnorm_ckv_rope_kernel(
    DKV, G, COS, SIN, CKV, KROPE,
    M, width, eps,
    HCKV: tl.constexpr, DR: tl.constexpr, HALF: tl.constexpr,
):
    """Fused c_kv RMSNorm (bf16 out) and k_rope (bf16 out) from fp32 dkv rows."""
    row = tl.program_id(0)
    cols = tl.arange(0, HCKV)
    j = tl.arange(0, HALF)
    base = row * width
    x = tl.load(DKV + base + cols)
    g = tl.load(G + cols).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / HCKV
    rms = tl.sqrt(mean_sq + eps)
    y = tl.div_rn(g * x, rms)
    tl.store(CKV + row * HCKV + cols, y.to(tl.bfloat16))

    kr = base + HCKV
    x1 = tl.load(DKV + kr + j)
    x2 = tl.load(DKV + kr + HALF + j)
    cs = row * DR + j
    cos1 = tl.load(COS + cs).to(tl.float32)
    cos2 = tl.load(COS + cs + HALF).to(tl.float32)
    sin1 = tl.load(SIN + cs).to(tl.float32)
    sin2 = tl.load(SIN + cs + HALF).to(tl.float32)
    y1 = x1 * cos1 - x2 * sin1
    y2 = x2 * cos2 + x1 * sin2
    ko = row * DR + j
    tl.store(KROPE + ko, y1.to(tl.bfloat16))
    tl.store(KROPE + ko + HALF, y2.to(tl.bfloat16))


# ---------------------------------------------------------------------------
# Launch helpers
# ---------------------------------------------------------------------------
def _gemm_bf16_launch(A, B, C, M, N, K, cfg, tag):
    BM, BN, BK, nw, ns = cfg
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    args = (A, B, C, M, N, K, BM, BN, BK)
    key = (tag, A.dtype, B.dtype, C.dtype, _icat(M), _icat(N),
           _icat(K), BM, BN, BK, nw, ns, A.device.index)
    _launch(_gemm_bf16_kernel, key, args, grid, nw, ns, A.device.index,
            _aligned16(A, B, C))


def _pick_xdq_cfg(M):
    if M <= 32:
        return (16, 64, 128, 4, 2)
    if M <= 64:
        return (32, 64, 256, 4, 2)
    if M <= 128:
        return (64, 64, 128, 4, 2)
    if M <= 192:
        return (64, 64, 256, 8, 2)
    return (128, 64, 64, 4, 2)


def _pick_wdkv_cfg(M):
    if M <= 128:
        return (16, 64, 128, 4, 2)
    return (32, 64, 64, 4, 2)


def _pick_wuk_cfg(M):
    if M <= 16:
        return (16, 64, 64)
    if M <= 64:
        return (32, 128, 32)
    return (32, 256, 16)


def _pick_bm(M):
    if M <= 16:
        return 16
    if M <= 32:
        return 32
    return 64


# ---------------------------------------------------------------------------
# Contract entry
# ---------------------------------------------------------------------------
def mla_prolog(
    token_x: torch.Tensor,
    w_dq: torch.Tensor,
    w_uq_qr: torch.Tensor,
    w_uk: torch.Tensor,
    w_dkv_kr: torch.Tensor,
    rmsnorm_gamma_cq: torch.Tensor,
    rmsnorm_gamma_ckv: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    n_heads: int,
    rmsnorm_epsilon_cq: float = 1e-5,
    rmsnorm_epsilon_ckv: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    token_x = token_x.contiguous()
    w_dq = w_dq.contiguous()
    w_uq_qr = w_uq_qr.contiguous()
    w_uk = w_uk.contiguous()
    w_dkv_kr = w_dkv_kr.contiguous()
    rmsnorm_gamma_cq = rmsnorm_gamma_cq.contiguous()
    rmsnorm_gamma_ckv = rmsnorm_gamma_ckv.contiguous()
    rope_sin = rope_sin.contiguous()
    rope_cos = rope_cos.contiguous()

    B, S, He = token_x.shape
    M = B * S
    NH = int(n_heads)
    Hcq = w_dq.shape[1]
    D = w_uk.shape[1]
    Hckv = w_uk.shape[2]
    Dr = rope_cos.shape[-1]
    half = Dr // 2
    dev = token_x.device
    dev_idx = token_x.device.index or 0

    x2d = token_x.reshape(M, He)
    dkv_width = Hckv + Dr

    # fp32 GEMM outputs / RMSNorm input
    c_q_raw = torch.empty((M, Hcq), dtype=torch.float32, device=dev)
    dkv = torch.empty((M, dkv_width), dtype=torch.float32, device=dev)

    # c_q split buffers
    c_q_hi = torch.empty((M, Hcq), dtype=torch.float16, device=dev)
    c_q_mid = torch.empty((M, Hcq), dtype=torch.float16, device=dev)
    c_q_b0 = torch.empty((M, Hcq), dtype=torch.bfloat16, device=dev)
    c_q_b1 = torch.empty((M, Hcq), dtype=torch.bfloat16, device=dev)
    c_q_b2 = torch.empty((M, Hcq), dtype=torch.bfloat16, device=dev)

    q_c = torch.empty((M, NH, D), dtype=torch.float32, device=dev)
    query = torch.empty((B, S, NH, Hckv), dtype=torch.bfloat16, device=dev)
    query_rope = torch.empty((B, S, NH, Dr), dtype=torch.bfloat16, device=dev)
    c_kv = torch.empty((B, S, Hckv), dtype=torch.bfloat16, device=dev)
    k_rope = torch.empty((B, S, Dr), dtype=torch.bfloat16, device=dev)

    # 1) c_q_raw = token_x @ w_dq
    _gemm_bf16_launch(x2d, w_dq, c_q_raw, M, Hcq, He, _pick_xdq_cfg(M), "xdq")

    # 2) dkv = token_x @ w_dkv_kr
    _gemm_bf16_launch(x2d, w_dkv_kr, dkv, M, dkv_width, He, _pick_wdkv_cfg(M), "wdkv")

    # 3) c_q RMSNorm + precision splits
    block_k_cq = triton.next_power_of_2(Hcq)
    grid_rms = (M,)
    args_rms = (c_q_raw, rmsnorm_gamma_cq, c_q_hi, c_q_mid,
                c_q_b0, c_q_b1, c_q_b2, M, Hcq, float(rmsnorm_epsilon_cq),
                block_k_cq)
    key_rms = ("rmscq", _icat(Hcq), _icat(M), float(rmsnorm_epsilon_cq),
               block_k_cq, 8, dev_idx)
    _launch(_rmsnorm_cq_split_kernel, key_rms, args_rms, grid_rms, 8, 2,
            dev_idx, _aligned16(c_q_raw, rmsnorm_gamma_cq, c_q_hi, c_q_mid,
                                c_q_b0, c_q_b1, c_q_b2))

    # 4) q_c = c_q @ W_uq_qc (per head, fp16x2 scaled; two-head tiles for large M)
    bm = _pick_bm(M)
    if M >= 120 and NH % 2 == 0:
        bm_qc, bk_qc = 128, 64
        grid_qc = (triton.cdiv(M, bm_qc), NH // 2)
        args_qc = (c_q_hi, c_q_mid, w_uq_qr, q_c, M, NH, Hcq, bm_qc, bk_qc, D, Dr)
        key_qc = ("qc2", _icat(M), _icat(NH), _icat(Hcq), bm_qc, bk_qc, D, Dr, dev_idx)
        _launch(_gemm_qc2_kernel, key_qc, args_qc, grid_qc, 8, 2, dev_idx,
                _aligned16(c_q_hi, c_q_mid, w_uq_qr, q_c))
    else:
        grid_qc = (triton.cdiv(M, bm), NH)
        args_qc = (c_q_hi, c_q_mid, w_uq_qr, q_c, M, NH, Hcq, bm, 64, D, Dr)
        key_qc = ("qc", _icat(M), _icat(NH), _icat(Hcq), bm, 64, D, Dr, dev_idx)
        _launch(_gemm_qc_kernel, key_qc, args_qc, grid_qc, 4, 2, dev_idx,
                _aligned16(c_q_hi, c_q_mid, w_uq_qr, q_c))

    # 5) query_rope = RoPE(c_q @ W_uq_qr_rope) (bf16x3 + epilogue; two-head tiles for large M)
    qr_out = query_rope.reshape(M, NH, Dr)
    use_rope2 = False
    if use_rope2 and NH % 2 == 0:
        bm_rp = 128
        grid_rp = (triton.cdiv(M, bm_rp), NH // 2)
        args_rp = (c_q_b0, c_q_b1, c_q_b2, w_uq_qr, rope_cos, rope_sin, qr_out,
                   M, NH, Hcq, bm_rp, 64, D, Dr, half)
        key_rp = ("rope2", _icat(M), _icat(NH), _icat(Hcq), bm_rp, 64, D, Dr,
                  half, dev_idx)
        _launch(_gemm_rope2_kernel, key_rp, args_rp, grid_rp, 8, 2, dev_idx,
                _aligned16(c_q_b0, c_q_b1, c_q_b2, w_uq_qr, rope_cos, rope_sin, qr_out),
                opts={"enable_fp_fusion": False})
    else:
        grid_rp = (triton.cdiv(M, bm), NH)
        args_rp = (c_q_b0, c_q_b1, c_q_b2, w_uq_qr, rope_cos, rope_sin, qr_out,
                   M, NH, Hcq, bm, 64, D, Dr, half)
        key_rp = ("rope", _icat(M), _icat(NH), _icat(Hcq), bm, 64, D, Dr,
                  half, dev_idx)
        _launch(_gemm_rope_kernel, key_rp, args_rp, grid_rp, 4, 2, dev_idx,
                _aligned16(c_q_b0, c_q_b1, c_q_b2, w_uq_qr, rope_cos, rope_sin, qr_out),
                opts={"enable_fp_fusion": False})

    # 6) query = q_c @ W_uk (per head, fp16 hi/lo)
    bm_wuk, bn_wuk, bk_wuk = _pick_wuk_cfg(M)
    grid_wuk = (triton.cdiv(M, bm_wuk), triton.cdiv(Hckv, bn_wuk), NH)
    q_out = query.reshape(M, NH, Hckv)
    args_wuk = (q_c, w_uk, q_out, M, NH, bm_wuk, bn_wuk, bk_wuk, D, Hckv)
    key_wuk = ("wuk", _icat(M), _icat(NH), bm_wuk, bn_wuk, bk_wuk, D, Hckv,
               dev_idx)
    _launch(_gemm_wuk_kernel, key_wuk, args_wuk, grid_wuk, 4, 2, dev_idx,
            _aligned16(q_c, w_uk, q_out))

    # 7) fused c_kv RMSNorm + k_rope
    ckv_out = c_kv.reshape(M, Hckv)
    krope_out = k_rope.reshape(M, Dr)
    args_ckv = (dkv, rmsnorm_gamma_ckv, rope_cos, rope_sin, ckv_out, krope_out,
                M, dkv_width, float(rmsnorm_epsilon_ckv), Hckv, Dr, half)
    key_ckv = ("ckv", _icat(M), _icat(dkv_width), float(rmsnorm_epsilon_ckv),
               Hckv, Dr, half, dev_idx)
    _launch(_rmsnorm_ckv_rope_kernel, key_ckv, args_ckv, (M,), 4, 2,
            dev_idx, _aligned16(dkv, rmsnorm_gamma_ckv, rope_cos, rope_sin,
                                ckv_out, krope_out))

    return query, query_rope, c_kv, k_rope
