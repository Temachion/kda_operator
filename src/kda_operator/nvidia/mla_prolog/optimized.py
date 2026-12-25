"""MlaProlog single-file pure-Triton candidate (tuned for RTX 5090 sm_120).

Contract: CANNBench official-tasks v2.1.1 MlaProlog (bf16 inputs, fp32 intermediates,
4 contiguous bf16 outputs; supports N in {1,2,4,8,16,32,64,128}, He in {6144,7168,7680},
M = B*S <= 256).
Strategy: fused small-M path (M<=32): proj_fused + norms_fused + per-head fused
qc/rope/RoPE/W_uk (3 launches). Separate path (M>32): proj_fused + norms_fused +
tuned qc + tuned rope + tuned W_uk (5 launches, no reduce/apply launches).
torch is used only for allocation/metadata/launch; all compute is pure Triton.
"""
"""MlaProlog pure-Triton experimental candidate v2 (lead)."""
"""MlaProlog single-file pure-Triton candidate (lead integration of scout kernels).

Contract: CANNBench official-tasks v2.1.1 MlaProlog (bf16 inputs, fp32 intermediates,
4 contiguous bf16 outputs). torch is used only for allocation/metadata/launch.
"""
"""Pure-Triton kernels for MlaProlog on RTX 5090 (sm_120).

Numerical contract (established by lead's precision study + scout's real-kernel tests):
  * x @ W_dq, x @ W_dkv_kr: bf16 tl.dot with fp32 acc (products exact, fp32 accumulation)
  * c_q RMSNorm: fp32 (gamma * x / sqrt(mean(x^2)+eps))
  * c_q @ W_uq_qr qc columns: fp16 2-term split of fp32 c_q, W converted bf16->fp16 in-reg
  * c_q @ W_uq_qr rope columns: exact fp32 tl.dot(input_precision="ieee"), RoPE in fp32
  * q_c @ W_uk: fp16 2-term split of q_c, W converted bf16->fp16 in-reg
  * c_kv RMSNorm + k_rope: fp32
All kernels are strict Triton device code; torch is only used for allocation/launch.
"""
import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. skinny projection GEMM: X[M,K] bf16 @ W[K,N] bf16 -> P[SK, M, N] fp32
# ---------------------------------------------------------------------------
@triton.jit
def skinny_gemm_kernel(
    X, W, P,
    M, N,
    K: tl.constexpr, K_PER: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLIT_K: tl.constexpr, KAHAN: tl.constexpr = True,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    k0 = pid_k * K_PER
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    comp = tl.zeros((BM, BN), dtype=tl.float32)
    a_ptrs = X + offs_m[:, None] * K + (k0 + offs_k)[None, :]
    b_ptrs = W + (k0 + offs_k)[:, None] * N + offs_n[None, :]
    for k in tl.range(0, K_PER, BK):
        a = tl.load(a_ptrs + k, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs + k * N, mask=mask_n[None, :], other=0.0)
        part = tl.dot(a, b)
        y = part - comp
        t = acc + y
        comp = (t - acc) - y
        acc = t
    p = P + pid_k * M * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(p, acc, mask=mask_m[:, None] & mask_n[None, :])


# ---------------------------------------------------------------------------
# 2. c_q reduction + RMSNorm: P[SK, M, HCQ] fp32 -> c_q[M, HCQ] fp32
# ---------------------------------------------------------------------------
@triton.jit
def norm_cq_kernel(
    P, GAMMA, OUT,
    M, EPS,
    HCQ: tl.constexpr, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < HCQ
    x = tl.zeros((BLOCK,), dtype=tl.float32)
    c = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        part = tl.load(P + s * M * HCQ + row * HCQ + offs, mask=mask, other=0.0)
        y = part - c
        t = x + y
        c = (t - x) - y
        x = t
    g = tl.load(GAMMA + offs, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(x * x) / HCQ
    rms = tl.sqrt(ms + EPS)
    y = g * x / rms
    tl.store(OUT + row * HCQ + offs, y, mask=mask)


# ---------------------------------------------------------------------------
# 3. key-path epilogue: P_dkv[SK, M, 576] fp32 -> c_kv[M,512] bf16, k_rope[M,64] bf16
# ---------------------------------------------------------------------------
@triton.jit
def key_epilogue_kernel(
    P, GAMMA, SIN, COS, CKV_OUT, KROPE_OUT,
    M, EPS,
    HCKV: tl.constexpr, DR: tl.constexpr, SPLIT_K: tl.constexpr,
):
    row = tl.program_id(0)
    HD: tl.constexpr = DR // 2
    stride = HCKV + DR
    offs = tl.arange(0, 512)
    mask = offs < HCKV
    x = tl.zeros((512,), dtype=tl.float32)
    c = tl.zeros((512,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        part = tl.load(P + s * M * stride + row * stride + offs, mask=mask, other=0.0)
        y = part - c
        t = x + y
        c = (t - x) - y
        x = t
    g = tl.load(GAMMA + offs, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(x * x) / HCKV
    rms = tl.sqrt(ms + EPS)
    y = g * x / rms
    tl.store(CKV_OUT + row * HCKV + offs, y.to(tl.bfloat16), mask=mask)
    # rope on last DR=64 columns, split into two 32-wide halves
    h = tl.arange(0, HD)
    kr1 = tl.zeros((HD,), dtype=tl.float32)
    kr2 = tl.zeros((HD,), dtype=tl.float32)
    kc1 = tl.zeros((HD,), dtype=tl.float32)
    kc2 = tl.zeros((HD,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        base = P + s * M * stride + row * stride + HCKV
        p1 = tl.load(base + h)
        y = p1 - kc1
        t = kr1 + y
        kc1 = (t - kr1) - y
        kr1 = t
        p2 = tl.load(base + HD + h)
        y2 = p2 - kc2
        t2 = kr2 + y2
        kc2 = (t2 - kr2) - y2
        kr2 = t2
    c1 = tl.load(COS + row * DR + h).to(tl.float32)
    c2 = tl.load(COS + row * DR + HD + h).to(tl.float32)
    s1 = tl.load(SIN + row * DR + h).to(tl.float32)
    s2 = tl.load(SIN + row * DR + HD + h).to(tl.float32)
    y1 = kr1 * c1 - kr2 * s1
    y2 = kr2 * c2 + kr1 * s2
    tl.store(KROPE_OUT + row * DR + h, y1.to(tl.bfloat16))
    tl.store(KROPE_OUT + row * DR + HD + h, y2.to(tl.bfloat16))


# ---------------------------------------------------------------------------
# 4. qc GEMM: c_q[M,1536] fp32 @ W_qc (strided 128-col groups in W_uq_qr) -> q_c[M, N*128] fp32
#    fp16 2-term split of c_q; W bf16->fp16 in-register.
# ---------------------------------------------------------------------------
@triton.jit
def uq_qc_kernel(
    CQ, W, P,
    M, N,
    HCQ: tl.constexpr, WN: tl.constexpr, K_PER: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLIT_K: tl.constexpr, KAHAN: tl.constexpr = True,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    n0 = pid_n * BN
    head = n0 // 128
    sub = n0 % 128
    w_col = head * 192 + sub + offs_n
    k0 = pid_k * K_PER
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    comp = tl.zeros((BM, BN), dtype=tl.float32)
    a_ptrs = CQ + offs_m[:, None] * HCQ + (k0 + offs_k)[None, :]
    b_ptrs = W + (k0 + offs_k)[:, None] * WN + w_col[None, :]
    for k in tl.range(0, K_PER, BK):
        a = tl.load(a_ptrs + k, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs + k * WN)
        ah = a.to(tl.float16)
        al = ((a - ah.to(tl.float32)) * 2048.0).to(tl.float16)
        b16 = b.to(tl.float16)
        if KAHAN:
            part = tl.dot(ah, b16) + tl.dot(al, b16) * (1.0 / 2048.0)
            y = part - comp
            t = acc + y
            comp = (t - acc) - y
            acc = t
        else:
            t = tl.dot(al, b16)
            acc = tl.dot(ah, b16, acc + t * (1.0 / 2048.0))
    p = P + pid_k * M * (N * 128) + offs_m[:, None] * (N * 128) + n0 + offs_n[None, :]
    tl.store(p, acc, mask=mask_m[:, None])


# ---------------------------------------------------------------------------
# 5. rope-column GEMM + (optionally fused) RoPE epilogue
#    c_q[M,1536] @ W_rope cols -> query_rope[M,N,64] bf16 (fused) or partials fp32
#    MODE 0: exact fp32 tl.dot(input_precision="ieee")
#    MODE 1: 3-term bf16 tensor dots (scaled; experimental accuracy comparison)
# ---------------------------------------------------------------------------
@triton.jit
def uq_rope_kernel(
    CQ, W, SIN, COS, OUT,
    M, N,
    HCQ: tl.constexpr, WN: tl.constexpr, K_PER: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr,
    MODE: tl.constexpr, FUSE_ROPE: tl.constexpr, KAHAN: tl.constexpr = True,
):
    head = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    offs_j = tl.arange(0, 32)
    mask_m = offs_m < M
    w1_col = head * 192 + 128 + offs_j
    w2_col = head * 192 + 160 + offs_j
    k0 = pid_k * K_PER
    acc1 = tl.zeros((BM, 32), dtype=tl.float32)
    acc2 = tl.zeros((BM, 32), dtype=tl.float32)
    comp1 = tl.zeros((BM, 32), dtype=tl.float32)
    comp2 = tl.zeros((BM, 32), dtype=tl.float32)
    a_ptrs = CQ + offs_m[:, None] * HCQ + (k0 + offs_k)[None, :]
    w1_ptrs = W + (k0 + offs_k)[:, None] * WN + w1_col[None, :]
    w2_ptrs = W + (k0 + offs_k)[:, None] * WN + w2_col[None, :]
    for k in tl.range(0, K_PER, BK):
        a = tl.load(a_ptrs + k, mask=mask_m[:, None], other=0.0)
        b1 = tl.load(w1_ptrs + k * WN)
        b2 = tl.load(w2_ptrs + k * WN)
        if MODE == 0:
            b1f = b1.to(tl.float32)
            b2f = b2.to(tl.float32)
            t1 = tl.dot(a, b1f, input_precision="ieee")
            t2 = tl.dot(a, b2f, input_precision="ieee")
        else:
            # 3-term bf16 scaled split of fp32 c_q; W is exact bf16
            h = a.to(tl.bfloat16)
            r = a - h.to(tl.float32)
            m_ = (r * 256.0).to(tl.bfloat16)
            r2 = r - m_.to(tl.float32) * (1.0 / 256.0)
            l = (r2 * 65536.0).to(tl.bfloat16)
            t1 = tl.dot(h, b1) + tl.dot(m_, b1) * (1.0 / 256.0) + tl.dot(l, b1) * (1.0 / 65536.0)
            t2 = tl.dot(h, b2) + tl.dot(m_, b2) * (1.0 / 256.0) + tl.dot(l, b2) * (1.0 / 65536.0)
        if KAHAN:
            y1 = t1 - comp1
            s1 = acc1 + y1
            comp1 = (s1 - acc1) - y1
            acc1 = s1
            y2 = t2 - comp2
            s2 = acc2 + y2
            comp2 = (s2 - acc2) - y2
            acc2 = s2
        else:
            acc1 = acc1 + t1
            acc2 = acc2 + t2
    if FUSE_ROPE:
        mask_j = mask_m[:, None]
        c1 = tl.load(COS + offs_m[:, None] * 64 + offs_j[None, :], mask=mask_j, other=0.0).to(tl.float32)
        c2 = tl.load(COS + offs_m[:, None] * 64 + 32 + offs_j[None, :], mask=mask_j, other=0.0).to(tl.float32)
        s1 = tl.load(SIN + offs_m[:, None] * 64 + offs_j[None, :], mask=mask_j, other=0.0).to(tl.float32)
        s2 = tl.load(SIN + offs_m[:, None] * 64 + 32 + offs_j[None, :], mask=mask_j, other=0.0).to(tl.float32)
        y1 = acc1 * c1 - acc2 * s1
        y2 = acc2 * c2 + acc1 * s2
        obase = OUT + offs_m[:, None] * (N * 64) + head * 64
        tl.store(obase + offs_j[None, :], y1.to(tl.bfloat16), mask=mask_m[:, None])
        tl.store(obase + 32 + offs_j[None, :], y2.to(tl.bfloat16), mask=mask_m[:, None])
    else:
        obase = OUT + pid_k * M * (N * 64) + offs_m[:, None] * (N * 64) + head * 64
        tl.store(obase + offs_j[None, :], acc1, mask=mask_m[:, None])
        tl.store(obase + 32 + offs_j[None, :], acc2, mask=mask_m[:, None])


@triton.jit
def rope_apply_kernel(
    P, SIN, COS, OUT,
    M, N, SPLIT_K: tl.constexpr,
):
    """Reduce rope partials P[SK,M,N,64] fp32 and apply RoPE -> OUT[M,N,64] bf16."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = M * N
    # one program handles one (m, head) row of 64 values
    row = pid
    if row < total:
        m = row // N
        head = row % N
        offs_j = tl.arange(0, 32)
        x1 = tl.zeros((32,), dtype=tl.float32)
        x2 = tl.zeros((32,), dtype=tl.float32)
        k1 = tl.zeros((32,), dtype=tl.float32)
        k2 = tl.zeros((32,), dtype=tl.float32)
        base = m * (N * 64) + head * 64
        for s in tl.static_range(SPLIT_K):
            src = P + s * M * (N * 64) + base
            p1 = tl.load(src + offs_j)
            y = p1 - k1
            t = x1 + y
            k1 = (t - x1) - y
            x1 = t
            p2 = tl.load(src + 32 + offs_j)
            y2 = p2 - k2
            t2 = x2 + y2
            k2 = (t2 - x2) - y2
            x2 = t2
        c1 = tl.load(COS + m * 64 + offs_j).to(tl.float32)
        c2 = tl.load(COS + m * 64 + 32 + offs_j).to(tl.float32)
        s1 = tl.load(SIN + m * 64 + offs_j).to(tl.float32)
        s2 = tl.load(SIN + m * 64 + 32 + offs_j).to(tl.float32)
        y1 = x1 * c1 - x2 * s1
        y2 = x2 * c2 + x1 * s2
        tl.store(OUT + base + offs_j, y1.to(tl.bfloat16))
        tl.store(OUT + base + 32 + offs_j, y2.to(tl.bfloat16))


# ---------------------------------------------------------------------------
# 6. qc partial reduce (only when qc SPLIT_K > 1): P[SK,M,N*128] fp32 -> q_c[M,N*128] fp32
# ---------------------------------------------------------------------------
@triton.jit
def qc_reduce_kernel(
    P, OUT, M, NCOLS, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nblk = tl.cdiv(NCOLS, BLOCK)
    row = pid // nblk
    blk = pid % nblk
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < NCOLS
    x = tl.zeros((BLOCK,), dtype=tl.float32)
    c = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        part = tl.load(P + s * M * NCOLS + row * NCOLS + offs, mask=mask, other=0.0)
        y = part - c
        t = x + y
        c = (t - x) - y
        x = t
    tl.store(OUT + row * NCOLS + offs, x, mask=mask)


# ---------------------------------------------------------------------------
# 7. W_uk GEMM: q_c[M,N,128] fp32 @ W_uk[N,128,512] bf16 -> query[M,N,512] bf16
#    fp16 2-term split of q_c; W bf16->fp16 in register.
# ---------------------------------------------------------------------------
@triton.jit
def wuk_kernel(
    QC, W, OUT,
    M, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_t = tl.program_id(0)
    head = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    offs_n = pid_t * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    # A: q_c rows for this head, cols head*128 + 0..127
    a = tl.load(QC + offs_m[:, None] * (N * 128) + head * 128 + offs_k[None, :],
                mask=mask_m[:, None], other=0.0)
    ah = a.to(tl.float16)
    al = ((a - ah.to(tl.float32)) * 2048.0).to(tl.float16)
    # B: W_uk[head, k, n]
    b = tl.load(W + head * (128 * 512) + offs_k[:, None] * 512 + offs_n[None, :])
    b16 = b.to(tl.float16)
    t = tl.dot(al, b16)
    acc = tl.dot(ah, b16, t * (1.0 / 2048.0))
    o = OUT + offs_m[:, None] * (N * 512) + head * 512 + offs_n[None, :]
    tl.store(o, acc.to(tl.bfloat16), mask=mask_m[:, None])


# ---------------------------------------------------------------------------
# Persistent / fused variants added below as tuning proceeds.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 8. 64-wide rope GEMM (single dot per K block, Kahan) -> q_r_raw[M,N,64] fp32
#    Used with rope_apply_kernel(SPLIT_K=1) to apply RoPE in a separate tiny pass.
# ---------------------------------------------------------------------------
@triton.jit
def uq_rope64_kernel(
    CQ, W, OUT,
    M, N,
    HCQ: tl.constexpr, WN: tl.constexpr, K_PER: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr,
    MODE: tl.constexpr, KAHAN: tl.constexpr = True,
):
    head = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    offs_j = tl.arange(0, 64)
    mask_m = offs_m < M
    w_col = head * 192 + 128 + offs_j
    k0 = pid_k * K_PER
    acc = tl.zeros((BM, 64), dtype=tl.float32)
    comp = tl.zeros((BM, 64), dtype=tl.float32)
    a_ptrs = CQ + offs_m[:, None] * HCQ + (k0 + offs_k)[None, :]
    w_ptrs = W + (k0 + offs_k)[:, None] * WN + w_col[None, :]
    for k in tl.range(0, K_PER, BK):
        a = tl.load(a_ptrs + k, mask=mask_m[:, None], other=0.0)
        b = tl.load(w_ptrs + k * WN)
        if MODE == 0:
            t = tl.dot(a, b.to(tl.float32), input_precision="ieee")
        else:
            h = a.to(tl.bfloat16)
            r = a - h.to(tl.float32)
            m_ = (r * 256.0).to(tl.bfloat16)
            r2 = r - m_.to(tl.float32) * (1.0 / 256.0)
            l = (r2 * 65536.0).to(tl.bfloat16)
            t = tl.dot(h, b) + tl.dot(m_, b) * (1.0 / 256.0) + tl.dot(l, b) * (1.0 / 65536.0)
        if KAHAN:
            y = t - comp
            s = acc + y
            comp = (s - acc) - y
            acc = s
        else:
            acc = acc + t
    o = OUT + pid_k * M * (N * 64) + offs_m[:, None] * (N * 64) + head * 64 + offs_j[None, :]
    tl.store(o, acc, mask=mask_m[:, None])


# ===========================================================================
# Host dispatch and launch
# ===========================================================================

# ===========================================================================
# Fused kernels for launch/overhead reduction (round 2)
# ===========================================================================
@triton.jit
def proj_fused_kernel(
    X, W1, W2, P1, P2,
    M,
    K: tl.constexpr, K_PER: tl.constexpr,
    N1: tl.constexpr, N2: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLIT_K: tl.constexpr, T1: tl.constexpr, KAHAN: tl.constexpr = True,
):
    """One launch computes x@W1 (N1 cols -> P1[SK,M,N1]) and x@W2 (N2 cols -> P2[SK,M,N2])."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    k0 = pid_k * K_PER
    a_ptrs = X + offs_m[:, None] * K + (k0 + offs_k)[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    comp = tl.zeros((BM, BN), dtype=tl.float32)
    if pid_n < T1:
        n0 = pid_n * BN
        mask_n = (n0 + offs_n) < N1
        b_ptrs = W1 + (k0 + offs_k)[:, None] * N1 + (n0 + offs_n)[None, :]
        for k in tl.range(0, K_PER, BK):
            a = tl.load(a_ptrs + k, mask=mask_m[:, None], other=0.0)
            b = tl.load(b_ptrs + k * N1, mask=mask_n[None, :], other=0.0)
            part = tl.dot(a, b)
            if KAHAN:
                y = part - comp
                t = acc + y
                comp = (t - acc) - y
                acc = t
            else:
                acc = acc + part
        p = P1 + pid_k * M * N1 + offs_m[:, None] * N1 + (n0 + offs_n)[None, :]
        tl.store(p, acc, mask=mask_m[:, None] & mask_n[None, :])
    else:
        n0 = (pid_n - T1) * BN
        mask_n = (n0 + offs_n) < N2
        b_ptrs = W2 + (k0 + offs_k)[:, None] * N2 + (n0 + offs_n)[None, :]
        for k in tl.range(0, K_PER, BK):
            a = tl.load(a_ptrs + k, mask=mask_m[:, None], other=0.0)
            b = tl.load(b_ptrs + k * N2, mask=mask_n[None, :], other=0.0)
            part = tl.dot(a, b)
            if KAHAN:
                y = part - comp
                t = acc + y
                comp = (t - acc) - y
                acc = t
            else:
                acc = acc + part
        p = P2 + pid_k * M * N2 + offs_m[:, None] * N2 + (n0 + offs_n)[None, :]
        tl.store(p, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def norms_fused_kernel(
    P_DQ, P_DKV, GAMMA_CQ, GAMMA_CKV, SIN, COS, CQ_OUT, CKV_OUT, KROPE_OUT,
    M, EPS_CQ, EPS_CKV,
    HCQ: tl.constexpr, HCKV: tl.constexpr, DR: tl.constexpr,
    SK_DQ: tl.constexpr, SK_DKV: tl.constexpr,
):
    """One launch: pid<M -> c_q split-K reduction + RMSNorm; pid>=M -> c_kv norm + k_rope."""
    pid = tl.program_id(0)
    if pid < M:
        row_q = pid
        offs_q = tl.arange(0, 2048)
        mask_q = offs_q < HCQ
        xq = tl.zeros((2048,), dtype=tl.float32)
        cq = tl.zeros((2048,), dtype=tl.float32)
        for sq in tl.static_range(SK_DQ):
            part_q = tl.load(P_DQ + sq * M * HCQ + row_q * HCQ + offs_q, mask=mask_q, other=0.0)
            yq = part_q - cq
            tq = xq + yq
            cq = (tq - xq) - yq
            xq = tq
        gq = tl.load(GAMMA_CQ + offs_q, mask=mask_q, other=0.0).to(tl.float32)
        msq = tl.sum(xq * xq) / HCQ
        rmsq = tl.sqrt(msq + EPS_CQ)
        outq = gq * xq / rmsq
        tl.store(CQ_OUT + row_q * HCQ + offs_q, outq, mask=mask_q)
    else:
        row_k = pid - M
        stride_k = HCKV + DR
        offs_k = tl.arange(0, 512)
        mask_k = offs_k < HCKV
        xk = tl.zeros((512,), dtype=tl.float32)
        ck = tl.zeros((512,), dtype=tl.float32)
        for sk in tl.static_range(SK_DKV):
            part_k = tl.load(P_DKV + sk * M * stride_k + row_k * stride_k + offs_k,
                             mask=mask_k, other=0.0)
            yk = part_k - ck
            tk = xk + yk
            ck = (tk - xk) - yk
            xk = tk
        gk = tl.load(GAMMA_CKV + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        msk = tl.sum(xk * xk) / HCKV
        rmsk = tl.sqrt(msk + EPS_CKV)
        outk = gk * xk / rmsk
        tl.store(CKV_OUT + row_k * HCKV + offs_k, outk.to(tl.bfloat16), mask=mask_k)
        h = tl.arange(0, 32)
        kr1 = tl.zeros((32,), dtype=tl.float32)
        kr2 = tl.zeros((32,), dtype=tl.float32)
        kc1 = tl.zeros((32,), dtype=tl.float32)
        kc2 = tl.zeros((32,), dtype=tl.float32)
        for sk2 in tl.static_range(SK_DKV):
            base = P_DKV + sk2 * M * stride_k + row_k * stride_k + HCKV
            p1 = tl.load(base + h)
            y1k = p1 - kc1
            t1k = kr1 + y1k
            kc1 = (t1k - kr1) - y1k
            kr1 = t1k
            p2 = tl.load(base + 32 + h)
            y2k = p2 - kc2
            t2k = kr2 + y2k
            kc2 = (t2k - kr2) - y2k
            kr2 = t2k
        c1k = tl.load(COS + row_k * DR + h).to(tl.float32)
        c2k = tl.load(COS + row_k * DR + 32 + h).to(tl.float32)
        s1k = tl.load(SIN + row_k * DR + h).to(tl.float32)
        s2k = tl.load(SIN + row_k * DR + 32 + h).to(tl.float32)
        yr1k = kr1 * c1k - kr2 * s1k
        yr2k = kr2 * c2k + kr1 * s2k
        tl.store(KROPE_OUT + row_k * DR + h, yr1k.to(tl.bfloat16))
        tl.store(KROPE_OUT + row_k * DR + 32 + h, yr2k.to(tl.bfloat16))


@triton.jit
def head_fused_kernel(
    CQ, WUQ, WUK, SIN, COS, Q_OUT, QROPE_OUT,
    M, N,
    HCQ: tl.constexpr, WN: tl.constexpr, DR: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr,
):
    """Per-head fused kernel for small M: q_c (fp16 hi+lo), q_r_raw (fp32 ieee + Kahan)
    + RoPE epilogue, then query = q_c @ W_uk (fp16 hi+lo). One CTA per (head, m-tile)."""
    head = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    offs_128 = tl.arange(0, 128)
    offs_j = tl.arange(0, 32)
    mask_m = offs_m < M
    w_qc = head * 192 + offs_128
    w_r1 = head * 192 + 128 + offs_j
    w_r2 = head * 192 + 160 + offs_j
    acc_qc = tl.zeros((BM, 128), dtype=tl.float32)
    comp_qc = tl.zeros((BM, 128), dtype=tl.float32)
    acc_r1 = tl.zeros((BM, 32), dtype=tl.float32)
    acc_r2 = tl.zeros((BM, 32), dtype=tl.float32)
    comp_r1 = tl.zeros((BM, 32), dtype=tl.float32)
    comp_r2 = tl.zeros((BM, 32), dtype=tl.float32)
    a_ptrs = CQ + offs_m[:, None] * HCQ + offs_k[None, :]
    bqc_ptrs = WUQ + offs_k[:, None] * WN + w_qc[None, :]
    br1_ptrs = WUQ + offs_k[:, None] * WN + w_r1[None, :]
    br2_ptrs = WUQ + offs_k[:, None] * WN + w_r2[None, :]
    for k in tl.range(0, HCQ, BK):
        a = tl.load(a_ptrs + k, mask=mask_m[:, None], other=0.0)
        bqc = tl.load(bqc_ptrs + k * WN).to(tl.float16)
        bh = a.to(tl.float16)
        bl = ((a - bh.to(tl.float32)) * 2048.0).to(tl.float16)
        part = tl.dot(bh, bqc) + tl.dot(bl, bqc) * (1.0 / 2048.0)
        y = part - comp_qc
        t = acc_qc + y
        comp_qc = (t - acc_qc) - y
        acc_qc = t
        br1 = tl.load(br1_ptrs + k * WN).to(tl.float32)
        br2 = tl.load(br2_ptrs + k * WN).to(tl.float32)
        t1 = tl.dot(a, br1, input_precision="ieee")
        t2 = tl.dot(a, br2, input_precision="ieee")
        y1 = t1 - comp_r1
        s1 = acc_r1 + y1
        comp_r1 = (s1 - acc_r1) - y1
        acc_r1 = s1
        y2 = t2 - comp_r2
        s2 = acc_r2 + y2
        comp_r2 = (s2 - acc_r2) - y2
        acc_r2 = s2
    # RoPE epilogue -> query_rope [M,N,64]
    c1 = tl.load(COS + offs_m[:, None] * DR + offs_j[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
    c2 = tl.load(COS + offs_m[:, None] * DR + 32 + offs_j[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
    s1 = tl.load(SIN + offs_m[:, None] * DR + offs_j[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
    s2 = tl.load(SIN + offs_m[:, None] * DR + 32 + offs_j[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
    yr1 = acc_r1 * c1 - acc_r2 * s1
    yr2 = acc_r2 * c2 + acc_r1 * s2
    obase = QROPE_OUT + offs_m[:, None] * (N * 64) + head * 64
    tl.store(obase + offs_j[None, :], yr1.to(tl.bfloat16), mask=mask_m[:, None])
    tl.store(obase + 32 + offs_j[None, :], yr2.to(tl.bfloat16), mask=mask_m[:, None])
    # query = q_c @ W_uk[head] in 4 column blocks of 128 -> query [M,N,512]
    qh = acc_qc.to(tl.float16)
    ql = ((acc_qc - qh.to(tl.float32)) * 2048.0).to(tl.float16)
    offs_k2 = tl.arange(0, 128)
    offs_n = tl.arange(0, 128)
    wuk_base = WUK + head * (128 * 512) + offs_k2[:, None] * 512
    for nt in tl.static_range(4):
        n0 = nt * 128
        buk = tl.load(wuk_base + (n0 + offs_n)[None, :]).to(tl.float16)
        t = tl.dot(ql, buk)
        accq = tl.dot(qh, buk, t * (1.0 / 2048.0))
        oq = Q_OUT + offs_m[:, None] * (N * 512) + head * 512 + (n0 + offs_n)[None, :]
        tl.store(oq, accq.to(tl.bfloat16), mask=mask_m[:, None])

# ===========================================================================
# Host dispatch: tuned config table + fused small-M path
# ===========================================================================
HCQ = 1536
HCKV = 512
DR = 64
D = 128
WN_FACTOR = 192

# Fused small-M path is used for M <= FUSED_MAX_M (3 launches: proj_fused,
# norms_fused, head_fused). It is also faster for M<=64 with N<=64 (case 4:
# 102.2us fused vs 117.2us separate), because small N makes the separate path
# launch/occupancy limited. Larger M uses the separate path (5 launches:
# proj_fused, norms_fused, uq_qc, uq_rope fused, wuk).
FUSED_MAX_M = 32
FUSED_MAX_M_SMALL_N = 64

# Kahan compensation switches (validated 20/20 official + 8/8 supplementary).
KAHAN_QC = False      # qc GEMM (query path only; bf16 output tolerance)
KAHAN_PROJ = True     # x@W_dq / x@W_dkv (feeds rope tiny values via c_q)
KAHAN_ROPE = True     # exact-fp32 rope GEMM
ROPE_MODE = 0         # 0 = exact fp32 ieee dot


def _pick_sk(K, BK, target):
    """Largest split-K <= target that divides K/BK (so K_PER is a multiple of BK)."""
    n = K // BK
    best = 1
    for sk in range(1, target + 1):
        if n % sk == 0 and K % sk == 0:
            best = sk
    return best


# ---------------------------------------------------------------------------
# Tuned per-shape config table (graph-timed sweeps on RTX 5090, see REPORT.md)
# ---------------------------------------------------------------------------
def select_config(M, He, N):
    """Launch parameters for the separate path (M > FUSED_MAX_M)."""
    cfg = {}
    # -- fused projections x@W_dq (1536) and x@W_dkv_kr (576) --
    # Skinny dq: M=128 best BM32/BN64/BK64/SK4/w4/s3 (22.8us); M=256 best
    # BM64/BN64/BK64/SK4/w4/s3 (38.3us, dkv 14.7us). BM32 for M<=128.
    cfg["proj"] = dict(
        BM=32 if M <= 128 else 64,
        BN=64, BK=64, SK=4, warps=4, stages=3, KAHAN=KAHAN_PROJ,
    )
    # -- qc GEMM: BM64 BN64 BK32 SK1 w4 s3; M=120 (2 m-tiles) prefers BK64.
    if 110 < M <= 120:
        cfg["qc"] = dict(BM=64, BN=64, BK=64, SK=1, warps=4, stages=3, KAHAN=KAHAN_QC)
    elif 120 < M <= 192:
        cfg["qc"] = dict(BM=64, BN=64, BK=16, SK=1, warps=4, stages=3, KAHAN=KAHAN_QC)
    elif M >= 256:
        cfg["qc"] = dict(BM=64, BN=64, BK=32, SK=2, warps=4, stages=3, KAHAN=KAHAN_QC)
    else:
        cfg["qc"] = dict(BM=64, BN=64, BK=32, SK=1, warps=4, stages=3, KAHAN=KAHAN_QC)
    # -- rope GEMM + fused RoPE epilogue --
    # MODE1 = 3-term scaled bf16 split of c_q (tensor-core dots, Kahan off) with
    # exact bf16 W; validated 20/20 official + 8/8 supplementary under task
    # eval.py (all cases pass overall MERE/MARE stage 1). Faster than MODE0
    # exact-fp32 ieee by 3/6/8/12/24us at M=64/120/128/192/256.
    # (M<=64 with N<=64 goes through the fused head_fused path which uses exact
    # fp32 rope + Kahan.)
    if M <= 64:
        cfg["rope"] = dict(BM=64, BK=64, SK=1, warps=4, stages=3, MODE=1, KAHAN=False)
    elif M <= 120:
        cfg["rope"] = dict(BM=64, BK=32, SK=1, warps=4, stages=2, MODE=1, KAHAN=False)
    elif M >= 256:
        cfg["rope"] = dict(BM=64, BK=32, SK=2, warps=4, stages=2, MODE=1, KAHAN=False)
    else:
        cfg["rope"] = dict(BM=64, BK=64, SK=1, warps=4, stages=2, MODE=1, KAHAN=False)
    # -- W_uk GEMM: q_c @ W_uk -> query (BN=64 avoids register spills at w4) --
    if N <= 64:
        cfg["wuk"] = dict(BM=32, BN=64, warps=4, stages=3)
    else:
        cfg["wuk"] = dict(BM=64, BN=64, warps=4, stages=2)
    return cfg


def _proj_cfg(M, He, N):
    """Fused small-M path: x@W_dq and x@W_dkv_kr in one launch (BN=64 -> T1=24, T2=9)."""
    bm = 16 if M <= 16 else 32
    return dict(BM=bm, BN=64, BK=64, SK=8, warps=8, stages=3, KAHAN=KAHAN_PROJ)


def _head_cfg(M):
    """Per-head fused qc + rope + RoPE + W_uk kernel config.
    M<=16: BM16 w8 (128 CTAs); M=32: BM16 w4 gives 256 CTAs -> fills all SMs
    (115.1us vs 119.2us for BM32 w8); M=64 (only if FUSED_MAX_M>=64): BM32 w8."""
    if M <= 16:
        return dict(BM=16, BK=64, warps=8, stages=2)
    if M <= 32:
        return dict(BM=16, BK=64, warps=4, stages=2)
    return dict(BM=32, BK=64, warps=8, stages=2)


def _run_fused(M, He, N, B, S, dev,
               token_x, w_dq, w_uq_qr, w_uk, w_dkv_kr,
               rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos,
               cq_eps, ckv_eps):
    pc = _proj_cfg(M, He, N)
    sk_p = _pick_sk(He, pc["BK"], pc["SK"])
    k_per = He // sk_p
    T1 = triton.cdiv(HCQ, pc["BN"])
    T2 = triton.cdiv(HCKV + DR, pc["BN"])
    P_dq = torch.empty((sk_p, M, HCQ), dtype=torch.float32, device=dev)
    P_dk = torch.empty((sk_p, M, HCKV + DR), dtype=torch.float32, device=dev)
    c_q = torch.empty((M, HCQ), dtype=torch.float32, device=dev)
    proj_fused_kernel[(T1 + T2, triton.cdiv(M, pc["BM"]), sk_p)](
        token_x, w_dq, w_dkv_kr, P_dq, P_dk, M,
        He, k_per, HCQ, HCKV + DR,
        pc["BM"], pc["BN"], pc["BK"], sk_p, T1, pc["KAHAN"],
        num_warps=pc["warps"], num_stages=pc["stages"],
    )
    query = torch.empty((B, S, N, HCKV), dtype=torch.bfloat16, device=dev)
    query_rope = torch.empty((B, S, N, DR), dtype=torch.bfloat16, device=dev)
    c_kv = torch.empty((B, S, HCKV), dtype=torch.bfloat16, device=dev)
    k_rope = torch.empty((B, S, DR), dtype=torch.bfloat16, device=dev)
    norms_fused_kernel[(2 * M,)](
        P_dq, P_dk, rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos,
        c_q, c_kv, k_rope, M, cq_eps, ckv_eps,
        HCQ, HCKV, DR, sk_p, sk_p,
        num_warps=8,
    )
    hc = _head_cfg(M)
    head_fused_kernel[(N, triton.cdiv(M, hc["BM"]))](
        c_q, w_uq_qr, w_uk, rope_sin, rope_cos, query, query_rope,
        M, N, HCQ, N * WN_FACTOR, DR, hc["BM"], hc["BK"],
        num_warps=hc["warps"], num_stages=hc["stages"],
    )
    return query, query_rope, c_kv, k_rope


def _run_separate(M, He, N, B, S, dev,
                  token_x, w_dq, w_uq_qr, w_uk, w_dkv_kr,
                  rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos,
                  cq_eps, ckv_eps):
    """M > FUSED_MAX_M: 5 launches (proj_fused, norms_fused, qc, rope, wuk)."""
    cfg = select_config(M, He, N)

    # ---- Projections + norms ----
    pc = cfg["proj"]
    sk_p = _pick_sk(He, pc["BK"], pc["SK"])
    k_per = He // sk_p
    T1 = triton.cdiv(HCQ, pc["BN"])
    T2 = triton.cdiv(HCKV + DR, pc["BN"])
    P_dq = torch.empty((sk_p, M, HCQ), dtype=torch.float32, device=dev)
    P_dk = torch.empty((sk_p, M, HCKV + DR), dtype=torch.float32, device=dev)
    proj_fused_kernel[(T1 + T2, triton.cdiv(M, pc["BM"]), sk_p)](
        token_x, w_dq, w_dkv_kr, P_dq, P_dk, M,
        He, k_per, HCQ, HCKV + DR,
        pc["BM"], pc["BN"], pc["BK"], sk_p, T1, pc["KAHAN"],
        num_warps=pc["warps"], num_stages=pc["stages"],
    )
    c_q = torch.empty((M, HCQ), dtype=torch.float32, device=dev)
    c_kv = torch.empty((B, S, HCKV), dtype=torch.bfloat16, device=dev)
    k_rope = torch.empty((B, S, DR), dtype=torch.bfloat16, device=dev)
    norms_fused_kernel[(2 * M,)](
        P_dq, P_dk, rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos,
        c_q, c_kv, k_rope, M, cq_eps, ckv_eps,
        HCQ, HCKV, DR, sk_p, sk_p, num_warps=8,
    )

    # ---- Query path: qc columns (SK=1) ----
    qc = cfg["qc"]
    sk_qc = _pick_sk(HCQ, qc["BK"], qc["SK"])
    ncols = N * D
    if sk_qc == 1:
        q_c = torch.empty((M, ncols), dtype=torch.float32, device=dev)
        uq_qc_kernel[(triton.cdiv(ncols, qc["BN"]), triton.cdiv(M, qc["BM"]), 1)](
            c_q, w_uq_qr, q_c, M, N, HCQ, N * WN_FACTOR, HCQ,
            qc["BM"], qc["BN"], qc["BK"], 1, KAHAN=qc["KAHAN"],
            num_warps=qc["warps"], num_stages=qc["stages"],
        )
    else:
        P_qc = torch.empty((sk_qc, M, ncols), dtype=torch.float32, device=dev)
        uq_qc_kernel[(triton.cdiv(ncols, qc["BN"]), triton.cdiv(M, qc["BM"]), sk_qc)](
            c_q, w_uq_qr, P_qc, M, N, HCQ, N * WN_FACTOR, HCQ // sk_qc,
            qc["BM"], qc["BN"], qc["BK"], sk_qc, KAHAN=qc["KAHAN"],
            num_warps=qc["warps"], num_stages=qc["stages"],
        )
        q_c = torch.empty((M, ncols), dtype=torch.float32, device=dev)
        qc_reduce_kernel[(M * triton.cdiv(ncols, 1024),)](
            P_qc, q_c, M, ncols, sk_qc, 1024, num_warps=8,
        )

    # ---- rope columns + fused RoPE epilogue (SK>=1) ----
    rp = cfg["rope"]
    sk_rp = _pick_sk(HCQ, rp["BK"], rp["SK"])
    query_rope = torch.empty((B, S, N, DR), dtype=torch.bfloat16, device=dev)
    if sk_rp == 1:
        uq_rope_kernel[(N, triton.cdiv(M, rp["BM"]), 1)](
            c_q, w_uq_qr, rope_sin, rope_cos, query_rope, M, N,
            HCQ, N * WN_FACTOR, HCQ,
            rp["BM"], rp["BK"], 1, rp["MODE"], True, KAHAN=rp["KAHAN"],
            num_warps=rp["warps"], num_stages=rp["stages"],
        )
    else:
        P_rp = torch.empty((sk_rp, M, N * DR), dtype=torch.float32, device=dev)
        uq_rope_kernel[(N, triton.cdiv(M, rp["BM"]), sk_rp)](
            c_q, w_uq_qr, rope_sin, rope_cos, P_rp, M, N,
            HCQ, N * WN_FACTOR, HCQ // sk_rp,
            rp["BM"], rp["BK"], sk_rp, rp["MODE"], False, KAHAN=rp["KAHAN"],
            num_warps=rp["warps"], num_stages=rp["stages"],
        )
        rope_apply_kernel[(M * N,)](
            P_rp, rope_sin, rope_cos, query_rope, M, N, sk_rp, num_warps=4,
        )

    # ---- W_uk ----
    uk = cfg["wuk"]
    query = torch.empty((B, S, N, HCKV), dtype=torch.bfloat16, device=dev)
    wuk_kernel[(HCKV // uk["BN"], N, triton.cdiv(M, uk["BM"]))](
        q_c, w_uk, query, M, N, uk["BM"], uk["BN"], D,
        num_warps=uk["warps"], num_stages=uk["stages"],
    )
    return query, query_rope, c_kv, k_rope


def mla_prolog(
    token_x, w_dq, w_uq_qr, w_uk, w_dkv_kr,
    rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos,
    n_heads, rmsnorm_epsilon_cq=1e-5, rmsnorm_epsilon_ckv=1e-5,
):
    B, S, He = token_x.shape
    M = B * S
    N = n_heads
    dev = token_x.device
    cq_eps = float(rmsnorm_epsilon_cq)
    ckv_eps = float(rmsnorm_epsilon_ckv)
    if M <= FUSED_MAX_M or (M <= FUSED_MAX_M_SMALL_N and N <= 64):
        return _run_fused(M, He, N, B, S, dev,
                          token_x, w_dq, w_uq_qr, w_uk, w_dkv_kr,
                          rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos,
                          cq_eps, ckv_eps)
    return _run_separate(M, He, N, B, S, dev,
                         token_x, w_dq, w_uq_qr, w_uk, w_dkv_kr,
                         rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos,
                         cq_eps, ckv_eps)
