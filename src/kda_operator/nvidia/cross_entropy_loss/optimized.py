"""CrossEntropyLoss — single-file pure-Triton implementation for CUDA (RTX 5090).

Public API (matches CANNBench golden):
    cross_entropy_loss(input, target, reduction='mean', ignore_index=-100) -> Tensor

Supported contract
------------------
* input logits: (N, C) or (N, C, d1, ..., dk) channel-first; dtype fp16/bf16/fp32;
  arbitrary (strided) layout for rank 2; spatial dims must be packed for rank>2
  (exotic unpaced spatial layouts fall back to a single .contiguous() copy).
* hard targets: int32/int64, shape (N,) or (N, d1, ...); ignore_index rows
  produce 0 for reduction none/sum and are excluded from the mean denominator
  (all-ignored mean -> NaN).
* soft targets: floating dtype, shape == input shape; loss = -sum_c t_c * log_softmax(x)_c
  (ignore_index not applied).
* reduction: 'none' -> shape input.shape without dim 1; 'mean'/'sum' -> scalar.
* output: fresh contiguous tensor, dtype == input.dtype, on input device/stream.
* numerical stability: fp32 accumulation, loss = log(S) + (m - x_target) with
  m = max(x); NaN logits -> NaN; +Inf logits -> NaN; target -Inf -> +Inf;
  all -Inf -> NaN; ignored rows -> 0 even with NaN logits.
* input tensors are never mutated.

Device computation is 100% Triton.  torch is used only for output/scratch
allocation, shape/stride/dtype metadata, and the Triton launcher fetches the
current stream at each call (no tensor results or streams are cached).

Architecture (see experiments/crossentropy-scout/results/tuning_table.md):
* rank 2 / D == 1: row-tile kernel (BLOCK_R rows x BLOCK_C classes, chunked
  one-pass online max/sum) with post-loop target-logit gather.
* C <= 8 power-of-two 2D: flat-load row-tile kernel (vectorized 2D contiguous).
* rank > 2: 2D-tiled D-tile kernel: one program per (n, BLOCK_D spatial lanes),
  loops over C in BLOCK_C chunks loading (BLOCK_C, BLOCK_D) coalesced tiles;
  low-row/high-C shapes use a strided row-per-program kernel or small-BLOCK_D
  D-tile; huge row counts fall back to the row kernel.
* mean/sum: deterministic two-launch path; programs write per-program (sum,
  count) partials to a torch.empty scratch, then a tiny reduce kernel sums the
  partials and writes the dtype-correct scalar (no zero-initialized scratch and
  no atomics on the active path; bitwise deterministic).
* A lightweight launcher caches compiled Triton kernels and calls the C launcher
  directly with the current stream fetched on every call, and caches a bounded
  metadata-only launch plan (no tensors/results/streams; fallback: standard
  Triton JIT launch).
"""
import threading

import torch
import triton
import triton.language as tl
import triton.runtime.driver as _driver

@triton.jit
def _ce2d_hard_kernel(
    X, T, OUT, SCRATCH,
    N, C, sN, sC, sT, ignore_index, P,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    MODE: tl.constexpr,
    MEAN: tl.constexpr,
    BLOCK_P: tl.constexpr,
    TARGET_INT32: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    row_mask = rows < N
    rows_safe = tl.where(row_mask, rows, 0)

    if TARGET_INT32:
        t = tl.load(T + rows_safe * sT, mask=row_mask, other=0).to(tl.int64)
    else:
        t = tl.load(T + rows_safe * sT, mask=row_mask, other=0)
    ignored = row_mask & (t == ignore_index)
    valid_g = row_mask & (~ignored) & (t >= 0) & (t < C)
    t_safe = tl.where(valid_g, t, 0)
    xt = tl.load(X + rows_safe * sN + t_safe * sC, mask=valid_g, other=0.0).to(tl.float32)

    m = tl.full((BLOCK_R,), -float('inf'), tl.float32)
    s = tl.zeros((BLOCK_R,), tl.float32)
    x_row = X + rows_safe[:, None] * sN
    for c0 in range(0, C, BLOCK_C):
        cs = c0 + tl.arange(0, BLOCK_C)
        cmask = cs < C
        x = tl.load(x_row + cs[None, :] * sC, mask=row_mask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
        x = tl.where(cmask[None, :], x, -float('inf'))
        cmax = tl.max(x, axis=1)
        m_new = tl.maximum(m, cmax)
        m_safe = tl.where(m_new == -float('inf'), 0.0, m_new)
        m_old_safe = tl.where(m == -float('inf'), 0.0, m)
        old_scale = tl.where(m == -float('inf'), 0.0, tl.exp(m_old_safe - m_safe))
        s = s * old_scale + tl.sum(tl.exp(x - m_safe[:, None]), axis=1)
        m = m_new

    loss = tl.log(s) + (m - xt)
    loss = tl.where(ignored, 0.0, loss)

    if MODE == 0:
        tl.store(OUT + rows, loss, mask=row_mask)
    else:
        row_valid = row_mask & (~ignored)
        psum = tl.sum(tl.where(row_valid, loss, 0.0), axis=0)
        pcnt = tl.sum(row_valid.to(tl.float32), axis=0)
        if MODE == 1:
            tl.store(SCRATCH + pid, psum)
            tl.store(SCRATCH + P + pid, pcnt)
        else:
            tl.atomic_add(SCRATCH, psum, sem="acq_rel", scope="gpu")
            tl.atomic_add(SCRATCH + 1, pcnt, sem="acq_rel", scope="gpu")
            old = tl.atomic_add(SCRATCH + 2, 1.0, sem="acq_rel", scope="gpu")
            if old == P - 1:
                total = tl.atomic_add(SCRATCH, 0.0, sem="acq_rel", scope="gpu")
                cnt = tl.atomic_add(SCRATCH + 1, 0.0, sem="acq_rel", scope="gpu")
                if MEAN:
                    total = total / cnt
                tl.store(OUT, total)


@triton.jit
def _ce_smallc_flat_kernel(
    X, T, OUT, SCRATCH,
    N, sT, ignore_index, P,
    C: tl.constexpr,
    BLOCK_R: tl.constexpr,
    MODE: tl.constexpr,
    MEAN: tl.constexpr,
    BLOCK_P: tl.constexpr,
    TARGET_INT32: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    row_mask = rows < N
    rows_safe = tl.where(row_mask, rows, 0)
    n_elems: tl.constexpr = BLOCK_R * C
    flat = pid * n_elems + tl.arange(0, n_elems)
    x = tl.load(X + flat, mask=flat < N * C, other=0.0).to(tl.float32)
    x = tl.reshape(x, (BLOCK_R, C))
    x = tl.where(row_mask[:, None], x, -float('inf'))
    m = tl.max(x, axis=1)
    m_safe = tl.where(m == -float('inf'), 0.0, m)
    s = tl.sum(tl.exp(x - m_safe[:, None]), axis=1)

    if TARGET_INT32:
        t = tl.load(T + rows_safe * sT, mask=row_mask, other=0).to(tl.int64)
    else:
        t = tl.load(T + rows_safe * sT, mask=row_mask, other=0)
    ignored = row_mask & (t == ignore_index)
    valid_g = row_mask & (~ignored) & (t >= 0) & (t < C)
    t_safe = tl.where(valid_g, t, 0)
    xt = tl.load(X + rows_safe * C + t_safe, mask=valid_g, other=0.0).to(tl.float32)

    loss = tl.log(s) + (m - xt)
    loss = tl.where(ignored, 0.0, loss)
    if MODE == 0:
        tl.store(OUT + rows, loss, mask=row_mask)
    else:
        row_valid = row_mask & (~ignored)
        psum = tl.sum(tl.where(row_valid, loss, 0.0), axis=0)
        pcnt = tl.sum(row_valid.to(tl.float32), axis=0)
        if MODE == 1:
            tl.store(SCRATCH + pid, psum)
            tl.store(SCRATCH + P + pid, pcnt)
        else:
            tl.atomic_add(SCRATCH, psum, sem="acq_rel", scope="gpu")
            tl.atomic_add(SCRATCH + 1, pcnt, sem="acq_rel", scope="gpu")
            old = tl.atomic_add(SCRATCH + 2, 1.0, sem="acq_rel", scope="gpu")
            if old == P - 1:
                total = tl.atomic_add(SCRATCH, 0.0, sem="acq_rel", scope="gpu")
                cnt = tl.atomic_add(SCRATCH + 1, 0.0, sem="acq_rel", scope="gpu")
                if MEAN:
                    total = total / cnt
                tl.store(OUT, total)


@triton.jit
def _ce_hr_dtile2_hard_kernel(
    X, T, OUT, SCRATCH,
    N, C, D, sN, sC, sTn, sTd, ignore_index, n_db, P,
    BLOCK_D: tl.constexpr,
    BLOCK_C: tl.constexpr,
    MODE: tl.constexpr,
    MEAN: tl.constexpr,
    BLOCK_P: tl.constexpr,
    GATHER: tl.constexpr,
    TARGET_INT32: tl.constexpr,
):
    db = tl.program_id(0)
    n = tl.program_id(1)
    d = db * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = d < D
    d_safe = tl.where(dmask, d, 0)

    if TARGET_INT32:
        t = tl.load(T + n * sTn + d_safe * sTd, mask=dmask, other=0).to(tl.int64)
    else:
        t = tl.load(T + n * sTn + d_safe * sTd, mask=dmask, other=0)
    ignored = dmask & (t == ignore_index)

    if GATHER:
        valid_g = dmask & (~ignored) & (t >= 0) & (t < C)
        t_safe = tl.where(valid_g, t, 0)
        xt = tl.load(X + n * sN + t_safe * sC + d_safe, mask=valid_g, other=0.0).to(tl.float32)
    else:
        xt = tl.zeros((BLOCK_D,), tl.float32)

    m = tl.full((BLOCK_D,), -float('inf'), tl.float32)
    s = tl.zeros((BLOCK_D,), tl.float32)
    xbase = X + n * sN + d_safe
    for c0 in range(0, C, BLOCK_C):
        cs = c0 + tl.arange(0, BLOCK_C)
        cmask = cs < C
        msk = cmask[:, None] & dmask[None, :]
        xv = tl.load(xbase[None, :] + cs[:, None] * sC, mask=msk, other=0.0).to(tl.float32)
        xm = tl.where(msk, xv, -float('inf'))
        if not GATHER:
            match = (t[None, :] == cs[:, None]) & cmask[:, None] & dmask[None, :]
            xt = xt + tl.sum(tl.where(match, xm, 0.0), axis=0)
        cm = tl.max(xm, axis=0)
        m_new = tl.maximum(m, cm)
        m_safe = tl.where(m_new == -float('inf'), 0.0, m_new)
        m_old_safe = tl.where(m == -float('inf'), 0.0, m)
        old_scale = tl.where(m == -float('inf'), 0.0, tl.exp(m_old_safe - m_safe))
        ex = tl.where(msk, tl.exp(xm - m_safe[None, :]), 0.0)
        s = s * old_scale + tl.sum(ex, axis=0)
        m = m_new

    loss = tl.log(s) + (m - xt)
    loss = tl.where(ignored, 0.0, loss)

    if MODE == 0:
        tl.store(OUT + n * D + d, loss, mask=dmask)
    else:
        pid = n * n_db + db
        row_valid = dmask & (~ignored)
        psum = tl.sum(tl.where(row_valid, loss, 0.0), axis=0)
        pcnt = tl.sum(row_valid.to(tl.float32), axis=0)
        if MODE == 1:
            tl.store(SCRATCH + pid, psum)
            tl.store(SCRATCH + P + pid, pcnt)
        else:
            tl.atomic_add(SCRATCH, psum, sem="acq_rel", scope="gpu")
            tl.atomic_add(SCRATCH + 1, pcnt, sem="acq_rel", scope="gpu")
            old = tl.atomic_add(SCRATCH + 2, 1.0, sem="acq_rel", scope="gpu")
            if old == P - 1:
                total = tl.atomic_add(SCRATCH, 0.0, sem="acq_rel", scope="gpu")
                cnt = tl.atomic_add(SCRATCH + 1, 0.0, sem="acq_rel", scope="gpu")
                if MEAN:
                    total = total / cnt
                tl.store(OUT, total)


@triton.jit
def _ce_hr_row_hard_kernel(
    X, T, OUT, SCRATCH,
    rows_total, D, C, sN, sC, sTn, sTd, ignore_index, P,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    MODE: tl.constexpr,
    MEAN: tl.constexpr,
    BLOCK_P: tl.constexpr,
    TARGET_INT32: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    row_mask = rows < rows_total
    rows_safe = tl.where(row_mask, rows, 0)
    n = rows_safe // D
    d = rows_safe - n * D

    if TARGET_INT32:
        t = tl.load(T + n * sTn + d * sTd, mask=row_mask, other=0).to(tl.int64)
    else:
        t = tl.load(T + n * sTn + d * sTd, mask=row_mask, other=0)
    ignored = row_mask & (t == ignore_index)
    valid_g = row_mask & (~ignored) & (t >= 0) & (t < C)
    t_safe = tl.where(valid_g, t, 0)
    xt = tl.load(X + n * sN + t_safe * sC + d, mask=valid_g, other=0.0).to(tl.float32)

    xbase = X + n[:, None] * sN + d[:, None]
    m = tl.full((BLOCK_R,), -float('inf'), tl.float32)
    s = tl.zeros((BLOCK_R,), tl.float32)
    for c0 in range(0, C, BLOCK_C):
        cs = c0 + tl.arange(0, BLOCK_C)
        cmask = cs < C
        x = tl.load(xbase + cs[None, :] * sC, mask=row_mask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
        x = tl.where(cmask[None, :], x, -float('inf'))
        cmax = tl.max(x, axis=1)
        m_new = tl.maximum(m, cmax)
        m_safe = tl.where(m_new == -float('inf'), 0.0, m_new)
        m_old_safe = tl.where(m == -float('inf'), 0.0, m)
        old_scale = tl.where(m == -float('inf'), 0.0, tl.exp(m_old_safe - m_safe))
        s = s * old_scale + tl.sum(tl.exp(x - m_safe[:, None]), axis=1)
        m = m_new

    loss = tl.log(s) + (m - xt)
    loss = tl.where(ignored, 0.0, loss)
    if MODE == 0:
        tl.store(OUT + rows, loss, mask=row_mask)
    else:
        row_valid = row_mask & (~ignored)
        psum = tl.sum(tl.where(row_valid, loss, 0.0), axis=0)
        pcnt = tl.sum(row_valid.to(tl.float32), axis=0)
        if MODE == 1:
            tl.store(SCRATCH + pid, psum)
            tl.store(SCRATCH + P + pid, pcnt)
        else:
            tl.atomic_add(SCRATCH, psum, sem="acq_rel", scope="gpu")
            tl.atomic_add(SCRATCH + 1, pcnt, sem="acq_rel", scope="gpu")
            old = tl.atomic_add(SCRATCH + 2, 1.0, sem="acq_rel", scope="gpu")
            if old == P - 1:
                total = tl.atomic_add(SCRATCH, 0.0, sem="acq_rel", scope="gpu")
                cnt = tl.atomic_add(SCRATCH + 1, 0.0, sem="acq_rel", scope="gpu")
                if MEAN:
                    total = total / cnt
                tl.store(OUT, total)


@triton.jit
def _ce2d_soft_kernel(
    X, T, OUT, SCRATCH,
    N, C, sN, sC, sTn, sTc, P,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    MODE: tl.constexpr,
    MEAN: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    row_mask = rows < N
    rows_safe = tl.where(row_mask, rows, 0)

    m = tl.full((BLOCK_R,), -float('inf'), tl.float32)
    s = tl.zeros((BLOCK_R,), tl.float32)
    dot = tl.zeros((BLOCK_R,), tl.float32)
    sum_t = tl.zeros((BLOCK_R,), tl.float32)
    x_row = X + rows_safe[:, None] * sN
    t_row = T + rows_safe[:, None] * sTn
    for c0 in range(0, C, BLOCK_C):
        cs = c0 + tl.arange(0, BLOCK_C)
        cmask = cs < C
        msk = row_mask[:, None] & cmask[None, :]
        x = tl.load(x_row + cs[None, :] * sC, mask=msk, other=0.0).to(tl.float32)
        tv = tl.load(t_row + cs[None, :] * sTc, mask=msk, other=0.0).to(tl.float32)
        x = tl.where(cmask[None, :], x, -float('inf'))
        cmax = tl.max(x, axis=1)
        m_new = tl.maximum(m, cmax)
        m_safe = tl.where(m_new == -float('inf'), 0.0, m_new)
        m_old_safe = tl.where(m == -float('inf'), 0.0, m)
        old_scale = tl.where(m == -float('inf'), 0.0, tl.exp(m_old_safe - m_safe))
        s = s * old_scale + tl.sum(tl.exp(x - m_safe[:, None]), axis=1)
        m = m_new
        x_dot = tl.where(cmask[None, :], x, 0.0)
        dot = dot + tl.sum(tv * x_dot, axis=1)
        sum_t = sum_t + tl.sum(tv, axis=1)

    loss = tl.log(s) * sum_t + m * sum_t - dot
    if MODE == 0:
        tl.store(OUT + rows, loss, mask=row_mask)
    else:
        psum = tl.sum(tl.where(row_mask, loss, 0.0), axis=0)
        pcnt = tl.sum(row_mask.to(tl.float32), axis=0)
        if MODE == 1:
            tl.store(SCRATCH + pid, psum)
            tl.store(SCRATCH + P + pid, pcnt)
        else:
            tl.atomic_add(SCRATCH, psum, sem="acq_rel", scope="gpu")
            tl.atomic_add(SCRATCH + 1, pcnt, sem="acq_rel", scope="gpu")
            old = tl.atomic_add(SCRATCH + 2, 1.0, sem="acq_rel", scope="gpu")
            if old == P - 1:
                total = tl.atomic_add(SCRATCH, 0.0, sem="acq_rel", scope="gpu")
                cnt = tl.atomic_add(SCRATCH + 1, 0.0, sem="acq_rel", scope="gpu")
                if MEAN:
                    total = total / cnt
                tl.store(OUT, total)


@triton.jit
def _ce_hr_dtile_soft_kernel(
    X, T, OUT, SCRATCH,
    N, C, D, sN, sC, sTn, sTc, sTd, n_db, P,
    BLOCK_D: tl.constexpr,
    MODE: tl.constexpr,
    MEAN: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    db = tl.program_id(0)
    n = tl.program_id(1)
    d = db * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = d < D
    d_safe = tl.where(dmask, d, 0)

    m = tl.full((BLOCK_D,), -float('inf'), tl.float32)
    s = tl.zeros((BLOCK_D,), tl.float32)
    dot = tl.zeros((BLOCK_D,), tl.float32)
    sum_t = tl.zeros((BLOCK_D,), tl.float32)
    xbase = X + n * sN + d_safe
    tbase = T + n * sTn + d_safe * sTd
    for c in range(0, C):
        x = tl.load(xbase + c * sC, mask=dmask, other=0.0).to(tl.float32)
        tv = tl.load(tbase + c * sTc, mask=dmask, other=0.0).to(tl.float32)
        x = tl.where(dmask, x, -float('inf'))
        m_new = tl.maximum(m, x)
        m_safe = tl.where(m_new == -float('inf'), 0.0, m_new)
        m_old_safe = tl.where(m == -float('inf'), 0.0, m)
        old_scale = tl.where(m == -float('inf'), 0.0, tl.exp(m_old_safe - m_safe))
        s = s * old_scale + tl.exp(x - m_safe)
        m = m_new
        x_dot = tl.where(dmask, x, 0.0)
        dot = dot + tv * x_dot
        sum_t = sum_t + tv

    loss = tl.log(s) * sum_t + m * sum_t - dot
    if MODE == 0:
        tl.store(OUT + n * D + d, loss, mask=dmask)
    else:
        pid = n * n_db + db
        psum = tl.sum(tl.where(dmask, loss, 0.0), axis=0)
        pcnt = tl.sum(dmask.to(tl.float32), axis=0)
        if MODE == 1:
            tl.store(SCRATCH + pid, psum)
            tl.store(SCRATCH + P + pid, pcnt)
        else:
            tl.atomic_add(SCRATCH, psum, sem="acq_rel", scope="gpu")
            tl.atomic_add(SCRATCH + 1, pcnt, sem="acq_rel", scope="gpu")
            old = tl.atomic_add(SCRATCH + 2, 1.0, sem="acq_rel", scope="gpu")
            if old == P - 1:
                total = tl.atomic_add(SCRATCH, 0.0, sem="acq_rel", scope="gpu")
                cnt = tl.atomic_add(SCRATCH + 1, 0.0, sem="acq_rel", scope="gpu")
                if MEAN:
                    total = total / cnt
                tl.store(OUT, total)


@triton.jit
def _ce_reduce_kernel(SCRATCH, OUT, P, BLOCK_P: tl.constexpr, MEAN: tl.constexpr):
    total = 0.0
    cnt = 0.0
    for base in range(0, P, BLOCK_P):
        offs = base + tl.arange(0, BLOCK_P)
        msk = offs < P
        total += tl.sum(tl.load(SCRATCH + offs, mask=msk, other=0.0, cache_modifier=".cg"), axis=0)
        cnt += tl.sum(tl.load(SCRATCH + P + offs, mask=msk, other=0.0, cache_modifier=".cg"), axis=0)
    if MEAN:
        total = total / cnt
    tl.store(OUT, total)


# ===========================================================================
# Lean launcher: manual specialization cache + cached CompiledKernel C launch.
# Only compiled kernels are cached; the current stream is fetched per call.
# ===========================================================================
_KCACHE = {}
_PLAN_CACHE = {}   # metadata key -> precomputed launch plan (no tensors/results/streams)
_TL = threading.local()  # per-thread capture list for generic (cache-miss) launches
_PLAN_CACHE_MAX = 256


def _args_key(args, kwargs):
    parts = []
    for a in args:
        ta = type(a)
        if ta is torch.Tensor:
            parts.append((id(a.dtype), a.data_ptr() & 15, a.device.index))
        elif ta is int:
            if a == 1:
                parts.append((1,))
            elif -2147483648 <= a < 2147483648:
                parts.append((2, (a & 15) == 0))
            else:
                parts.append((3, (a & 15) == 0))
        else:
            return None
    return (tuple(parts), tuple(kwargs.items()))


def _launch(jitfn, grid, args, kwargs):
    t0 = args[0] if args else None
    dev = (t0.device.index if (t0 is not None and hasattr(t0, "device")
                               and t0.device.index is not None)
           else _driver.active.get_current_device())
    akey = _args_key(args, kwargs)
    if akey is not None:
        key = (id(jitfn), dev, akey)
        entry = _KCACHE.get(key)
        if entry is None:
            try:
                ck = jitfn.run(*args, grid=grid, warmup=False, **kwargs)
                L = ck.run
                if (L.global_scratch_size == 0 and L.profile_scratch_size == 0
                        and not L.gsan_enabled and not L.launch_cooperative_grid
                        and not L.launch_pdl and L.num_ctas == 1):
                    entry = (L.launch, ck.function, ck.packed_metadata,
                             L.arg_annotations, L.kernel_signature)
                else:
                    entry = (None, ck, None, None, None)
                _KCACHE[key] = entry
            except Exception:
                _TL.launches = None
                return jitfn[grid](*args, **kwargs)
        stream = _driver.active.get_current_stream(dev)
        g0 = grid[0]
        g1 = grid[1] if len(grid) > 1 else 1
        g2 = grid[2] if len(grid) > 2 else 1
        # Capture this launch for the plan cache; the wrapper consumes and
        # clears the per-thread list immediately, so tensors are never retained.
        lst = getattr(_TL, "launches", None)
        if lst is not None:
            lst.append((entry, g0, g1, g2, dev, args))
        if entry[0] is not None:
            entry[0](g0, g1, g2, stream, entry[1], False, False, entry[2],
                     None, None, None, None, None, entry[3], entry[4], args)
            return
        ck = entry[1]
        ck.run(g0, g1, g2, stream, ck.function, ck.packed_metadata, None, None, None, *args)
        return
    _TL.launches = None
    jitfn[grid](*args, **kwargs)


def _np2(n):
    return 1 << (int(n) - 1).bit_length()


def _tl_launches():
    return getattr(_TL, "launches", None)


def _spatial_packed(t):
    expected = 1
    for i in range(t.dim() - 1, 1, -1):
        if t.stride(i) != expected:
            return False
        expected *= t.shape[i]
    return True


def _alloc_none(x, out_shape):
    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    return out, out  # reduction none: scratch arg unused, pass out (keeps cache key tensors)


def _alloc_kind(reduction, xdtype, P):
    """0 = reduction none, 3 = deterministic partials + reduce kernel."""
    return 0 if reduction == "none" else 3


def _alloc_reduce(xdtype, P, dev, reduction="mean"):
    # Deterministic two-launch path: torch.empty output + torch.empty partials.
    # No zero-initialized scratch, no atomics.
    out = torch.empty((), dtype=xdtype, device=dev)
    scr = torch.empty(2 * P, dtype=torch.float32, device=dev)
    return scr, out, 1


def _reduce_with_scratch(scr, out, P, mean):
    block_p = 16 if P < 16 else min(_np2(P), 1024)
    nw = 4 if block_p <= 256 else 8
    _launch(_ce_reduce_kernel, (1,), (scr, out, P),
            {"BLOCK_P": block_p, "MEAN": mean, "num_warps": nw})


# ===========================================================================
# Generic dispatch (cache-miss path)
# ===========================================================================
def _generic(input, target, reduction, ignore_index):
    x = input
    tgt = target
    if reduction != "mean" and reduction != "sum" and reduction != "none":
        raise ValueError(f"invalid reduction {reduction!r}")
    nd = x.dim()
    N = x.shape[0]
    C = x.shape[1]
    D = 1
    if nd > 2:
        for s in x.shape[2:]:
            D *= s
    tdt = tgt.dtype
    hard = tdt is torch.int64 or tdt is torch.int32
    none = reduction == "none"
    mean = reduction == "mean"
    xdtype = x.dtype
    dev = x.device

    if hard:
        if nd == 2 or D == 1:
            if (nd == 2 and C <= 8 and (C & (C - 1)) == 0 and x.stride(0) == C
                    and x.stride(1) == 1 and tgt.stride(0) == 1):
                return _run_flat(x, tgt, N, C, none, mean, ignore_index, xdtype, dev)
            return _run_2d_hard(x, tgt, N, C, none, mean, ignore_index, xdtype, dev)
        return _run_hr_hard(x, tgt, N, C, D, none, mean, ignore_index, xdtype, dev)
    if nd == 2 or D == 1:
        return _run_2d_soft(x, tgt, N, C, D, none, mean, xdtype, dev)
    return _run_hr_soft(x, tgt, N, C, D, none, mean, xdtype, dev)


# ------------------------------- 2D hard -----------------------------------
def _run_2d_hard(x, tgt, N, C, none, mean, ignore_index, xdtype, dev):
    # Tuned configuration (quiet-GPU sweeps, see tuning_table.md)
    if C <= 4096:
        BR = 4
        BC = _np2(C) if C <= 1024 else 2048
        nw = 4
    elif C <= 8192:
        # One program per row with a full 8192-wide class tile (e.g. c3:
        # 4096x8192 bf16): paired A/B ~20.7us vs 22.5us for BR=2/BC=4096/nw=8.
        BR = 1
        BC = 8192
        nw = 8
    else:
        BR = 2
        BC = 4096
        nw = 8
    P = (N + BR - 1) // BR
    while P > 8192:  # keep last-block reduction short for huge N (>1M rows)
        BR *= 2
        P = (N + BR - 1) // BR
    if none:
        out_shape = tuple(x.shape[:1]) + tuple(x.shape[2:])
        out, scr = _alloc_none(x, out_shape)
        mode = 0
    else:
        scr, out, mode = _alloc_reduce(xdtype, P, dev, "mean" if mean else "sum")
    block_p = 16 if P < 16 else min(_np2(P), 1024)
    _launch(_ce2d_hard_kernel, (P,),
            (x, tgt, out, scr, N, C, x.stride(0), x.stride(1), tgt.stride(0),
             ignore_index, P),
            {"BLOCK_R": BR, "BLOCK_C": BC, "MODE": mode, "MEAN": mean,
             "BLOCK_P": block_p, "TARGET_INT32": tgt.dtype is torch.int32,
             "num_warps": nw, "num_stages": 1})
    if mode == 1:
        _reduce_with_scratch(scr, out, P, mean)
    return out


def _run_flat(x, tgt, N, C, none, mean, ignore_index, xdtype, dev):
    BR = 512
    P = (N + BR - 1) // BR
    while P > 8192:
        BR *= 2
        P = (N + BR - 1) // BR
    if none:
        out, scr = _alloc_none(x, (N,))
        mode = 0
    else:
        scr, out, mode = _alloc_reduce(xdtype, P, dev, "mean" if mean else "sum")
    block_p = 16 if P < 16 else min(_np2(P), 1024)
    _launch(_ce_smallc_flat_kernel, (P,),
            (x, tgt, out, scr, N, tgt.stride(0), ignore_index, P),
            {"C": C, "BLOCK_R": BR, "MODE": mode, "MEAN": mean,
             "BLOCK_P": block_p, "TARGET_INT32": tgt.dtype is torch.int32,
             "num_warps": 4})
    if mode == 1:
        _reduce_with_scratch(scr, out, P, mean)
    return out


# ------------------------------ high-rank hard ------------------------------
def _run_hr_hard(x, tgt, N, C, D, none, mean, ignore_index, xdtype, dev):
    if not _spatial_packed(x):
        x = x.contiguous()  # fallback for exotic spatial layouts
    if not _spatial_packed(tgt):
        tgt = tgt.contiguous()
    rows = N * D
    if rows <= 512 and C >= 512:
        # very low row parallelism (e.g. N=3, D=91, C=4001): strided row kernel
        return _run_hr_row(x, tgt, N, C, D, none, mean, ignore_index, xdtype, dev)
    if rows <= 8192:
        # low-row/high-C shapes: small-BLOCK_D tiled D-tile fills the SMs
        if D >= 768:
            BD, BC, nw = 8, 64, 4
        else:
            BD = 4 if D >= 4 else _np2(D)
            BC, nw = 64, 4
    else:
        # high-row shapes: 2D-tiled D-tile; small D uses narrower BLOCK_D for
        # more programs (case 9: D=367 -> BD=64), large D uses BD=128.
        if D <= 512:
            BD = 64 if D >= 64 else _np2(D)
        else:
            BD = 128
        BC, nw = 32, 8
    n_db = (D + BD - 1) // BD
    if N * n_db > 16384:
        return _run_hr_row(x, tgt, N, C, D, none, mean, ignore_index, xdtype, dev)
    P = N * n_db
    if none:
        out_shape = tuple(x.shape[:1]) + tuple(x.shape[2:])
        out, scr = _alloc_none(x, out_shape)
        mode = 0
    else:
        scr, out, mode = _alloc_reduce(xdtype, P, dev, "mean" if mean else "sum")
    block_p = 16 if P < 16 else min(_np2(P), 1024)
    _launch(_ce_hr_dtile2_hard_kernel, (n_db, N),
            (x, tgt, out, scr, N, C, D, x.stride(0), x.stride(1), tgt.stride(0), 1,
             ignore_index, n_db, P),
            {"BLOCK_D": BD, "BLOCK_C": BC, "MODE": mode, "MEAN": mean,
             "BLOCK_P": block_p, "GATHER": True, "TARGET_INT32": tgt.dtype is torch.int32,
             "num_warps": nw, "num_stages": 1})
    if mode == 1:
        _reduce_with_scratch(scr, out, P, mean)
    return out


def _run_hr_row(x, tgt, N, C, D, none, mean, ignore_index, xdtype, dev):
    rows = N * D
    if rows <= 8192:
        BR = 1
    else:
        BR = _np2((rows + 8191) // 8192)
        if BR > 64:
            BR = 64
    BC = _np2(C) if C <= 1024 else 1024
    P = (rows + BR - 1) // BR
    if none:
        out_shape = tuple(x.shape[:1]) + tuple(x.shape[2:])
        out, scr = _alloc_none(x, out_shape)
        mode = 0
    else:
        scr, out, mode = _alloc_reduce(xdtype, P, dev, "mean" if mean else "sum")
    block_p = 16 if P < 16 else min(_np2(P), 1024)
    _launch(_ce_hr_row_hard_kernel, (P,),
            (x, tgt, out, scr, rows, D, C, x.stride(0), x.stride(1), tgt.stride(0), 1,
             ignore_index, P),
            {"BLOCK_R": BR, "BLOCK_C": BC, "MODE": mode, "MEAN": mean,
             "BLOCK_P": block_p, "TARGET_INT32": tgt.dtype is torch.int32,
             "num_warps": 4})
    if mode == 1:
        _reduce_with_scratch(scr, out, P, mean)
    return out


# ---------------------------------- soft -----------------------------------
def _run_2d_soft(x, tgt, N, C, D, none, mean, xdtype, dev):
    if D > 1 and not _spatial_packed(tgt):
        tgt = tgt.contiguous()
    # Triton 3.8's OptimizeThreadLocality pass asserts `loopResult.hasOneUse()`
    # on this 4-loop-carried-value kernel for wider tiles (observed: BR=4 with
    # BC>=128, or BR=1 with BC>=1024).  A 2x64 tile compiles for every tested C
    # (including chunked C>64); soft labels are not part of the timed official
    # suite, so robustness is preferred over tuning here.
    BR, BC, nw = 2, min(64, _np2(C)), 4
    P = (N + BR - 1) // BR
    while P > 8192:
        BR *= 2
        P = (N + BR - 1) // BR
    if none:
        out_shape = tuple(x.shape[:1]) + tuple(x.shape[2:])
        out, scr = _alloc_none(x, out_shape)
        mode = 0
    else:
        scr, out, mode = _alloc_reduce(xdtype, P, dev, "mean" if mean else "sum")
    block_p = 16 if P < 16 else min(_np2(P), 1024)
    _launch(_ce2d_soft_kernel, (P,),
            (x, tgt, out, scr, N, C, x.stride(0), x.stride(1), tgt.stride(0), tgt.stride(1), P),
            {"BLOCK_R": BR, "BLOCK_C": BC, "MODE": mode, "MEAN": mean,
             "BLOCK_P": block_p, "num_warps": nw})
    if mode == 1:
        _reduce_with_scratch(scr, out, P, mean)
    return out


def _run_hr_soft(x, tgt, N, C, D, none, mean, xdtype, dev):
    if not _spatial_packed(x):
        x = x.contiguous()
    if not _spatial_packed(tgt):
        tgt = tgt.contiguous()
    BD = 128 if D >= 128 else _np2(D)
    n_db = (D + BD - 1) // BD
    while N * n_db > 16384:
        BD *= 2
        n_db = (D + BD - 1) // BD
    P = N * n_db
    if none:
        out_shape = tuple(x.shape[:1]) + tuple(x.shape[2:])
        out, scr = _alloc_none(x, out_shape)
        mode = 0
    else:
        scr, out, mode = _alloc_reduce(xdtype, P, dev, "mean" if mean else "sum")
    block_p = 16 if P < 16 else min(_np2(P), 1024)
    _launch(_ce_hr_dtile_soft_kernel, (n_db, N),
            (x, tgt, out, scr, N, C, D, x.stride(0), x.stride(1),
             tgt.stride(0), tgt.stride(1), 1, n_db, P),
            {"BLOCK_D": BD, "MODE": mode, "MEAN": mean,
             "BLOCK_P": block_p, "num_warps": 8})
    if mode == 1:
        _reduce_with_scratch(scr, out, P, mean)
    return out


# ===========================================================================
# Public entry point: metadata-keyed launch-plan cache fast path
# ===========================================================================
def _make_fast_plan(e1, g0, g1, g2, e2, dev, ints, out_shape, xdtype,
                    devobj, ak, out_align, scr_align, xc, tc, P):
    """Build a metadata-only replay closure for one launch plan.

    Captures compiled Triton launcher entries, grid, int runtime arguments,
    output shape/dtype/device, allocation kind, alignment values, contiguity
    flags and P.  It retains no input/output/scratch tensors and no stream.
    """
    empty = torch.empty
    f32 = torch.float32
    get_stream = _driver.active.get_current_stream
    if e1[0] is not None:
        def launch1(stream, args):
            e1[0](g0, g1, g2, stream, e1[1], False, False, e1[2],
                  None, None, None, None, None, e1[3], e1[4], args)
    else:
        ck1 = e1[1]
        def launch1(stream, args):
            ck1.run(g0, g1, g2, stream, ck1.function, ck1.packed_metadata,
                    None, None, None, *args)
    launch2 = None
    if e2 is not None:
        if e2[0] is not None:
            def launch2(stream, scr, out):
                e2[0](1, 1, 1, stream, e2[1], False, False, e2[2],
                      None, None, None, None, None, e2[3], e2[4],
                      (scr, out, P))
        else:
            ck2 = e2[1]
            def launch2(stream, scr, out):
                ck2.run(1, 1, 1, stream, ck2.function, ck2.packed_metadata,
                        None, None, None, scr, out, P)
    if ak == 0:
        def fast(x, tgt):
            if xc:
                x = x.contiguous()
            if tc:
                tgt = tgt.contiguous()
            out = empty(out_shape, dtype=xdtype, device=devobj)
            if (out.data_ptr() & 15) != out_align:
                return None
            stream = get_stream(dev)
            launch1(stream, (x, tgt, out, out) + ints)
            return out
    else:
        def fast(x, tgt):
            if xc:
                x = x.contiguous()
            if tc:
                tgt = tgt.contiguous()
            out = empty((), dtype=xdtype, device=devobj)
            scr = empty(2 * P, dtype=f32, device=devobj)
            if ((out.data_ptr() & 15) != out_align
                    or (scr.data_ptr() & 15) != scr_align):
                return None
            stream = get_stream(dev)
            launch1(stream, (x, tgt, out, scr) + ints)
            if launch2 is not None:
                launch2(stream, scr, out)
            return out
    return fast


def cross_entropy_loss(input, target, reduction="mean", ignore_index=-100):
    x = input
    tgt = target
    if reduction != "mean" and reduction != "sum" and reduction != "none":
        raise ValueError(f"invalid reduction {reduction!r}")
    if x.device.type != "cuda":
        raise ValueError("cross_entropy_loss requires CUDA tensors")
    if tgt.device != x.device:
        raise ValueError("input and target must be on the same device")
    try:
        if type(x) is not torch.Tensor or type(tgt) is not torch.Tensor:
            raise TypeError
        mkey = (x.shape, x.stride(), x.dtype, tgt.shape, tgt.stride(), tgt.dtype,
                reduction, ignore_index, x.device.index,
                x.data_ptr() & 15, tgt.data_ptr() & 15)
    except Exception:
        mkey = None
    if mkey is not None:
        plan = _PLAN_CACHE.get(mkey)
        if plan is not None:
            out = plan(x, tgt)
            if out is not None:
                return out
            update_plan = False
        else:
            update_plan = True
    else:
        update_plan = False
    _TL.launches = [] if update_plan else None
    try:
        out = _generic(x, tgt, reduction, ignore_index)
        launches = _TL.launches
    finally:
        _TL.launches = None  # never retain launch records (tensors) after this call
    if update_plan and launches:
        if len(launches) == 1 and reduction == "none":
            entry, g0, g1, g2, dev, margs = launches[0]
            ints = tuple(margs[4:])
            P = ints[-1]
            ak = 0
            e2 = None
            ko, ks = margs[2], margs[3]
            kx_ptr, kt_ptr = margs[0].data_ptr(), margs[1].data_ptr()
            oshape, odtype, odev = ko.shape, ko.dtype, ko.device
        elif len(launches) == 1:
            entry, g0, g1, g2, dev, margs = launches[0]
            ints = tuple(margs[4:])
            P = ints[-1]
            ko, ks = margs[2], margs[3]
            kx_ptr, kt_ptr = margs[0].data_ptr(), margs[1].data_ptr()
            oshape, odtype, odev = ko.shape, ko.dtype, ko.device
            ak = _alloc_kind(reduction, odtype, P)
            e2 = None
        elif len(launches) == 2:
            (e1, g0, g1, g2, dev, margs), (e2, rg0, rg1, rg2, _dev2, rargs) = launches
            ints = tuple(margs[4:])
            P = ints[-1]
            ko, ks = margs[2], margs[3]
            kx_ptr, kt_ptr = margs[0].data_ptr(), margs[1].data_ptr()
            oshape, odtype, odev = ko.shape, ko.dtype, ko.device
            ak = 3
            entry = e1
        else:
            entry = None
        if entry is not None:
            if len(_PLAN_CACHE) >= _PLAN_CACHE_MAX:
                _PLAN_CACHE.clear()
            _PLAN_CACHE[mkey] = _make_fast_plan(
                entry, g0, g1, g2, e2, dev, ints, tuple(oshape), odtype, odev, ak,
                ko.data_ptr() & 15, ks.data_ptr() & 15,
                kx_ptr != x.data_ptr(), kt_ptr != tgt.data_ptr(), P)
    return out
