"""Strict-Triton CrossEntropyLoss for Hygon BW1000 (gfx936, FlagTree 3.6).

Entry point: cross_entropy_loss(input, target, reduction="mean", ignore_index=-100)

Design
------
Fast path (hard int32/int64 labels, contiguous input & target, aligned
pointers, rank 2..5): ONE fused Triton launch for the whole forward
(lse + target gather + ignore mask + reduction).  A persistent 1-D grid
sweeps work items; for mean/sum each program accumulates fp32 partial
loss/count, atomically adds them into a tiny fp32 workspace and the last
program to finish (atomic arrival counter) writes the scalar output (cast
once to the input dtype) and resets the workspace for the next call, so
steady-state calls need no torch memset.  reduction="none" stores row losses
directly and uses no workspace at all.

  * `_ce2d_kernel`       rank-2 (rows, C): row tiles of BLOCK_M rows;
                         online (max, sumexp) over C chunks in fp32.
  * `_ce_cf_kernel`      channel-first rank 3..5 (N, C, D), D=prod(spatial):
                         coalesced [BLOCK_C, BLOCK_D] tiles over (classes,
                         spatial), online over C chunks.
  * `_ce_cf_stream_kernel`  alternative channel-first kernel: one lane per
                         spatial position, K-unrolled class streaming.

Numerics: fp32 online max/sum, loss = log(S) + (m - x_t) (this grouping keeps
tiny-loss rows accurate); row losses and the mean/sum reduction are fp32 and
cast to the output dtype once.  Rows containing +/-inf logits follow the
PyTorch fp64-CPU golden behaviour (NaN), and all-ignored mean yields NaN.

Fallback path (soft float labels, non-contiguous layouts, unaligned or
odd-C inputs): generic persistent strided row kernel + tiny reduce kernel
(normal Triton launches; not timed by the official suite).

Host overhead: a per-geometry plan cache holds compiled launch metadata and
config ints only (no input/output tensors, no stream handles, no graphs).
The only cached tensor is the 3-float workspace per (device, stream), which
the last program of every mean/sum launch resets to zero before the kernel
ends, so calls on the same stream are race-free and back-to-back calls of
different shapes are safe.  The current stream is queried on every call.
"""

import torch
import triton
import triton.language as tl
from triton.runtime import driver as _triton_driver

_GET_STREAM = _triton_driver.active.get_current_stream
_LAUNCH_CACHE = {}
_PLAN_CACHE = {}
_WS_CACHE = {}
_NEG_INF = float("-inf")
_POS_INF = float("inf")
_NAN = float("nan")


# ---------------------------------------------------------------------------
# Launcher helpers
# ---------------------------------------------------------------------------
def _bind(kernel, spec_key, spec_args, grid, num_warps, num_stages):
    """Compile once and cache the pre-bound FlagTree HIP launcher."""
    entry = _LAUNCH_CACHE.get(spec_key)
    if entry is None:
        ck = kernel.warmup(*spec_args, grid=grid, num_warps=num_warps,
                           num_stages=num_stages)
        ck._init_handles()
        run = ck.run
        entry = (run.launch, run.launch_cooperative_grid,
                 run.profile_scratch_size or None, ck.function,
                 ck.packed_metadata, ck)
        _LAUNCH_CACHE[spec_key] = entry
    return entry


def _aligned16(*tensors):
    for t in tensors:
        if (t.data_ptr() & 15) != 0:
            return False
    return True


def _next_pow2(value):
    return 1 << (value - 1).bit_length() if value > 1 else 1


def _get_ws(dev, dev_idx, stream):
    """Per-(device, stream) 3-float workspace: [sum, count, arrival counter].

    Reset to zero by the last program of every mean/sum launch; keyed by
    stream so concurrent calls on different streams never share it.
    """
    key = (dev_idx, stream)
    ws = _WS_CACHE.get(key)
    if ws is None:
        ws = torch.zeros(3, dtype=torch.float32, device=dev)
        _WS_CACHE[key] = ws
    return ws


# ---------------------------------------------------------------------------
# Fast-path kernels: single launch, hard labels, contiguous
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["rows", "C", "ignore_index"])
def _ce2d_kernel(
    X, T, OUT, WS, rows, C, ignore_index,
    BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
    MODE_NONE: tl.constexpr, MEAN: tl.constexpr,
):
    """Rank-2 (rows, C) fused loss, persistent 1-D grid, last-block finalize."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total_blocks = (rows + BLOCK_M - 1) // BLOCK_M
    acc_s = 0.0
    acc_n = 0.0
    for blk in range(pid, total_blocks, nprog):
        row_offs = blk * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = row_offs < rows
        # Start from the most negative finite fp32 instead of -inf so an
        # all-(-inf) early class chunk yields exp(-inf - -FLT_MAX) = 0 rather
        # than exp(-inf - -inf) = NaN, which would poison s even when later
        # classes are finite.  For any finite maximum this is identical.
        m = tl.full([BLOCK_M], -3.4028234663852886e38, tl.float32)
        s = tl.zeros([BLOCK_M], tl.float32)
        for off in range(0, C, BLOCK_C):
            cols = off + tl.arange(0, BLOCK_C)
            mask = row_mask[:, None] & (cols[None, :] < C)
            v = tl.load(X + row_offs[:, None] * C + cols[None, :],
                        mask=mask, other=-float("inf")).to(tl.float32)
            cm = tl.maximum(m, tl.max(v, axis=1))
            s = s * tl.exp(m - cm) + tl.sum(tl.exp(v - cm[:, None]), axis=1)
            m = cm
        tgt = tl.load(T + row_offs, mask=row_mask, other=ignore_index)
        valid = row_mask & (tgt != ignore_index) & (tgt >= 0) & (tgt < C)
        tsafe = tl.where(valid, tgt, 0).to(tl.int32)
        tlogit = tl.load(X + row_offs * C + tsafe, mask=valid,
                         other=0.0).to(tl.float32)
        loss = tl.log(s) + (m - tlogit)
        loss = tl.where(valid, loss, 0.0)
        if MODE_NONE:
            tl.store(OUT + row_offs, loss.to(OUT.dtype.element_ty), mask=row_mask)
        else:
            acc_s += tl.sum(loss, axis=0)
            acc_n += tl.sum(valid.to(tl.float32), axis=0)
    if not MODE_NONE:
        tl.atomic_add(WS, acc_s)
        tl.atomic_add(WS + 1, acc_n)
        done = tl.atomic_add(WS + 2, 1.0)
        if done == (nprog - 1).to(tl.float32):
            s_tot = tl.atomic_add(WS, 0.0)
            n_tot = tl.atomic_add(WS + 1, 0.0)
            if MEAN:
                res = s_tot / n_tot
            else:
                res = s_tot
            tl.store(OUT, res.to(OUT.dtype.element_ty))
            tl.store(WS, 0.0)
            tl.store(WS + 1, 0.0)
            tl.store(WS + 2, 0.0)


@triton.jit(do_not_specialize=["N", "C", "D", "ignore_index"])
def _ce_cf_kernel(
    X, T, OUT, WS, N, C, D, ignore_index,
    BLOCK_C: tl.constexpr, BLOCK_D: tl.constexpr,
    MODE_NONE: tl.constexpr, MEAN: tl.constexpr,
):
    """Channel-first (N, C, D) fused loss, coalesced [BLOCK_C, BLOCK_D] tiles."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    n_dblocks = (D + BLOCK_D - 1) // BLOCK_D
    total_blocks = n_dblocks * N
    acc_s = 0.0
    acc_n = 0.0
    for blk in range(pid, total_blocks, nprog):
        pid_n = blk // n_dblocks
        pid_d = blk - pid_n * n_dblocks
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        dmask = offs_d < D
        # See _ce2d_kernel: finite -FLT_MAX seed avoids NaN on all-(-inf) chunks.
        m = tl.full([BLOCK_D], -3.4028234663852886e38, tl.float32)
        s = tl.zeros([BLOCK_D], tl.float32)
        base = pid_n * C * D
        for off in range(0, C, BLOCK_C):
            offs_c = off + tl.arange(0, BLOCK_C)
            mask = (offs_c[:, None] < C) & dmask[None, :]
            v = tl.load(X + base + offs_c[:, None] * D + offs_d[None, :],
                        mask=mask, other=-float("inf")).to(tl.float32)
            cm = tl.maximum(m, tl.max(v, axis=0))
            s = s * tl.exp(m - cm) + tl.sum(tl.exp(v - cm[None, :]), axis=0)
            m = cm
        tgt = tl.load(T + pid_n * D + offs_d, mask=dmask, other=ignore_index)
        valid = dmask & (tgt != ignore_index) & (tgt >= 0) & (tgt < C)
        tsafe = tl.where(valid, tgt, 0).to(tl.int32)
        tlogit = tl.load(X + base + tsafe * D + offs_d, mask=valid,
                         other=0.0).to(tl.float32)
        loss = tl.log(s) + (m - tlogit)
        loss = tl.where(valid, loss, 0.0)
        r = pid_n * D + offs_d
        if MODE_NONE:
            tl.store(OUT + r, loss.to(OUT.dtype.element_ty), mask=dmask)
        else:
            acc_s += tl.sum(loss, axis=0)
            acc_n += tl.sum(valid.to(tl.float32), axis=0)
    if not MODE_NONE:
        tl.atomic_add(WS, acc_s)
        tl.atomic_add(WS + 1, acc_n)
        done = tl.atomic_add(WS + 2, 1.0)
        if done == (nprog - 1).to(tl.float32):
            s_tot = tl.atomic_add(WS, 0.0)
            n_tot = tl.atomic_add(WS + 1, 0.0)
            if MEAN:
                res = s_tot / n_tot
            else:
                res = s_tot
            tl.store(OUT, res.to(OUT.dtype.element_ty))
            tl.store(WS, 0.0)
            tl.store(WS + 1, 0.0)
            tl.store(WS + 2, 0.0)


@triton.jit(do_not_specialize=["N", "C", "D", "ignore_index"])
def _ce_cf_stream_kernel(
    X, T, OUT, WS, N, C, D, ignore_index,
    BLOCK_D: tl.constexpr, K: tl.constexpr,
    MODE_NONE: tl.constexpr, MEAN: tl.constexpr,
):
    """Channel-first (N, C, D): one lane per spatial position, K-unrolled c."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    n_dblocks = (D + BLOCK_D - 1) // BLOCK_D
    total_blocks = n_dblocks * N
    acc_s = 0.0
    acc_n = 0.0
    for blk in range(pid, total_blocks, nprog):
        pid_n = blk // n_dblocks
        pid_d = blk - pid_n * n_dblocks
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        dmask = offs_d < D
        base = pid_n * C * D
        m = tl.full([BLOCK_D], -float("inf"), tl.float32)
        s = tl.zeros([BLOCK_D], tl.float32)
        for c0 in range(0, C, K):
            for k in tl.static_range(K):
                c = c0 + k
                cmask = dmask & (c < C)
                v = tl.load(X + base + c * D + offs_d, mask=cmask,
                            other=-float("inf")).to(tl.float32)
                d = v - m
                d = tl.where(v == m, 0.0, d)
                e = tl.exp(-tl.abs(d))
                s = tl.where(v > m, s * e + 1.0, s + e)
                m = tl.maximum(m, v)
        tgt = tl.load(T + pid_n * D + offs_d, mask=dmask, other=ignore_index)
        valid = dmask & (tgt != ignore_index) & (tgt >= 0) & (tgt < C)
        tsafe = tl.where(valid, tgt, 0).to(tl.int32)
        tlogit = tl.load(X + base + tsafe * D + offs_d, mask=valid,
                         other=0.0).to(tl.float32)
        loss = tl.log(s) + (m - tlogit)
        loss = tl.where((m == float("inf")) | (m == -float("inf")),
                        float("nan"), loss)
        loss = tl.where(valid, loss, 0.0)
        r = pid_n * D + offs_d
        if MODE_NONE:
            tl.store(OUT + r, loss.to(OUT.dtype.element_ty), mask=dmask)
        else:
            acc_s += tl.sum(loss, axis=0)
            acc_n += tl.sum(valid.to(tl.float32), axis=0)
    if not MODE_NONE:
        tl.atomic_add(WS, acc_s)
        tl.atomic_add(WS + 1, acc_n)
        done = tl.atomic_add(WS + 2, 1.0)
        if done == (nprog - 1).to(tl.float32):
            s_tot = tl.atomic_add(WS, 0.0)
            n_tot = tl.atomic_add(WS + 1, 0.0)
            if MEAN:
                res = s_tot / n_tot
            else:
                res = s_tot
            tl.store(OUT, res.to(OUT.dtype.element_ty))
            tl.store(WS, 0.0)
            tl.store(WS + 1, 0.0)
            tl.store(WS + 2, 0.0)


# ---------------------------------------------------------------------------
# Generic fallback kernels (soft labels, arbitrary strides, unaligned)
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["R", "C", "D1", "D2", "D3",
                               "XSN", "XSC", "XS1", "XS2", "XS3",
                               "TSN", "TSC", "TS1", "TS2", "TS3", "ign"])
def _ce_nd_kernel(
    X, T, O, R, C, D1, D2, D3,
    XSN, XSC, XS1, XS2, XS3,
    TSN, TSC, TS1, TS2, TS3, ign,
    BC: tl.constexpr, MODE_NONE: tl.constexpr, SOFT: tl.constexpr,
):
    """One logical row per iteration, arbitrary strides for rank 2..5."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    D = D1 * D2 * D3
    local_sum = 0.0
    local_cnt = 0.0
    for r in range(pid, R, nprog):
        n = r // D
        s = r - n * D
        i2 = s % D3
        s1 = s // D3
        i1 = s1 % D2
        i0 = s1 // D2
        xb = n * XSN + i0 * XS1 + i1 * XS2 + i2 * XS3
        tb = n * TSN + i0 * TS1 + i1 * TS2 + i2 * TS3
        # Finite -FLT_MAX seed avoids NaN on all-(-inf) chunks (see _ce2d_kernel).
        m = -3.4028234663852886e38
        ssum = 0.0
        tsum = 0.0
        txsum = 0.0
        for c0 in range(0, C, BC):
            offs_c = c0 + tl.arange(0, BC)
            cmask = offs_c < C
            v = tl.load(X + xb + offs_c * XSC, mask=cmask,
                        other=-float("inf")).to(tl.float32)
            cm = tl.maximum(m, tl.max(v, axis=0))
            ssum = ssum * tl.exp(m - cm) + tl.sum(tl.exp(v - cm), axis=0)
            m = cm
            if SOFT:
                tt = tl.load(T + tb + offs_c * TSC, mask=cmask,
                             other=0.0).to(tl.float32)
                tsum += tl.sum(tt, axis=0)
                txsum += tl.sum(tt * tl.where(cmask, v, 0.0), axis=0)
        logS = tl.log(ssum)
        if SOFT:
            loss = (m + logS) * tsum - txsum
            ok = 1
        else:
            t = tl.load(T + tb)
            ok = (t != ign) & (t >= 0) & (t < C)
            tsafe = tl.where(ok, t, 0).to(tl.int32)
            xt = tl.load(X + xb + tsafe * XSC, mask=ok,
                         other=0.0).to(tl.float32)
            loss = logS + (m - xt)
        if MODE_NONE:
            if SOFT:
                tl.store(O + r, loss.to(O.dtype.element_ty))
            else:
                tl.store(O + r, tl.where(ok, loss, 0.0).to(O.dtype.element_ty))
        else:
            if SOFT:
                local_sum += loss
                local_cnt += 1.0
            else:
                local_sum += tl.where(ok, loss, 0.0)
                local_cnt += ok.to(tl.float32)
    if not MODE_NONE:
        tl.store(O + pid, local_sum)
        tl.store(O + nprog + pid, local_cnt)


@triton.jit(do_not_specialize=["P"])
def _ce_reduce_kernel(WS, O, P, BLOCK: tl.constexpr, DO_DIV: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    s = 0.0
    c = 0.0
    for p0 in range(0, P, BLOCK):
        mask = (p0 + offs) < P
        s += tl.sum(tl.load(WS + p0 + offs, mask=mask, other=0.0), axis=0)
        c += tl.sum(tl.load(WS + P + p0 + offs, mask=mask, other=0.0),
                    axis=0)
    if DO_DIV:
        s = s / c
    tl.store(O, s.to(O.dtype.element_ty))


# ---------------------------------------------------------------------------
# Config selection (tuned on Hygon BW1000; see REPORT.md)
# ---------------------------------------------------------------------------
def _plan_2d(rows, C, itemsize, mode_none):
    """(BLOCK_M, BLOCK_C, num_warps, num_stages, cap) for rank-2 inputs."""
    if C <= 4:
        return 2048, _next_pow2(C), 4, 2, 320
    if C <= 512:
        if mode_none and rows > 1024:
            # one warp per (4 rows x 512) block: smooth full-grid launch, avoids
            # the odd-C unaligned-row and small-tile grid-size anomalies.
            return 4, _next_pow2(C), 1, 2, 0
        return 1, _next_pow2(C), 4, 2, 320
    if C <= 1024:
        if rows >= 1200:
            return 2, 1024, 4, 2, 320
        return 1, 1024, 4, 2, 320
    if C <= 2049:
        return 1, 2048, 4, 2, 640
    if C <= 4096:
        return 1, 4096, 4, 2, 640
    # C > 4096
    if mode_none:
        return 1, 4096, 4, 2, 0
    if itemsize <= 2:
        if C >= 16384:
            # large fp16/bf16 sum/mean: wider grid + 2 warps is much faster
            return 1, 2048, 2, 2, 8192
        return 1, 4096, 4, 2, 0
    return 1, 4096, 4, 2, 0


def _plan_cf(N, C, D, itemsize, mode_none):
    """(kind, P1, P2, num_warps, num_stages, cap) for channel-first rank>2.

    kind 0 = tiled [BLOCK_C, BLOCK_D] (P1=BLOCK_C, P2=BLOCK_D)
    kind 1 = streaming class loop (P1=K, P2=BLOCK_D)
    cap == 0 means nprog = total_blocks.
    """
    if D >= 4096:
        if C <= 128:
            # large spatial extent, few classes: one-lane-per-position stream
            return 1, 8, 512, 8, 2, 320
        return 0, 128, 256, 4, 2, 320
    if C <= 3000 and N * ((D + 63) // 64) >= 128:
        bc = 128 if C > 64 else _next_pow2(C)
        return 0, bc, 64, 4, 2, 1600
    if C > 3000:
        return 0, 1024, 8, 8, 2, 0
    if D <= 128 or C < 512:
        bc = _next_pow2(C) if C < 512 else 1024
        nw = 8 if bc >= 1024 else 4
        bd = 8 if bc >= 1024 else 32
        return 0, bc, bd, nw, 2, 0
    if C >= 1500:
        return 0, 1024, 16, 8, 2, 0
    return 0, 256, 32, 4, 2, 0


# ---------------------------------------------------------------------------
# Plan building
# ---------------------------------------------------------------------------
def _build_fast_plan(x, target, reduction, ignore_index, dev_idx, ws0):
    ndim = x.dim()
    N = int(x.shape[0])
    C = int(x.shape[1])
    rows = x.numel() // C
    out_dtype = x.dtype
    dev = x.device
    mode_none = reduction == "none"
    mean = reduction == "mean"
    out_shape = tuple(target.shape) if mode_none else ()
    out0 = torch.empty(out_shape, dtype=out_dtype, device=dev)

    if ndim == 2:
        BM, BC, nw, ns, cap = _plan_2d(rows, C, x.element_size(), mode_none)
        total_blocks = (rows + BM - 1) // BM
        nprog = min(total_blocks, cap) if cap else total_blocks
        skey = ("2d", x.dtype, target.dtype, out_dtype, BM, BC, nw, ns,
                mode_none, mean, dev_idx)
        args0 = (x, target, out0, ws0, rows, C, ignore_index,
                 BM, BC, mode_none, mean)
        l, coop, scratch, fn, md, _ck = _bind(
            _ce2d_kernel, skey, args0, (nprog,), nw, ns)

        def run(x_, t_, out_, stream_, ws_,
                _l=l, _coop=coop, _scratch=scratch, _fn=fn, _md=md,
                _nprog=nprog, _rows=rows, _C=C, _ig=ignore_index,
                _BM=BM, _BC=BC, _mn=mode_none, _mean=mean):
            _l(_coop, _nprog, 1, 1, stream_, _fn, _scratch, _md,
               None, None, None, x_, t_, out_, ws_, _rows, _C, _ig,
               _BM, _BC, _mn, _mean)

        return out_shape, run, True

    # rank 3..5 channel-first contiguous: D = prod(shape[2:])
    D = rows // N
    kind, P1, P2, nw, ns, cap = _plan_cf(N, C, D, x.element_size(),
                                        mode_none)
    if kind == 0:
        total_blocks = N * ((D + P2 - 1) // P2)
        nprog = min(total_blocks, cap) if cap else total_blocks
        skey = ("cft", x.dtype, target.dtype, out_dtype, P1, P2, nw, ns,
                mode_none, mean, dev_idx)
        args0 = (x, target, out0, ws0, N, C, D, ignore_index,
                 P1, P2, mode_none, mean)
        l, coop, scratch, fn, md, _ck = _bind(
            _ce_cf_kernel, skey, args0, (nprog,), nw, ns)

        def run(x_, t_, out_, stream_, ws_,
                _l=l, _coop=coop, _scratch=scratch, _fn=fn, _md=md,
                _nprog=nprog, _N=N, _C=C, _D=D, _ig=ignore_index,
                _P1=P1, _P2=P2, _mn=mode_none, _mean=mean):
            _l(_coop, _nprog, 1, 1, stream_, _fn, _scratch, _md,
               None, None, None, x_, t_, out_, ws_, _N, _C, _D, _ig,
               _P1, _P2, _mn, _mean)

        return out_shape, run, True

    # streaming channel-first (P1=K, P2=BLOCK_D)
    total_blocks = N * ((D + P2 - 1) // P2)
    nprog = min(total_blocks, cap) if cap else total_blocks
    skey = ("cfs", x.dtype, target.dtype, out_dtype, P2, P1, nw, ns,
            mode_none, mean, dev_idx)
    args0 = (x, target, out0, ws0, N, C, D, ignore_index,
             P2, P1, mode_none, mean)
    l, coop, scratch, fn, md, _ck = _bind(
        _ce_cf_stream_kernel, skey, args0, (nprog,), nw, ns)

    def run(x_, t_, out_, stream_, ws_,
            _l=l, _coop=coop, _scratch=scratch, _fn=fn, _md=md,
            _nprog=nprog, _N=N, _C=C, _D=D, _ig=ignore_index,
            _BD=P2, _K=P1, _mn=mode_none, _mean=mean):
        _l(_coop, _nprog, 1, 1, stream_, _fn, _scratch, _md,
           None, None, None, x_, t_, out_, ws_, _N, _C, _D, _ig,
           _BD, _K, _mn, _mean)

    return out_shape, run, True


def _build_slow_plan(x, target, reduction, ignore_index, dev_idx, key):
    """Generic strided path: `_ce_nd_kernel` (+ reduce for mean/sum)."""
    ndim = x.dim()
    soft = target.is_floating_point()
    N = int(x.shape[0])
    C = int(x.shape[1])
    rows = x.numel() // C
    out_dtype = x.dtype
    dev = x.device
    mode_none = reduction == "none"
    mean = reduction == "mean"
    if soft:
        if tuple(target.shape) != tuple(x.shape):
            raise ValueError(
                "soft target shape must match input shape: "
                f"{tuple(target.shape)} vs {tuple(x.shape)}")
        out_shape = ((N,) + tuple(x.shape[2:])) if mode_none else ()
    else:
        expected = (N,) + tuple(x.shape[2:])
        if tuple(target.shape) != expected:
            raise ValueError(
                "hard target shape must match input without class dim: "
                f"{tuple(target.shape)} vs {expected}")
        out_shape = tuple(target.shape) if mode_none else ()

    # Map spatial dims (rank-2 has none) onto 3 generic slots.
    nsp = ndim - 2
    s_dims = list(x.shape[2:]) + [1] * (3 - nsp)
    x_st = list(x.stride())
    t_st = list(target.stride())
    x_s = x_st[2:] + [0] * (3 - nsp)
    XSN = int(x_st[0])
    XSC = int(x_st[1])
    if soft:
        t_s = t_st[2:] + [0] * (3 - nsp)
        TSN = int(t_st[0])
        TSC = int(t_st[1])
    else:
        t_s = t_st[1:] + [0] * (3 - nsp)
        TSN = int(t_st[0])
        TSC = 0
    D1, D2, D3 = int(s_dims[0]), int(s_dims[1]), int(s_dims[2])
    BC = 1024

    def run(x_, t_, out_, stream_, ws_):
        if mode_none:
            _ce_nd_kernel[(rows,)](
                x_, t_, out_, rows, C, D1, D2, D3,
                XSN, XSC, int(x_s[0]), int(x_s[1]), int(x_s[2]),
                TSN, TSC, int(t_s[0]), int(t_s[1]), int(t_s[2]),
                ignore_index, BC=BC, MODE_NONE=True, SOFT=soft,
                num_warps=4, num_stages=2)
            return
        P = min(rows, 320)
        wsl = torch.empty(2 * P, dtype=torch.float32, device=out_.device)
        _ce_nd_kernel[(P,)](
            x_, t_, wsl, rows, C, D1, D2, D3,
            XSN, XSC, int(x_s[0]), int(x_s[1]), int(x_s[2]),
            TSN, TSC, int(t_s[0]), int(t_s[1]), int(t_s[2]),
            ignore_index, BC=BC, MODE_NONE=False, SOFT=soft,
            num_warps=4, num_stages=2)
        _ce_reduce_kernel[(1,)](
            wsl, out_, P, BLOCK=1024, DO_DIV=mean,
            num_warps=4, num_stages=2)

    return out_shape, run, False


def _build_plan(x, target, reduction, ignore_index, dev_idx, ws0, fast):
    if fast:
        return _build_fast_plan(x, target, reduction, ignore_index,
                                dev_idx, ws0)
    return _build_slow_plan(x, target, reduction, ignore_index, dev_idx, None)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def cross_entropy_loss(input, target, reduction="mean", ignore_index=-100):
    x = input
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"invalid reduction: {reduction}")
    shape = x.shape
    ndim = len(shape)
    if ndim < 2 or ndim > 5:
        raise ValueError(f"input must have rank 2..5, got {ndim}")
    dev_idx = x.get_device()
    stream = _GET_STREAM(dev_idx if dev_idx >= 0 else 0)
    xd = x.dtype
    td = target.dtype
    tshape = target.shape
    xc = x.is_contiguous()
    tc = target.is_contiguous()
    strides = None if (xc and tc) else (x.stride(), target.stride())
    key = (xd, td, shape, tshape, reduction, ignore_index, xc, tc, strides,
           (x.data_ptr() | target.data_ptr()) & 15, dev_idx)
    plan = _PLAN_CACHE.get(key)
    if plan is None:
        dev = x.device
        hard = td is torch.int64 or td is torch.int32
        fast = (hard and int(shape[1]) >= 2 and xc and tc
                and key[-2] == 0)
        ws0 = None
        if fast:
            wkey = (dev_idx, stream)
            ws0 = _WS_CACHE.get(wkey)
            if ws0 is None:
                ws0 = torch.zeros(3, dtype=torch.float32, device=dev)
                _WS_CACHE[wkey] = ws0
        plan = _build_plan(x, target, reduction, ignore_index, dev_idx,
                           ws0, fast)
        _PLAN_CACHE[key] = plan
    out_shape, run, fast = plan
    out = x.new_empty(out_shape)
    if fast:
        wkey = (dev_idx, stream)
        ws = _WS_CACHE.get(wkey)
        if ws is None:
            ws = torch.zeros(3, dtype=torch.float32, device=x.device)
            _WS_CACHE[wkey] = ws
        run(x, target, out, stream, ws)
    else:
        run(x, target, out, stream, None)
    return out
