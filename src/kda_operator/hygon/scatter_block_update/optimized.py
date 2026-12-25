"""Strict-Triton ScatterBlockUpdate for Hygon BW1000 (gfx936, FlagTree 3.6).

Candidate v2 (lead): R1 plan-cache host path + contiguous-specialized fast
kernels and a tuned config policy.

  * Contiguous aligned calls take the fast plan keyed by dtype/shape/device.
    D=1 uses `_sbu_flat_contig_kernel` (folded contiguous offsets); D>1 uses
    `_sbu_rows_contig_kernel` with folded contiguous inner strides and `D` as a
    compile-time constexpr so the D loop is unrolled and tails are constant.
    T/bn/bs remain runtime args that Triton specializes (1 / %16 / other); the
    launch cache key mirrors that specialization.
  * Non-contiguous or unaligned calls take the general plan keyed by explicit
    strides/alignment and use the general stride-aware kernels.
  * Plans are closures capturing only config ints + pre-bound launcher; the
    current HIP stream is fetched every call.  No tensor results or stream
    handles are cached.

All device work is Triton; PyTorch is used only for metadata and the current
HIP stream.  In-place: returns `input` (same storage).
"""

import torch
import triton
import triton.language as tl
from triton.runtime import driver as _triton_driver

_GET_STREAM = _triton_driver.active.get_current_stream
_LAUNCH_CACHE = {}
_PLAN_CACHE = {}


# ---------------------------------------------------------------------------
# Pre-bound FlagTree launcher
# ---------------------------------------------------------------------------
def _bind(kernel, key, args, grid, num_warps, num_stages):
    entry = _LAUNCH_CACHE.get(key)
    if entry is None:
        ck = kernel.warmup(*args, grid=grid, num_warps=num_warps,
                           num_stages=num_stages)
        ck._init_handles()
        run = ck.run
        entry = (run.launch, run.launch_cooperative_grid,
                 run.profile_scratch_size or None, ck.function,
                 ck.packed_metadata, ck)
        _LAUNCH_CACHE[key] = entry
    return entry


def _icat(value):
    """Mirror Triton integer specialization: 1 is constexpr, %16==0 is D."""
    if value == 1:
        return 1
    if value % 16 == 0:
        return 2
    return 0


def _p2(value):
    return 1 << (value - 1).bit_length() if value > 1 else 1


# ---------------------------------------------------------------------------
# Fast contiguous kernels
# ---------------------------------------------------------------------------
@triton.jit
def _sbu_flat_contig_kernel(IN, IDX, UPD, T, bn, bs, BLOCK_T: tl.constexpr):
    """D=1 contiguous: IN[r0*bs + r1] = UPD[k]; IDX contiguous (T,2)."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    rmask = rows < T
    rows64 = rows.to(tl.int64)

    r0 = tl.load(IDX + rows64 * 2, mask=rmask, other=0).to(tl.int64)
    r1 = tl.load(IDX + rows64 * 2 + 1, mask=rmask, other=0).to(tl.int64)
    r0 = tl.where(r0 < 0, r0 + bn, r0)
    r1 = tl.where(r1 < 0, r1 + bs, r1)

    vals = tl.load(UPD + rows64, mask=rmask, other=0)
    tl.store(IN + r0 * bs + r1, vals, mask=rmask)


@triton.jit
def _sbu_rows_contig_kernel(
    IN, IDX, UPD,
    T, bn, bs,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """D>1 contiguous: IN[(r0*bs + r1)*D + d] = UPD[k*D + d]."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    rmask = rows < T
    rows64 = rows.to(tl.int64)

    r0 = tl.load(IDX + rows64 * 2, mask=rmask, other=0).to(tl.int64)
    r1 = tl.load(IDX + rows64 * 2 + 1, mask=rmask, other=0).to(tl.int64)
    r0 = tl.where(r0 < 0, r0 + bn, r0)
    r1 = tl.where(r1 < 0, r1 + bs, r1)

    base_dst = (r0 * bs + r1) * D
    base_src = rows64 * D
    for d0 in range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        mask = rmask[:, None] & (offs_d < D)[None, :]
        vals = tl.load(UPD + base_src[:, None] + offs_d[None, :], mask=mask)
        tl.store(IN + base_dst[:, None] + offs_d[None, :], vals, mask=mask)


# ---------------------------------------------------------------------------
# General stride-aware kernels (non-contiguous / unaligned fallback)
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["T", "bn", "bs"])
def _sbu_flat_kernel(
    IN, IDX, UPD,
    T, bn, bs,
    in_s0, in_s1,
    idx_s0, idx_s1,
    upd_s0,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    rmask = rows < T
    rows64 = rows.to(tl.int64)

    i0 = tl.load(IDX + rows64 * idx_s0, mask=rmask, other=0).to(tl.int64)
    i1 = tl.load(IDX + rows64 * idx_s0 + idx_s1, mask=rmask, other=0).to(tl.int64)
    i0 = tl.where(i0 < 0, i0 + bn, i0)
    i1 = tl.where(i1 < 0, i1 + bs, i1)

    vals = tl.load(UPD + rows64 * upd_s0, mask=rmask, other=0)
    tl.store(IN + i0 * in_s0 + i1 * in_s1, vals, mask=rmask)


@triton.jit(do_not_specialize=["T", "D", "bn", "bs"])
def _sbu_rows_kernel(
    IN, IDX, UPD,
    T, D, bn, bs,
    in_s0, in_s1, in_s2,
    idx_s0, idx_s1,
    upd_s0, upd_s1,
    BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    rmask = rows < T
    rows64 = rows.to(tl.int64)

    i0 = tl.load(IDX + rows64 * idx_s0, mask=rmask, other=0).to(tl.int64)
    i1 = tl.load(IDX + rows64 * idx_s0 + idx_s1, mask=rmask, other=0).to(tl.int64)
    i0 = tl.where(i0 < 0, i0 + bn, i0)
    i1 = tl.where(i1 < 0, i1 + bs, i1)

    in_base = i0 * in_s0 + i1 * in_s1
    upd_base = rows64 * upd_s0
    d_offs = tl.arange(0, BLOCK_D)
    for d0 in range(0, D, BLOCK_D):
        cols = (d0 + d_offs).to(tl.int64)
        cmask = cols < D
        mask = rmask[:, None] & cmask[None, :]
        vals = tl.load(
            UPD + upd_base[:, None] + cols[None, :] * upd_s1,
            mask=mask, other=0,
        )
        tl.store(
            IN + in_base[:, None] + cols[None, :] * in_s2,
            vals, mask=mask,
        )


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def _pick_contig(T, D, itemsize):
    """Repeat-verified regime config (block_t, block_d, num_warps, num_stages).

    Derived from tuner sweeps (sweep-a/b/c, sweep-extra, sweep-repeat):
      * D=1: T<=16 one row; T<=256 64x4w; T<=4096 128x4w; T>4096 BT=clamp(T//512,
        128,512) x 4w, 2 stages (c2 128; c8/c14 512).
      * D>1: T==1 single row; T<=16 small grid (BD<=128, 4w); 16<T<=4096
        BT=8, BD<=64, 2w, 2s; T>4096 bandwidth-bound: D>=256 & it>=2 ->
        8x256/8w/2s (c5); it<=1 -> 32x128/2w/1s (c9); else -> 16x64/2w/1s
        (c10/c17).
    """
    if D == 1:
        if T <= 16:
            return max(1, _p2(T)), 1, 1, 1
        if T <= 256:
            return 64, 1, 4, 2
        if T <= 4096:
            return 128, 1, 4, 2
        return min(512, max(128, T // 512)), 1, 4, 2
    p2D = _p2(D)
    if T == 1:
        return 1, min(128, max(4, p2D)), 1, 1
    if T <= 16:
        bd = min(128, max(4, p2D))
        nw = 4 if bd >= 32 else 1
        return min(2, max(1, _p2(T))), bd, nw, 2
    if T <= 4096:
        bd = min(64, max(4, p2D))
        nw = 2 if bd >= 64 else 1
        return 8, bd, nw, 2
    if D >= 256 and itemsize >= 2:
        return 8, min(256, max(4, p2D)), 8, 2
    if itemsize <= 1:
        return 32, min(128, max(4, p2D)), 2, 1
    return 16, min(64, max(4, p2D)), 2, 1


def _pick_general(T, D):
    if D == 1:
        bt = min(512, max(1, _p2(T)))
        nw = 4 if bt >= 256 else (2 if bt >= 64 else 1)
        return bt, 1, nw, 1
    bd = min(256, max(1, _p2(D)))
    bt = max(1, min(64, 2048 // bd))
    bt = min(bt, max(1, _p2(T)))
    elems = bt * bd
    nw = 8 if elems >= 2048 else (4 if elems >= 1024 else (2 if elems >= 256 else 1))
    return bt, bd, nw, 2


# ---------------------------------------------------------------------------
# Plan builders
# ---------------------------------------------------------------------------
def _make_contig_plan(inp, idx, upd, dev):
    bn, bs, D = (int(s) for s in inp.shape)
    T = int(idx.shape[0])
    itemsize = inp.element_size()
    block_t, block_d, nw, ns = _pick_contig(T, D, itemsize)
    gx = (T + block_t - 1) // block_t

    if D == 1:
        args0 = (inp, idx, upd, T, bn, bs, block_t)
        lkey = ("fc", inp.dtype, idx.dtype, _icat(T), _icat(bn), _icat(bs),
                block_t, nw, ns, dev)
        l, coop, scratch, fn, md, _ck = _bind(
            _sbu_flat_contig_kernel, lkey, args0, (gx,), nw, ns)

        def run(inp_, idx_, upd_, stream_,
                _l=l, _coop=coop, _scratch=scratch, _fn=fn, _md=md,
                _gx=gx, _T=T, _bn=bn, _bs=bs, _bt=block_t):
            _l(_coop, _gx, 1, 1, stream_, _fn, _scratch, _md,
               None, None, None, inp_, idx_, upd_, _T, _bn, _bs, _bt)

        return run

    args0 = (inp, idx, upd, T, bn, bs, D, block_t, block_d)
    lkey = ("rc", inp.dtype, idx.dtype, D, _icat(T), _icat(bn), _icat(bs),
            block_t, block_d, nw, ns, dev)
    l, coop, scratch, fn, md, _ck = _bind(
        _sbu_rows_contig_kernel, lkey, args0, (gx,), nw, ns)

    def run(inp_, idx_, upd_, stream_,
            _l=l, _coop=coop, _scratch=scratch, _fn=fn, _md=md,
            _gx=gx, _T=T, _bn=bn, _bs=bs, _D=D,
            _bt=block_t, _bd=block_d):
        _l(_coop, _gx, 1, 1, stream_, _fn, _scratch, _md,
           None, None, None, inp_, idx_, upd_, _T, _bn, _bs, _D,
           _bt, _bd)

    return run


def _make_general_plan(inp, idx, upd, dev, aligned):
    shape = inp.shape
    bn, bs, D = int(shape[0]), int(shape[1]), int(shape[2])
    T = int(idx.shape[0])
    in_s0, in_s1, in_s2 = (int(s) for s in inp.stride())
    idx_s0, idx_s1 = (int(s) for s in idx.stride())
    upd_s0, upd_s1 = (int(s) for s in upd.stride())
    block_t, block_d, nw, ns = _pick_general(T, D)
    gx = (T + block_t - 1) // block_t

    if D == 1:
        args0 = (inp, idx, upd, T, bn, bs, in_s0, in_s1,
                 idx_s0, idx_s1, upd_s0, block_t)
        if aligned:
            lkey = ("gf", inp.dtype, idx.dtype, _icat(in_s0), _icat(in_s1),
                    _icat(idx_s0), _icat(idx_s1), _icat(upd_s0),
                    block_t, nw, ns, dev)
            l, coop, scratch, fn, md, _ck = _bind(
                _sbu_flat_kernel, lkey, args0, (gx,), nw, ns)

            def run(inp_, idx_, upd_, stream_,
                    _l=l, _coop=coop, _scratch=scratch, _fn=fn, _md=md,
                    _gx=gx, _T=T, _bn=bn, _bs=bs, _is0=in_s0, _is1=in_s1,
                    _ix0=idx_s0, _ix1=idx_s1, _us0=upd_s0, _bt=block_t):
                _l(_coop, _gx, 1, 1, stream_, _fn, _scratch, _md,
                   None, None, None, inp_, idx_, upd_, _T, _bn, _bs,
                   _is0, _is1, _ix0, _ix1, _us0, _bt)

            return run

        def run(inp_, idx_, upd_, stream_,
                _T=T, _bn=bn, _bs=bs, _is0=in_s0, _is1=in_s1,
                _ix0=idx_s0, _ix1=idx_s1, _us0=upd_s0, _bt=block_t,
                _nw=nw, _ns=ns, _gx=gx):
            _sbu_flat_kernel[(_gx,)](
                inp_, idx_, upd_, _T, _bn, _bs, _is0, _is1,
                _ix0, _ix1, _us0, _bt, num_warps=_nw, num_stages=_ns)

        return run

    args0 = (inp, idx, upd, T, D, bn, bs,
             in_s0, in_s1, in_s2, idx_s0, idx_s1, upd_s0, upd_s1,
             block_t, block_d)
    if aligned:
        lkey = ("gr", inp.dtype, idx.dtype,
                _icat(in_s0), _icat(in_s1), _icat(in_s2),
                _icat(idx_s0), _icat(idx_s1), _icat(upd_s0), _icat(upd_s1),
                block_t, block_d, nw, ns, dev)
        l, coop, scratch, fn, md, _ck = _bind(
            _sbu_rows_kernel, lkey, args0, (gx,), nw, ns)

        def run(inp_, idx_, upd_, stream_,
                _l=l, _coop=coop, _scratch=scratch, _fn=fn, _md=md,
                _gx=gx, _T=T, _D=D, _bn=bn, _bs=bs,
                _is0=in_s0, _is1=in_s1, _is2=in_s2,
                _ix0=idx_s0, _ix1=idx_s1, _us0=upd_s0, _us1=upd_s1,
                _bt=block_t, _bd=block_d):
            _l(_coop, _gx, 1, 1, stream_, _fn, _scratch, _md,
               None, None, None, inp_, idx_, upd_, _T, _D, _bn, _bs,
               _is0, _is1, _is2, _ix0, _ix1, _us0, _us1, _bt, _bd)

        return run

    def run(inp_, idx_, upd_, stream_,
            _T=T, _D=D, _bn=bn, _bs=bs,
            _is0=in_s0, _is1=in_s1, _is2=in_s2,
            _ix0=idx_s0, _ix1=idx_s1, _us0=upd_s0, _us1=upd_s1,
            _bt=block_t, _bd=block_d, _nw=nw, _ns=ns, _gx=gx):
        _sbu_rows_kernel[(_gx,)](
            inp_, idx_, upd_, _T, _D, _bn, _bs,
            _is0, _is1, _is2, _ix0, _ix1, _us0, _us1,
            _bt, _bd, num_warps=_nw, num_stages=_ns)

    return run


# ---------------------------------------------------------------------------
# Public entry point (R3 lean hot path)
# ---------------------------------------------------------------------------
def _validate_contract(input, indices, update, dev):
    shape = input.shape
    if len(shape) != 3:
        raise ValueError(f"input must be rank 3, got shape {tuple(shape)}")
    ishape = indices.shape
    if len(ishape) != 2 or ishape[1] != 2:
        raise ValueError(f"indices must have shape (T, 2), got {tuple(ishape)}")
    ushape = update.shape
    if len(ushape) != 2 or ushape[0] != ishape[0] or ushape[1] != shape[2]:
        raise ValueError(f"update must have shape (T, D), got {tuple(ushape)}")
    idt = indices.dtype
    if idt is not torch.int32 and idt is not torch.int64:
        raise TypeError(f"unsupported indices dtype {idt}")
    if update.dtype is not input.dtype:
        raise TypeError("update dtype must match input dtype")
    if dev < 0:
        raise ValueError("input must be a CUDA/HIP tensor")
    if indices.get_device() != dev or update.get_device() != dev:
        raise ValueError("all tensors must be on the same device")


def scatter_block_update(input, indices, update):
    """In-place ScatterBlockUpdate, strict Triton (lean hot path).

    The cache key covers dtype (input/indices/update), all three shapes and the
    device; a plan hit therefore implies the shape/dtype/rank contract already
    validated when the plan was created.  Contiguity and 16B pointer alignment
    are still checked on every call to choose the correct plan/launcher.  The
    cold path performs the full contract validation before building a plan.
    """
    xd = input.dtype
    idt = indices.dtype
    ud = update.dtype
    shape = input.shape
    ishape = indices.shape
    ushape = update.shape
    dev = input.get_device()
    if indices.get_device() != dev or update.get_device() != dev:
        raise ValueError("all tensors must be on the same device")

    contig = (input.is_contiguous() and indices.is_contiguous()
              and update.is_contiguous())
    aligned = ((input.data_ptr() | indices.data_ptr() | update.data_ptr())
               & 15) == 0

    if contig and aligned:
        key = (xd, idt, ud, shape, ishape, ushape, dev)
        plan = _PLAN_CACHE.get(key)
        if plan is not None:
            plan(input, indices, update, _GET_STREAM(dev))
            return input
        _validate_contract(input, indices, update, dev)
        if ishape[0] == 0 or shape[2] == 0:
            return input
        plan = _make_contig_plan(input, indices, update, dev)
        _PLAN_CACHE[key] = plan
        plan(input, indices, update, _GET_STREAM(dev))
        return input

    key = ("s", xd, idt, ud, shape, ishape, ushape,
           input.stride(), indices.stride(), update.stride(), dev, aligned)
    plan = _PLAN_CACHE.get(key)
    if plan is not None:
        plan(input, indices, update, _GET_STREAM(dev))
        return input
    _validate_contract(input, indices, update, dev)
    if ishape[0] == 0 or shape[2] == 0:
        return input
    plan = _make_general_plan(input, indices, update, dev, aligned)
    _PLAN_CACHE[key] = plan
    plan(input, indices, update, _GET_STREAM(dev))
    return input
