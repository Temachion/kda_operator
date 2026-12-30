# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Strict-Triton ``aten.upsample_bilinear2d`` (NCHW bilinear) for Hygon DCU.

Two paths cover the domain:

``_blk2x_kernel`` (exact 2x fast path, contiguous input)
    For the fixed 2x coordinate map (``align_corners=False``, no explicit
    scales, ``OH == 2*IH``, ``OW == 2*IW``) the interpolation weights are
    exactly ``1/4`` and ``3/4``.  With pair ``r = 1 .. IH`` the output rows

        even row 2r   = 0.25*row[r-1] + 0.75*row[r]
        odd  row 2r-1 = 0.75*row[r-1] + 0.25*row[r]

    and each mixed row is expanded horizontally by the same 1-D recurrence:
    ``even column = 0.25*left + 0.75*self``, ``odd column = 0.75*self + 0.25*right``.
    Each program owns ``BR`` consecutive image rows of one channel image and
    loads the ``BR`` row-pair stencils ``f = row[max(r-1,0)]`` and
    ``g = row[r]`` contiguously (each input row is read once), computes the
    vertical and horizontal mixes in fp32 registers, and builds the exactly
    ``OW``-wide rows with ``tl.join`` + ``tl.reshape`` for contiguous row
    stores.  The ±1 column shifts are done with an in-register ``tl.gather``
    (no extra global-shift loads).  Every output row ``0 .. OH-2`` is written
    by exactly one program; the clamped bottom row ``OH-1`` is written by the
    program owning ``r == IH`` separately (a horizontal resample of input row
    ``IH-1``, which is the PyTorch clamped edge rule).

``_bilinear_flat_kernel`` (general remainder)
    Flat 1-D output tile covering the whole remaining domain: non-2x ratios,
    ``align_corners=True``, explicit scales, 1x1 outputs, non-power-of-two or
    non-contiguous inputs.  Four neighbour loads per output element through
    the real strides, fp32 accumulation, cast back to the input dtype.

All paths reproduce PyTorch's coordinate mapping:
``src = idx*(in-1)/(out-1)`` for ``align_corners`` (0 when ``out == 1``),
otherwise ``src = max((idx + 0.5)*scale - 0.5, 0)`` with ``scale = 1/scales_*``
when given and positive, else ``in/out``; the right/bottom neighbour is
``min(i0 + 1, size - 1)``, matching PyTorch's ``i1p`` edge rule.
"""

import torch
import triton
import triton.language as tl

_UB_ELEMS = 2048
_FLAT_ELEMS = 2048
_TARGET_PROGRAMS = 256
_BLK_NPROG = 640

# Dispatch-layer caches (metadata keys only; never tensors or streams).
_LAUNCH_CACHE = {}
_STREAM_GETTER = None


# --------------------------------------------------------------------------
# exact 2x fast path: BR row-pairs per program, contiguous row stores
# --------------------------------------------------------------------------
@triton.jit
def _blk2x_kernel(
    ptr_o,
    ptr_i,
    IH: tl.constexpr,
    IW: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    NB: tl.constexpr,
    BR: tl.constexpr,
    NIMG: tl.constexpr,
    NPROG: tl.constexpr,
):
    """Persistent exact-2x kernel (one launch per full call)."""
    pid = tl.program_id(0)
    k = tl.arange(0, IW)[None, :]
    col = tl.arange(0, OW)[None, :]
    il = tl.broadcast_to(tl.maximum(tl.arange(0, IW) - 1, 0)[None, :], (BR, IW))
    ir = tl.broadcast_to(tl.minimum(tl.arange(0, IW) + 1, IW - 1)[None, :], (BR, IW))
    # write-through stores measured ~1.08x faster for 4-byte outputs on gfx936
    # and ~1.5% slower for 2-byte outputs, so select by output element size.
    F32: tl.constexpr = ptr_o.dtype.element_ty == tl.float32
    total = NIMG * NB
    for t in range(pid, total, NPROG):
        img = t // NB
        b = t - img * NB
        r = b * BR + tl.arange(0, BR)      # image-local input row indices
        ib = img * (IH * IW)
        ob = img * (OH * OW)
        m = (r < IH)[:, None]
        rm = tl.maximum(r - 1, 0)

        f = tl.load(ptr_i + ib + rm[:, None] * IW + k, mask=m, other=0.0).to(tl.float32)
        g = tl.load(ptr_i + ib + r[:, None] * IW + k, mask=m, other=0.0).to(tl.float32)

        vf = 0.25 * f + 0.75 * g
        vo = 0.75 * f + 0.25 * g
        vf_l = tl.gather(vf, il, 1)
        vf_r = tl.gather(vf, ir, 1)
        vo_l = tl.gather(vo, il, 1)
        vo_r = tl.gather(vo, ir, 1)

        ef = 0.25 * vf_l + 0.75 * vf
        df = 0.75 * vf + 0.25 * vf_r
        eo = 0.25 * vo_l + 0.75 * vo
        do = 0.75 * vo + 0.25 * vo_r

        pe = tl.reshape(tl.join(ef, df), (BR, OW)).to(ptr_o.dtype.element_ty)
        po = tl.reshape(tl.join(eo, do), (BR, OW)).to(ptr_o.dtype.element_ty)
        orow = (2 * r)[:, None] * OW + col
        om = m & (r > 0)[:, None]
        if F32:
            tl.store(ptr_o + ob + orow, pe, mask=m, cache_modifier=".wt")
            tl.store(ptr_o + ob + orow - OW, po, mask=om, cache_modifier=".wt")
        else:
            tl.store(ptr_o + ob + orow, pe, mask=m)
            tl.store(ptr_o + ob + orow - OW, po, mask=om)

        # clamped bottom row OH-1: horizontal resample of input row IH-1.
        # Only the block that owns input row IH-1 (block b == NB-1) can write
        # this row, so skip the extra gathers/join/store on all other blocks.
        if b == NB - 1:
            lm = (r == IH - 1)[:, None]
            g_l = tl.gather(g, il, 1)
            g_r = tl.gather(g, ir, 1)
            be = 0.25 * g_l + 0.75 * g
            bd = 0.75 * g + 0.25 * g_r
            pb = tl.reshape(tl.join(be, bd), (BR, OW)).to(ptr_o.dtype.element_ty)
            tl.store(ptr_o + ob + (OH - 1) * OW + tl.broadcast_to(col, (BR, OW)), pb,
                     mask=lm)


# --------------------------------------------------------------------------
# general path: flat 1-D tile, neighbours read through the real strides
# --------------------------------------------------------------------------
@triton.jit
def _bilinear_flat_kernel(
    ptr_o,
    ptr_i,
    total,
    s_n,
    s_c,
    s_h,
    s_w,
    rh,
    rw,
    C: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    ALIGN_CORNERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    ow = offs % OW
    row = offs // OW
    oh = row % OH
    nc = row // OH

    if ALIGN_CORNERS:
        if OH > 1:
            real_h = oh.to(tl.float32) * ((IH - 1.0) / (OH - 1.0))
        else:
            real_h = tl.zeros([BLOCK], dtype=tl.float32)
        if OW > 1:
            real_w = ow.to(tl.float32) * ((IW - 1.0) / (OW - 1.0))
        else:
            real_w = tl.zeros([BLOCK], dtype=tl.float32)
    else:
        real_h = tl.maximum((oh.to(tl.float32) + 0.5) * rh - 0.5, 0.0)
        real_w = tl.maximum((ow.to(tl.float32) + 0.5) * rw - 0.5, 0.0)

    h0 = real_h.to(tl.int32)
    w0 = real_w.to(tl.int32)
    hl = real_h - h0.to(tl.float32)
    wl = real_w - w0.to(tl.float32)

    h0 = tl.minimum(h0, IH - 1)
    w0 = tl.minimum(w0, IW - 1)
    h1 = tl.minimum(h0 + 1, IH - 1)
    w1 = tl.minimum(w0 + 1, IW - 1)

    n = nc // C
    c = nc - n * C
    base = n * s_n + c * s_c
    r0 = base + h0 * s_h
    r1 = base + h1 * s_h
    c0 = w0 * s_w
    c1 = w1 * s_w

    v00 = tl.load(ptr_i + (r0 + c0), mask=mask, other=0.0).to(tl.float32)
    v01 = tl.load(ptr_i + (r0 + c1), mask=mask, other=0.0).to(tl.float32)
    v10 = tl.load(ptr_i + (r1 + c0), mask=mask, other=0.0).to(tl.float32)
    v11 = tl.load(ptr_i + (r1 + c1), mask=mask, other=0.0).to(tl.float32)

    w0l = 1.0 - wl
    h0l = 1.0 - hl
    top = w0l * v00 + wl * v01
    bot = w0l * v10 + wl * v11
    val = h0l * top + hl * bot

    tl.store(ptr_o + offs, val.to(ptr_o.dtype.element_ty), mask=mask)


def _reciprocal_scale(in_size, out_size, align_corners, scale):
    if align_corners:
        if out_size > 1:
            return (in_size - 1) / (out_size - 1)
        return 0.0
    if scale is not None and scale > 0:
        return 1.0 / float(scale)
    return in_size / out_size


def _pick_flat_block(total):
    if total >= (1 << 20):
        return _FLAT_ELEMS
    if total >= (1 << 16):
        return 1024
    if total >= (1 << 12):
        return 512
    return 256


def _pick_block_rows(ih, images):
    br = 4 if ih >= 16 else 2
    if images * triton.cdiv(ih, br) < 64:
        br = 2
    if images * triton.cdiv(ih, br) < 64:
        br = 1
    return max(1, br)


def _get_raw_stream(device_index):
    """Current raw stream handle from the Triton runtime (no torch._C)."""
    global _STREAM_GETTER
    if _STREAM_GETTER is None:
        try:
            from triton.runtime import driver
            active = driver.active
            _STREAM_GETTER = active.get_current_stream
        except Exception:
            _STREAM_GETTER = lambda _idx: 0
    return _STREAM_GETTER(device_index)


def _load_launcher(compiled):
    """(launch, function, packed_metadata) for the raw C launcher, or None."""
    try:
        launcher = compiled.run
        launch = getattr(launcher, "launch", None)
        if launch is None:
            return None
        return (launch, compiled.function, compiled.packed_metadata)
    except Exception:
        return None


def _run_blk2x(input, out, N, C, IH, IW, OH, OW):
    images = N * C
    br = _pick_block_rows(IH, images)
    nb = triton.cdiv(IH, br)
    nprog = min(images * nb, _BLK_NPROG)
    compiled = _blk2x_kernel[(nprog,)](
        out, input, IH=IH, IW=IW, OH=OH, OW=OW, NB=nb, BR=br,
        NIMG=images, NPROG=nprog,
    )
    launcher = _load_launcher(compiled)
    if launcher is not None:
        launch, fn, pm = launcher
        return (launch, fn, pm, nprog, (IH, IW, OH, OW, nb, br, images, nprog))
    return None


def run(input, output_size, align_corners=False, scales_h=None, scales_w=None):
    N, C, IH, IW = input.shape
    oh = int(output_size[0])
    ow = int(output_size[1])
    out = input.new_empty((N, C, oh, ow))
    total = N * C * oh * ow
    if total == 0:
        return out

    ac = bool(align_corners)
    dtype = input.dtype
    # Host-side fast path: one metadata-key lookup ahead of the stride and
    # predicate chain.  The cached entry is a compiled exact-2x kernel and is
    # only valid for a fully contiguous input, so the full stride check still
    # guards the cached reuse (a non-contiguous view with the same shape must
    # not take the contiguous fast path).
    if not ac and scales_h is None and scales_w is None:
        key = (N, C, IH, IW, oh, ow, dtype, input.device)
        entry = _LAUNCH_CACHE.get(key)
        if entry is not None:
            s_n, s_c, s_h, s_w = input.stride()
            if (s_w == 1 and s_h == IW and s_c == IH * IW
                    and s_n == C * IH * IW):
                launch, fn, pm, grid0, args = entry
                launch(0, grid0, 1, 1, _get_raw_stream(input.device.index),
                       fn, None, pm, None, None, None, out, input, *args)
                return out

    s_n, s_c, s_h, s_w = input.stride()
    contiguous = (s_w == 1 and s_h == IW and s_c == IH * IW and s_n == C * IH * IW)

    if (
        not ac
        and scales_h is None
        and scales_w is None
        and contiguous
        and ow == 2 * IW
        and oh == 2 * IH
        and IW >= 8
        and (IW & (IW - 1)) == 0
        and IH >= 4
        and dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        key = (N, C, IH, IW, oh, ow, dtype, input.device)
        entry = _run_blk2x(input, out, N, C, IH, IW, oh, ow)
        if entry is not None:
            _LAUNCH_CACHE[key] = entry
        return out

    rh = _reciprocal_scale(IH, oh, ac, scales_h)
    rw = _reciprocal_scale(IW, ow, ac, scales_w)
    block = _pick_flat_block(total)
    grid = (triton.cdiv(total, block),)
    _bilinear_flat_kernel[grid](
        out, input, total, s_n, s_c, s_h, s_w, rh, rw,
        C=C, OH=oh, OW=ow, IH=IH, IW=IW,
        ALIGN_CORNERS=ac, BLOCK=block,
    )
    return out


def upsample_bilinear2d(input, output_size, align_corners=False, scales_h=None, scales_w=None):
    return run(input, output_size, align_corners, scales_h, scales_w)
