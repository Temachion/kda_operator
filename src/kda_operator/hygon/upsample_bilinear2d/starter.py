"""Starter (round-0) strict-Triton upsample_bilinear2d for the BW1000 task.

This is a deliberately simple, correct starting point — the evaluator scores
the candidate (``workspace/candidate.py``) against the frozen FlagGems
baseline in ``baseline.py``.  The starter implements the PyTorch coordinate
mapping directly with a flat 1-D output tile: four neighbour loads per output
element, fp32 accumulation, cast back to the input dtype.

Semantics reproduced (see ``reference.py``):
  * NCHW input, output_size = (OH, OW), contiguous output of shape
    (N, C, OH, OW) in the input dtype/device;
  * align_corners=True: ``src = idx * (in - 1) / (out - 1)`` (0 when out == 1);
  * align_corners=False: ``src = max((idx + 0.5) * scale - 0.5, 0)`` where
    ``scale = 1 / scales_*`` if the explicit scale is given and positive,
    otherwise ``in / out``;
  * right/bottom neighbour index is ``min(i0 + 1, size - 1)``.
"""

import torch
import triton
import triton.language as tl

_FLAT_BLOCK = 1024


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


def run(input, output_size, align_corners=False, scales_h=None, scales_w=None):
    N, C, IH, IW = input.shape
    OH = int(output_size[0])
    OW = int(output_size[1])
    out = torch.empty((N, C, OH, OW), device=input.device, dtype=input.dtype)
    total = N * C * OH * OW
    if total == 0:
        return out
    rh = _reciprocal_scale(IH, OH, bool(align_corners), scales_h)
    rw = _reciprocal_scale(IW, OW, bool(align_corners), scales_w)
    s_n, s_c, s_h, s_w = input.stride()
    block = _FLAT_BLOCK if total >= 4096 else 256
    grid = (triton.cdiv(total, block),)
    _bilinear_flat_kernel[grid](
        out, input, total, s_n, s_c, s_h, s_w, rh, rw,
        C=C, OH=OH, OW=OW, IH=IH, IW=IW,
        ALIGN_CORNERS=bool(align_corners), BLOCK=block,
    )
    return out


def upsample_bilinear2d(input, output_size, align_corners=False, scales_h=None, scales_w=None):
    return run(input, output_size, align_corners, scales_h, scales_w)
