"""Correctness oracle for the upsample_bilinear2d task on Hygon BW1000.

This is the frozen PyTorch oracle from the delivered ``operators/upsample_bilinear2d``
contract (``references/pytorch/oracle.py``).  It is used for value/shape/dtype/
layout checks only; it is NOT the performance denominator (the performance
baseline is ``baseline.py``, the pinned FlagGems implementation).

Semantics:
  * ``input`` is NCHW (4-D) on the target device, dtype float16/bfloat16/float32.
  * ``output_size`` = (OH, OW) output spatial size.
  * ``align_corners`` selects the coordinate map:
      - True:  src = idx * (in - 1) / (out - 1)  (0 when out == 1)
      - False: src = max((idx + 0.5) * in / out - 0.5, 0), or with explicit
               positive ``scales_h``/``scales_w``: scale = 1 / scale.
  * right/bottom neighbour is ``min(i0 + 1, size - 1)``.
  * Output is a fresh contiguous tensor of shape (N, C, OH, OW) in the input
    dtype/device; it must not alias the input, and the input is not mutated.
"""

import torch


def gen_inputs(ctx, device="cuda:0"):
    """Build the op inputs from a frozen contract case entry (seed + spec)."""
    s = ctx["inputs"]["spec"]
    dtype = getattr(torch, s.get("dtype", "float32"))
    g = torch.Generator().manual_seed(ctx.get("seed", 0))
    x = torch.randn(tuple(s["shape"]), generator=g).to(dtype=dtype, device=device)
    return dict(
        input=x,
        output_size=list(s["output_size"]),
        align_corners=bool(s.get("align_corners", False)),
    )


def run(input, output_size, align_corners=False, scales_h=None, scales_w=None):
    """Frozen PyTorch reference: ``aten.upsample_bilinear2d`` full call."""
    return torch.ops.aten.upsample_bilinear2d(
        input, list(output_size), align_corners, scales_h, scales_w
    )
