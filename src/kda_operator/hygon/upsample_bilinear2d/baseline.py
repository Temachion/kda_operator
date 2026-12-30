"""Pinned performance baseline adapter for the upsample_bilinear2d task on Hygon BW1000.

Baseline identity: ``flag_gems_hygon_upsample_bilinear2d`` — the FlagGems
``upsample_bilinear2d`` operator (v5.4.0) installed in the Hygon FlagOS
container image ``kda-torchprof-bw1000`` on ``baai-bw1000``.

This adapter is a faithful inlining of the installed
``/flagos/lib/python3.10/site-packages/flag_gems/ops/upsample_bilinear2d.py``
kernel and host prologue.  The only substitutions are:

* ``flag_gems.runtime.get_tuned_config("upsample_bilinear2d")`` — replaced by
  the exact ``triton.autotune`` config space FlagGems resolves on Hygon
  (the Hygon backend has no ``upsample_bilinear2d`` tune entry, so
  ``configs_loader.get_default_tune_config()`` falls back to the NVIDIA
  table: ``BLOCK_X in {512,256,128,64}``, ``BLOCK_Y in {2,1}``,
  ``num_warps in {4,8}``, ``num_stages=2``), passed as a literal config list so
  the adapter does not import the ``flag_gems`` package (which would override
  aten dispatch in the evaluator process);
* ``flag_gems.runtime.torch_device_fn.device`` — the evaluator already runs on
  the target device, so the ``with`` context is a no-op;
* ``tle.program_id`` — ``tl.program_id``.

Kernel body, coordinate mapping, clamping (``h0 = min(h0, IH-1)``,
``h1 = min(h0+1, IH-1)``, weight clamp to [0,1]), fp32 accumulation, and the
per-(n,c) ``for`` loops are unchanged.  The call boundary is a full Python
call: allocate ``torch.empty((N,C,OH,OW))`` and launch the kernel.
"""

import torch
import triton
import triton.language as tl

BASELINE_KIND = "flag_gems_hygon_upsample_bilinear2d"
BASELINE_LABEL = (
    "FlagGems 5.4.0 upsample_bilinear2d (flag_gems/ops/upsample_bilinear2d.py, "
    "NVIDIA default autotune table) full-call on Hygon BW1000"
)
ORACLE_KIND = "dcu_upsample_bilinear2d_pytorch_v1"
INSTALLED_FLAG_GEMS_UPSAMPLE = (
    "/flagos/lib/python3.10/site-packages/flag_gems/ops/upsample_bilinear2d.py"
)


def _flag_gems_upsample_configs():
    """Exact autotune config space FlagGems resolves for this op on Hygon."""
    configs = []
    for block_x in (512, 256, 128, 64):
        for block_y in (2, 1):
            for warps in (4, 8):
                configs.append(
                    triton.Config(
                        {"BLOCK_X": block_x, "BLOCK_Y": block_y},
                        num_warps=warps,
                        num_stages=2,
                    )
                )
    return configs


@triton.autotune(
    configs=_flag_gems_upsample_configs(),
    key=["N", "C", "OH", "OW"],
)
@triton.jit
def upsample_bilinear2d_kernel(
    ptr_o,
    ptr_i,
    N,
    C,
    OH,
    OW,
    IH,
    IW,
    reciprocal_scale_h,
    reciprocal_scale_w,
    ALIGN_CORNERS: tl.constexpr,
    BLOCK_X: tl.constexpr,
    BLOCK_Y: tl.constexpr,
):
    pid_x = tl.program_id(axis=0)
    pid_y = tl.program_id(axis=1)
    ow = (pid_x * BLOCK_X + tl.arange(0, BLOCK_X)) % OW
    oh = (pid_y * BLOCK_Y + tl.arange(0, BLOCK_Y)) % OH

    if ALIGN_CORNERS:
        real_h = tl.where(
            OH > 1,
            oh.to(tl.float32) * (IH - 1) / (OH - 1),
            tl.zeros_like(oh).to(tl.float32),
        )
        real_w = tl.where(
            OW > 1,
            ow.to(tl.float32) * (IW - 1) / (OW - 1),
            tl.zeros_like(ow).to(tl.float32),
        )
    else:
        real_h = (oh.to(tl.float32) + 0.5) * reciprocal_scale_h - 0.5
        real_w = (ow.to(tl.float32) + 0.5) * reciprocal_scale_w - 0.5

    real_h = tl.maximum(real_h, 0.0)
    real_w = tl.maximum(real_w, 0.0)

    h0 = real_h.to(tl.int32)
    w0 = real_w.to(tl.int32)

    h0 = tl.minimum(h0, IH - 1)
    w0 = tl.minimum(w0, IW - 1)
    h1 = tl.minimum(h0 + 1, IH - 1)
    w1 = tl.minimum(w0 + 1, IW - 1)

    h_weight = real_h - h0.to(tl.float32)
    w_weight = real_w - w0.to(tl.float32)

    h_weight = tl.maximum(tl.minimum(h_weight, 1.0), 0.0)
    w_weight = tl.maximum(tl.minimum(w_weight, 1.0), 0.0)

    w00 = (1.0 - h_weight[:, None]) * (1.0 - w_weight[None, :])
    w01 = (1.0 - h_weight[:, None]) * w_weight[None, :]
    w10 = h_weight[:, None] * (1.0 - w_weight[None, :])
    w11 = h_weight[:, None] * w_weight[None, :]

    for n in range(0, N, 1):
        for c in range(0, C, 1):
            base_offset = (n * C + c) * IH

            offset_00 = (base_offset + h0[:, None]) * IW + w0[None, :]
            offset_01 = (base_offset + h0[:, None]) * IW + w1[None, :]
            offset_10 = (base_offset + h1[:, None]) * IW + w0[None, :]
            offset_11 = (base_offset + h1[:, None]) * IW + w1[None, :]

            data_00 = tl.load(ptr_i + offset_00)
            data_01 = tl.load(ptr_i + offset_01)
            data_10 = tl.load(ptr_i + offset_10)
            data_11 = tl.load(ptr_i + offset_11)

            result = (
                data_00.to(tl.float32) * w00
                + data_01.to(tl.float32) * w01
                + data_10.to(tl.float32) * w10
                + data_11.to(tl.float32) * w11
            )

            offset_o = ((n * C + c) * OH + oh[:, None]) * OW + ow[None, :]
            tl.store(ptr_o + offset_o, result)


def bilinear_reciprocal_scale(src_size, dst_size, align_corners, scale):
    if align_corners:
        if dst_size > 1:
            return (src_size - 1) / (dst_size - 1)
        else:
            return 0.0
    else:
        if scale is not None and scale > 0:
            return 1.0 / scale
        else:
            return src_size / dst_size


def run(
    input: torch.Tensor,
    output_size,
    align_corners: bool = False,
    scales_h=None,
    scales_w=None,
) -> torch.Tensor:
    """FlagGems ``upsample_bilinear2d`` full call (verbatim semantics)."""
    assert input.ndim == 4, "The ndim of input must be 4"
    assert len(output_size) == 2, "The len of output_size must be 2"

    OH, OW = int(output_size[0]), int(output_size[1])
    N, C, IH, IW = input.shape

    reciprocal_scale_h = bilinear_reciprocal_scale(IH, OH, align_corners, scales_h)
    reciprocal_scale_w = bilinear_reciprocal_scale(IW, OW, align_corners, scales_w)

    output = torch.empty((N, C, OH, OW), device=input.device, dtype=input.dtype)

    grid = lambda META: (
        triton.cdiv(OW, META["BLOCK_X"]),
        triton.cdiv(OH, META["BLOCK_Y"]),
    )

    upsample_bilinear2d_kernel[grid](
        output,
        input,
        N,
        C,
        OH,
        OW,
        IH,
        IW,
        reciprocal_scale_h,
        reciprocal_scale_w,
        bool(align_corners),
    )
    return output


class Baseline:
    run = staticmethod(run)


def upsample_bilinear2d(input, output_size, align_corners=False, scales_h=None, scales_w=None):
    return run(input, output_size, align_corners, scales_h, scales_w)
