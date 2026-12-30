"""Pinned FlagGems ``native_group_norm`` full-call baseline for the RTX 5090 task.

This module is the FlagGems member of the performance-baseline pool
(``baseline.py``), **not** the correctness oracle (``reference.py``).

Provenance: FlagGems master commit ``28edd388faff9e982e7fbb3a196e54a2eda30e59``
(2026-12-25), file ``src/flag_gems/ops/native_group_norm.py`` (dispatches to
``ops/groupnorm.py::group_norm``); a byte-identical copy lives in
``provenance/flag_gems_ops_native_group_norm.py`` and
``provenance/flag_gems_ops_groupnorm.py``.

The FlagGems package cannot be imported standalone in the evaluation venv (its
runtime registry needs optional dependencies), so this adapter is a
self-contained inline of the exact pinned kernel and orchestration:

* ``flag_gems_run(input, weight, bias, N, C, HxW, group, eps)``
* ``input/weight/bias .contiguous()`` (identity for the contiguous frozen
  timing inputs), ``torch.empty_like(input)`` for the output,
  ``mean``/``rstd`` ``(N, group)`` with the input dtype, then
  ``group_norm_kernel[(N * group,)](... BLOCK_GROUP_SIZE=
  next_power_of_2(C // group), BLOCK_HW_SIZE=next_power_of_2(HxW))`` launched
  through the ordinary Triton metacall inside ``torch.cuda.device(input.device)``
  (the FlagGems ``torch_device_fn.device`` guard resolves to the current CUDA
  device on this backend).  The kernel body is the verbatim FlagGems math:
  one 2-D tile ``[BLOCK_GROUP_SIZE, BLOCK_HW_SIZE]``, fp32 mean, ``x = x - mean``,
  ``var = sum(x*x) / num_elements``, ``rstd = rsqrt(var + eps)``,
  ``x_hat = x * rstd``, ``y = x_hat * weight + bias``.
* ``flag_gems.enable`` is never called and no dispatch table is monkeypatched.

Baseline series: ``rtx5090_native_group_norm_best_of_native_torch_cudnn_flag_gems_28edd388``
(RTX 5090 only); never compare with CANN/Ascend, Hygon DCU or other reference kinds.
"""
from contextlib import nullcontext

import torch
import triton
import triton.language as tl


@triton.jit
def _fg_group_norm_kernel(
    X, Y, W, B, Mean, Rstd,
    group_size, C, HW, num_groups, eps,
    BLOCK_GROUP_SIZE: tl.constexpr, BLOCK_HW_SIZE: tl.constexpr,
):
    """FlagGems ``ops/groupnorm.py::group_norm_kernel`` (verbatim math)."""
    pid = tl.program_id(0)
    group = pid % num_groups
    num_elements = group_size * HW
    group_offset = tl.arange(0, BLOCK_GROUP_SIZE)
    hw_offset = tl.arange(0, BLOCK_HW_SIZE)

    wb_offset = group * group_size + group_offset
    wb_mask = wb_offset < C

    xy_offset = pid * num_elements + group_offset[:, None] * HW + hw_offset[None, :]
    xy_mask = wb_offset[:, None] < C and hw_offset[None, :] < HW

    Mean_ptr = Mean + pid
    Rstd_ptr = Rstd + pid

    X_ptr = X + xy_offset
    Y_ptr = Y + xy_offset

    X_val = tl.load(X_ptr, mask=xy_mask, other=0.0).to(tl.float32)
    mean = tl.sum(X_val) / num_elements
    x = tl.where(xy_mask, X_val - mean, 0.0)

    var = tl.sum(x * x) / num_elements
    rstd = 1.0 / tl.sqrt(var + eps)
    x_hat = x * rstd

    if W is None:
        weight = 1
    else:
        weight = tl.load(W + wb_offset, mask=wb_mask, other=0.0)[:, None]
    if B is None:
        bias = 0
    else:
        bias = tl.load(B + wb_offset, mask=wb_mask, other=0.0)[:, None]
    Y_val = x_hat * weight + bias

    tl.store(Y_ptr, Y_val, mask=xy_mask)
    tl.store(Mean_ptr, mean)
    tl.store(Rstd_ptr, rstd)


def flag_gems_run(input, weight, bias, N, C, HxW, group, eps=1e-05):
    """Pinned FlagGems ``native_group_norm`` full call (dispatches to group_norm)."""
    N = int(N)
    C = int(C)
    HxW = int(HxW)
    group = int(group)
    eps = float(eps)
    group_size = triton.cdiv(C, group)
    x = input.contiguous()
    w = None if weight is None else weight.contiguous()
    b = None if bias is None else bias.contiguous()
    y = torch.empty_like(x)
    mean = torch.empty((N, group), dtype=x.dtype, device=x.device)
    rstd = torch.empty((N, group), dtype=x.dtype, device=x.device)
    with torch.cuda.device(x.device):
        _fg_group_norm_kernel[(N * group,)](
            x, y, w, b, mean, rstd,
            group_size, C, HxW, group, eps,
            BLOCK_GROUP_SIZE=triton.next_power_of_2(group_size),
            BLOCK_HW_SIZE=triton.next_power_of_2(HxW),
        )
    return y, mean, rstd


native_group_norm = flag_gems_run


def native_group_norm(input, weight, bias, N, C, HxW, group, eps):
    """Alias of ``flag_gems_run`` under the operator name."""
    return flag_gems_run(input, weight, bias, N, C, HxW, group, eps)
