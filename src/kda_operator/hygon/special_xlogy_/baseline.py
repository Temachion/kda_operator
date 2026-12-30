"""Pinned performance baselines for the ``special_xlogy_`` task on Hygon BW1000.

This module is the **performance baseline** (the speedup denominator), not the
correctness oracle (``reference.py``).  The task baseline is a *pool* of two
pinned full-call in-place implementations and the evaluator scores against the
faster of the two on each timing case
(``baseline_ms = min(native_ms, flag_gems_ms)``):

1. ``native_run`` — the vendor high-performance implementation on the target:
   the Tensor-method entry ``A.xlogy_(B)`` of torch 2.9.0+das.opt1.dtk2604,
   which dispatches straight to ATen's native CUDA/HIP kernel
   ``at::native::vectorized_elementwise_kernel<..., at::native::BinaryFunctor<
   ..., xlogy_kernel_cuda ...>>`` registered for ``aten::xlogy_.Tensor`` (the
   CUDA/cuDNN-class vendor counterpart on the Hygon DCU backend; cuDNN 9.24 /
   hipDNN exposes no ``xlogy`` API).  ``A.xlogy_(B)`` is the same entry point
   the delivered oracle uses (``kwargs['A'].xlogy_(kwargs['B'])``), so it is the
   fair full-call boundary: one Python call that launches the compiled ATen
   kernel on the current stream and returns the mutated input alias, with no
   allocation.

   The OpOverload entry ``torch.ops.aten.xlogy_`` is timed only as a control
   (``native_aten_run``) and is therefore **not** part of the baseline pool.

2. ``flag_gems_run`` — the installed FlagGems 5.4.0 implementation:
   ``flag_gems.ops.special_xlogy.special_xlogy_(A, B)`` (in-place
   ``pointwise_dynamic`` Triton kernel with ``out0=A``).  It supports strided
   A and B operands, returns the mutated input alias and passes all 18 official
   correctness cases (9 contiguous + 9 ``base[..., 0]`` strided A; B is always
   contiguous and strictly positive in the frozen official cases).  It is the
   direct FlagGems implementation of the same operator name; the equivalent
   ``flag_gems.ops.xlogy_.xlogy_`` entry (in-place ``xlogy``) was measured as an
   alternative and behaves equivalently (see ``baseline-notes.md``).  The
   ``flag_gems.experimental_ops`` xlogy entries are **not** in the pool: they
   violate the oracle's NaN precedence (``A == 0`` with ``B`` NaN returns 0
   instead of NaN) and their in-place variant rejects non-contiguous input.

The FlagGems package is imported only for its op function; ``flag_gems.enable``
is never called and no dispatch table is monkeypatched.  Importing FlagGems
changes only the unrelated ``aten::cudnn_convolution`` registration; the
``aten::xlogy`` / ``aten::xlogy_`` dispatch dumps are byte-identical before and
after import (probe ``fg_surface.json``).
"""
import torch

from flag_gems.ops.special_xlogy import special_xlogy_ as _fg_special_xlogy_

BASELINE_KIND = "dcu_special_xlogy__best_of_native_torch_flag_gems_5.4.0"
BASELINE_LABEL = (
    "min(native torch 2.9.0+das Tensor.xlogy_() ATen HIP/CUDA kernel full-call, "
    "FlagGems 5.4.0 special_xlogy_ full-call) on Hygon BW1000"
)
ORACLE_KIND = "dcu_special_xlogy__pytorch_v1"
NATIVE_LABEL = (
    "native torch Tensor.xlogy_() full-call on Hygon BW1000 "
    "(torch 2.9.0+das.opt1.dtk2604, HIP 6.3.26045; ATen HIP/CUDA "
    "xlogy_kernel_cuda, CUDA/cuDNN-class vendor counterpart; cuDNN/hipDNN has "
    "no xlogy API)"
)
FLAG_GEMS_LABEL = (
    "FlagGems 5.4.0 special_xlogy_ full-call on Hygon BW1000 "
    "(flag_gems.ops.special_xlogy.special_xlogy_ in-place pointwise_dynamic kernel)"
)
NATIVE_ATEN_LABEL = (
    "control only (not in the baseline pool): torch.ops.aten.xlogy_ OpOverload "
    "entry on Hygon BW1000"
)
FLAG_GEMS_UNSUPPORTED_CASES = ()
FLAG_GEMS_UNSUPPORTED_REASON = (
    "FlagGems 5.4.0 special_xlogy_ supports all 18 official cases "
    "(contiguous and base[..., 0] strided A, contiguous strictly-positive B)."
)


# ---------------------------------------------------------------- native (vendor)
def native_run(A, B):
    """High-performance native ATen in-place xlogy via Tensor.xlogy_()."""
    return A.xlogy_(B)


def native_aten_run(A, B):
    """Control-only OpOverload entry ``torch.ops.aten.xlogy_`` (not in the pool)."""
    return torch.ops.aten.xlogy_(A, B)


# ---------------------------------------------------------------- FlagGems impl
def flag_gems_run(A, B):
    """Installed FlagGems 5.4.0 ``special_xlogy_`` full call (in-place, returns A)."""
    return _fg_special_xlogy_(A, B)


# ``run`` is the primary high-performance baseline; the evaluator times both pool
# entries and the native_aten control.
run = native_run

BASELINES = (
    ("native", NATIVE_LABEL, native_run),
    ("flag_gems", FLAG_GEMS_LABEL, flag_gems_run),
)
