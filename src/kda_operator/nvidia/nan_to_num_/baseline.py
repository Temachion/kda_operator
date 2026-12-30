"""Pinned performance baselines for ``nan_to_num_`` on RTX 5090 (CUDA).

This module is the **performance baseline** (the speedup denominator), not the
correctness oracle (``reference.py``).  The task baseline is a *pool* of pinned
full-call in-place implementations and the evaluator scores against the faster
entry on each timing case:

    baseline_ms = min(native_tensor_ms, native_torch_ms, flag_gems_ms)

1. ``native_tensor_run`` / ``native_torch_run`` — the high-performance vendor
   implementations on the target:
   * ``A.nan_to_num_()`` (Tensor method entry, the same entry as the delivered
     oracle ``getattr(a, 'nan_to_num_')(nan, posinf, neginf)``; the canonical
     default full call is the no-argument ``A.nan_to_num_()``);
   * ``torch.nan_to_num_(A)`` (functional entry) from torch 2.14.1+cu130.
   Both dispatch to the same compiled ATen CUDA in-place kernel
   (``at::native::vectorized_elementwise_kernel<4, ... nan_to_num_kernel_cuda>``)
   on the current stream and return the mutated input alias with no
   allocation.  Their Python call overhead differs slightly, so both native
   entries are pinned in the pool and the per-case minimum is used.

   cuDNN 9.24 (``torch.backends.cudnn.version() == 92400``) is installed and
   available, but it exposes **no callable/PyTorch ``nan_to_num_`` /
   ``nan_to_num`` API**: the graph backend only defines a C/C++ pointwise mode
   enum, there is no ``cudnnNanToNum`` entry or PyTorch binding, and
   ``aten::nan_to_num_`` never dispatches to cuDNN.  ``nan_to_num_`` is a
   memory-bound elementwise in-place ATen operation, so the CUDA ATen kernel is
   the high-performance CUDA/cuDNN-class counterpart for this operator; this is
   recorded in ``CUDNN_UNAVAILABLE`` and the evaluator result.

   The OpOverload entry ``torch.ops.aten.nan_to_num_`` is a slower wrapper on
   the target and is kept as a reported **control only** (``CONTROLS``); it
   never enters ``baseline_ms``.

2. ``flag_gems_run`` — pinned FlagGems implementation at commit
   ``28edd388faff9e982e7fbb3a196e54a2eda30e59``:

     * ``flag_gems.ops.nan_to_num_.nan_to_num_(A, nan, posinf, neginf)``
       resolves the dtype defaults and calls
       ``flag_gems.ops.nan_to_num.nan_to_num_func(A, nan, posinf, neginf, out0=A)``;
     * ``nan_to_num_func`` is ``@pointwise_dynamic(is_tensor=[True, False, False,
       False], promotion_methods=[(0, "DEFAULT")]) @triton.jit`` whose scalar
       function performs the fp32-staged compare/select
       ``x_nan = isnan(x.to(fp32)); x_posinf = x == +inf; x_neginf = x == -inf;
       x = where(x_nan, nan, x); where(x_posinf, posinf, x); where(x_neginf,
       neginf, x)``;
     * the generated wrapper partitions the logical tensor into tiles with
       ``heuristics_for_tile_size(512, *shape)``, grid
       ``min(65536, num_tiles)``, ``heuristics_for_num_warps(tile_size)``
       (4 warps for tile 512), and launches the generated block-pointer kernel
       with scalar runtime arguments ``val0..val2``.

Upstream FlagGems cannot be imported standalone in the evaluation venv
(missing optional ``sqlalchemy``), and on this Triton 3.8.0 stack its
``pointwise_dynamic`` generated block-pointer kernel fails to compile
(``out0_bptr.type.element_ty`` no longer exists on block-pointer aggregate
types), followed on the second call by an upstream ``libentry`` cache-hit
branch that passes only non-constexpr arguments to the Triton 3.8 launcher.
``flag_gems_baseline.py`` is therefore a self-contained transcription of the
pinned FlagGems orchestration, generated rank-N block-pointer kernels/scalar
argument plumbing, and ``libentry`` host path with only those minimal
Triton-3.8 compatibility fixes.  The FlagGems package is never imported and
``flag_gems.enable`` is never called, so torch dispatch is untouched.
Provenance copies live in ``provenance/``; measured behaviour is documented in
``baseline-notes.md``.
"""
import importlib.util
from pathlib import Path

import torch

BASELINE_KIND = "rtx5090_best_of_native_tensor_nan_to_num_and_flag_gems_nan_to_num_"
BASELINE_LABEL = (
    "min(native torch 2.14.1+cu130 A.nan_to_num_() and torch.nan_to_num_(A) ATen CUDA "
    "kernel full-calls, FlagGems 28edd388 nan_to_num_ full-call) on RTX 5090 "
    "(cuDNN 9.24 has no callable/PyTorch nan_to_num_ API)"
)
ORACLE_KIND = "pytorch"
NATIVE_TENSOR_LABEL = (
    "native torch Tensor.nan_to_num_() full-call on RTX 5090 "
    "(torch 2.14.1+cu130, CUDA 13.0; ATen in-place CUDA kernel; "
    "CUDA/cuDNN-class vendor counterpart)"
)
NATIVE_TORCH_LABEL = (
    "native torch.nan_to_num_(A) full-call on RTX 5090 "
    "(torch 2.14.1+cu130, CUDA 13.0; same ATen in-place CUDA kernel as "
    "Tensor.nan_to_num_(), Python entry variant)"
)
FLAG_GEMS_LABEL = (
    "FlagGems 28edd388 nan_to_num_ full-call on RTX 5090 "
    "(nan_to_num_ -> nan_to_num_func pointwise_dynamic in-place, tile 512, 4 warps, "
    "self-contained transcription with Triton-3.8 compatibility fixes)"
)
NATIVE_ATEN_LABEL = (
    "control only (not in the baseline pool): torch.ops.aten.nan_to_num_ OpOverload entry "
    "on RTX 5090, slower than the Tensor/torch entries on small/medium shapes"
)
CUDNN_LABEL = (
    "cuDNN 9.24: no callable/PyTorch-exposed nan_to_num_/nan_to_num API; "
    "only a C/C++ graph pointwise mode enum (unavailable)"
)


# ---------------------------------------------------------------- native (vendor)
def native_tensor_run(A, nan=None, posinf=None, neginf=None):
    """High-performance native ATen in-place nan_to_num via Tensor.nan_to_num_().

    Full call.  With the default parameters this is the canonical no-argument
    ``A.nan_to_num_()``; explicit parameters are applied literally (same
    semantics as the delivered oracle ``A.nan_to_num_(nan, posinf, neginf)``).
    """
    if nan is None and posinf is None and neginf is None:
        return A.nan_to_num_()
    return A.nan_to_num_(nan, posinf, neginf)


def native_torch_run(A, nan=None, posinf=None, neginf=None):
    """High-performance native ATen in-place nan_to_num via torch.nan_to_num_()."""
    if nan is None and posinf is None and neginf is None:
        return torch.nan_to_num_(A)
    return torch.nan_to_num_(A, nan=nan, posinf=posinf, neginf=neginf)


def native_aten_control(A, nan=None, posinf=None, neginf=None):
    """Control-only OpOverload entry ``torch.ops.aten.nan_to_num_`` (not in the pool)."""
    if nan is None and posinf is None and neginf is None:
        return torch.ops.aten.nan_to_num_(A)
    return torch.ops.aten.nan_to_num_(A, nan, posinf, neginf)


# ---------------------------------------------------------------- FlagGems impl
def _load_flag_gems_adapter():
    path = Path(__file__).resolve().parent / "flag_gems_baseline.py"
    spec = importlib.util.spec_from_file_location("nan_to_num_flag_gems_baseline", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load FlagGems baseline adapter from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_FLAG_GEMS_ADAPTER = _load_flag_gems_adapter()
flag_gems_run = _FLAG_GEMS_ADAPTER.flag_gems_run
flag_gems_available = _FLAG_GEMS_ADAPTER.flag_gems_available


# ``run`` is the primary high-performance baseline (fastest native entry); the
# evaluator times every entry in ``BASELINES`` and uses the per-case minimum.
run = native_tensor_run

BASELINES = (
    ("native_tensor", NATIVE_TENSOR_LABEL, native_tensor_run),
    ("native_torch", NATIVE_TORCH_LABEL, native_torch_run),
    ("flag_gems", FLAG_GEMS_LABEL, flag_gems_run),
)
CONTROLS = (("native_aten_control", NATIVE_ATEN_LABEL, native_aten_control),)
CUDNN_UNAVAILABLE = {
    "name": "cudnn",
    "available": False,
    "label": CUDNN_LABEL,
    "reason": (
        "cuDNN 9.24 (torch.backends.cudnn.version() == 92400) exposes no "
        "callable/PyTorch nan_to_num_/nan_to_num API: no cudnnNanToNum entry or "
        "PyTorch binding exists, and aten::nan_to_num_ never dispatches to cuDNN. "
        "nan_to_num_ is a memory-bound elementwise ATen in-place operation, so the "
        "CUDA/cuDNN-class vendor baseline is the native ATen CUDA kernel."
    ),
}
