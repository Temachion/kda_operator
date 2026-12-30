"""Pinned performance baselines for the ``negative_`` task on RTX 5090.

This module is the **performance baseline** (the speedup denominator), not the
correctness oracle (``reference.py``).  The task baseline is a *pool* of pinned
full-call in-place implementations and the evaluator scores against the faster
entry on each timing case:

    baseline_ms = min(native_tensor_ms, native_torch_ms, flag_gems_ms)

1. ``native_tensor_run`` / ``native_torch_run`` — the high-performance vendor
   implementations on the target: ``A.neg_()`` (Tensor method entry) and
   ``torch.neg_(A)`` (functional entry) from torch 2.14.1+cu130.  Both dispatch
   to the same compiled ATen CUDA in-place kernel
   (``at::native::vectorized_elementwise_kernel<4, ... neg_kernel_cuda>``) on
   the current stream and return the mutated input alias with no allocation.
   Their Python call overhead differs: on this stack ``torch.neg_(A)`` measures
   faster for the 1024-element cases (~5.4 us vs ~6.1 us in an interleaved
   probe) and essentially tied elsewhere, so both are pinned in the pool and
   the per-case minimum is used.

   cuDNN 9.24 has no callable/PyTorch-exposed ``negative_``/``neg_`` API: its
   graph backend defines ``CUDNN_POINTWISE_NEG`` only as a C/C++ graph
   pointwise mode, there is no ``cudnnNeg`` entry or PyTorch binding, and
   ``aten::neg_`` never dispatches to cuDNN.  The CUDA ATen kernel is therefore
   the high-performance CUDA/cuDNN-class counterpart for this operator; this is
   recorded in ``CUDNN_UNAVAILABLE`` and the evaluator result.

   The OpOverload entry ``torch.ops.aten.neg_(A)`` is a slower wrapper on the
   target (~6.0-6.9 us vs ~5.1-5.4 us for the two native entries on small/medium
   cases) and is kept as a reported **control only** (``CONTROLS``); it never
   enters ``baseline_ms``.

2. ``flag_gems_run`` — pinned FlagGems implementation at commit
   ``28edd388faff9e982e7fbb3a196e54a2eda30e59``:

     * ``flag_gems.ops.negative_.negative_(A)`` -> ``flag_gems.ops.neg.neg_(A)``
       -> ``pointwise_dynamic(promotion_methods=[(0, "DEFAULT")]) @ triton.jit
       def neg_func(x): return -x`` called with ``out0=A`` (in-place);
     * the generated wrapper partitions the logical tensor into tiles with
       ``heuristics_for_tile_size(512, *shape)``, grid
       ``min(65536, num_tiles)``, ``heuristics_for_num_warps(tile_size)``
       (4 warps for tile 512), and launches the generated block-pointer kernel
       (``in0``/``out0`` block pointers, ``neg_func``).

   Upstream FlagGems cannot be imported standalone in the evaluation venv
   (missing optional ``sqlalchemy``), and on this Triton 3.8.0 stack its
   ``pointwise_dynamic`` generated block-pointer kernel fails to compile
   (``out0_bptr.type.element_ty`` no longer exists on block-pointer aggregate
   types), followed on the second call by an upstream ``libentry`` cache-hit
   branch that passes only non-constexpr arguments to the Triton 3.8 launcher.
   ``flag_gems_baseline.py`` is therefore a self-contained transcription of the
   pinned FlagGems orchestration, generated rank-N block-pointer kernels, and
   ``libentry`` host path with only those two minimal Triton-3.8 compatibility
   fixes.  The FlagGems package is never imported and ``flag_gems.enable`` is
   never called, so torch dispatch is untouched.  Provenance copies and the
   generated-code snapshots live in ``provenance/``; measured behaviour is
   documented in ``baseline-notes.md``.
"""
import importlib.util
from pathlib import Path

import torch

BASELINE_KIND = "rtx5090_best_of_native_tensor_neg_torch_neg_and_flag_gems_negative_"
BASELINE_LABEL = (
    "min(native torch 2.14.1+cu130 A.neg_() and torch.neg_(A) ATen CUDA kernel "
    "full-calls, FlagGems 28edd388 negative_ full-call) on RTX 5090 "
    "(cuDNN 9.24 has no callable/PyTorch neg_ API)"
)
ORACLE_KIND = "pytorch"
NATIVE_TENSOR_LABEL = (
    "native torch Tensor.neg_() full-call on RTX 5090 "
    "(torch 2.14.1+cu130, CUDA 13.0; ATen in-place CUDA kernel; "
    "CUDA/cuDNN-class vendor counterpart)"
)
NATIVE_TORCH_LABEL = (
    "native torch.neg_(A) full-call on RTX 5090 "
    "(torch 2.14.1+cu130, CUDA 13.0; same ATen in-place CUDA kernel as "
    "Tensor.neg_(), faster Python entry on small shapes)"
)
FLAG_GEMS_LABEL = (
    "FlagGems 28edd388 negative_ full-call on RTX 5090 "
    "(negative_ -> neg_ -> pointwise_dynamic neg_func in-place, tile 512, 4 warps; "
    "self-contained transcription with Triton-3.8 compatibility fixes)"
)
NATIVE_ATEN_LABEL = (
    "control only (not in the baseline pool): torch.ops.aten.neg_ OpOverload entry "
    "on RTX 5090, slower than Tensor.neg_()/torch.neg_() for small/medium shapes"
)
CUDNN_LABEL = (
    "cuDNN 9.24: no callable/PyTorch-exposed negative_/neg_ API; "
    "CUDNN_POINTWISE_NEG exists only as a C/C++ graph pointwise mode (unavailable)"
)


# ---------------------------------------------------------------- native (vendor)
def native_tensor_run(A):
    """High-performance native ATen in-place negation via Tensor.neg_() (full call)."""
    return A.neg_()


def native_torch_run(A):
    """High-performance native ATen in-place negation via torch.neg_(A) (full call)."""
    return torch.neg_(A)


def native_aten_control(A):
    """Control-only OpOverload entry ``torch.ops.aten.neg_`` (not in the pool)."""
    return torch.ops.aten.neg_(A)


# ---------------------------------------------------------------- FlagGems impl
def _load_flag_gems_adapter():
    path = Path(__file__).resolve().parent / "flag_gems_baseline.py"
    spec = importlib.util.spec_from_file_location("negative_flag_gems_baseline", path)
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
run = native_torch_run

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
        "callable/PyTorch negative_/neg_ API: the graph backend defines "
        "CUDNN_POINTWISE_NEG only as a C/C++ graph pointwise mode, there is no "
        "cudnnNeg entry or PyTorch binding, and aten::neg_ never dispatches to "
        "cuDNN.  negative_ is a memory-bound elementwise ATen in-place operation, "
        "so the CUDA/cuDNN-class vendor baseline is the native ATen CUDA kernel."
    ),
}
