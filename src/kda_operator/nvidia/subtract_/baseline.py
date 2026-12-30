"""Pinned performance baselines for the ``subtract_`` task on RTX 5090.

This module is the **performance baseline** (the speedup denominator), not the
correctness oracle (``reference.py``).  The task baseline is a *pool* of pinned
full-call in-place implementations and the evaluator scores against the faster
entry on each timing case:

    baseline_ms = min(native_tensor_ms, native_torch_ms, flag_gems_ms)

1. ``native_tensor_run`` / ``native_torch_run`` — the high-performance vendor
   implementations on the target: ``A.sub_(B, alpha=alpha)`` (Tensor method
   entry) and ``torch.subtract(A, B, alpha=alpha, out=A)`` (functional entry
   with the in-place ``out=A`` destination; torch 2.14.1 exposes no
   ``torch.subtract_`` attribute — ``torch.subtract`` is a functional alias of
   ``torch.sub``, and ``out=A`` is the in-place form).  Both dispatch to the
   same compiled ATen CUDA in-place kernel
   (``at::native::vectorized_elementwise_kernel<4, ... sub_kernel_cuda>``) on
   the current stream and return the mutated input alias with no allocation;
   ``B`` is read-only.  Their Python call overhead differs slightly on small
   shapes, so both are pinned in the pool and the per-case minimum is used.

   cuDNN 9.24 has no callable/PyTorch-exposed ``subtract_``/``sub_`` API: its
   graph backend defines ``CUDNN_POINTWISE_SUB = 9`` only as a C/C++ graph
   pointwise mode (``cudnn_graph.h:554``), there is no ``cudnnSub`` entry or
   PyTorch binding, the ``cudnn`` Python package is not installed in the venv,
   and ``aten::sub_`` never dispatches to cuDNN.  The CUDA ATen kernel is
   therefore the high-performance CUDA/cuDNN-class counterpart for this
   operator; this is recorded in ``CUDNN_UNAVAILABLE`` and the evaluator
   result.

   The OpOverload entry ``torch.ops.aten.sub_.Tensor(A, B, alpha=alpha)`` is a
   slower wrapper on the target and is kept as a reported **control only**
   (``CONTROLS``); it never enters ``baseline_ms``.

2. ``flag_gems_run`` — pinned FlagGems implementation at commit
   ``28edd388faff9e982e7fbb3a196e54a2eda30e59``:

     * ``flag_gems.ops.subtract_.subtract_(A, B, alpha=...)`` ->
       ``flag_gems.ops.sub.sub_(A, B, alpha=...)`` ->
       ``pointwise_dynamic(is_tensor=[True, True, False],
       promotion_methods=[(0, 1, "DEFAULT")]) @ triton.jit
       def sub_func(x, y, alpha): return x - y * alpha`` called with
       positionals ``(A, B, alpha)`` and ``out0=A`` (in-place);
     * the generated wrapper partitions the logical task shape (broadcast shape
       of ``A`` and ``B``) into tiles with ``heuristics_for_tile_size(512,
       *shape)``, grid ``min(65536, num_tiles)``,
       ``heuristics_for_num_warps(tile_size)`` (4 warps for tile 512), and
       launches the generated block-pointer kernel (``in0``/``in1`` inputs,
       ``val0`` scalar, ``out0`` output block pointers, ``sub_func``).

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

BASELINE_KIND = "rtx5090_best_of_native_tensor_sub_torch_subtract_and_flag_gems_subtract_"
BASELINE_LABEL = (
    "min(native torch 2.14.1+cu130 A.sub_() and torch.subtract(A,B,alpha,out=A) "
    "(no torch.subtract_ attribute in 2.14.1) ATen CUDA kernel full-calls, "
    "FlagGems 28edd388 subtract_ full-call) on RTX 5090 "
    "(cuDNN 9.24 has no callable/PyTorch subtract_ API)"
)
ORACLE_KIND = "pytorch"
NATIVE_TENSOR_LABEL = (
    "native torch Tensor.sub_(B, alpha=alpha) full-call on RTX 5090 "
    "(torch 2.14.1+cu130, CUDA 13.0; ATen in-place CUDA kernel; "
    "CUDA/cuDNN-class vendor counterpart)"
)
NATIVE_TORCH_LABEL = (
    "native torch.subtract(A, B, alpha=alpha, out=A) full-call on RTX 5090 "
    "(torch 2.14.1+cu130, CUDA 13.0; functional entry with in-place out=A; "
    "torch 2.14.1 exposes no torch.subtract_ attribute; same ATen in-place CUDA "
    "kernel as Tensor.sub_())"
)
FLAG_GEMS_LABEL = (
    "FlagGems 28edd388 subtract_ full-call on RTX 5090 "
    "(subtract_ -> sub_ -> pointwise_dynamic sub_func in-place, tile 512, 4 warps; "
    "self-contained transcription with Triton-3.8 compatibility fixes)"
)
NATIVE_ATEN_LABEL = (
    "control only (not in the baseline pool): torch.ops.aten.sub_.Tensor OpOverload "
    "entry on RTX 5090"
)
CUDNN_LABEL = (
    "cuDNN 9.24: no callable/PyTorch-exposed subtract_/sub_ API; "
    "CUDNN_POINTWISE_SUB exists only as a C/C++ graph pointwise mode (unavailable)"
)


# ---------------------------------------------------------------- native (vendor)
def native_tensor_run(A, B, *, alpha=1):
    """High-performance native ATen in-place subtraction via Tensor.sub_() (full call)."""
    return A.sub_(B, alpha=alpha)


def native_torch_run(A, B, *, alpha=1):
    """High-performance native ATen in-place subtraction via torch.subtract(..., out=A) (full call)."""
    return torch.subtract(A, B, alpha=alpha, out=A)


def native_aten_control(A, B, *, alpha=1):
    """Control-only OpOverload entry ``torch.ops.aten.sub_.Tensor`` (not in the pool)."""
    return torch.ops.aten.sub_.Tensor(A, B, alpha=alpha)


# ---------------------------------------------------------------- FlagGems impl
def _load_flag_gems_adapter():
    path = Path(__file__).resolve().parent / "flag_gems_baseline.py"
    spec = importlib.util.spec_from_file_location("subtract_flag_gems_baseline", path)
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
        "callable/PyTorch subtract_/sub_ API: the graph backend defines "
        "CUDNN_POINTWISE_SUB = 9 only as a C/C++ graph pointwise mode "
        "(cudnn_graph.h:554), there is no cudnnSub entry or PyTorch binding, the "
        "cudnn Python package is not installed in the evaluation venv, and "
        "aten::sub_ never dispatches to cuDNN.  subtract_ is a memory-bound "
        "elementwise ATen in-place operation, so the CUDA/cuDNN-class vendor "
        "baseline is the native ATen CUDA kernel."
    ),
}
