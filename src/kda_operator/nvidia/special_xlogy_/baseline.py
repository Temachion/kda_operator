"""Pinned performance baselines for the ``special_xlogy_`` task on RTX 5090.

This module is the **performance baseline** (the speedup denominator), not the
correctness oracle (``reference.py``).  The task baseline is a *pool* of pinned
full-call in-place implementations and the evaluator scores against the faster
entry on each timing case:

    baseline_ms = min(native_tensor_ms, native_torch_ms, native_xlogy_out_ms,
                      native_special_xlogy_out_ms, flag_gems_ms)

1. Native ATen CUDA entries (torch 2.14.1+cu130, CUDA 13.0, RTX 5090 / sm_120):

   * ``native_tensor_run`` — ``A.xlogy_(B)`` (Tensor method entry);
   * ``native_torch_run`` — ``torch.xlogy_(A, B)`` (top-level in-place entry;
     torch 2.14.1 does expose ``torch.xlogy_``);
   * ``native_xlogy_out_run`` — ``torch.xlogy(A, B, out=A)`` (functional entry
     with the in-place ``out=A`` destination);
   * ``native_special_xlogy_out_run`` — ``torch.special.xlogy(A, B, out=A)``
     (``torch.special`` functional entry with ``out=A``).

   All four dispatch to the same compiled ATen CUDA in-place kernel
   (``at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<
   float, float, float, at::native::xlogy_kernel_cuda(...)>>``) on the current
   stream and return the mutated input alias with no allocation; ``B`` is
   read-only.  Their Python call overhead differs slightly on small shapes, so
   all four are pinned in the pool and the per-case minimum is used.

   cuDNN 9.24 has no callable/PyTorch-exposed ``xlogy``/``xlogy_`` API: the
   graph backend defines only the primitive pointwise modes
   ``CUDNN_POINTWISE_LOG = 15``, ``CUDNN_POINTWISE_MUL = 1``,
   ``CUDNN_POINTWISE_CMP_EQ = 300``, ``CUDNN_POINTWISE_CMP_NEQ = 301`` and
   ``CUDNN_POINTWISE_BINARY_SELECT = 601`` (``cudnn_graph.h`` lines 546-609);
   there is no ``CUDNN_POINTWISE_XLOGY`` mode and no ``cudnnXlogy`` API, the
   ``cudnn``/``cudnn_frontend`` Python packages are not installed in the
   evaluation venv, and ``aten::xlogy_`` never dispatches to cuDNN.  A
   multi-node composition (``log -> mul -> compare/select``) is not a cuDNN
   ``xlogy`` primitive: it needs intermediate tensors, an out-of-place output
   and a copy-back to satisfy the in-place ``A`` alias boundary.  The CUDA ATen
   kernel is therefore the high-performance CUDA/cuDNN-class counterpart for
   this operator; this is recorded in ``CUDNN_UNAVAILABLE`` and the evaluator
   result.

   The OpOverload entry ``torch.ops.aten.xlogy_.Tensor(A, B)`` is a slower
   wrapper on the target and is kept as a reported **control only**
   (``CONTROLS``); it never enters ``baseline_ms``.

2. ``flag_gems_run`` — pinned FlagGems implementation at commit
   ``28edd388faff9e982e7fbb3a196e54a2eda30e59``:

     * ``flag_gems.ops.special_xlogy.special_xlogy_(A, B)`` ->
       ``pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")]) @ triton.jit
       def special_xlogy_func(x, y)`` called with positionals ``(A, B)`` and
       ``out0=A`` (in-place);
     * the compute casts both operands to float32, uses
       ``tl_extra_shim.log`` (on NVIDIA: ``triton.language.extra.cuda.
       libdevice.log``), and returns ``tl.where(y_is_nan, nan,
       tl.where(x_is_zero, 0.0, x * log(y)))``;
     * the generated wrapper partitions the logical task shape (broadcast shape
       of ``A`` and ``B``) into tiles with ``heuristics_for_tile_size(512,
       *shape)``, grid ``min(65536, num_tiles)``,
       ``heuristics_for_num_warps(tile_size)`` (4 warps for tile 512), and
       launches the generated block-pointer kernel (``in0``/``in1`` inputs and
       ``out0`` output block pointers, ``special_xlogy_func(in0, in1)``).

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

BASELINE_KIND = "rtx5090_best_of_native_xlogy_entries_and_flag_gems_special_xlogy_"
BASELINE_LABEL = (
    "min(native torch 2.14.1+cu130 A.xlogy_(B), torch.xlogy_(A,B), "
    "torch.xlogy(A,B,out=A), torch.special.xlogy(A,B,out=A) ATen CUDA kernel "
    "full-calls, FlagGems 28edd388 special_xlogy_ full-call) on RTX 5090 "
    "(cuDNN 9.24 has no xlogy pointwise primitive or PyTorch binding)"
)
ORACLE_KIND = "pytorch"
NATIVE_TENSOR_LABEL = (
    "native torch Tensor.xlogy_(B) full-call on RTX 5090 "
    "(torch 2.14.1+cu130, CUDA 13.0; ATen in-place CUDA kernel "
    "at::native::xlogy_kernel_cuda; CUDA/cuDNN-class vendor counterpart)"
)
NATIVE_TORCH_LABEL = (
    "native torch.xlogy_(A, B) full-call on RTX 5090 "
    "(torch 2.14.1+cu130, CUDA 13.0; top-level in-place entry; same ATen "
    "in-place CUDA kernel as Tensor.xlogy_())"
)
NATIVE_XLOGY_OUT_LABEL = (
    "native torch.xlogy(A, B, out=A) full-call on RTX 5090 "
    "(torch 2.14.1+cu130, CUDA 13.0; functional entry with in-place out=A; "
    "same ATen in-place CUDA kernel)"
)
NATIVE_SPECIAL_XLOGY_OUT_LABEL = (
    "native torch.special.xlogy(A, B, out=A) full-call on RTX 5090 "
    "(torch 2.14.1+cu130, CUDA 13.0; torch.special functional entry with "
    "in-place out=A; same ATen in-place CUDA kernel)"
)
FLAG_GEMS_LABEL = (
    "FlagGems 28edd388 special_xlogy_ full-call on RTX 5090 "
    "(special_xlogy_ -> pointwise_dynamic special_xlogy_func in-place, tile 512, "
    "4 warps; self-contained transcription with Triton-3.8 compatibility fixes)"
)
NATIVE_ATEN_LABEL = (
    "control only (not in the baseline pool): torch.ops.aten.xlogy_.Tensor "
    "OpOverload entry on RTX 5090"
)
CUDNN_LABEL = (
    "cuDNN 9.24: no xlogy pointwise primitive or PyTorch binding "
    "(CUDNN_POINTWISE_LOG=15, MUL=1, CMP_EQ/NEQ, BINARY_SELECT=601 exist only "
    "as C/C++ graph modes; no CUDNN_POINTWISE_XLOGY, no cudnnXlogy API; "
    "unavailable)"
)


# ---------------------------------------------------------------- native (vendor)
def native_tensor_run(A, B):
    """High-performance native ATen in-place xlogy via Tensor.xlogy_() (full call)."""
    return A.xlogy_(B)


def native_torch_run(A, B):
    """High-performance native ATen in-place xlogy via torch.xlogy_(A, B) (full call)."""
    return torch.xlogy_(A, B)


def native_xlogy_out_run(A, B):
    """High-performance native ATen in-place xlogy via torch.xlogy(A, B, out=A) (full call)."""
    return torch.xlogy(A, B, out=A)


def native_special_xlogy_out_run(A, B):
    """High-performance native ATen in-place xlogy via torch.special.xlogy(A, B, out=A) (full call)."""
    return torch.special.xlogy(A, B, out=A)


def native_aten_control(A, B):
    """Control-only OpOverload entry ``torch.ops.aten.xlogy_.Tensor`` (not in the pool)."""
    return torch.ops.aten.xlogy_.Tensor(A, B)


# ---------------------------------------------------------------- FlagGems impl
def _load_flag_gems_adapter():
    path = Path(__file__).resolve().parent / "flag_gems_baseline.py"
    spec = importlib.util.spec_from_file_location(
        "special_xlogy_flag_gems_baseline", path
    )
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
    ("native_xlogy_out", NATIVE_XLOGY_OUT_LABEL, native_xlogy_out_run),
    ("native_special_xlogy_out", NATIVE_SPECIAL_XLOGY_OUT_LABEL, native_special_xlogy_out_run),
    ("flag_gems", FLAG_GEMS_LABEL, flag_gems_run),
)
CONTROLS = (("native_aten_control", NATIVE_ATEN_LABEL, native_aten_control),)
CUDNN_UNAVAILABLE = {
    "name": "cudnn",
    "available": False,
    "label": CUDNN_LABEL,
    "reason": (
        "cuDNN 9.24 (torch.backends.cudnn.version() == 92400) exposes no "
        "xlogy pointwise primitive or PyTorch binding: cudnn_graph.h defines "
        "CUDNN_POINTWISE_LOG = 15 (line 562), CUDNN_POINTWISE_MUL = 1 (line 552), "
        "CUDNN_POINTWISE_CMP_EQ = 300 (line 594), CUDNN_POINTWISE_CMP_NEQ = 301 "
        "(line 595) and CUDNN_POINTWISE_BINARY_SELECT = 601 (line 609) only as "
        "C/C++ graph pointwise modes; there is no CUDNN_POINTWISE_XLOGY mode and "
        "no cudnnXlogy API in the headers or shared libraries, the cudnn and "
        "cudnn_frontend Python packages are not installed in the evaluation "
        "venv, and aten::xlogy_ dispatches to the ATen CUDA kernel "
        "(at::native::xlogy_kernel_cuda via vectorized_elementwise_kernel), "
        "never to cuDNN.  A multi-node composition (log -> mul -> compare/select) "
        "is not a cuDNN xlogy primitive: it needs intermediate tensors, an "
        "out-of-place output and a copy-back to satisfy the in-place A alias "
        "boundary, so it is not a fair cuDNN-class single-primitive baseline.  "
        "special_xlogy_ is a memory-bound elementwise ATen in-place operation, "
        "so the CUDA/cuDNN-class vendor baseline is the native ATen CUDA kernel."
    ),
}
