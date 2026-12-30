"""Pinned performance baselines for the ``_conj_physical`` task on RTX 5090.

This module is the **performance baseline** (the speedup denominator), not the
correctness oracle (``reference.py``).  The task baseline is a *pool* of two
pinned implementations and the evaluator scores against the faster of the two on
each timing case (``baseline_ms = min(native_ms, flag_gems_ms)``):

1. ``native_run`` — the high-performance vendor implementation on the target:
   ``torch.ops.aten._conj_physical(input)`` from torch 2.14.1+cu130.  The CUDA
   ATen kernel (``at::native::vectorized_elementwise_kernel``) is the
   CUDA/cuDNN-class vendor counterpart; cuDNN 9.24 exposes no conjugate or
   ``_conj_physical`` primitive, so there is no cuDNN implementation to time.
   Full call: one Python call that allocates a fresh preserve-format output and
   launches the compiled ATen kernel on the current stream.

2. ``flag_gems_run`` — the FlagGems implementation of ``_conj_physical``
   (FlagGems commit 28edd388faff9e982e7fbb3a196e54a2eda30e59, 2026-12-25):

     * ``flag_gems.ops._conj_physical._conj_physical`` orchestration:
       ``_resolved`` (conjugate-bit resolution), ``_materialize`` for
       non-complex inputs (fresh ``empty_like`` + copy), and for complex inputs
       a fresh ``empty_like`` output plus ``launch_conj_physical``;
     * ``flag_gems.ops.conj_physical.conj_physical_kernel`` (the interleaved
       ``(real, imag)`` pair kernel selected by the NVIDIA tuner) with the
       pinned tuned config ``BLOCK_SIZE=2048, num_warps=8`` (the NVIDIA
       ``tune_configs.yaml`` list for ``conj_physical`` is
       ``(64,8) .. (2048,8)``; measured best across the six timing cases);
     * for real dtypes ``_materialize`` uses FlagGems' ``copy_`` semantics, here
       a flat copy kernel with ``BLOCK_SIZE=1024, num_warps=8`` (FlagGems'
       ``pointwise_dynamic`` copy path selects its own block size; all measured
       FlagGems copy configs were within noise of this pin).

   Full call: the same Python boundary and semantics as ``native_run``.  The
   FlagGems package cannot be imported standalone in the evaluation venv (its
   runtime registry needs optional dependencies such as ``sqlalchemy``), so
   this adapter is a self-contained inline of the pinned FlagGems
   orchestration/kernels.  Provenance copies live in ``provenance/``.

The FlagGems package is never imported, and ``flag_gems.enable`` is never
called, so the evaluator's native reference callable is untouched.
"""
import torch
import triton
import triton.language as tl

BASELINE_KIND = "rtx5090_conj_physical_best_of_native_aten_cuda_and_flag_gems_28edd388"
BASELINE_LABEL = (
    "min(native torch 2.14.1+cu130 ATen _conj_physical CUDA kernel full-call, "
    "FlagGems 28edd388 _conj_physical full-call [copy_ / conj_physical_kernel]) "
    "on RTX 5090 (cuDNN has no _conj_physical API)"
)
NATIVE_LABEL = (
    "native torch.ops.aten._conj_physical full-call on RTX 5090 "
    "(torch 2.14.1+cu130, CUDA 13.0, ATen vectorized_elementwise_kernel; "
    "CUDA/cuDNN-class vendor kernel)"
)
FLAG_GEMS_LABEL = (
    "FlagGems _conj_physical full-call on RTX 5090 "
    "(FlagGems 28edd388: _materialize copy_ for real; conj_physical_kernel "
    "pair kernel BLOCK_SIZE=2048 num_warps=8 for complex)"
)
CUDNN_LABEL = "cuDNN 9.24: no _conj_physical/conjugate primitive (unavailable)"


# ---------------------------------------------------------------- native (vendor)
def native_run(input):
    """High-performance native ATen implementation (full call)."""
    return torch.ops.aten._conj_physical(input)


# ---------------------------------------------------------------- FlagGems impl
@triton.jit
def _fg_copy_kernel(src, dst, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(dst + offs, tl.load(src + offs, mask=mask), mask=mask)


@triton.jit
def _fg_conj_physical_kernel(in_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """FlagGems ``ops/conj_physical.py::conj_physical_kernel`` (verbatim math)."""
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    base = offsets * 2
    real = tl.load(in_ptr + base, mask=mask)
    imag = tl.load(in_ptr + base + 1, mask=mask)
    tl.store(out_ptr + base, real, mask=mask)
    tl.store(out_ptr + base + 1, -imag, mask=mask)


_FG_CONJ_BLOCK = 2048
_FG_CONJ_WARPS = 8
_FG_COPY_BLOCK = 1024
_FG_COPY_WARPS = 8


def _fg_materialize(input):
    """FlagGems ``_conj_physical._materialize`` semantics (fresh copy)."""
    out = torch.empty_like(input)
    if out.numel():
        n = out.numel()
        _fg_copy_kernel[(triton.cdiv(n, _FG_COPY_BLOCK),)](
            input, out, n, BLOCK=_FG_COPY_BLOCK, num_warps=_FG_COPY_WARPS
        )
    return out


def _fg_launch_conj_physical(src, output):
    """FlagGems ``ops/conj_physical.py::launch_conj_physical`` with pinned config."""
    n_elements = src.numel()
    if n_elements == 0:
        return
    in_real = torch.view_as_real(src)
    out_real = torch.view_as_real(output)
    grid = (triton.cdiv(n_elements, _FG_CONJ_BLOCK),)
    _fg_conj_physical_kernel[grid](
        in_real,
        out_real,
        n_elements,
        BLOCK_SIZE=_FG_CONJ_BLOCK,
        num_warps=_FG_CONJ_WARPS,
    )


def flag_gems_run(input):
    """FlagGems ``_conj_physical`` full call (same semantics/layout as native)."""
    # FlagGems _resolved(): a lazy conjugate bit is materialised first.  The
    # timing/correctness cases have no bit, so keep this path faithful without
    # changing the timed contiguous case.
    if input.is_conj():
        input = torch.ops.aten._conj_physical(input)
    if not input.is_complex():
        return _fg_materialize(input)
    output = torch.empty_like(input)
    src = input if input.is_contiguous() else input.contiguous()
    if output.is_contiguous():
        _fg_launch_conj_physical(src, output)
    else:
        tmp = torch.empty_like(src)
        _fg_launch_conj_physical(src, tmp)
        if tmp.numel():
            _fg_copy_kernel[(triton.cdiv(tmp.numel(), _FG_COPY_BLOCK),)](
                tmp, output, tmp.numel(), BLOCK=_FG_COPY_BLOCK, num_warps=_FG_COPY_WARPS
            )
    return output


# ``run`` is the primary high-performance baseline (native vendor kernel); the
# evaluator times every entry in ``BASELINES`` and uses the per-case minimum.
run = native_run

BASELINES = (
    ("native_aten_cuda", NATIVE_LABEL, native_run),
    ("flag_gems_28edd388", FLAG_GEMS_LABEL, flag_gems_run),
)
CUDNN_UNAVAILABLE = {
    "name": "cudnn",
    "available": False,
    "label": CUDNN_LABEL,
    "reason": (
        "cuDNN 9.24 (torch.backends.cudnn.version() == 92400) exposes no "
        "conjugate/conj_physical API; _conj_physical is a memory-bound "
        "elementwise ATen operation, so the CUDA/cuDNN-class vendor baseline "
        "is the native ATen CUDA kernel."
    ),
}
