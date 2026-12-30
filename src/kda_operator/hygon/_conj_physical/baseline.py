"""Pinned performance baselines for the ``_conj_physical`` task on Hygon BW1000.

This module is the **performance baseline** (the speedup denominator), not the
correctness oracle (``reference.py``).  The task baseline is a *pool* of two
pinned implementations and the evaluator scores against the faster of the two on
each timing case (``baseline_ms = min(native_ms, flag_gems_ms)``):

1. ``native_run`` — the vendor high-performance implementation on the target:
   ``torch.ops.aten._conj_physical(input)`` from torch 2.9.0+das.opt1.dtk2604,
   i.e. ATen's native CUDA/HIP kernel (the CUDA/cuDNN-class counterpart on the
   Hygon DCU backend; cuDNN itself ships no ``_conj_physical`` kernel).  Full
   call: one Python call that allocates a fresh ``preserve_format`` output and
   launches the compiled ATen kernel on the current stream.

2. ``flag_gems_run`` — the FlagGems implementation of ``_conj_physical``
   (FlagGems ``ops/_conj_physical.py`` orchestration, pinned in
   ``provenance/flag_gems_ops__conj_physical.py``) running the FlagGems 5.4.0
   kernels installed in the FlagOS container image:
     * ``flag_gems.ops.copy.copy_`` for non-complex materialisation and the
       conjugate-bit resolve / non-contiguous output fallback;
     * ``flag_gems.ops.conj_physical.conj_physical_kernel`` (the generic
       libtuner-wrapped kernel selected by the installed FlagGems package) for
       complex inputs, driven exactly like FlagGems' ``launch_conj_physical``
       (``view_as_real`` pair, ``grid = cdiv(n, meta["BLOCK_SIZE"])``).
   Full call: the same Python boundary and semantics as ``native_run``.

The FlagGems package is imported only for its op functions; ``flag_gems.enable``
is never called, so the evaluator's native reference callable is untouched.
"""
import torch
import triton

from flag_gems.ops.copy import copy_ as _fg_copy_
from flag_gems.ops.conj_physical import conj_physical_kernel as _fg_conj_kernel

BASELINE_KIND = "dcu_conj_physical_best_of_native_torch_flag_gems_5.4.0"
BASELINE_LABEL = (
    "min(native torch 2.9.0+das ATen _conj_physical HIP/CUDA kernel full-call, "
    "FlagGems 5.4.0 _conj_physical orchestration with flag_gems copy_ + "
    "conj_physical_kernel) on Hygon BW1000"
)
ORACLE_KIND = "dcu_conj_physical_pytorch_v1"
NATIVE_LABEL = (
    "native torch.ops.aten._conj_physical full-call on Hygon BW1000 "
    "(torch 2.9.0+das.opt1.dtk2604, HIP 6.3.26045; CUDA/cuDNN-class vendor kernel)"
)
FLAG_GEMS_LABEL = (
    "FlagGems _conj_physical full-call on Hygon BW1000 "
    "(flag_gems 5.4.0 copy_ + conj_physical_kernel, FlagGems-main orchestration)"
)


# ---------------------------------------------------------------- native (vendor)
def native_run(input):
    """High-performance native ATen implementation (full call)."""
    return torch.ops.aten._conj_physical(input)


# ---------------------------------------------------------------- FlagGems impl
def _fg_resolved(input):
    """FlagGems ``_conj_physical._resolved`` (inline copy, same logic)."""
    if not input.is_conj():
        return input
    resolved = torch.empty_like(input)
    if resolved.numel() != 0:
        _fg_copy_(resolved, input)
    return resolved


def _fg_materialize(input):
    """FlagGems ``_conj_physical._materialize`` (fresh preserve-format copy)."""
    out = torch.empty_like(input)
    if out.numel() != 0:
        _fg_copy_(out, input)
    return out


def _fg_launch_conj_physical(src, output):
    """FlagGems ``launch_conj_physical`` driven with the installed kernel."""
    n_elements = src.numel()
    if n_elements == 0:
        return
    in_real = torch.view_as_real(src)
    out_real = torch.view_as_real(output)
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _fg_conj_kernel[grid](in_real, out_real, n_elements)


def flag_gems_run(input):
    """FlagGems ``_conj_physical`` full call (same semantics/layout as native)."""
    input = _fg_resolved(input)
    if not input.is_complex():
        return _fg_materialize(input)
    output = torch.empty_like(input)
    src = input if input.is_contiguous() else input.contiguous()
    if output.is_contiguous():
        _fg_launch_conj_physical(src, output)
    else:
        tmp = torch.empty_like(src)
        _fg_launch_conj_physical(src, tmp)
        if tmp.numel() != 0:
            _fg_copy_(output, tmp)
    return output


# ``run`` is the primary high-performance baseline; the evaluator times both.
run = native_run

BASELINES = (
    ("native", NATIVE_LABEL, native_run),
    ("flag_gems", FLAG_GEMS_LABEL, flag_gems_run),
)
