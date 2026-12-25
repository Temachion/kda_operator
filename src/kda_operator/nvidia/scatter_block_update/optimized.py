#!/usr/bin/env python3
"""Correctness-first pure-Triton ScatterBlockUpdate for the HG-KDA task harness.

Contract (CANNBench v2.1.1 official-tasks `level3/ScatterBlockUpdate`):

    scatter_block_update(input, indices, update) -> input   (in place)

* ``input``: rank-3 tensor, shape ``(b_n, b_s, D)``; dtypes float16, bfloat16,
  float32, int8.  May be non-contiguous; the update happens in place in the
  input's own storage.
* ``indices``: shape ``(T, 2)``, dtypes int32/int64; ``indices[k, 0]`` and
  ``indices[k, 1]`` address ``input`` dims 0 and 1 (negative indices follow
  PyTorch wrap-around semantics).  Destinations are distinct by contract.
* ``update``: shape ``(T, D)``, same dtype as ``input``, may be
  non-contiguous.
* Returns the same tensor object/storage as ``input``.

The copy is bit-exact: no arithmetic or dtype conversion is performed, so the
payload of every element (including NaN/Inf bit patterns) is preserved.

Only tensor metadata (shape, stride, dtype, device, data pointer, current
stream) is used on the host; all device work is a single Triton copy kernel.
The kernel takes the shape/stride scalars as ``tl.constexpr`` so Triton can
fold contiguity, alignment and masks and emit 128-bit vector accesses for
contiguous rows.  A cached launch plan (keyed by shapes/strides/dtypes/pointer
alignment/device) invokes Triton's compiled launch helper directly with the
current raw stream and the already-read data pointers; the standard Triton
launch path is the fallback.
"""

import torch
import triton
import triton.language as tl

_MAX_BLOCK_D = 256

# Triton 3.8 exposes the compiled launcher and a raw current-stream getter;
# the fast path is only used when both are available (fallback below).
_FAST_OK = hasattr(torch._C, "_cuda_getCurrentRawStream")
_RAW_STREAM = torch._C._cuda_getCurrentRawStream if _FAST_OK else None


@triton.jit
def _scatter_block_update_kernel(
    in_ptr,
    idx_ptr,
    upd_ptr,
    T: tl.constexpr,
    D: tl.constexpr,
    b_n: tl.constexpr,
    b_s: tl.constexpr,
    in_s0: tl.constexpr,
    in_s1: tl.constexpr,
    in_s2: tl.constexpr,
    idx_s0: tl.constexpr,
    idx_s1: tl.constexpr,
    upd_s0: tl.constexpr,
    upd_s1: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * ROWS_PER_PROG + tl.arange(0, ROWS_PER_PROG).to(tl.int64)
    rmask = rows < T

    i0 = tl.load(idx_ptr + rows * idx_s0, mask=rmask, other=0).to(tl.int64)
    i1 = tl.load(idx_ptr + rows * idx_s0 + idx_s1, mask=rmask, other=0).to(tl.int64)
    i0 = tl.where(i0 < 0, i0 + b_n, i0)
    i1 = tl.where(i1 < 0, i1 + b_s, i1)

    in_base = i0 * in_s0 + i1 * in_s1
    upd_base = rows * upd_s0

    d = tl.arange(0, BLOCK_D).to(tl.int64)
    for d0 in tl.static_range(0, D, BLOCK_D):
        cols = d0 + d
        mask = rmask[:, None] & (cols < D)[None, :]
        vals = tl.load(
            upd_ptr + upd_base[:, None] + cols[None, :] * upd_s1,
            mask=mask,
            other=0,
        )
        tl.store(
            in_ptr + in_base[:, None] + cols[None, :] * in_s2,
            vals,
            mask=mask,
        )


def _launch_config(d):
    block_d = min(_MAX_BLOCK_D, max(1, triton.next_power_of_2(d)))
    rows = max(1, 2048 // block_d)
    rows = min(rows, 256)
    elems = rows * block_d
    if elems <= 128:
        num_warps = 1
    elif elems <= 512:
        num_warps = 2
    else:
        num_warps = 4
    return rows, block_d, num_warps


_PLANS = {}
_PLAN_GET = _PLANS.get


def _build_plan(input, indices, update, key, t, d, in_shape, idx_shape, upd_shape,
                in_stride, idx_stride, upd_stride, dev):
    """Validate (cache-miss path only) and build the cached launch plan."""
    if not isinstance(input, torch.Tensor):
        raise TypeError("input must be a torch.Tensor")
    if not isinstance(indices, torch.Tensor) or not isinstance(update, torch.Tensor):
        raise TypeError("indices and update must be torch.Tensor")
    if not input.is_cuda or not indices.is_cuda or not update.is_cuda:
        raise ValueError("input, indices and update must be CUDA tensors")
    if input.ndim != 3:
        raise ValueError(f"input must be rank 3, got shape {tuple(input.shape)}")
    if indices.ndim != 2 or idx_shape[1] != 2:
        raise ValueError(f"indices must have shape (T, 2), got {tuple(indices.shape)}")
    if update.ndim != 2:
        raise ValueError(f"update must be rank 2, got shape {tuple(update.shape)}")
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"unsupported indices dtype {indices.dtype}")
    if update.dtype != input.dtype:
        raise TypeError("update dtype must match input dtype")
    if t != upd_shape[0] or upd_shape[1] != d:
        raise ValueError("update shape must be (T, D)")
    if indices.device != input.device or update.device != input.device:
        raise ValueError("all tensors must be on the same device")

    b_n, b_s = in_shape[0], in_shape[1]
    rows, block_d, num_warps = _launch_config(d)
    grid = (t + rows - 1) // rows
    scalar_kwargs = {
        "T": t,
        "D": d,
        "b_n": b_n,
        "b_s": b_s,
        "in_s0": in_stride[0],
        "in_s1": in_stride[1],
        "in_s2": in_stride[2],
        "idx_s0": idx_stride[0],
        "idx_s1": idx_stride[1],
        "upd_s0": upd_stride[0],
        "upd_s1": upd_stride[1],
    }
    cfg = (rows, block_d, num_warps)
    # (c_launch, py_launch, fn, pm, grid, arg_annotations, kernel_signature,
    #  coop, pdl, full_args_tail, scalar_kwargs, cfg)
    plan = (None, None, None, None, grid, None, None, None, None, None,
            scalar_kwargs, cfg)
    if _FAST_OK:
        try:
            ck = _scatter_block_update_kernel.warmup(
                input,
                indices,
                update,
                ROWS_PER_PROG=rows,
                BLOCK_D=block_d,
                num_warps=num_warps,
                grid=grid,
                **scalar_kwargs,
            )
            launcher = ck.run  # triggers _init_handles(); sets ck.function
            fn = ck.function
            pm = ck.packed_metadata
            tail = (
                t, d, b_n, b_s,
                scalar_kwargs["in_s0"], scalar_kwargs["in_s1"], scalar_kwargs["in_s2"],
                scalar_kwargs["idx_s0"], scalar_kwargs["idx_s1"],
                scalar_kwargs["upd_s0"], scalar_kwargs["upd_s1"],
                rows, block_d,
            )
            c_launch = None
            arg_annotations = None
            kernel_signature = None
            coop = pdl = None
            if (not launcher.gsan_enabled
                    and launcher.global_scratch_size == 0
                    and launcher.profile_scratch_size == 0):
                # Triton's compiled C launch helper (same helper CudaLauncher
                # calls) skips the Python launcher wrapper when no scratch
                # buffers are required.
                c_launch = launcher.launch
                arg_annotations = launcher.arg_annotations
                kernel_signature = launcher.kernel_signature
                coop = launcher.launch_cooperative_grid
                pdl = launcher.launch_pdl
            plan = (c_launch, launcher, fn, pm, grid, arg_annotations,
                    kernel_signature, coop, pdl, tail, scalar_kwargs, cfg)
        except Exception:
            plan = (None, None, None, None, grid, None, None, None, None, None,
                    scalar_kwargs, cfg)
    _PLANS[key] = plan
    return plan


def scatter_block_update(
    input: torch.Tensor,
    indices: torch.Tensor,
    update: torch.Tensor,
) -> torch.Tensor:
    """In-place ScatterBlockUpdate, pure Triton."""
    global _FAST_OK, _RAW_STREAM
    in_shape = input.shape
    idx_shape = indices.shape
    upd_shape = update.shape
    t = idx_shape[0]
    d = in_shape[2]
    if t == 0 or d == 0:
        return input

    in_stride = input.stride()
    idx_stride = indices.stride()
    upd_stride = update.stride()
    ip = input.data_ptr()
    jp = indices.data_ptr()
    up = update.data_ptr()
    dev = input.get_device()
    key = (
        input.dtype,
        indices.dtype,
        update.dtype,
        in_shape,
        in_stride,
        idx_shape,
        idx_stride,
        upd_shape,
        upd_stride,
        ip & 15 == 0,
        jp & 15 == 0,
        up & 15 == 0,
        dev,
    )
    plan = _PLAN_GET(key)
    if plan is None:
        plan = _build_plan(input, indices, update, key, t, d, in_shape, idx_shape,
                           upd_shape, in_stride, idx_stride, upd_stride, dev)
    (c_launch, launcher, fn, pm, grid, arg_annotations, kernel_signature,
     coop, pdl, tail, scalar_kwargs, cfg) = plan

    if c_launch is not None:
        try:
            c_launch(grid, 1, 1, _RAW_STREAM(dev), fn, coop, pdl, pm,
                     None, None, None, None, None, arg_annotations,
                     kernel_signature, (ip, jp, up) + tail)
            return input
        except Exception:
            # Internal launcher mismatch: drop to the Python launcher below.
            _PLANS[key] = (None, launcher, fn, pm, grid, None, None, None, None,
                           None, scalar_kwargs, cfg)
            plan = _PLANS[key]
            (c_launch, launcher, fn, pm, grid, arg_annotations, kernel_signature,
             coop, pdl, tail, scalar_kwargs, cfg) = plan

    if launcher is not None:
        try:
            launcher(grid, 1, 1, _RAW_STREAM(dev), fn, pm, None, None, None,
                     ip, jp, up)
            return input
        except Exception:
            # Internal launcher mismatch: drop to the standard JIT launch.
            _FAST_OK = False
            _RAW_STREAM = None
            _PLANS[key] = (None, None, None, None, grid, None, None, None, None,
                           None, scalar_kwargs, cfg)

    rows, block_d, num_warps = cfg
    _scatter_block_update_kernel[grid](
        input,
        indices,
        update,
        ROWS_PER_PROG=rows,
        BLOCK_D=block_d,
        num_warps=num_warps,
        **scalar_kwargs,
    )
    return input
