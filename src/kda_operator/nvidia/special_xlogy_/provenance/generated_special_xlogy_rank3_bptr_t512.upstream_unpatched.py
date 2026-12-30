import math
from typing import Union
import torch
import triton
from triton import language as tl

from flag_gems.utils.shape_utils import (
    heuristics_for_tile_size,
    heuristics_for_num_warps,
    stride_order,
)
from flag_gems.utils.tensor_wrapper import StridedBuffer
from flag_gems.utils.libentry import libentry
from flag_gems.runtime import torch_device_fn


def special_xlogy_func_wrapper_rank_3(in0: Union[torch.Tensor, StridedBuffer], in1: Union[torch.Tensor, StridedBuffer], /, *, out0: Union[torch.Tensor, StridedBuffer]): 
    """Generated wrapper function with Pointwise: StridedBuffer, StridedBuffer, StridedBuffer(a1!) -> StridedBuffer(a1!)"""
    assert in0.shape == in1.shape == out0.shape, 'operand shapes mismatch'
    # task partitioning
    shape = out0.shape
    num_tasks = out0.numel()
    if num_tasks == 0:
        return out0
    tile_sizes = heuristics_for_tile_size(512, *shape)
    tile_size = math.prod(tile_sizes)
    num_tiles = math.prod(triton.cdiv(size, tile_size) for size, tile_size in zip(shape, tile_sizes))
    num_ctas = min(65536, num_tiles)
    tiles_per_cta = triton.cdiv(num_tiles, num_ctas)
    num_warps = heuristics_for_num_warps(tile_size)
    one_tile_per_cta = tiles_per_cta==1
    grid = (num_ctas, 1, 1)
    # kernel launch
    in0_strides = in0.stride()
    in0_stride_order = stride_order(in0_strides)
    in1_strides = in1.stride()
    in1_stride_order = stride_order(in1_strides)
    out0_strides = out0.stride()
    out0_stride_order = stride_order(out0_strides)
    with torch_device_fn.device(in0.device.index):
        special_xlogy_func_kernel_rank_3[grid](
            in0, in1, out0,
            in0_strides[0], in0_strides[1], in0_strides[2], # stride for in0
            in0_stride_order[0], in0_stride_order[1], in0_stride_order[2], # stride order for in0
            in1_strides[0], in1_strides[1], in1_strides[2], # stride for in1
            in1_stride_order[0], in1_stride_order[1], in1_stride_order[2], # stride order for in1
            out0_strides[0], out0_strides[1], out0_strides[2], # stride for out0
            out0_stride_order[0], out0_stride_order[1], out0_stride_order[2], # stride orderfor out0
            shape[0], shape[1], shape[2], # task indexing space
            num_tasks, # num tasks
            tiles_per_cta=tiles_per_cta, # tiles_per_cta
            tile_size0=tile_sizes[0],
            tile_size1=tile_sizes[1],
            tile_size2=tile_sizes[2],
            one_tile_per_cta=one_tile_per_cta,
            num_warps=num_warps,
        )
    return out0

@triton.jit
def special_xlogy_func(x, y):
    # special_xlogy(x, y) = x * log(y) but returns 0 when x == 0 (even if y is 0)
    # But if y is NaN, return NaN (regardless of x)
    # Use float32 for computation
    x_fp32 = x.to(tl.float32)
    y_fp32 = y.to(tl.float32)
    # Check if y is NaN (NaN != NaN is True)
    y_is_nan = y_fp32 != y_fp32
    # Check if x is zero
    x_is_zero = x_fp32 == 0.0
    # Compute log(y) - may produce inf/-inf/nan
    log_y = tl_extra_shim.log(y_fp32)
    # Compute product
    prod = x_fp32 * log_y
    # If y is NaN, return NaN (regardless of x)
    # Else if x is 0, return 0 (even if y is 0 or inf)
    # Else return x * log(y)
    return tl.where(y_is_nan, float("nan"), tl.where(x_is_zero, 0.0, prod))

@libentry()
@triton.jit
def special_xlogy_func_kernel_rank_3(
    in0_ptr: tl.tensor, # of tl.pointer_type
    in1_ptr: tl.tensor, # of tl.pointer_type
    out0_ptr: tl.tensor, # of tl.pointer_type
    in0_stride0: tl.constexpr, in0_stride1: tl.constexpr, in0_stride2: tl.constexpr, # strides for in0
    in0_stride_order0: tl.constexpr, in0_stride_order1: tl.constexpr, in0_stride_order2: tl.constexpr, # stride order for in0
    in1_stride0: tl.constexpr, in1_stride1: tl.constexpr, in1_stride2: tl.constexpr, # strides for in1
    in1_stride_order0: tl.constexpr, in1_stride_order1: tl.constexpr, in1_stride_order2: tl.constexpr, # stride order for in1
    out0_stride0: tl.constexpr, out0_stride1: tl.constexpr, out0_stride2: tl.constexpr, # strides for out0
    out0_stride_order0: tl.constexpr, out0_stride_order1: tl.constexpr, out0_stride_order2: tl.constexpr, # stride order for out0
    s0, s1, s2, # task_space
    num_tasks,
    tiles_per_cta: int,
    tile_size0: tl.constexpr, tile_size1: tl.constexpr, tile_size2: tl.constexpr,
    one_tile_per_cta: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_tiles0 = tl.cdiv(s0, tile_size0)
    num_tiles1 = tl.cdiv(s1, tile_size1)
    num_tiles2 = tl.cdiv(s2, tile_size2)
    if one_tile_per_cta: # monolitic kernel style
        tile_id = pid
        # pid multi index recontruction: we use c ordering, right axes changes fastest
        tile_id2 = tile_id % num_tiles2
        tile_id //= num_tiles2
        tile_id1 = tile_id % num_tiles1
        tile_id //= num_tiles1
        tile_id0 = tile_id

        # tile offsets
        offset0 = (tile_id0 * tile_size0).to(tl.int32)
        offset1 = (tile_id1 * tile_size1).to(tl.int32)
        offset2 = (tile_id2 * tile_size2).to(tl.int32)
        # loads
        in0_bptr = tl.make_block_ptr(in0_ptr, (s0, s1, s2), (in0_stride0, in0_stride1, in0_stride2), (offset0, offset1, offset2), (tile_size0, tile_size1, tile_size2), order=(in0_stride_order0, in0_stride_order1, in0_stride_order2))
        in0 = tl.load(in0_bptr, boundary_check=(in0_stride_order0, in0_stride_order1, in0_stride_order2)).to(in0_ptr.type.element_ty) # workaround the bug on bool, we should use the original pointer's dtype(instead of block pointer's)
        in1_bptr = tl.make_block_ptr(in1_ptr, (s0, s1, s2), (in1_stride0, in1_stride1, in1_stride2), (offset0, offset1, offset2), (tile_size0, tile_size1, tile_size2), order=(in1_stride_order0, in1_stride_order1, in1_stride_order2))
        in1 = tl.load(in1_bptr, boundary_check=(in1_stride_order0, in1_stride_order1, in1_stride_order2)).to(in1_ptr.type.element_ty) # workaround the bug on bool, we should use the original pointer's dtype(instead of block pointer's)

        # compute
        out0 = special_xlogy_func(in0, in1)

        # stores, note that store to block pointer does not automatically cast the value to the pointer's dtype
        out0_bptr = tl.make_block_ptr(out0_ptr, (s0, s1, s2), (out0_stride0, out0_stride1, out0_stride2), (offset0, offset1, offset2), (tile_size0, tile_size1, tile_size2), order=(out0_stride_order0, out0_stride_order1, out0_stride_order2))
        tl.store(out0_bptr, out0.to(out0_bptr.type.element_ty), boundary_check=(out0_stride_order0, out0_stride_order1, out0_stride_order2))
    else: # grid-stride-loop style kernel
        num_ctas = tl.num_programs(0).to(tl.int64)
        for j in range(0, tiles_per_cta):
            tile_id = pid + j * num_ctas
            # pid multi index recontruction: we use c ordering, right axes changes fastest
            tile_id2 = tile_id % num_tiles2
            tile_id //= num_tiles2
            tile_id1 = tile_id % num_tiles1
            tile_id //= num_tiles1
            tile_id0 = tile_id

            # tile offsets
            offset0 = (tile_id0 * tile_size0).to(tl.int32)
            offset1 = (tile_id1 * tile_size1).to(tl.int32)
            offset2 = (tile_id2 * tile_size2).to(tl.int32)
            # loads
            in0_bptr = tl.make_block_ptr(in0_ptr, (s0, s1, s2), (in0_stride0, in0_stride1, in0_stride2), (offset0, offset1, offset2), (tile_size0, tile_size1, tile_size2), order=(in0_stride_order0, in0_stride_order1, in0_stride_order2))
            in0 = tl.load(in0_bptr, boundary_check=(in0_stride_order0, in0_stride_order1, in0_stride_order2)).to(in0_ptr.type.element_ty) # workaround the bug on bool, we should use the original pointer's dtype(instead of block pointer's)
            in1_bptr = tl.make_block_ptr(in1_ptr, (s0, s1, s2), (in1_stride0, in1_stride1, in1_stride2), (offset0, offset1, offset2), (tile_size0, tile_size1, tile_size2), order=(in1_stride_order0, in1_stride_order1, in1_stride_order2))
            in1 = tl.load(in1_bptr, boundary_check=(in1_stride_order0, in1_stride_order1, in1_stride_order2)).to(in1_ptr.type.element_ty) # workaround the bug on bool, we should use the original pointer's dtype(instead of block pointer's)

            # compute
            out0 = special_xlogy_func(in0, in1)

            # stores, note that store to block pointer does not automatically cast the value to the pointer's dtype
            out0_bptr = tl.make_block_ptr(out0_ptr, (s0, s1, s2), (out0_stride0, out0_stride1, out0_stride2), (offset0, offset1, offset2), (tile_size0, tile_size1, tile_size2), order=(out0_stride_order0, out0_stride_order1, out0_stride_order2))
            tl.store(out0_bptr, out0.to(out0_bptr.type.element_ty), boundary_check=(out0_stride_order0, out0_stride_order1, out0_stride_order2))

