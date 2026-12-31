"""Strict-Triton ``hardswish`` starter on RTX 5090 (round 0).

Round-0 candidate for the trusted ``hardswish`` task.  The frozen contract:

* ``run(x) -> out`` is **out-of-place**: it returns a newly allocated tensor
  with the same shape, dtype and device as ``x``; ``x`` is not mutated and the
  output does not alias ``x``;
* output layout follows native ``F.hardswish`` (``torch.empty_like(x)`` with
  preserve-format): contiguous and gappy strided inputs produce a contiguous
  output; dense non-contiguous inputs (transpose, channels-last) preserve
  their dense strides;
* dtype scope: float16 / bfloat16 / float32; values match the target
  ``F.hardswish(x)`` = ``x * clamp(x + 3, 0, 6) / 6`` within the frozen
  per-case tolerance (fp16/bf16 atol=rtol=0.015, fp32 atol=rtol=0.0001,
  ``equal_nan=True``);
* IEEE special values follow PyTorch: ``hardswish(+0) = +0``,
  ``hardswish(-0) = -0``, ``hardswish(+inf) = +inf``,
  ``hardswish(-inf) = NaN`` (``-inf * 0``), ``hardswish(NaN) = NaN``;
  ``x <= -3 -> 0`` (``-0`` for finite ``x < -3``), ``x >= 3 -> x``;
* contiguous inputs (including contiguous slices with a storage_offset) use a
  flat one-dimensional masked kernel; non-contiguous views use a rank-generic
  kernel mapping each logical flat index to its input and output storage
  offsets from the logical shape/strides, so only logical elements are read
  and only output elements are written;
* empty tensors return a new empty tensor of the same shape/dtype/device;
  0-d scalars are one-element contiguous tensors;
* every device computation runs inside the Triton kernels below (no torch
  device compute, no copies, no fallbacks, no Ascend/NPU paths); kernels are
  launched through the ordinary Triton metacall on the current stream, so a
  non-default caller stream is honoured automatically.

This starter is deliberately simple (block 1024, 4 warps, fp32-staged
``x * min(max(x + 3, 0), 6) * (1 / 6)``, masked flat kernel + rank-generic
strided kernel, no host caching or launcher tricks) and is not expected to
beat the pinned baselines; it exists to be a correct, strict-Triton round-0
starting point for the two-stage campaign.
"""
import torch
import triton
import triton.language as tl

_BLOCK = 1024
_NUM_WARPS = 4
_STRIDED_BLOCK = 256
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def _hardswish_flat(X, Y, N, BLOCK: tl.constexpr):
    """Contiguous out-of-place hardswish: flat logical offset is storage offset."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    y = x * inner * (1.0 / 6.0)
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _hardswish_strided(
    X,
    Y,
    N,
    SHAPE: tl.constexpr,
    XSTRIDES: tl.constexpr,
    YSTRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Non-contiguous out-of-place hardswish via logical index -> offsets."""
    pid = tl.program_id(0)
    index = pid * BLOCK + tl.arange(0, BLOCK)
    mask = index < N
    # int64 arithmetic keeps large shapes/strides from overflowing int32.
    remainder = index.to(tl.int64)
    xoffset = tl.zeros((BLOCK,), tl.int64)
    yoffset = tl.zeros((BLOCK,), tl.int64)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        coord = remainder % SHAPE[axis]
        remainder = remainder // SHAPE[axis]
        xoffset += coord * XSTRIDES[axis]
        yoffset += coord * YSTRIDES[axis]
    x = tl.load(X + xoffset, mask=mask, other=0.0).to(tl.float32)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    y = x * inner * (1.0 / 6.0)
    tl.store(Y + yoffset, y.to(Y.dtype.element_ty), mask=mask)


def run(x):
    """Out-of-place hardswish of ``x`` in strict Triton; returns a new tensor."""
    if not isinstance(x, torch.Tensor):
        raise TypeError("hardswish candidate expects a torch.Tensor")
    if x.dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError(
            f"hardswish starter supports float16/bfloat16/float32, got {x.dtype}"
        )
    n = x.numel()
    out = torch.empty_like(x)
    if n == 0:
        return out
    if x.is_contiguous():
        grid = (triton.cdiv(n, _BLOCK),)
        _hardswish_flat[grid](x, out, n, BLOCK=_BLOCK, num_warps=_NUM_WARPS)
        return out
    # Keep the full logical rank for both input and output so their offset
    # mappings share the same coordinate decomposition.
    shape = tuple(x.shape)
    xstrides = tuple(x.stride())
    ystrides = tuple(out.stride())
    grid = (triton.cdiv(n, _STRIDED_BLOCK),)
    _hardswish_strided[grid](
        x,
        out,
        n,
        shape,
        xstrides,
        ystrides,
        BLOCK=_STRIDED_BLOCK,
        num_warps=_NUM_WARPS,
    )
    return out
