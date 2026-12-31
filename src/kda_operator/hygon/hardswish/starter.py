"""Strict-Triton ``hardswish`` starter on Hygon BW1000 (DCU), round 0.

Round-0 candidate for the trusted ``hardswish`` task.  The frozen contract:

* ``run(x) -> out`` is **out-of-place** hardswish
  (``hardswish(x) = x * clamp(x + 3, 0, 6) / 6``): it returns a NEW tensor with
  the same shape, dtype and device as ``x``; ``x`` is not mutated and ``out``
  does not alias ``x`` (or its storage);
* ``out`` is always a dense **contiguous** tensor
  (``torch.empty(x.shape, dtype=x.dtype, device=x.device)``), including when
  ``x`` is a strided view, a gappy slice, a transpose or a permuted tensor;
* dtype scope: float16 / bfloat16 / float32 (the delivered kernel scope);
* semantics follow the target PyTorch reference ``F.hardswish``:
  ``hardswish(x) = x * min(max(x + 3, 0), 6) / 6`` evaluated in fp32 opmath
  (``one_sixth = 1/6``) and cast back to ``x.dtype``.  That is not a
  bit-exact operation (e.g. the reference's ``-inf`` result is NaN and
  fp16/bf16/fp32 rounding differs), so the frozen per-dtype tolerance and a
  NaN-mask match are the acceptance rule; signed zeros and NaN payload/sign
  bits are observed by the evaluator but not required to match bitwise;
* contiguous inputs (including contiguous slices with a storage_offset) use a
  flat one-dimensional masked kernel; non-contiguous views use a rank-generic
  strided kernel that maps each logical flat index to its input storage offset
  from the logical shape/strides (``x.data_ptr()`` already contains the
  storage offset), so only logical elements are read and the storage gaps
  between them are never touched.  Because the output is contiguous, its
  storage offset for a logical flat index is simply that index;
* empty tensors return a new empty contiguous tensor of the same
  shape/dtype/device; 0-d scalars are one-element contiguous tensors;
* every device computation runs inside the Triton kernels below (no torch
  device compute, no copies, no fallbacks, no Ascend/NPU paths); kernels are
  launched through the ordinary Triton metacall on the current stream, so a
  non-default caller stream is honoured automatically.

This starter is deliberately simple (BLOCK 1024, 4 warps, one element per lane,
no host caching or launcher tricks) and is not expected to beat the pinned
baselines; it exists to be a correct, strict-Triton round-0 starting point for
the optimization campaign.
"""
import torch
import triton
import triton.language as tl

_BLOCK = 1024
_NUM_WARPS = 4
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def _hardswish_value(x):
    """fp32-opmath hardswish: ``x * min(max(x + 3, 0), 6) / 6``.

    The reference computes ``x * clamp(x + 3, 0, 6) * (1/6)`` in fp32 opmath
    and casts back to the input dtype.  Mirroring that order keeps the starter
    close to the reference on every finite value (including the fp16 maximum
    65504, which would overflow if ``x * 6`` were evaluated in fp16).  NaN
    positions stay NaN; the exact NaN payload/sign is not part of the contract.
    """
    xf = x.to(tl.float32)
    inner = tl.minimum(tl.maximum(xf + 3.0, 0.0), 6.0)
    return xf * inner * (1.0 / 6.0)


@triton.jit
def _hardswish_flat(X, Y, N, BLOCK: tl.constexpr):
    """Contiguous out-of-place hardswish: flat logical offset is storage offset."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = _hardswish_value(x)
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _hardswish_strided(X, Y, N, SHAPE: tl.constexpr, STRIDES: tl.constexpr, BLOCK: tl.constexpr):
    """Non-contiguous out-of-place hardswish via logical index -> input offset.

    The output ``Y`` is always contiguous, so its offset is the logical flat
    index; only ``X`` needs the shape/stride walk.
    """
    pid = tl.program_id(0)
    index = pid * BLOCK + tl.arange(0, BLOCK)
    mask = index < N
    # int64 arithmetic keeps large shapes/strides from overflowing int32.
    remainder = index.to(tl.int64)
    offset = tl.zeros((BLOCK,), tl.int64)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        coord = remainder % SHAPE[axis]
        remainder = remainder // SHAPE[axis]
        offset += coord * STRIDES[axis]
    x = tl.load(X + offset, mask=mask, other=0.0)
    y = _hardswish_value(x)
    tl.store(Y + index, y.to(Y.dtype.element_ty), mask=mask)


def _merge_dims(shape, strides):
    """Drop size-1 dimensions and merge adjacent dimensions whose strides chain.

    Only the input layout is compressed; the output is always contiguous.
    A dimension pair can be merged exactly when ``strides[i] == strides[i + 1] *
    shape[i + 1]``.  This usually collapses strided views to rank 1 or 2.
    """
    kept = [(size, stride) for size, stride in zip(shape, strides) if size != 1]
    shape = [item[0] for item in kept]
    strides = [item[1] for item in kept]
    i = len(shape) - 2
    while i >= 0:
        if strides[i] == strides[i + 1] * shape[i + 1]:
            shape[i] = shape[i] * shape[i + 1]
            strides[i] = strides[i + 1]
            del shape[i + 1]
            del strides[i + 1]
        i -= 1
    return shape, strides


def run(x):
    """Out-of-place hardswish of ``x`` in strict Triton."""
    if not isinstance(x, torch.Tensor):
        raise TypeError("hardswish candidate expects a torch.Tensor")
    if x.dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError(
            f"hardswish starter supports float16/bfloat16/float32, got {x.dtype}"
        )
    n = x.numel()
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if n == 0:
        return out
    if x.is_contiguous():
        grid = (triton.cdiv(n, _BLOCK),)
        _hardswish_flat[grid](x, out, n, BLOCK=_BLOCK, num_warps=_NUM_WARPS)
        return out
    shape, strides = _merge_dims(list(x.shape), list(x.stride()))
    if len(shape) == 0:
        shape, strides = [1], [0]
    grid = (triton.cdiv(n, _BLOCK),)
    _hardswish_strided[grid](
        x,
        out,
        n,
        tuple(shape),
        tuple(strides),
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
    )
    return out
