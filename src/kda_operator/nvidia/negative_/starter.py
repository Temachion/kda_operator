"""Strict-Triton ``negative_`` starter on RTX 5090 (round 0).

Round-0 candidate for the trusted ``negative_`` task.  The frozen contract:

* ``run(A) -> out`` is **in-place**: it mutates the logical elements of ``A``
  (negation) and returns an alias of ``A``; shape, dtype, device, strides,
  storage_offset and data pointer are unchanged;
* the negation is the exact IEEE sign-bit flip: ``fp32`` bitcast ``uint32`` XOR
  ``0x80000000``; ``fp16``/``bf16`` bitcast ``uint16`` XOR ``0x8000`` (so
  ``+0.0 <-> -0.0``, ``+inf <-> -inf`` and finite values are exact; NaN
  payload/sign handling is not constrained by the contract);
* contiguous inputs (including contiguous slices with a storage_offset) use a
  flat one-dimensional masked kernel; non-contiguous views use a rank-generic
  strided kernel mapping each logical flat index to its storage offset from
  the logical shape/strides (``A.data_ptr()`` already contains the storage
  offset), so only logical elements are touched and storage gaps are never
  written;
* empty tensors are a no-op returning ``A``; 0-d scalars are one-element
  contiguous tensors;
* every device computation runs inside the Triton kernels below (no torch
  device compute, no copies, no fallbacks, no Ascend/NPU paths); kernels are
  launched through the ordinary Triton metacall on the current stream, so a
  non-default caller stream is honoured automatically.

This starter is deliberately simple (block 1024, 4 warps, no host caching or
launcher tricks) and is not expected to beat the pinned baselines; it exists to
be a correct, strict-Triton round-0 starting point for the two-stage campaign.
"""
import torch
import triton
import triton.language as tl

_BLOCK = 1024
_NUM_WARPS = 4
_STRIDED_BLOCK = 256
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def _negative_flat(X, N, BLOCK: tl.constexpr):
    """Contiguous in-place negation: flat logical offset is the storage offset."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    if X.dtype.element_ty == tl.float32:
        y = (x.to(tl.uint32, bitcast=True) ^ 0x80000000).to(tl.float32, bitcast=True)
    else:
        y = (x.to(tl.uint16, bitcast=True) ^ 0x8000).to(X.dtype.element_ty, bitcast=True)
    tl.store(X + offs, y, mask=mask)


@triton.jit
def _negative_strided(X, N, SHAPE: tl.constexpr, STRIDES: tl.constexpr, BLOCK: tl.constexpr):
    """Non-contiguous in-place negation via logical index -> storage offset."""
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
    x = tl.load(X + offset, mask=mask)
    if X.dtype.element_ty == tl.float32:
        y = (x.to(tl.uint32, bitcast=True) ^ 0x80000000).to(tl.float32, bitcast=True)
    else:
        y = (x.to(tl.uint16, bitcast=True) ^ 0x8000).to(X.dtype.element_ty, bitcast=True)
    tl.store(X + offset, y, mask=mask)


def _merge_dims(shape, strides):
    """Drop size-1 dimensions and merge adjacent dimensions whose strides chain.

    Read and write layouts are identical for an in-place operator, so a
    dimension pair can be merged exactly when ``strides[i] == strides[i + 1] *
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


def _launch_strided(A, n, shape, strides, block):
    """Launch the rank-generic path; recurse over leading axes when rank > 8."""
    if len(shape) > 8:
        step = n // shape[0]
        for k in range(shape[0]):
            sub = A[k]
            _launch_strided(sub, step, shape[1:], strides[1:], block)
        return
    if len(shape) == 0:
        shape, strides = [1], [0]
    grid = (triton.cdiv(n, block),)
    _negative_strided[grid](
        A, n, tuple(shape), tuple(strides), BLOCK=block, num_warps=_NUM_WARPS,
    )


def run(A):
    """In-place negation of ``A`` in strict Triton; returns ``A``."""
    if not isinstance(A, torch.Tensor):
        raise TypeError("negative_ candidate expects a torch.Tensor")
    if A.dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError(
            f"negative_ starter supports float16/bfloat16/float32, got {A.dtype}"
        )
    n = A.numel()
    if n == 0:
        return A
    if A.is_contiguous():
        grid = (triton.cdiv(n, _BLOCK),)
        _negative_flat[grid](A, n, BLOCK=_BLOCK, num_warps=_NUM_WARPS)
        return A
    shape, strides = _merge_dims(list(A.shape), list(A.stride()))
    _launch_strided(A, n, shape, strides, _STRIDED_BLOCK)
    return A
