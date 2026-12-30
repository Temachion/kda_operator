"""Strict-Triton ``nan_to_num_`` starter on Hygon BW1000 (DCU).

Round-0 candidate for the trusted ``nan_to_num_`` task.  The contract:

* ``run(A, nan=None, posinf=None, neginf=None) -> out`` is **in-place**: it
  replaces NaN / +inf / -inf in the logical elements of ``A`` and returns ``A``
  (a tensor aliasing the input, same data pointer); shape, dtype, device,
  strides and storage_offset are unchanged;
* default parameters per dtype: ``nan=None`` -> ``0.0``,
  ``posinf=None`` -> ``finfo(dtype).max``, ``neginf=None`` ->
  ``finfo(dtype).min``.  Explicit ``nan`` / ``posinf`` / ``neginf`` values are
  applied literally; an explicit ``neginf=-0.0`` keeps the negative-zero sign;
* semantics: NaN -> ``nan``; ``+inf`` -> ``posinf``; ``-inf`` -> ``neginf``;
  every other value (finite values and ``-0.0`` included) passes through
  **bit-exactly**;
* contiguous inputs (including contiguous slices with a storage_offset) use a
  flat one-dimensional masked kernel; non-contiguous views use a rank-generic
  strided kernel that maps each logical flat index to its storage offset from
  the logical shape/strides (``A.data_ptr()`` already contains the storage
  offset), so only logical elements are touched and the storage gaps between
  them are never written.  Size-1 dimensions are dropped and stride chains
  merged before the index math; tensors whose non-contiguous rank still
  exceeds 8 are handled by recursing over the leading dimension;
* empty tensors are a no-op that returns ``A``; 0-d scalars are one-element
  contiguous tensors; non-floating inputs are a no-op returning ``A`` (the
  native operator is a no-op for integer/bool tensors);
* every device computation runs inside the Triton kernels below (no torch
  device compute, no copies, no fallbacks, no Ascend/NPU paths); kernels are
  launched through the ordinary Triton metacall on the current stream, so a
  non-default caller stream is honoured automatically.

This starter is deliberately simple (fp32-staged compare/select, block 1024,
4 warps, no host caching or launcher tricks) and is not expected to beat the
pinned baselines; it exists to be a correct, strict-Triton round-0 starting
point.
"""
import torch
import triton
import triton.language as tl

_BLOCK = 1024
_NUM_WARPS = 4
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MAX_RANK = 8


@triton.jit
def _nan_to_num_flat(X, N, nan_v, pos_v, neg_v, BLOCK: tl.constexpr):
    """Contiguous in-place nan_to_num: flat logical offset is the storage offset."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.where(x != x, nan_v, x)
    y = tl.where(x == float("inf"), pos_v, y)
    y = tl.where(x == float("-inf"), neg_v, y)
    tl.store(X + offs, y.to(X.dtype.element_ty), mask=mask)


@triton.jit
def _nan_to_num_strided(
    X, N, nan_v, pos_v, neg_v,
    SHAPE: tl.constexpr, STRIDES: tl.constexpr, BLOCK: tl.constexpr,
):
    """Non-contiguous in-place nan_to_num via logical index -> storage offset."""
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
    x = tl.load(X + offset, mask=mask, other=0.0).to(tl.float32)
    y = tl.where(x != x, nan_v, x)
    y = tl.where(x == float("inf"), pos_v, y)
    y = tl.where(x == float("-inf"), neg_v, y)
    tl.store(X + offset, y.to(X.dtype.element_ty), mask=mask)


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


def _resolve_params(dtype, nan, posinf, neginf):
    """Resolve the dtype-dependent defaults of ``nan_to_num_`` on the host."""
    finfo = torch.finfo(dtype)
    nan_v = 0.0 if nan is None else float(nan)
    pos_v = finfo.max if posinf is None else float(posinf)
    neg_v = finfo.min if neginf is None else float(neginf)
    return nan_v, pos_v, neg_v


def run(A, nan=None, posinf=None, neginf=None):
    """In-place nan_to_num_ of ``A`` in strict Triton; returns ``A``."""
    if not isinstance(A, torch.Tensor):
        raise TypeError("nan_to_num_ candidate expects a torch.Tensor")
    dtype = A.dtype
    if dtype not in _SUPPORTED_DTYPES:
        if not A.is_floating_point():
            # nan_to_num_ is a no-op for non-floating tensors.
            return A
        raise NotImplementedError(
            f"nan_to_num_ starter supports float16/bfloat16/float32, got {dtype}"
        )
    n = A.numel()
    if n == 0:
        return A
    nan_v, pos_v, neg_v = _resolve_params(dtype, nan, posinf, neginf)
    if A.is_contiguous():
        grid = (triton.cdiv(n, _BLOCK),)
        _nan_to_num_flat[grid](
            A, n, nan_v, pos_v, neg_v, BLOCK=_BLOCK, num_warps=_NUM_WARPS,
        )
        return A
    if A.ndim > _MAX_RANK:
        # Rank-generic fallback: slice the leading dimension and recurse.
        for index in range(A.shape[0]):
            run(A[index], nan, posinf, neginf)
        return A
    shape, strides = _merge_dims(list(A.shape), list(A.stride()))
    grid = (triton.cdiv(n, _BLOCK),)
    _nan_to_num_strided[grid](
        A, n, nan_v, pos_v, neg_v,
        tuple(shape), tuple(strides),
        BLOCK=_BLOCK, num_warps=_NUM_WARPS,
    )
    return A
