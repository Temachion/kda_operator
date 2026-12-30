"""Strict-Triton ``subtract_`` starter on Hygon BW1000 (DCU).

Round-0 candidate for the trusted ``subtract_`` task.  The contract:

* ``run(A, B, *, alpha=1) -> out`` is **in-place**: it computes
  ``A <- A - alpha * B`` for every logical element of ``A`` and returns ``A``
  (a tensor aliasing the input, same data pointer); shape, dtype, device,
  strides and storage_offset are unchanged.  ``B`` is read-only and must not be
  modified.  ``alpha`` may be passed positionally or by keyword (default 1).
* the arithmetic is performed in fp32 (exactly like the ATen native kernel,
  which upcasts fp16/bf16 operands to float, computes ``a - alpha * b`` and
  stores back in the input dtype); ``alpha`` is a python float.
* contiguous inputs (including contiguous slices with a storage_offset) use a
  flat one-dimensional masked kernel; non-contiguous inputs use a rank-generic
  strided kernel that maps each logical flat index to its storage offset from
  the logical shape/strides.  The in-place layout of ``A`` and ``B`` may differ
  (``B`` can be contiguous while ``A`` is strided, or vice versa), so each
  operand carries its own shape/stride descriptor; the merged layout descriptor
  collapses adjacent dimensions where both operands are dense, otherwise a
  generic index decomposition is used.
* broadcast ``B`` (``B.shape != A.shape``, e.g. scalar) is supported through the
  same generic index decomposition: the logical index is decomposed by the
  broadcast shape and each axis contributes only when its size > 1.
* empty tensors are a no-op that returns ``A``; 0-d scalars are one-element
  tensors.
* every device computation runs inside the Triton kernels below (no torch
  device compute, no copies, no fallbacks); kernels are launched through the
  ordinary Triton metacall on the current stream, so a non-default caller
  stream is honoured automatically.

This starter is deliberately simple (block 1024, 4 warps) and is not expected
to beat the pinned baselines; it exists to be a correct, strict-Triton round-0
starting point.
"""
import torch
import triton
import triton.language as tl

_BLOCK = 1024
_NUM_WARPS = 4
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def _subtract_flat(A, B, N, ALPHA, BLOCK: tl.constexpr):
    """Contiguous in-place subtraction: flat logical offset is the storage offset."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(A + offs, mask=mask).to(tl.float32)
    b = tl.load(B + offs, mask=mask).to(tl.float32)
    out = a - b * ALPHA
    tl.store(A + offs, out.to(A.dtype.element_ty), mask=mask)


@triton.jit
def _subtract_strided(
    A, B, N, ALPHA,
    A_SHAPE: tl.constexpr, A_STRIDES: tl.constexpr,
    B_SHAPE: tl.constexpr, B_STRIDES: tl.constexpr,
    RANK: tl.constexpr, BLOCK: tl.constexpr,
):
    """Generic strided in-place subtraction with broadcast ``B``."""
    pid = tl.program_id(0)
    index = pid * BLOCK + tl.arange(0, BLOCK)
    mask = index < N
    rem = index.to(tl.int64)
    a_off = tl.zeros((BLOCK,), tl.int64)
    b_off = tl.zeros((BLOCK,), tl.int64)
    # Row-major logical flat index: axis 0 is the slowest (outermost) dimension,
    # so decompose from the last axis backwards with modulo on each size.
    for axis in tl.static_range(RANK - 1, -1, -1):
        a_size = A_SHAPE[axis]
        coord = rem % a_size
        rem = rem // a_size
        a_off += coord * A_STRIDES[axis]
        b_size = B_SHAPE[axis]
        b_coord = tl.where(b_size > 1, coord, 0)
        b_off += b_coord * B_STRIDES[axis]
    a = tl.load(A + a_off, mask=mask).to(tl.float32)
    b = tl.load(B + b_off, mask=mask).to(tl.float32)
    out = a - b * ALPHA
    tl.store(A + a_off, out.to(A.dtype.element_ty), mask=mask)


def _merge_dims(shape, strides):
    """Drop size-1 dimensions and merge adjacent dimensions whose strides chain."""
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


def run(A, B, alpha=1):
    """In-place ``A -= alpha * B`` in strict Triton; returns ``A``."""
    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        raise TypeError("subtract_ candidate expects torch.Tensor operands")
    if A.dtype not in _SUPPORTED_DTYPES or B.dtype != A.dtype:
        raise NotImplementedError(
            f"subtract_ starter supports matching float16/bfloat16/float32, got {A.dtype}/{B.dtype}"
        )
    n = A.numel()
    if n == 0:
        return A
    alpha = float(alpha)
    if A.is_contiguous() and B.is_contiguous() and B.shape == A.shape:
        grid = (triton.cdiv(n, _BLOCK),)
        _subtract_flat[grid](A, B, n, alpha, BLOCK=_BLOCK, num_warps=_NUM_WARPS)
        return A
    if B.shape == A.shape:
        a_shape, a_strides = _merge_dims(list(A.shape), list(A.stride()))
        b_shape, b_strides = _merge_dims(list(B.shape), list(B.stride()))
        # merged descriptors can reach different ranks when one operand is
        # dense and the other strided; never pad a merged axis with size 1
        # (that changes the row-major index split).  Only use the merged
        # descriptors when both have the same rank and matching sizes;
        # otherwise fall back to the full-rank unmerged descriptors.
        if len(a_shape) != len(b_shape) or a_shape != b_shape:
            a_shape = list(A.shape)
            a_strides = list(A.stride())
            b_shape = list(B.shape)
            b_strides = list(B.stride())
    else:
        # broadcast operand: keep the full rank; pad B to rank len(A) with size-1 axes
        a_shape = list(A.shape)
        a_strides = list(A.stride())
        b_shape = list(B.shape)
        b_strides = list(B.stride())
        while len(b_shape) < len(a_shape):
            b_shape.insert(0, 1)
            b_strides.insert(0, 0)
    grid = (triton.cdiv(n, _BLOCK),)
    _subtract_strided[grid](
        A, B, n, alpha,
        tuple(a_shape), tuple(a_strides), tuple(b_shape), tuple(b_strides),
        RANK=len(a_shape), BLOCK=_BLOCK, num_warps=_NUM_WARPS,
    )
    return A
