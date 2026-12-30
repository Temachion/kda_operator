"""Strict-Triton ``special_xlogy_`` starter on Hygon BW1000 (DCU).

Round-0 candidate for the trusted ``special_xlogy_`` task.  The contract:

* ``run(A, B) -> out`` is **in-place**: it computes
  ``A <- xlogy(A, B)`` for every logical element of ``A`` and returns ``A`` (a
  tensor aliasing the input, same data pointer); shape, dtype, device, strides
  and storage_offset are unchanged.  ``B`` is read-only and must not be
  modified.
* Semantics (PyTorch ``xlogy``): if ``B`` is NaN the result is NaN (even if
  ``A == 0``); else if ``A == 0`` (including ``-0.0``) the result is ``+0.0``
  (even if ``B`` is 0, inf or negative); otherwise ``A * log(B)`` computed in
  fp32 (opmath) and cast back to the input dtype.
* contiguous inputs (including contiguous slices with a storage_offset) use a
  flat one-dimensional masked kernel; non-contiguous inputs use a rank-generic
  strided kernel that maps each logical flat index to its storage offset from
  the logical shape/strides.  ``A`` and ``B`` may have independent layouts, and
  ``B`` may be broadcast to ``A``'s shape (e.g. a scalar or ``(1, C, 1)`` view).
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
def _xlogy_value(a, b):
    """fp32 opmath xlogy with the PyTorch special-case precedence."""
    x = a.to(tl.float32)
    y = b.to(tl.float32)
    y_is_nan = y != y
    x_is_zero = x == 0.0
    prod = x * tl.log(y)
    return tl.where(y_is_nan, float("nan"), tl.where(x_is_zero, 0.0, prod))


@triton.jit
def _xlogy_flat(A, B, N, BLOCK: tl.constexpr):
    """Contiguous in-place xlogy: flat logical offset is the storage offset."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(A + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=1.0)
    out = _xlogy_value(a, b)
    tl.store(A + offs, out.to(A.dtype.element_ty), mask=mask)


@triton.jit
def _xlogy_strided(
    A, B, N,
    A_SHAPE: tl.constexpr, A_STRIDES: tl.constexpr,
    B_SHAPE: tl.constexpr, B_STRIDES: tl.constexpr,
    RANK: tl.constexpr, BLOCK: tl.constexpr,
):
    """Generic strided in-place xlogy with broadcast ``B``."""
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
    a = tl.load(A + a_off, mask=mask, other=0.0)
    b = tl.load(B + b_off, mask=mask, other=1.0)
    out = _xlogy_value(a, b)
    tl.store(A + a_off, out.to(A.dtype.element_ty), mask=mask)


def run(A, B):
    """In-place ``A <- xlogy(A, B)`` in strict Triton; returns ``A``."""
    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        raise TypeError("special_xlogy_ candidate expects torch.Tensor operands")
    if A.dtype not in _SUPPORTED_DTYPES or B.dtype != A.dtype:
        raise NotImplementedError(
            "special_xlogy_ starter supports matching float16/bfloat16/float32, "
            f"got {A.dtype}/{B.dtype}"
        )
    if tuple(torch.broadcast_shapes(A.shape, B.shape)) != tuple(A.shape):
        raise ValueError("B is not broadcastable to the in-place destination shape of A")
    n = A.numel()
    if n == 0:
        return A
    if A.is_contiguous() and B.is_contiguous() and B.shape == A.shape:
        grid = (triton.cdiv(n, _BLOCK),)
        _xlogy_flat[grid](A, B, n, BLOCK=_BLOCK, num_warps=_NUM_WARPS)
        return A
    a_shape = list(A.shape)
    a_strides = list(A.stride())
    b_shape = list(B.shape)
    b_strides = list(B.stride())
    while len(b_shape) < len(a_shape):
        b_shape.insert(0, 1)
        b_strides.insert(0, 0)
    grid = (triton.cdiv(n, _BLOCK),)
    _xlogy_strided[grid](
        A, B, n,
        tuple(a_shape), tuple(a_strides), tuple(b_shape), tuple(b_strides),
        RANK=len(a_shape), BLOCK=_BLOCK, num_warps=_NUM_WARPS,
    )
    return A
