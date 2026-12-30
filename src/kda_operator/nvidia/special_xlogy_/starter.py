"""Strict-Triton ``special_xlogy_`` starter on RTX 5090 (round 0).

Round-0 candidate for the trusted ``special_xlogy_`` task.  The frozen
contract:

* ``run(A, B) -> out`` is **in-place**: it mutates the logical elements of
  ``A`` to ``special_xlogy(A, B)`` and returns an alias of ``A``; shape,
  dtype, device, strides, storage_offset and data pointer of ``A`` are
  unchanged, and ``B`` is read-only (never mutated);
* special-value precedence (PyTorch ``xlogy``): ``y`` NaN -> NaN (even when
  ``x == 0``); else ``x == 0`` -> ``+0.0`` (even when ``y`` is 0, +/-inf or
  negative); else ``x * log(y)``.  Consequences: ``(0, nan) -> nan``,
  ``(0, 0) -> 0``, ``(0, +-inf) -> 0``, ``(2, 0) -> -inf``,
  ``(-2, 0) -> +inf``, ``(2, -1) -> nan``, ``(inf, 5) -> inf``,
  ``(-inf, 5) -> -inf``, ``(1, 5) -> log(5)``, ``(0.5, 0) -> -inf``;
* the result matches the target PyTorch ``A.xlogy_(B)`` within the frozen
  per-case tolerance (fp16/bf16 atol=rtol=0.015, fp32 atol=rtol=0.0001,
  ``equal_nan=True``);
* ``A`` is the output shape; ``B`` may broadcast to ``A``'s shape (scalar,
  per-row, middle-axis, ...), and either operand may be a non-contiguous /
  strided view.  Contiguous same-shape inputs (including contiguous slices
  with a storage_offset) use a flat one-dimensional masked kernel; the general
  path maps each logical flat index of the broadcast task space to independent
  storage offsets for ``A`` and ``B`` from their logical shape/strides (with
  ``B``'s broadcast strides = 0), using int64 offset arithmetic so only logical
  elements are touched and storage gaps are never written; dimensions are
  merged where possible; rank > 8 recurses over leading axes;
* empty tensors are a no-op returning ``A``; 0-d scalars are one-element
  contiguous tensors and are handled by the flat/general paths;
* every device computation runs inside the Triton kernels below (no torch
  device compute, no copies, no fallbacks, no Ascend/NPU paths); kernels are
  launched through the ordinary Triton metacall on the current stream, so a
  non-default caller stream is honoured automatically.

This starter is deliberately simple (block 1024, 4 warps, fp32-staged
``tl.log`` with the precedence select, no host caching or launcher tricks) and
is not expected to beat the pinned baselines; it exists to be a correct,
strict-Triton round-0 starting point for the two-stage campaign.
"""
import torch
import triton
import triton.language as tl

_BLOCK = 1024
_NUM_WARPS = 4
_STRIDED_BLOCK = 256
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def _xlogy_value(a, b):
    """fp32 special xlogy: y NaN -> NaN; x == 0 -> +0.0; else x * log(y)."""
    x = a.to(tl.float32)
    y = b.to(tl.float32)
    product = x * tl.log(y)
    return tl.where(y != y, float("nan"), tl.where(x == 0.0, 0.0, product))


@triton.jit
def _xlogy_flat(A, B, N, BLOCK: tl.constexpr):
    """Contiguous same-shape in-place ``A = special_xlogy(A, B)``."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(A + offs, mask=mask, other=0)
    b = tl.load(B + offs, mask=mask, other=1)
    out = _xlogy_value(a, b)
    tl.store(A + offs, out.to(A.dtype.element_ty), mask=mask)


@triton.jit
def _xlogy_strided(
    A,
    B,
    N,
    A_SHAPE: tl.constexpr,
    A_STRIDES: tl.constexpr,
    B_STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """General broadcast + strided in-place xlogy via logical->storage offset."""
    pid = tl.program_id(0)
    index = pid * BLOCK + tl.arange(0, BLOCK)
    mask = index < N
    # int64 arithmetic keeps large shapes/strides from overflowing int32.
    remainder = index.to(tl.int64)
    a_offset = tl.zeros((BLOCK,), tl.int64)
    b_offset = tl.zeros((BLOCK,), tl.int64)
    for axis in tl.static_range(len(A_SHAPE) - 1, -1, -1):
        coord = remainder % A_SHAPE[axis]
        remainder = remainder // A_SHAPE[axis]
        a_offset += coord * A_STRIDES[axis]
        b_offset += coord * B_STRIDES[axis]
    a = tl.load(A + a_offset, mask=mask, other=0)
    b = tl.load(B + b_offset, mask=mask, other=1)
    out = _xlogy_value(a, b)
    tl.store(A + a_offset, out.to(A.dtype.element_ty), mask=mask)


def _merge_dims(shape, a_strides, b_strides):
    """Drop size-1 dims and merge adjacent dims whose strides chain for both operands.

    A pair ``(i, i+1)`` can be merged exactly when both ``A`` and the broadcast
    ``B`` satisfy ``stride[i] == stride[i+1] * shape[i+1]`` (so the merged
    linear index maps identically for both).  This usually collapses strided
    views and broadcasts to rank 1 or 2.
    """
    kept = []
    for size, a_s, b_s in zip(shape, a_strides, b_strides):
        if size != 1:
            kept.append((size, a_s, b_s))
    shape = [item[0] for item in kept]
    a_strides = [item[1] for item in kept]
    b_strides = [item[2] for item in kept]
    i = len(shape) - 2
    while i >= 0:
        chain_a = a_strides[i] == a_strides[i + 1] * shape[i + 1]
        chain_b = b_strides[i] == b_strides[i + 1] * shape[i + 1]
        if chain_a and chain_b:
            shape[i] = shape[i] * shape[i + 1]
            a_strides[i] = a_strides[i + 1]
            b_strides[i] = b_strides[i + 1]
            del shape[i + 1]
            del a_strides[i + 1]
            del b_strides[i + 1]
        i -= 1
    return shape, a_strides, b_strides


def _broadcast_task(A, B):
    """Return (task_shape, a_broadcast_strides, b_broadcast_strides).

    ``A`` is the output/task shape (in-place: the broadcast result equals
    ``A``'s shape).  ``B``'s strides are right-aligned onto the task axes;
    broadcast axes (``B`` size 1 over a task size > 1) get stride 0.  Like
    PyTorch in-place broadcasting, ``B`` may not have more dimensions than
    ``A`` and every ``B`` dimension must equal the task dimension or be 1.
    """
    task_shape = list(A.shape)
    ndim = len(task_shape)
    b_shape = list(B.shape)
    if len(b_shape) > ndim:
        raise ValueError(
            f"special_xlogy_ in-place: B shape {tuple(B.shape)} has more dims "
            f"than A shape {tuple(A.shape)}"
        )
    a_bs = list(A.stride())
    b_bs = [0] * ndim
    b_stride = list(B.stride())
    offset = ndim - len(b_shape)
    for i in range(len(b_shape)):
        dim = offset + i
        if b_shape[i] == 1:
            b_bs[dim] = 0
        elif b_shape[i] == task_shape[dim]:
            b_bs[dim] = b_stride[i]
        else:
            raise ValueError(
                f"special_xlogy_ in-place: B shape {tuple(B.shape)} is not "
                f"broadcastable to A shape {tuple(A.shape)}"
            )
    return task_shape, a_bs, b_bs


def _storage_offset_view(t, offset):
    """Zero-copy 1-D view of ``t``'s storage starting at element ``offset``."""
    return torch.as_strided(
        t,
        (t.untyped_storage().nbytes() // t.element_size() - offset,),
        (1,),
        storage_offset=offset,
    )


def _launch_strided(A, B, n, shape, a_strides, b_strides, block, a_base=0, b_base=0):
    """Launch the rank-generic path; recurse over leading axes when rank > 8."""
    if len(shape) > 8:
        step = n // shape[0]
        for k in range(shape[0]):
            _launch_strided(
                A,
                B,
                step,
                shape[1:],
                a_strides[1:],
                b_strides[1:],
                block,
                a_base + k * a_strides[0],
                b_base + k * b_strides[0],
            )
        return
    if len(shape) == 0:
        shape, a_strides, b_strides = [1], [0], [0]
    A_arg = A if a_base == 0 else _storage_offset_view(A, A.storage_offset() + a_base)
    B_arg = B if b_base == 0 else _storage_offset_view(B, B.storage_offset() + b_base)
    grid = (triton.cdiv(n, block),)
    _xlogy_strided[grid](
        A_arg,
        B_arg,
        n,
        tuple(shape),
        tuple(a_strides),
        tuple(b_strides),
        BLOCK=block,
        num_warps=_NUM_WARPS,
    )


def run(A, B):
    """In-place ``A = special_xlogy(A, B)`` in strict Triton; returns ``A``.

    ``B`` is read-only and may broadcast to ``A``'s shape.  Empty ``A`` is a
    no-op returning ``A``.
    """
    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        raise TypeError("special_xlogy_ candidate expects torch.Tensor A and B")
    if A.dtype not in _SUPPORTED_DTYPES or B.dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError(
            "special_xlogy_ starter supports float16/bfloat16/float32, got "
            f"{A.dtype}, {B.dtype}"
        )
    if A.dtype != B.dtype:
        raise NotImplementedError(
            f"special_xlogy_ starter expects matching dtypes, got {A.dtype}, {B.dtype}"
        )
    n = A.numel()
    if n == 0:
        return A
    if A.is_contiguous() and B.is_contiguous() and tuple(A.shape) == tuple(B.shape):
        grid = (triton.cdiv(n, _BLOCK),)
        _xlogy_flat[grid](A, B, n, BLOCK=_BLOCK, num_warps=_NUM_WARPS)
        return A
    task_shape, a_bs, b_bs = _broadcast_task(A, B)
    shape, a_strides, b_strides = _merge_dims(task_shape, a_bs, b_bs)
    _launch_strided(A, B, n, shape, a_strides, b_strides, _STRIDED_BLOCK)
    return A
