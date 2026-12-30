"""Strict-Triton ``fix`` starter on Hygon BW1000 (DCU), round 0.

Round-0 candidate for the trusted ``fix`` task.  The frozen contract:

* ``run(self) -> out`` is **out-of-place** truncation toward zero
  (``torch.fix``): it returns a NEW tensor with the same shape, dtype and
  device as ``self``; ``self`` is not mutated and ``out`` does not alias
  ``self`` (or its storage);
* ``out`` is always a dense **contiguous** tensor (``torch.empty(self.shape,
  dtype=self.dtype, device=self.device)``), including when ``self`` is a
  strided view, a gappy slice, a transpose or a permuted tensor;
* dtype scope: float16 / bfloat16 / float32 (the delivered kernel scope);
* exact truncation toward zero for every non-NaN value: ``+0.0 -> +0.0``,
  ``-0.0 -> -0.0``, ``+inf -> +inf``, ``-inf -> -inf``, ``(0, 1) -> +0.0``,
  ``(-1, 0) -> -0.0``, finite ``|x| >= 1`` -> integer part with the original
  sign.  NaN positions stay NaN (NaN payload/sign bits are not part of the
  frozen contract; the evaluator records whether they match native
  ``torch.fix``);
* contiguous inputs (including contiguous slices with a storage_offset) use a
  flat one-dimensional masked kernel; non-contiguous views use a rank-generic
  strided kernel that maps each logical flat index to its input storage offset
  from the logical shape/strides (``self.data_ptr()`` already contains the
  storage offset), so only logical elements are read and the storage gaps
  between them are never touched.  Because the output is contiguous, its
  storage offset for a logical flat index is simply that index;
* empty tensors return a new empty contiguous tensor of the same
  shape/dtype/device; 0-d scalars are one-element contiguous tensors;
* every device computation runs inside the Triton kernels below (no torch
  device compute, no copies, no fallbacks, no Ascend/NPU paths); kernels are
  launched through the ordinary Triton metacall on the current stream, so a
  non-default caller stream is honoured automatically.

This starter is deliberately simple (BLOCK 1024, 4 warps, magnitude-floor
truncation, no host caching or launcher tricks) and is not expected to beat
the pinned baselines; it exists to be a correct, strict-Triton round-0
starting point for the optimization campaign.
"""
import torch
import triton
import triton.language as tl

_BLOCK = 1024
_NUM_WARPS = 4
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def _trunc(x):
    """Truncate toward zero, preserving NaN/Inf and the sign bit of zero.

    ``|x|`` is floored in fp32 and the original sign bit is restored, which is
    exact for every finite value (including values in ``(-1, 0)`` -> ``-0.0``
    and ``(0, 1)`` -> ``+0.0``) and leaves ``+-inf`` / NaN untouched.
    """
    u = x.to(tl.float32).to(tl.uint32, bitcast=True)
    mag = (u & 0x7FFFFFFF).to(tl.float32, bitcast=True)
    return (tl.floor(mag).to(tl.uint32, bitcast=True) | (u & 0x80000000)).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _fix_flat(X, Y, N, BLOCK: tl.constexpr):
    """Contiguous out-of-place fix: flat logical offset is the storage offset."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = _trunc(x)
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _fix_strided(X, Y, N, SHAPE: tl.constexpr, STRIDES: tl.constexpr, BLOCK: tl.constexpr):
    """Non-contiguous out-of-place fix via logical index -> input storage offset.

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
    y = _trunc(x)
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


def run(self):
    """Out-of-place truncation toward zero of ``self`` in strict Triton."""
    if not isinstance(self, torch.Tensor):
        raise TypeError("fix candidate expects a torch.Tensor")
    if self.dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError(
            f"fix starter supports float16/bfloat16/float32, got {self.dtype}"
        )
    n = self.numel()
    out = torch.empty(self.shape, dtype=self.dtype, device=self.device)
    if n == 0:
        return out
    if self.is_contiguous():
        grid = (triton.cdiv(n, _BLOCK),)
        _fix_flat[grid](self, out, n, BLOCK=_BLOCK, num_warps=_NUM_WARPS)
        return out
    shape, strides = _merge_dims(list(self.shape), list(self.stride()))
    if len(shape) == 0:
        shape, strides = [1], [0]
    grid = (triton.cdiv(n, _BLOCK),)
    _fix_strided[grid](
        self,
        out,
        n,
        tuple(shape),
        tuple(strides),
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
    )
    return out
