"""Strict-Triton ``hardshrink_backward`` starter on Hygon BW1000 (DCU).

Round-0 candidate for the trusted ``hardshrink_backward`` task.  The contract:

* ``run(grad_out, self_t, lambd=0.5) -> out`` is **out-of-place**: it allocates
  a new dense contiguous tensor with ``grad_out.shape`` and dtype and returns
  it; neither input is mutated and the output aliases neither input;
* semantics: ``out = grad_out`` where ``|self_t| > lambd`` (strict), and
  ``0.0`` where ``|self_t| <= lambd``; NaN / +inf / -inf in ``self_t`` pass the
  gradient through (the comparison is false for them, like ATen);
* contiguous inputs use a flat 1-D masked Triton kernel with fp32-staged
  compare/select; non-contiguous views use a rank-generic strided kernel that
  maps each logical flat index to its storage offset from the logical
  shape/strides.  ``grad_out`` and ``self_t`` may have different layouts;
  the output is always contiguous (matching ATen);
* empty tensors return an empty tensor with the same shape; 0-d scalars are
  one-element contiguous tensors; non-floating dtypes are rejected
  (``NotImplementedError``) — the frozen contract scope is float16 / bfloat16 /
  float32;
* every device computation runs inside the Triton kernels below (no torch
  device compute, no copies, no fallbacks, no Ascend/NPU paths); kernels are
  launched through the ordinary Triton metacall on the current stream.

This starter is deliberately simple (element-lane fp32 staged compare/select,
block 1024, 4 warps, no host caching or launcher tricks) and is not expected to
beat the pinned baselines; it exists to be a correct, strict-Triton round-0
starting point.
"""
import torch
import triton
import triton.language as tl

_BLOCK = 1024
_NUM_WARPS = 4
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MAX_RANK = 8


@triton.jit
def _hsb_flat(GO, X, OUT, N, lambd, BLOCK: tl.constexpr):
    """Contiguous out-of-place hardshrink_backward: flat logical offset."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    go = tl.load(GO + offs, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    # ATen kernel semantics: 0 where isfinite(x) and |x| <= lambd, else grad_out.
    # ``tl.where(keep, go, 0)`` would wrongly zero NaN (select, not multiply);
    # ``x == x`` detects finite values (false for NaN) and passes NaN/inf grads.
    drop = (x == x) & (tl.abs(x) <= lambd)
    y = tl.where(drop, 0.0, go)
    tl.store(OUT + offs, y.to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _hsb_strided(
    GO, X, OUT, N, lambd,
    GSHAPE: tl.constexpr, GSTRIDES: tl.constexpr,
    XSHAPE: tl.constexpr, XSTRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Non-contiguous out-of-place hardshrink_backward via logical index -> storage offset."""
    pid = tl.program_id(0)
    index = pid * BLOCK + tl.arange(0, BLOCK)
    mask = index < N
    go_off = tl.zeros((BLOCK,), tl.int64)
    x_off = tl.zeros((BLOCK,), tl.int64)
    rem = index.to(tl.int64)
    for axis in tl.static_range(len(GSHAPE) - 1, -1, -1):
        coord = rem % GSHAPE[axis]
        rem = rem // GSHAPE[axis]
        go_off += coord * GSTRIDES[axis]
    rem = index.to(tl.int64)
    for axis in tl.static_range(len(XSHAPE) - 1, -1, -1):
        coord = rem % XSHAPE[axis]
        rem = rem // XSHAPE[axis]
        x_off += coord * XSTRIDES[axis]
    go = tl.load(GO + go_off, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X + x_off, mask=mask, other=0.0).to(tl.float32)
    drop = (x == x) & (tl.abs(x) <= lambd)
    y = tl.where(drop, 0.0, go)
    tl.store(OUT + index, y.to(OUT.dtype.element_ty), mask=mask)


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


def _check_tensor(name, t):
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"hardshrink_backward candidate expects torch.Tensor, got {type(t).__name__} for {name}")
    if t.dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError(
            f"hardshrink_backward candidate supports float16/bfloat16/float32, got {t.dtype}"
        )


def run(grad_out, self_t, lambd=0.5):
    """Out-of-place hardshrink_backward in strict Triton; returns a new tensor."""
    _check_tensor("grad_out", grad_out)
    _check_tensor("self_t", self_t)
    if self_t.shape != grad_out.shape:
        raise ValueError(
            f"Shape mismatch: grad_out.shape={tuple(grad_out.shape)}, self.shape={tuple(self_t.shape)}"
        )
    if self_t.dtype != grad_out.dtype:
        raise TypeError(
            f"Dtype mismatch: grad_out.dtype={grad_out.dtype}, self.dtype={self_t.dtype}"
        )
    if grad_out.device != self_t.device:
        raise ValueError(
            f"Device mismatch: grad_out.device={grad_out.device}, self.device={self_t.device}"
        )
    out = torch.empty(tuple(grad_out.shape), dtype=grad_out.dtype, device=grad_out.device)
    n = out.numel()
    if n == 0:
        return out
    if grad_out.ndim > _MAX_RANK or self_t.ndim > _MAX_RANK:
        raise NotImplementedError(
            f"hardshrink_backward starter supports tensors of rank <= {_MAX_RANK}"
        )
    lam = float(lambd)
    if grad_out.is_contiguous() and self_t.is_contiguous():
        grid = (triton.cdiv(n, _BLOCK),)
        _hsb_flat[grid](grad_out, self_t, out, n, lam, BLOCK=_BLOCK, num_warps=_NUM_WARPS)
        return out
    g_shape, g_strides = _merge_dims(list(grad_out.shape), list(grad_out.stride()))
    x_shape, x_strides = _merge_dims(list(self_t.shape), list(self_t.stride()))
    if not g_shape:
        g_shape, g_strides = [n], [1]
    if not x_shape:
        x_shape, x_strides = [n], [1]
    grid = (triton.cdiv(n, _BLOCK),)
    _hsb_strided[grid](
        grad_out, self_t, out, n, lam,
        tuple(g_shape), tuple(g_strides),
        tuple(x_shape), tuple(x_strides),
        BLOCK=_BLOCK, num_warps=_NUM_WARPS,
    )
    return out
