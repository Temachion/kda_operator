"""Strict-Triton out-of-place ``hardswish`` candidate on RTX 5090 (stage 2, r3).

Contract: ``run(x) -> out`` returns a newly allocated dense tensor with the
same shape/dtype/device as ``x``; ``x`` is not mutated and ``out`` does not
alias ``x``.  Values are ``x * clamp(x + 3, 0, 6) / 6`` computed in fp32 and
rounded to the input dtype for float16 / bfloat16 / float32, matching
``F.hardswish`` within the frozen tolerance.

Stage-2 paired profiling localized the full-call gap to host/dispatch.  r2
removed the ordinary Triton metacall gap by raw-launching cached immutable
compiled-launcher slots (small/medium 12.8-13.0us -> 6.38-6.57us full call;
fp16/bf16 4096^2 13.5us -> 12.9us).  r3 tightens the remaining ~0.13-0.24us
small/medium host gap:
* Triton's C launcher validates each nonzero pointer argument with
  ``cuPointerGetAttribute``.  The aligned no-mask fast path therefore passes
  the current input/output addresses as int64 scalar arguments to
  dtype-specialized kernels and casts them to typed pointers inside the kernel
  with ``tl.multiple_of(..., 16)`` hints that preserve 128-bit vectorized
  loads/stores.  This is valid only when both pointers are 16-byte aligned,
  which is re-checked on every call.
* The hot path uses one packed ``(dtype, n, dev)`` key, validates supported
  dtypes only on the cold path, reads the current raw CUDA stream directly and
  allocates a fresh ``torch.empty_like`` output on every call.
* Masked tails, unaligned contiguous slices and non-contiguous views keep the
  tensor-pointer Triton kernels (ordinary metacall), which are also the
  correctness fallback.

No tensor, result or stream handle is cached.  ``_PLANS`` stores only immutable
compiled-launch plans for the aligned address kernel, keyed by (dtype, n, dev).
"""
import torch
import triton
import triton.language as tl

try:  # same value as torch.cuda.current_stream().cuda_stream, much cheaper
    from torch._C import _cuda_getCurrentRawStream as _raw_stream
except Exception:  # pragma: no cover
    _raw_stream = None

if _raw_stream is not None:
    _stream = _raw_stream
else:  # pragma: no cover
    _stream = lambda device: triton.runtime.driver.active.get_current_stream(device)

_empty_like = torch.empty_like
_BLOCK = 1024
_NUM_WARPS = 4
_STRIDED_BLOCK = 256
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# Immutable compiled-launch plans for the aligned address kernel; never tensors.
_PLANS = {}
# Flattened hot plan:
# (dtype, n, dev, launch, function, coop, pdl, packed, annotations, signature, grid)
_HOT = [None]


@triton.jit
def _hardswish_addr_f16(x_addr, y_addr):
    """Aligned contiguous fp16 fast path via int64 addresses."""
    pid = tl.program_id(0)
    offs = pid * 1024 + tl.arange(0, 1024)
    xp = tl.multiple_of(tl.cast(x_addr, tl.pointer_type(tl.float16)), 16)
    yp = tl.multiple_of(tl.cast(y_addr, tl.pointer_type(tl.float16)), 16)
    x = tl.load(xp + offs).to(tl.float32)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    y = x * inner * (1.0 / 6.0)
    tl.store(yp + offs, y.to(tl.float16))


@triton.jit
def _hardswish_addr_bf16(x_addr, y_addr):
    """Aligned contiguous bf16 fast path via int64 addresses."""
    pid = tl.program_id(0)
    offs = pid * 1024 + tl.arange(0, 1024)
    xp = tl.multiple_of(tl.cast(x_addr, tl.pointer_type(tl.bfloat16)), 16)
    yp = tl.multiple_of(tl.cast(y_addr, tl.pointer_type(tl.bfloat16)), 16)
    x = tl.load(xp + offs).to(tl.float32)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    y = x * inner * (1.0 / 6.0)
    tl.store(yp + offs, y.to(tl.bfloat16))


@triton.jit
def _hardswish_addr_f32(x_addr, y_addr):
    """Aligned contiguous fp32 fast path via int64 addresses."""
    pid = tl.program_id(0)
    offs = pid * 1024 + tl.arange(0, 1024)
    xp = tl.multiple_of(tl.cast(x_addr, tl.pointer_type(tl.float32)), 16)
    yp = tl.multiple_of(tl.cast(y_addr, tl.pointer_type(tl.float32)), 16)
    x = tl.load(xp + offs).to(tl.float32)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    y = x * inner * (1.0 / 6.0)
    tl.store(yp + offs, y.to(tl.float32))


_ADDR_KERNELS = {
    torch.float16: _hardswish_addr_f16,
    torch.bfloat16: _hardswish_addr_bf16,
    torch.float32: _hardswish_addr_f32,
}


@triton.jit
def _hardswish_nomask(X, Y, BLOCK: tl.constexpr):
    """Tensor-pointer aligned contiguous path (fallback for direct launch)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offs).to(tl.float32)
    inner = tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0)
    y = x * inner * (1.0 / 6.0)
    tl.store(Y + offs, y.to(Y.dtype.element_ty))


@triton.jit
def _hardswish_flat(X, Y, N, BLOCK: tl.constexpr):
    """Masked contiguous path for tails, small shapes and unaligned slices."""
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


def _plan_slots(compiled):
    """Argument-independent launcher state of an immutable compiled artifact."""
    launcher = compiled.run
    for name in (
        "compile_only",
        "is_compile_only",
        "enable_msprof_register_tensor",
        "enable_tensor_register",
    ):
        if getattr(launcher, name, None):
            return None
    if getattr(launcher, "instrumentation_mode", ""):
        return None
    if getattr(launcher, "global_scratch_size", 0) or getattr(
        launcher, "profile_scratch_size", 0
    ):
        return None
    launch = getattr(launcher, "launch", None)
    function = getattr(compiled, "function", None)
    packed = getattr(compiled, "packed_metadata", None)
    if launch is None or function is None or packed is None:
        return None
    return (
        launch,
        function,
        launcher.launch_cooperative_grid,
        launcher.launch_pdl,
        packed,
        launcher.arg_annotations,
        launcher.kernel_signature,
    )


def _build_addr_plan(dtype, xp, yp, n, dev):
    """Resolve/create and cache the aligned address-kernel plan."""
    grid = n // _BLOCK
    key = (dtype, n, dev)
    cached = _PLANS.get(key)
    if cached is None:
        try:
            compiled = _ADDR_KERNELS[dtype].warmup(
                xp, yp, grid=(grid,), num_warps=_NUM_WARPS,
            )
            slots = _plan_slots(compiled)
        except Exception:
            return None, grid
        if slots is None:
            return None, grid
        cached = (slots, grid)
        _PLANS[key] = cached
    return cached


def _cold_addr(x, out, dtype, n, xp, yp):
    """Cold path for aligned contiguous n % 1024 == 0 inputs."""
    if dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError(
            f"hardswish candidate supports float16/bfloat16/float32, got {dtype}"
        )
    dev = x.get_device()
    slots, grid = _build_addr_plan(dtype, xp, yp, n, dev)
    if slots is None:
        _hardswish_nomask[(grid,)](x, out, BLOCK=_BLOCK, num_warps=_NUM_WARPS)
        return out
    _HOT[0] = (dtype, n, dev) + slots + (grid,)
    launch, function, coop, pdl, packed, annotations, signature = slots
    launch(
        grid,
        1,
        1,
        _stream(dev),
        function,
        coop,
        pdl,
        packed,
        None,
        None,
        None,
        None,
        None,
        annotations,
        signature,
        (xp, yp),
    )
    return out


def _fallback_contig(x, out, dtype, n):
    """Masked tensor-pointer kernel for tails, tiny and unaligned inputs."""
    if dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError(
            f"hardswish candidate supports float16/bfloat16/float32, got {dtype}"
        )
    grid = (triton.cdiv(n, _BLOCK),)
    _hardswish_flat[grid](x, out, n, BLOCK=_BLOCK, num_warps=_NUM_WARPS)
    return out


def _fallback_strided(x, out, dtype, n):
    """Ordinary Triton path for non-contiguous views."""
    if dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError(
            f"hardswish candidate supports float16/bfloat16/float32, got {dtype}"
        )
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


def run(
    x,
    _Tensor=torch.Tensor,
    _empty_like=_empty_like,
    _stream=_stream,
    _hot=_HOT,
    _supported=_SUPPORTED_DTYPES,
):
    """Out-of-place hardswish of ``x`` in strict Triton; returns a new tensor."""
    if not isinstance(x, _Tensor):
        raise TypeError("hardswish candidate expects a torch.Tensor")
    dtype = x.dtype
    n = x.numel()
    out = _empty_like(x)
    if n == 0:
        if dtype not in _supported:
            raise NotImplementedError(
                f"hardswish candidate supports float16/bfloat16/float32, got {dtype}"
            )
        return out
    if x.is_contiguous():
        xp = x.data_ptr()
        yp = out.data_ptr()
        if (n & 1023) == 0 and ((xp | yp) & 15) == 0:
            dev = x.get_device()
            hot = _hot[0]
            if hot is not None and hot[0] is dtype and hot[1] == n and hot[2] == dev:
                launch = hot[3]
                launch(
                    hot[10],
                    1,
                    1,
                    _stream(dev),
                    hot[4],
                    hot[5],
                    hot[6],
                    hot[7],
                    None,
                    None,
                    None,
                    None,
                    None,
                    hot[8],
                    hot[9],
                    (xp, yp),
                )
                return out
            return _cold_addr(x, out, dtype, n, xp, yp)
        return _fallback_contig(x, out, dtype, n)
    return _fallback_strided(x, out, dtype, n)
