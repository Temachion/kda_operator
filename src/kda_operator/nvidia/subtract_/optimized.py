"""Strict-Triton ``subtract_`` for RTX 5090 (stage 2, paired-profiling run).

Contract: in-place subtraction ``A -= B * alpha`` mutating every logical
element of ``A`` and returning an alias of ``A`` with unchanged
shape/dtype/device/strides/storage_offset/data pointer; ``B`` is read-only.
``A`` and ``B`` may be any broadcast-conforming pair and either may be
non-contiguous; only logical elements are touched (storage gaps untouched);
empty tensors are a no-op; 0-d scalars are supported.  Frozen dtype scope:
float16 / bfloat16 / float32.

Stage 2 paired profiling localized the stage-1 full-call gap to host/dispatch:
candidate and native ATen kernels are at parity on the same ncu metric set
(small cases 1.6 us, 16-bit 4096^2 ~20 us, fp32 4096^2 ~94 us) while the full
call was 13.7-14.1 us vs native 5.2-5.4 us.  The contiguous same-shape fast
path therefore compiles ``_subtract_flat`` once per (dtype, n, alignment
class, device) through ``kernel.warmup`` and caches only the immutable
launcher slots and grid; every call launches that compiled launcher with the
live current raw CUDA stream and the current input pointers.  No tensor,
result, or stream handle is cached.  rsi-2 trims the per-call Python work of
the hot path.  All other paths (debug/compile-only launchers, unsupported
slots, broadcast/strided views including rank > 8 recursion) use the ordinary
Triton launch, which is also the correctness fallback.
"""
import torch
import triton
import triton.language as tl

try:  # same value as torch.cuda.current_stream().cuda_stream, much cheaper
    from torch._C import _cuda_getCurrentRawStream as _raw_stream
except Exception:  # pragma: no cover
    _raw_stream = None

if _raw_stream is not None:
    _get_stream = _raw_stream
else:  # pragma: no cover
    _get_stream = lambda device: triton.runtime.driver.active.get_current_stream(device)

_BLOCK = 1024
_NUM_WARPS = 4
_STRIDED_BLOCK = 256
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# Immutable compiled-launch plans keyed by specialization; never tensor data.
_PLANS = {}
_HOT = [None]  # (key, launch, function, coop, pdl, packed, annotations, signature, grid, block)


@triton.jit
def _subtract_flat(A, B, N, ALPHA, BLOCK: tl.constexpr):
    """Contiguous same-shape in-place ``A -= B * ALPHA``."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(A + offs, mask=mask)
    b = tl.load(B + offs, mask=mask)
    out = a.to(tl.float32) - b.to(tl.float32) * ALPHA
    tl.store(A + offs, out.to(A.dtype.element_ty), mask=mask)


@triton.jit
def _subtract_flat_keep(A, B, N, ALPHA, BLOCK: tl.constexpr):
    """Large contiguous same-shape in-place ``A -= B * ALPHA`` keeping data in L2."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(A + offs, mask=mask, eviction_policy="evict_last")
    b = tl.load(B + offs, mask=mask, eviction_policy="evict_last")
    out = a.to(tl.float32) - b.to(tl.float32) * ALPHA
    tl.store(A + offs, out.to(A.dtype.element_ty), mask=mask, eviction_policy="evict_last")


@triton.jit
def _subtract_strided(
    A,
    B,
    A_BASE,
    B_BASE,
    N,
    ALPHA,
    A_SHAPE: tl.constexpr,
    A_STRIDES: tl.constexpr,
    B_STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """General broadcast + strided in-place subtraction via logical->storage offset."""
    pid = tl.program_id(0)
    index = pid * BLOCK + tl.arange(0, BLOCK)
    mask = index < N
    remainder = index.to(tl.int64)
    a_offset = tl.zeros((BLOCK,), tl.int64)
    b_offset = tl.zeros((BLOCK,), tl.int64)
    for axis in tl.static_range(len(A_SHAPE) - 1, -1, -1):
        coord = remainder % A_SHAPE[axis]
        remainder = remainder // A_SHAPE[axis]
        a_offset += coord * A_STRIDES[axis]
        b_offset += coord * B_STRIDES[axis]
    a_ptrs = A + A_BASE + a_offset
    b_ptrs = B + B_BASE + b_offset
    a = tl.load(a_ptrs, mask=mask)
    b = tl.load(b_ptrs, mask=mask)
    out = a.to(tl.float32) - b.to(tl.float32) * ALPHA
    tl.store(a_ptrs, out.to(A.dtype.element_ty), mask=mask)


def _merge_dims(shape, a_strides, b_strides):
    """Drop size-1 dims and merge adjacent dims whose strides chain for both operands."""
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
    """Return (task_shape, a_broadcast_strides, b_broadcast_strides)."""
    task_shape = list(A.shape)
    ndim = len(task_shape)
    a_bs = list(A.stride())
    b_bs = [0] * ndim
    b_shape = list(B.shape)
    b_stride = list(B.stride())
    offset = ndim - len(b_shape)
    for i in range(len(b_shape)):
        dim = offset + i
        if dim < 0:
            continue
        if b_shape[i] == 1 and task_shape[dim] > 1:
            b_bs[dim] = 0
        else:
            b_bs[dim] = b_stride[i]
    return task_shape, a_bs, b_bs


def _launch_strided(
    A, B, n, shape, a_strides, b_strides, alpha, block, a_base=0, b_base=0
):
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
                alpha,
                block,
                a_base + k * a_strides[0],
                b_base + k * b_strides[0],
            )
        return
    if len(shape) == 0:
        shape, a_strides, b_strides = [1], [0], [0]
    grid = (triton.cdiv(n, block),)
    _subtract_strided[grid](
        A,
        B,
        a_base,
        b_base,
        n,
        alpha,
        tuple(shape),
        tuple(a_strides),
        tuple(b_strides),
        BLOCK=block,
        num_warps=_NUM_WARPS,
    )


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


def _build_plan(dtype, A, B, n, align, dev):
    """Resolve/create and cache the flattened contiguous direct-launch plan."""
    block = _BLOCK
    grid = (n + block - 1) // block
    key = (dtype, n, align[0], align[1], dev, n >= 1048576)
    cached = _PLANS.get(key)
    if cached is None:
        try:
            kernel = _subtract_flat_keep if n >= 1048576 else _subtract_flat
            compiled = kernel.warmup(
                A, B, n, 1.0, block, grid=grid, num_warps=_NUM_WARPS,
            )
            slots = _plan_slots(compiled)
        except Exception:
            return None
        if slots is None:
            return None
        (
            launch,
            function,
            coop,
            pdl,
            packed,
            annotations,
            signature,
        ) = slots
        cached = (
            launch,
            function,
            coop,
            pdl,
            packed,
            annotations,
            signature,
            grid,
            block,
        )
        _PLANS[key] = cached
    return cached


def _cold(A, B, dtype, n, alpha):
    """Validate inputs and dispatch the non-hot contiguous/broadcast paths."""
    if dtype is not torch.float16 and dtype is not torch.bfloat16 and dtype is not torch.float32:
        raise NotImplementedError(
            f"subtract_ candidate supports float16/bfloat16/float32, got {dtype}"
        )
    if n == 0:
        return A
    if A.is_contiguous() and B.is_contiguous() and A.shape == B.shape:
        dev = A.get_device()
        align = (A.data_ptr() & 15, B.data_ptr() & 15)
        plan = _build_plan(dtype, A, B, n, align, dev)
        if plan is None:
            block = _BLOCK
            grid = (n + block - 1) // block
            _subtract_flat[grid](A, B, n, alpha, BLOCK=block, num_warps=_NUM_WARPS)
            _HOT[0] = None
            return A
        launch, function, coop, pdl, packed, annotations, signature, grid, block = plan
        _HOT[0] = (
            (dtype, n, align[0], align[1], dev),
            launch,
            function,
            coop,
            pdl,
            packed,
            annotations,
            signature,
            grid,
            block,
        )
        launch(
            grid,
            1,
            1,
            _get_stream(dev),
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
            (A, B, n, alpha, block),
        )
        return A
    task_shape, a_bs, b_bs = _broadcast_task(A, B)
    shape, a_strides, b_strides = _merge_dims(task_shape, a_bs, b_bs)
    _launch_strided(
        A, B, n, shape, a_strides, b_strides, alpha, _STRIDED_BLOCK,
    )
    return A


def run(
    A,
    B,
    *,
    alpha=1,
    _Tensor=torch.Tensor,
    _get_stream=_get_stream,
    _hot=_HOT,
):
    """In-place ``A -= B * alpha`` in strict Triton; returns ``A`` (``B`` read-only)."""
    if not isinstance(A, _Tensor) or not isinstance(B, _Tensor):
        raise TypeError("subtract_ candidate expects torch.Tensor A and B")
    n = A.numel()
    if n and A.is_contiguous() and B.is_contiguous() and A.shape == B.shape:
        key = (A.dtype, n, A.data_ptr() & 15, B.data_ptr() & 15, A.get_device())
        hot = _hot[0]
        if hot is not None and hot[0] == key:
            hot[1](
                hot[8],
                1,
                1,
                _get_stream(key[4]),
                hot[2],
                hot[3],
                hot[4],
                hot[5],
                None,
                None,
                None,
                None,
                None,
                hot[6],
                hot[7],
                (A, B, n, alpha if type(alpha) is float else float(alpha), hot[9]),
            )
            return A
        return _cold(A, B, A.dtype, n, float(alpha))
    return _cold(A, B, A.dtype, n, float(alpha))
