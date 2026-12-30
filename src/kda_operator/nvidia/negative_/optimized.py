"""Strict-Triton ``negative_`` for RTX 5090 (stage 2, paired-profiling run).

Contract: in-place negation of every logical element of ``A``, returning an
alias of ``A`` with unchanged shape/dtype/device/strides/storage_offset/data
pointer.  Exact IEEE sign-bit flip (``+0 <-> -0``, ``+inf <-> -inf``, finite
values exact; NaN positions stay NaN).  Non-contiguous views only touch their
logical elements; empty tensors are a no-op; 0-d scalars are supported.  Frozen
dtype scope: float16 / bfloat16 / float32.

Stage 2 paired profiling localized the stage-1 full-call gap to host/dispatch:
on timing-0/2/8 the candidate kernel measured 1.4-2.1 us vs native 1.6-2.1 us
with 100% bytes/sector, while the full call measured 12.5-12.8 us vs native
4.75-4.9 us; on the 4096x4096 cases the kernels were already at parity or
better under ncu replay.  The contiguous fast path therefore compiles
``_negative_flat`` once per (dtype, n, pointer alignment class, device) through
``kernel.warmup`` and caches only the immutable launcher slots and grid; each
call launches that compiled launcher with the live current raw CUDA stream and
the current input tensor pointer.  No tensor, result, or stream handle is
cached.  For ``n >= 1048576`` the equivalent ``_negative_flat_keep`` kernel is
used with ``eviction_policy="evict_last"`` so the 32/64 MB 4096x4096 tensors
stay resident in L2 (rsi-2).  The hot path checks a flattened single-entry
plan before cold validation (rsi-3).  All other paths (debug/compile-only
launchers, unsupported launch slots, non-contiguous views including rank>8
recursion) use the ordinary Triton entry, which is also the correctness
fallback.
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
_HOT = [None]  # flattened (dtype, n, align, dev, launch, function, coop, pdl, packed, annotations, signature, grid, block)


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
def _negative_flat_keep(X, N, BLOCK: tl.constexpr):
    """Large contiguous negation keeping the tensor resident in L2."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, eviction_policy="evict_last")
    if X.dtype.element_ty == tl.float32:
        y = (x.to(tl.uint32, bitcast=True) ^ 0x80000000).to(tl.float32, bitcast=True)
    else:
        y = (x.to(tl.uint16, bitcast=True) ^ 0x8000).to(X.dtype.element_ty, bitcast=True)
    tl.store(X + offs, y, mask=mask, eviction_policy="evict_last")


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
    """Drop size-1 dimensions and merge adjacent chainable dimensions."""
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
            _launch_strided(A[k], step, shape[1:], strides[1:], block)
        return
    if len(shape) == 0:
        shape, strides = [1], [0]
    grid = (triton.cdiv(n, block),)
    _negative_strided[grid](
        A, n, tuple(shape), tuple(strides), BLOCK=block, num_warps=_NUM_WARPS,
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


def _build_plan(dtype, A, n, align, dev):
    """Resolve/create and cache the flattened contiguous direct-launch plan."""
    block = _BLOCK
    grid = (n + block - 1) // block
    key = (dtype, n, align, dev)
    cached = _PLANS.get(key)
    if cached is None:
        try:
            kernel = _negative_flat_keep if n >= 1048576 else _negative_flat
            compiled = kernel.warmup(
                A, n, block, grid=grid, num_warps=_NUM_WARPS,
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


def _cold(A, dtype, n):
    """Validate inputs and dispatch the non-hot contiguous/non-contiguous paths."""
    if dtype is not torch.float16 and dtype is not torch.bfloat16 and dtype is not torch.float32:
        raise NotImplementedError(
            f"negative_ candidate supports float16/bfloat16/float32, got {dtype}"
        )
    if n == 0:
        return A
    if A.is_contiguous():
        dev = A.get_device()
        align = A.data_ptr() & 15
        plan = _build_plan(dtype, A, n, align, dev)
        if plan is None:
            block = _BLOCK
            grid = (n + block - 1) // block
            kernel = _negative_flat_keep if n >= 1048576 else _negative_flat
            kernel[(grid,)](A, n, BLOCK=block, num_warps=_NUM_WARPS)
            _HOT[0] = None
            return A
        _HOT[0] = (dtype, n, align, dev) + plan
        (
            launch,
            function,
            coop,
            pdl,
            packed,
            annotations,
            signature,
            grid,
            block,
        ) = plan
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
            (A, n, block),
        )
        return A
    shape, strides = _merge_dims(list(A.shape), list(A.stride()))
    _launch_strided(A, n, shape, strides, _STRIDED_BLOCK)
    return A


def run(
    A,
    _Tensor=torch.Tensor,
    _get_stream=_get_stream,
    _hot=_HOT,
):
    """In-place negation of ``A`` (strict Triton); returns ``A``."""
    if not isinstance(A, _Tensor):
        raise TypeError("negative_ candidate expects a torch.Tensor")
    dtype = A.dtype
    n = A.numel()
    if n and A.is_contiguous():
        dev = A.get_device()
        align = A.data_ptr() & 15
        hot = _hot[0]
        if (
            hot is not None
            and hot[0] is dtype
            and hot[1] == n
            and hot[2] == align
            and hot[3] == dev
        ):
            launch = hot[4]
            launch(
                hot[11],
                1,
                1,
                _get_stream(dev),
                hot[5],
                hot[6],
                hot[7],
                hot[8],
                None,
                None,
                None,
                None,
                None,
                hot[9],
                hot[10],
                (A, n, hot[12]),
            )
            return A
    return _cold(A, dtype, n)
