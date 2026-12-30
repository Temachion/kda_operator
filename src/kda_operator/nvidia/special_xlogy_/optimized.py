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

Stage 1 (ncu triage only) replaced the accurate libdevice ``log`` polynomial
with a single-instruction approximate log2 (inline PTX ``lg2.approx.f32``)
times ln(2): issue_active on fp16/bf16 4096x4096 fell from ~82-84% to ~40-44%
and the formal full calls reached 1.10x/1.21x native, while DRAM-roofed fp32
4096x4096 stayed at parity.

Stage 2 (paired profiling): paired candidate-vs-native ncu plus interleaved
full-call timing showed the kernels at parity or faster than native on all six
profiled cases, while the nine small/medium full calls were ~11us above their
~1.6-2.5us kernels because of the ordinary Triton metacall/dispatch path.  The
contiguous same-shape fast path therefore compiles a dtype-specialized no-mask
kernel once per specialization through ``kernel.warmup`` and caches only the
immutable launcher slots and grid; each call raw-launches that compiled
launcher with the live current raw CUDA stream and the current ``A``/``B``
element addresses (int64 scalar args cast to typed pointers in-kernel with
16-byte alignment hints, checked on every call, preserving 128-bit vectorized
loads/stores).  The in-place ``A`` load/store is marked L2 ``evict_last`` so it
stays resident across calls; the read-only ``B`` load is marked ``evict_first``
only when ``A+B`` exceeds the 96 MiB L2 capacity (fp32 4096x4096), and uses the
default policy when both operands fit (fp16/bf16 4096x4096), which the
paired/interleaved probes showed to be ~2x faster on fp32 4096x4096 and neutral
or slightly faster elsewhere.  No tensor, result or stream handle is cached.
Unavailable
launcher slots, unaligned/tail contiguous cases and all non-contiguous /
broadcast inputs use the masked tensor-pointer Triton kernels, which are also
the correctness fallback.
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
_HOT = [None]  # flattened (dtype, n, align_a, align_b, dev, *slots, grid, block)


@triton.jit
def _xlogy_value(a, b):
    """fp32 special xlogy: y NaN -> NaN; x == 0 -> +0.0; else x * log(y)."""
    x = a.to(tl.float32)
    y = b.to(tl.float32)
    lg2 = tl.inline_asm_elementwise(
        "lg2.approx.f32 $0, $1;",
        "=f,f",
        [y],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    product = x * (lg2 * 0.6931471805599453)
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
def _xlogy_nomask_addr_f16(a_addr, b_addr, EV_B: tl.constexpr):
    """Aligned contiguous fp16 fast path via int64 addresses (n % 1024 == 0)."""
    pid = tl.program_id(0)
    offs = pid * 1024 + tl.arange(0, 1024)
    ap = tl.multiple_of(tl.cast(a_addr, tl.pointer_type(tl.float16)), 16)
    bp = tl.multiple_of(tl.cast(b_addr, tl.pointer_type(tl.float16)), 16)
    a = tl.load(ap + offs, eviction_policy="evict_last")
    b = tl.load(bp + offs, eviction_policy=EV_B)
    tl.store(ap + offs, _xlogy_value(a, b).to(tl.float16), eviction_policy="evict_last")


@triton.jit
def _xlogy_nomask_addr_bf16(a_addr, b_addr, EV_B: tl.constexpr):
    """Aligned contiguous bf16 fast path via int64 addresses (n % 1024 == 0)."""
    pid = tl.program_id(0)
    offs = pid * 1024 + tl.arange(0, 1024)
    ap = tl.multiple_of(tl.cast(a_addr, tl.pointer_type(tl.bfloat16)), 16)
    bp = tl.multiple_of(tl.cast(b_addr, tl.pointer_type(tl.bfloat16)), 16)
    a = tl.load(ap + offs, eviction_policy="evict_last")
    b = tl.load(bp + offs, eviction_policy=EV_B)
    tl.store(ap + offs, _xlogy_value(a, b).to(tl.bfloat16), eviction_policy="evict_last")


@triton.jit
def _xlogy_nomask_addr_f32(a_addr, b_addr, EV_B: tl.constexpr):
    """Aligned contiguous fp32 fast path via int64 addresses (n % 1024 == 0)."""
    pid = tl.program_id(0)
    offs = pid * 1024 + tl.arange(0, 1024)
    ap = tl.multiple_of(tl.cast(a_addr, tl.pointer_type(tl.float32)), 16)
    bp = tl.multiple_of(tl.cast(b_addr, tl.pointer_type(tl.float32)), 16)
    a = tl.load(ap + offs, eviction_policy="evict_last")
    b = tl.load(bp + offs, eviction_policy=EV_B)
    tl.store(ap + offs, _xlogy_value(a, b).to(tl.float32), eviction_policy="evict_last")


_ADDR_KERNELS = {
    torch.float16: _xlogy_nomask_addr_f16,
    torch.bfloat16: _xlogy_nomask_addr_bf16,
    torch.float32: _xlogy_nomask_addr_f32,
}

# RTX 5090 L2 capacity is 96 MiB.  Keep the in-place A tensor resident
# (evict_last on its load/store) and stream the read-only B operand only when
# A+B cannot both fit in L2; otherwise let B use the default policy.
_ELEMENT_SIZE = {torch.float16: 2, torch.bfloat16: 2, torch.float32: 4}
_L2_BYTES = 96 * 1024 * 1024


@triton.jit
def _xlogy_strided(
    A,
    B,
    A_BASE,
    B_BASE,
    N,
    A_SHAPE: tl.constexpr,
    A_STRIDES: tl.constexpr,
    B_STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """General broadcast + strided in-place xlogy via logical->storage offset.

    ``A_BASE``/``B_BASE`` are element offsets relative to each tensor's own
    data pointer for the current sub-task; ``_launch_strided`` accumulates them
    when recursing over leading axes of rank > 8.
    """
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
    a_ptrs = A + A_BASE + a_offset
    b_ptrs = B + B_BASE + b_offset
    a = tl.load(a_ptrs, mask=mask, other=0)
    b = tl.load(b_ptrs, mask=mask, other=1)
    out = _xlogy_value(a, b)
    tl.store(a_ptrs, out.to(A.dtype.element_ty), mask=mask)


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
    grid = (triton.cdiv(n, block),)
    _xlogy_strided[grid](
        A,
        B,
        a_base,
        b_base,
        n,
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


def _build_addr_plan(dtype, pa, pb, n, dev):
    """Resolve/create and cache the aligned no-mask address-kernel plan."""
    grid = n // _BLOCK
    ev_b = "evict_first" if 2 * n * _ELEMENT_SIZE[dtype] > _L2_BYTES else ""
    key = (dtype, n, dev, ev_b)
    cached = _PLANS.get(key)
    if cached is None:
        try:
            compiled = _ADDR_KERNELS[dtype].warmup(
                pa, pb, ev_b, grid=grid, num_warps=_NUM_WARPS,
            )
            slots = _plan_slots(compiled)
        except Exception:
            return None, grid
        if slots is None:
            return None, grid
        cached = (slots, grid)
        _PLANS[key] = cached
    return cached


def _fallback_contig(A, B, n):
    """Masked tensor-pointer kernel for tails/unaligned contiguous inputs."""
    grid = (triton.cdiv(n, _BLOCK),)
    _xlogy_flat[grid](A, B, n, BLOCK=_BLOCK, num_warps=_NUM_WARPS)
    return A


def _cold_addr(A, B, dtype, n, pa, pb, dev):
    """Cold path for aligned contiguous same-shape n % 1024 == 0 inputs."""
    if (
        dtype is not torch.float16
        and dtype is not torch.bfloat16
        and dtype is not torch.float32
    ):
        raise NotImplementedError(
            f"special_xlogy_ candidate supports float16/bfloat16/float32, got {dtype}"
        )
    if B.dtype is not dtype:
        raise NotImplementedError(
            f"special_xlogy_ candidate expects matching dtypes, got {dtype}, {B.dtype}"
        )
    slots, grid = _build_addr_plan(dtype, pa, pb, n, dev)
    if slots is None:
        return _fallback_contig(A, B, n)
    _HOT[0] = (dtype, n, dev) + slots + (grid,)
    (
        launch,
        function,
        coop,
        pdl,
        packed,
        annotations,
        signature,
    ) = slots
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
        (pa, pb),
    )
    return A


def _cold(A, B, dtype, n, pa=None, pb=None, dev=None):
    """Validate inputs and dispatch the non-hot contiguous/non-contiguous paths."""
    if (
        dtype is not torch.float16
        and dtype is not torch.bfloat16
        and dtype is not torch.float32
    ):
        raise NotImplementedError(
            f"special_xlogy_ candidate supports float16/bfloat16/float32, got {dtype}"
        )
    if B.dtype is not dtype:
        raise NotImplementedError(
            f"special_xlogy_ candidate expects matching dtypes, got {dtype}, {B.dtype}"
        )
    if n == 0:
        return A
    if A.is_contiguous() and B.is_contiguous() and tuple(A.shape) == tuple(B.shape):
        if pa is None:
            pa = A.data_ptr()
            pb = B.data_ptr()
        if ((pa | pb) & 15) == 0 and (n & 1023) == 0:
            if dev is None:
                dev = A.get_device()
            return _cold_addr(A, B, dtype, n, pa, pb, dev)
        return _fallback_contig(A, B, n)
    task_shape, a_bs, b_bs = _broadcast_task(A, B)
    shape, a_strides, b_strides = _merge_dims(task_shape, a_bs, b_bs)
    _launch_strided(A, B, n, shape, a_strides, b_strides, _STRIDED_BLOCK)
    return A


def run(A, B, _Tensor=torch.Tensor, _get_stream=_get_stream, _hot=_HOT):
    """In-place ``A = special_xlogy(A, B)`` in strict Triton; returns ``A``.

    ``B`` is read-only and may broadcast to ``A``'s shape.  Empty ``A`` is a
    no-op returning ``A``.
    """
    if not isinstance(A, _Tensor) or not isinstance(B, _Tensor):
        raise TypeError("special_xlogy_ candidate expects torch.Tensor A and B")
    dtype = A.dtype
    n = A.numel()
    if (
        n
        and A.is_contiguous()
        and B.is_contiguous()
        and A.shape == B.shape
        and B.dtype is dtype
    ):
        pa = A.data_ptr()
        pb = B.data_ptr()
        if ((pa | pb) & 15) == 0 and (n & 1023) == 0:
            dev = A.get_device()
            hot = _hot[0]
            if hot is not None and hot[0] is dtype and hot[1] == n and hot[2] == dev:
                hot[3](
                    hot[10],
                    1,
                    1,
                    _get_stream(dev),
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
                    (pa, pb),
                )
                return A
            return _cold(A, B, dtype, n, pa, pb, dev)
    return _cold(A, B, dtype, n)
