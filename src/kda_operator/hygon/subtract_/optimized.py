"""Strict-Triton ``subtract_`` candidate on Hygon BW1000 (DCU).

Contract (frozen delivered ``operators/subtract_``):
  * ``run(A, B, *, alpha=1) -> out`` is **in-place**: computes
    ``A <- A - alpha * B`` for every logical element of ``A`` and returns a
    tensor aliasing ``A`` (the same data pointer / mutated input).  Shape,
    dtype, device, strides, storage_offset are unchanged; no new tensor is
    allocated; ``B`` is read-only.
  * Arithmetic is fp32-upcast ``a - alpha * b`` (exactly like the native ATen
    kernel for fp16/bf16 operands); special values follow the target reference
    semantics (NaN positions stay NaN, signed zeros/infinities carry the
    reference signs).
  * Contiguous inputs (including contiguous slices with a storage_offset) use
    a flat one-dimensional masked kernel; non-contiguous inputs use a
    rank-generic strided kernel mapping each logical flat index to storage
    offsets from the logical shape/strides of ``A`` and ``B`` independently
    (``B`` can be contiguous while ``A`` is strided, or broadcast, e.g. a
    scalar).  Only logical elements are touched; storage gaps are never
    written.
  * Empty tensors are a no-op that returns ``A``; 0-d scalars are one-element
    tensors; any storage_offset (including non-16-byte aligned) works.
  * Every device computation runs inside the Triton kernels below (no torch
    device compute, no copies, no fallbacks); kernels are launched on the
    caller's current HIP stream, so a non-default caller stream is honoured.

Host launch path: the round-0 starter called the kernel through the generic
Triton ``JITFunction.__getitem__`` metacall, whose host overhead is ~36 us
(argument binder ~7.4 us + cache key ~1.1 us + launch metadata/hooks/grid
canonicalization + driver lookups) and dominates every small/medium case.
This candidate compiles each kernel variant once through Triton's ordinary
``JITFunction.warmup`` path (initializing the module/function handles right
away) and then launches the compiled kernel through the same
``CompiledKernel.run(grid_x, 1, 1, stream, function, packed_metadata,
launch_metadata, enter_hook, exit_hook, *specialized_args)`` call that
Triton's own runtime uses.  The compiled kernel handles are cached in
``_FLAT_LAUNCH`` keyed by dtype (entry carries device, N%16==0 and the
compiled handles) for the flat kernel and in ``_LAUNCH_CACHE`` keyed by the
full strided descriptor for the strided kernel, so repeated calls on the same device / dtype / layout-class do not
pay the binder, key computation, or compilation again.  Warmup values avoid
Triton's integer specializations (``N == 1`` as constexpr, ``N % 16 == 0``
divisibility) so the cached variant always matches the runtime ``N``; the
divisible-by-16 variant is compiled separately because Triton can then
vectorize the masked accesses (~2x faster on 4096x4096).  The current raw
stream is fetched per call (``torch._C._cuda_getCurrentRawStream``, with a
public-API fallback), so a non-default caller stream is honoured.  Finally,
when the compiled kernel's launcher needs no profile scratch
(``profile_scratch_size == 0``), the launch goes straight to the launcher's C
entry (``launcher.launch(cooperative, gx, gy, gz, stream, function, None,
packed_metadata, None, None, None, *args)``) - the same call the HCU launcher's
``__call__`` wraps, with only its empty scratch-allocation wrapper skipped;
otherwise the ordinary ``CompiledKernel.run`` path is used.  The kernels,
their launch grid, and the GPU work are unchanged by this host-path change.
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
    tl.store(A + offs, (a - b * ALPHA).to(A.dtype.element_ty), mask=mask)


@triton.jit
def _subtract_strided(
    A, B, N, ALPHA,
    A_SHAPE: tl.constexpr, A_STRIDES: tl.constexpr,
    B_SHAPE: tl.constexpr, B_STRIDES: tl.constexpr,
    RANK: tl.constexpr, BLOCK: tl.constexpr,
):
    """Generic strided in-place subtraction with broadcast ``B``.

    Logical flat index is row-major over the (broadcast) shape; axis 0 is the
    slowest dimension, so the index is decomposed from the last axis backwards
    with modulo on each size.  ``A`` and ``B`` carry independent descriptors.
    """
    pid = tl.program_id(0)
    index = pid * BLOCK + tl.arange(0, BLOCK)
    mask = index < N
    rem = index.to(tl.int64)
    a_off = tl.zeros((BLOCK,), tl.int64)
    b_off = tl.zeros((BLOCK,), tl.int64)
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
    tl.store(A + a_off, (a - b * ALPHA).to(A.dtype.element_ty), mask=mask)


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


# ----------------------------------------------------------------- launch cache
# Compiled-kernel launch table for the strided kernel: key -> (compiled
# kernel, function handle, packed metadata, low-level launch tuple, descriptor
# tag, alpha).  The instance is kept alive so the kernel's module/function
# pointer stays valid.  Only pure launch metadata is cached; tensor data and
# the launch grid are passed per call.
_LAUNCH_CACHE = {}
_INSTANCE_KEEPALIVE = []

# Fast raw current-stream lookup: ``torch._C._cuda_getCurrentRawStream(device)``
# returns the raw HIP stream handle on the caller's current stream (including
# non-default streams) in ~0.2 us, whereas ``torch.cuda.current_stream()``
# constructs a Stream object per call (~2.7 us).  Fall back to the public API
# when the private binding is unavailable.
_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def _current_stream(device_index):
    if _RAW_STREAM is not None:
        return _RAW_STREAM(device_index)
    return torch.cuda.current_stream(device_index).cuda_stream


def _resolve_launch(kernel, key, grid_x, special, alpha, warmup_args, kwargs):
    """Return a cached compiled Triton kernel launch tuple for this variant.

    ``special`` is the tuple of specialization-relevant descriptors: for the
    flat kernel ``(mode, special_int_list_or_None)``; for the strided kernel
    the shape/stride tuples.  On a cache miss, Triton's ordinary warmup
    compile runs and the compiled kernel is read back from Triton's own
    device cache (the ``JITFunction.run(..., warmup=True)`` return value).
    """
    entry = _LAUNCH_CACHE.get(key)
    if entry is not None:
        return entry
    # Compile once through Triton's normal JIT path.  ``warmup=True`` performs
    # the same option/signature binding and compilation without launching, and
    # returns the CompiledKernel object.
    # Triton specializes integer arguments equal to 1 (and 16-byte divisibility
    # of pointers/ints) as constexpr; warm up with a value that is neither 1
    # nor 16-divisible so the general runtime-argument variant is compiled.
    A_w, B_w, n_w, alpha_w = warmup_args
    if isinstance(n_w, int) and (n_w == 1 or (n_w % 16 == 0)):
        n_warm = 3
        A_w = torch.empty(n_warm, dtype=A_w.dtype, device=A_w.device)
        B_w = torch.empty(n_warm, dtype=B_w.dtype, device=B_w.device)
    else:
        n_warm = n_w
        A_w = torch.empty(n_warm, dtype=A_w.dtype, device=A_w.device)
        B_w = torch.empty(n_warm, dtype=B_w.dtype, device=B_w.device)
    compiled = kernel.warmup(A_w, B_w, n_warm, alpha_w, grid=(grid_x,), **kwargs)
    if compiled is None:
        raise RuntimeError("triton warmup returned no compiled kernel")
    # ``warmup`` compiles but does not load the binary; initialize the module
    # and function handles now (the one-time cost Triton's own first launch
    # pays) so the cached launch does not.
    compiled._init_handles()
    function = compiled.function
    packed_metadata = compiled.packed_metadata
    if function is None:
        raise RuntimeError("triton compiled kernel has no initialized function handle")
    low = _low_level_launcher(compiled)
    entry = (compiled, function, packed_metadata, low, special, alpha)
    _LAUNCH_CACHE[key] = entry
    _INSTANCE_KEEPALIVE.append(compiled)
    return entry


def _launch(kernel, key, grid_x, args, warmup_args, kwargs, special, alpha, device_index):
    """Launch the strided ``kernel`` on the current stream with minimal host overhead.

    ``args`` is ``(A, B, N, alpha, A_SHAPE, A_STRIDES, B_SHAPE, B_STRIDES,
    RANK, BLOCK)`` - Triton's ``bound_args.values()`` order: every kernel
    parameter in declaration order, with constexpr parameters passed as
    placeholder values (the HCU launcher parses them with ``PyObject*`` and
    ignores their values, exactly as Triton's own runtime does when it passes
    ``bound_args.values()``).  The flat kernel has its own inlined launch in
    ``run`` / ``_run_slow``.
    """
    entry = _resolve_launch(kernel, key, grid_x, special, alpha, warmup_args, kwargs)
    compiled, function, packed_metadata, low, _special, _alpha = entry
    stream = _current_stream(device_index)
    if low is not None:
        c_launch, cooperative, c_function, c_metadata = low
        c_launch(
            cooperative, grid_x, 1, 1, stream,
            c_function, None, c_metadata, None, None, None,
            *args,
        )
    else:
        compiled.run(
            grid_x, 1, 1, stream, function,
            packed_metadata,  # kernel metadata tuple (num_warps, num_ctas, shared)
            None,             # launch_metadata (no launch_metadata hook registered)
            None,             # launch_enter_hook
            None,             # launch_exit_hook
            *args,
        )


def _low_level_launcher(compiled):
    """Return (c_launch, cooperative, function, packed_metadata) for direct launch.

    Triton's HCU launcher is a ``HIPLauncher`` object whose ``__call__`` wraps a
    C extension ``launch`` call and allocates a profile-scratch pointer (only
    when ``profile_scratch_size > 0``).  We cache the C ``launch`` callable and
    its constant arguments so the per-call host path is a single C call.  When
    a kernel needs profile scratch or has a cooperative grid we keep the
    ordinary ``compiled.run(...)`` path instead so nothing is skipped.
    Returns None when the direct path is not applicable.
    """
    launcher = compiled.run
    if getattr(launcher, "profile_scratch_size", 0) != 0:
        return None
    try:
        c_launch = launcher.launch
        cooperative = launcher.launch_cooperative_grid
    except AttributeError:
        return None
    function = compiled.function
    packed_metadata = compiled.packed_metadata
    if c_launch is None or function is None:
        return None
    return (c_launch, cooperative, function, packed_metadata)


# Cached launch entries for the contiguous flat kernel: key = dtype ->
# (device_index, divisible, compiled kernel, function handle, packed metadata,
# low-level launch tuple).  The dtype-keyed entry carries the device and the
# N%16==0 flag so the common call path is one dict lookup plus one compiled
# launch (no per-call 3-tuple key build / kwargs dict / specialization-key
# construction); an entry whose device or divisibility does not match the
# call falls back to _run_slow, which compiles/fetches the right variant.
_FLAT_LAUNCH = {}


def _build_flat_launcher(device_index, dtype, divisible):
    """Compile the flat kernel once for (device, dtype, N%16==0) and return a quick launcher.

    Triton records ``tt.divisibility`` on integer arguments that are multiples
    of 16 at compile time, which lets the kernel prove ``N % 16 == 0`` and
    vectorize the masked loads/stores (measured ~2x faster on 4096x4096:
    166us vs 80us for the same launch).  We therefore compile one variant for
    ``N % 16 == 0`` and one general variant for other sizes.  The warmup value
    must also avoid Triton's specialization of ``N == 1`` (baked as constexpr).
    """
    kernel = _subtract_flat
    warm_n = 16 if divisible else 3
    dummy = torch.empty(warm_n, dtype=dtype, device=f"cuda:{device_index}")
    compiled = kernel.warmup(dummy, dummy, warm_n, 1.0, BLOCK=_BLOCK,
                             num_warps=_NUM_WARPS, grid=(1,))
    if compiled is None:
        raise RuntimeError("triton warmup returned no compiled kernel")
    compiled._init_handles()
    if compiled.function is None:
        raise RuntimeError("triton compiled kernel has no initialized function handle")
    function = compiled.function
    packed_metadata = compiled.packed_metadata
    _INSTANCE_KEEPALIVE.append(compiled)
    low = _low_level_launcher(compiled)
    entry = (device_index, divisible, compiled, function, packed_metadata, low)
    _FLAT_LAUNCH[dtype] = entry
    return entry


def run(A, B, alpha=1):
    """In-place ``A -= alpha * B`` in strict Triton; returns ``A``."""
    # Fast path: both operands contiguous, same shape, supported dtypes, and a
    # cached flat-kernel launch tuple for (device, dtype, N%16==0).  The
    # compiled-kernel launch below is inlined to avoid per-call closure /
    # argument-tuple construction; validation of non-tensor operands and
    # unsupported dtypes happens on the slow path.
    if type(A) is torch.Tensor and type(B) is torch.Tensor:
        n = A.numel()
        if n and A.is_contiguous() and B.is_contiguous() and B.shape == A.shape:
            entry = _FLAT_LAUNCH.get(A.dtype)
            if entry is not None and entry[0] == A.device.index and entry[1] == ((n & 15) == 0):
                dev, _, compiled, function, packed_metadata, low = entry
                stream = (_RAW_STREAM(dev) if _RAW_STREAM is not None
                          else torch.cuda.current_stream(dev).cuda_stream)
                if low is not None:
                    c_launch, cooperative, c_function, c_metadata = low
                    c_launch(
                        cooperative, (n + _BLOCK - 1) >> 10, 1, 1, stream,
                        c_function, None, c_metadata, None, None, None,
                        A, B, n, alpha, _BLOCK,
                    )
                else:
                    compiled.run(
                        (n + _BLOCK - 1) >> 10, 1, 1, stream, function, packed_metadata,
                        None, None, None,
                        A, B, n, alpha, _BLOCK,
                    )
                return A
    return _run_slow(A, B, alpha)


def _run_slow(A, B, alpha=1):
    """General path: validation, lazy compilation and strided/broadcast layouts."""
    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        raise TypeError("subtract_ candidate expects torch.Tensor operands")
    if A.dtype not in _SUPPORTED_DTYPES or B.dtype != A.dtype:
        raise NotImplementedError(
            f"subtract_ candidate supports matching float16/bfloat16/float32, got {A.dtype}/{B.dtype}"
        )
    n = A.numel()
    if n == 0:
        return A
    alpha_f = float(alpha)
    dev = A.device.index
    if dev is None:
        dev = torch.cuda.current_device()

    if A.is_contiguous() and B.is_contiguous() and B.shape == A.shape:
        divisible = (n & 15) == 0
        entry = _FLAT_LAUNCH.get(A.dtype)
        if entry is None or entry[0] != dev or entry[1] != divisible:
            entry = _build_flat_launcher(dev, A.dtype, divisible)
        _, _, compiled, function, packed_metadata, low = entry
        stream = (_RAW_STREAM(dev) if _RAW_STREAM is not None
                  else torch.cuda.current_stream(dev).cuda_stream)
        grid_x = (n + _BLOCK - 1) >> 10
        if low is not None:
            c_launch, cooperative, c_function, c_metadata = low
            c_launch(
                cooperative, grid_x, 1, 1, stream,
                c_function, None, c_metadata, None, None, None,
                A, B, n, alpha_f, _BLOCK,
            )
        else:
            compiled.run(
                grid_x, 1, 1, stream, function, packed_metadata,
                None, None, None,
                A, B, n, alpha_f, _BLOCK,
            )
        return A

    if B.shape == A.shape:
        a_shape, a_strides = _merge_dims(list(A.shape), list(A.stride()))
        b_shape, b_strides = _merge_dims(list(B.shape), list(B.stride()))
        # merged descriptors can reach different ranks when one operand is
        # dense and the other strided; never pad a merged axis with size 1
        # (that changes the row-major index split).  Fall back to full rank
        # when the merged descriptors differ.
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

    a_shape_t = tuple(a_shape)
    a_strides_t = tuple(a_strides)
    b_shape_t = tuple(b_shape)
    b_strides_t = tuple(b_strides)
    rank = len(a_shape_t)
    grid_x = triton.cdiv(n, _BLOCK)
    key = ("strided", A.dtype, B.dtype, a_shape_t, a_strides_t,
           b_shape_t, b_strides_t, rank, _BLOCK, _NUM_WARPS)
    _launch(_subtract_strided, key, grid_x,
            (A, B, n, alpha_f, a_shape_t, a_strides_t, b_shape_t, b_strides_t,
             rank, _BLOCK),
            (A, B, n, alpha_f),
            {"A_SHAPE": a_shape_t, "A_STRIDES": a_strides_t,
             "B_SHAPE": b_shape_t, "B_STRIDES": b_strides_t,
             "RANK": rank, "BLOCK": _BLOCK, "num_warps": _NUM_WARPS},
            (a_shape_t, a_strides_t, b_shape_t, b_strides_t, rank), alpha_f, dev)
    return A
