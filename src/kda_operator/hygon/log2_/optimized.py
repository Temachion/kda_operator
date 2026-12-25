"""HG-KDA log2_ for Hygon BW1000 (gfx936 / ROCm DTK), strict Triton.

Every device computation, load, store and layout change is Triton. There is no
torch_npu / torch.npu stream lookup, no Ascend launcher ABI (packed_metadata,
enable_msprof_register_tensor), no msprof branch, no UB tile and no 40-program
streaming entry.

The tile rule and prefixed launcher are adapted from the measured same-family
log10_ result on this target; they are a starting hypothesis for log2_ and
remain to be validated by the log2_ contract:

* Geometry is one flat grid of cdiv(n, BLOCK) programs; the tile picks
  (1024, 4) for small inputs, (2048, 8) for mid, and wider tiles above 4M.
* Below ~1M elements a case can be shorter than one generic Triton dispatch,
  so the hot path issues a directly pre-bound HIP launcher call instead of
  JITFunction.run.
* Per-call Python bookkeeping is kept to the guards that safety requires.

Only immutable metadata (function handle, packed metadata, grid, constexpr
tail) is cached. The current stream is re-read on every call and the input
pointer is validated every call, so a caller that switches streams, or passes a
differently aligned view, stays correct.
"""

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634
_MAX_DIMS = 8

_SMALL_N = 2048        # <= this: one 1024-element program, no mask for n=1024
_BIG_N = 4194304       # > this: 2-byte dtypes want a wider tile
_SMALL_TILE = (1024, 4)
_MID_TILE = (2048, 8)

_ENTRIES = {}
_STREAM_RAW = {}


def _pick_tile(A, n):
    if n > _BIG_N:
        return (4096, 8) if A.element_size() <= 2 else (2048, 8)
    if n > _SMALL_N:
        return _MID_TILE
    return _SMALL_TILE


def _torch_stream(device):
    return torch.cuda.current_stream(device).cuda_stream


def _stream_raw(device):
    """Raw current-stream accessor for this device, resolved once.

    Only the accessor is cached, never a stream handle: it is called on every
    launch, so the stream that is current at call time is the one used.
    """
    raw = _STREAM_RAW.get(device)
    if raw is None:
        try:
            from triton.runtime import driver as _driver

            raw = _driver.active.get_current_stream
        except Exception:  # pragma: no cover - driver not importable
            raw = _torch_stream
        _STREAM_RAW[device] = raw
    return raw


@triton.jit
def _log2_flat(x_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs).to(tl.float32)
    tl.store(x_ptr + offs, (tl.log(x) * 1.4426950408889634).to(x_ptr.dtype.element_ty))


@triton.jit
def _log2_tail(x_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    tl.store(x_ptr + offs, (tl.log(x) * 1.4426950408889634).to(x_ptr.dtype.element_ty),
             mask=mask)


@triton.jit
def _log2_step(x_ptr, n, STEP, BLOCK: tl.constexpr):
    """One non-unit stride axis: logical element i lives at element-offset i*STEP."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    idx = offs.to(tl.int64) * STEP
    x = tl.load(x_ptr + idx, mask=mask, other=1.0).to(tl.float32)
    tl.store(x_ptr + idx, (tl.log(x) * 1.4426950408889634).to(x_ptr.dtype.element_ty),
             mask=mask)


@triton.jit
def _log2_nd(x_ptr, n,
              s0, s1, s2, s3, s4, s5, s6, s7,
              t0, t1, t2, t3, t4, t5, t6, t7,
              NDIM: tl.constexpr, BLOCK: tl.constexpr):
    """Non-mergeable n-D layout: decode the flat index by real sizes/strides."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    shapes = (s0, s1, s2, s3, s4, s5, s6, s7)
    strides = (t0, t1, t2, t3, t4, t5, t6, t7)
    rem = offs.to(tl.int64)
    off = tl.zeros((BLOCK,), dtype=tl.int64)
    for i in tl.static_range(8):
        if i < NDIM:
            size = shapes[NDIM - 1 - i]
            stride = strides[NDIM - 1 - i]
            off += (rem % size) * stride
            rem = rem // size
    x = tl.load(x_ptr + off, mask=mask, other=1.0).to(tl.float32)
    tl.store(x_ptr + off, (tl.log(x) * 1.4426950408889634).to(x_ptr.dtype.element_ty),
             mask=mask)


def _run_strided(A, n):
    """Non-contiguous or under-aligned in-place path; not on the timed contract."""
    shape = A.shape
    stride = A.stride()
    dims = []  # (size, stride) inner -> outer, adjacent dims merged when compact
    for d in range(len(shape) - 1, -1, -1):
        size = shape[d]
        if size == 1:
            continue
        st = stride[d]
        if dims and st == dims[-1][0] * dims[-1][1]:
            dims[-1] = (dims[-1][0] * size, dims[-1][1])
        else:
            dims.append((size, st))
    dims.reverse()
    if not dims:
        return
    block = 512
    grid = ((n + block - 1) // block,)
    if len(dims) == 1:
        _log2_step[grid](A, n, dims[0][1], BLOCK=block)
        return
    if len(dims) > _MAX_DIMS:
        for i in range(shape[0]):
            sub = A.select(0, i)
            m = sub.numel()
            if m:
                _run_strided(sub, m)
        return
    sizes = [d[0] for d in dims] + [1] * (_MAX_DIMS - len(dims))
    sts = [d[1] for d in dims] + [0] * (_MAX_DIMS - len(dims))
    _log2_nd[grid](A, n, *sizes, *sts, NDIM=len(dims), BLOCK=block)


def _bind_raw(ck, grid, tail, raw, device):
    """Pre-bind one compiled kernel so a call is a single HIP launcher call.

    ABI of this FlagTree build (triton 3.6.0, backends/hcu): cooperative_grid,
    gridX, gridY, gridZ, stream, function, profile_scratch, packed_metadata,
    launch_metadata, launch_enter_hook, launch_exit_hook, then the bound kernel
    arguments. launch_metadata and both hooks are None because no hooks are
    installed; profile_scratch is 0 here, which the launcher expects as None.
    """
    run = ck.run
    launch = run.launch
    cooperative = run.launch_cooperative_grid
    scratch = run.profile_scratch_size or None
    function = ck.function
    metadata = ck.packed_metadata
    keep = (ck, run, launch)

    if len(tail) == 1:
        block = tail[0]

        def call(A, _launch=launch, _coop=cooperative, _scratch=scratch,
                 _function=function, _metadata=metadata, _grid=grid, _block=block,
                 _raw=raw, _device=device, _keep=keep):
            _launch(_coop, _grid, 1, 1, _raw(_device), _function, _scratch,
                    _metadata, None, None, None, A, _block)
    else:
        n, block = tail

        def call(A, _launch=launch, _coop=cooperative, _scratch=scratch,
                 _function=function, _metadata=metadata, _grid=grid, _n=n,
                 _block=block, _raw=raw, _device=device, _keep=keep):
            _launch(_coop, _grid, 1, 1, _raw(_device), _function, _scratch,
                    _metadata, None, None, None, A, _n, _block)

    return call


def _build_entry(A, n, key):
    """Compile once per (dtype, numel, device) and cache one launch closure."""
    block, warps = _pick_tile(A, n)
    masked = bool(n % block)
    if masked:
        grid = triton.cdiv(n, block)
        kernel, head = _log2_tail, (n,)
    else:
        grid = n // block
        kernel, head = _log2_flat, ()
    tail = head + (block,)
    device = key[2]
    raw = _stream_raw(device)

    def dispatch(A, _k=kernel, _g=(grid,), _h=head, _b=block, _w=warps):
        _k[_g](A, *_h, BLOCK=_b, num_warps=_w)

    entry = dispatch
    try:
        if masked:
            ck = kernel.warmup(A, n, BLOCK=block, num_warps=warps, grid=(1,))
        else:
            ck = kernel.warmup(A, BLOCK=block, num_warps=warps, grid=(1,))
        ck._init_handles()
        # arg_names covers every kernel parameter, constexprs included; the raw
        # call supplies the pointer plus `tail`.
        if ck.function is not None and len(ck.src.fn.arg_names) == 1 + len(tail):
            # Validate the pre-bound ABI once on a throwaway buffer of exactly
            # one tile, so the caller's argument never runs twice.
            probe = torch.empty(block, dtype=A.dtype, device=A.device)
            _bind_raw(ck, 1, tail, raw, device)(probe)
            entry = _bind_raw(ck, grid, tail, raw, device)
    except Exception:
        entry = dispatch
    _ENTRIES[key] = entry
    return entry


def _triton_run(A):
    n = A.numel()
    if n == 0:
        return A
    # The pre-bound launch bakes this pointer's 16-byte alignment; anything
    # else (odd strides, odd storage offsets) takes the strided path instead.
    if not A.is_contiguous() or (A.data_ptr() & 15):
        _run_strided(A, n)
        return A
    key = (A.dtype, n, A.get_device())
    entry = _ENTRIES.get(key)
    if entry is None:
        entry = _build_entry(A, n, key)
    entry(A)
    return A


run = _triton_run
