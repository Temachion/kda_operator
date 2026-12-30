# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Strict Triton in-place radians-to-degrees (CUDA).

Port of the Ascend strict-Triton delivery (source sha256 5e47796a38a4...) to the
NVIDIA backend: the Ascend stream getter, tile constants and warmup/launcher
cache protocol are replaced by their CUDA equivalents.

Device side: one program covers one flat tile over contiguous storage. The
tile size is dtype-dependent (1024 fp32/fp64 elements, 2048 fp16/bf16) so a
program moves a few KiB; the count and tile are compile-time constants so full
tiles carry no mask, and a partial final tile is a separate specialization.
Non-contiguous views use a bounded-rank (<=8) generic strided kernel whose
strides/shape are passed as scalars; leading axes above rank 8 are peeled with
zero-copy views.

Host side: the ordinary Triton 3.8 dispatch rebuilds options and the JIT key on
every call (~10 us CPU). This module classifies the call itself (pointer type,
16-byte alignment class, constexpr values, device), looks the immutable launch
plan up in a bounded direct-mapped cache, and calls the generated launcher
directly with the current stream queried on every call. A cold call compiles
through the ordinary JIT (warmup only compiles) and executes exactly once.
No device work outside Triton: no torch fallback, no copies.
"""

import torch
import triton
import triton.language as tl

try:  # same value as torch.cuda.current_stream().cuda_stream, far cheaper
    from torch._C import _cuda_getCurrentRawStream as _current_raw_stream
except Exception:  # pragma: no cover
    _current_raw_stream = None

_INV = 57.29577951308232


@triton.jit
def _rad2deg_flat_kernel(x_ptr, N: tl.constexpr, BLOCK: tl.constexpr,
                         FULL: tl.constexpr):
    """Contiguous flat tile; N and BLOCK are constexpr (fixed device ABI)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if FULL:
        x = tl.load(x_ptr + offs)
        tl.store(x_ptr + offs, (x.to(tl.float32) * 57.29577951308232).to(x.dtype))
    else:
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask)
        tl.store(x_ptr + offs, (x.to(tl.float32) * 57.29577951308232).to(x.dtype),
                 mask=mask)


@triton.jit
def _rad2deg_strided_kernel(
    x_ptr, n_elements,
    s0, s1, s2, s3, s4, s5, s6, s7,
    t0, t1, t2, t3, t4, t5, t6, t7,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Rank <= 8 in-place scaling over a strided view.

    A linear index over the logical element order is decomposed into the
    multi-index (last axis fastest) and recombined with the storage strides,
    so every store lands on the element that was read.
    """
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_elements
    rem = idx
    off = tl.zeros_like(idx)

    if NDIM >= 1:
        off += (rem % s7) * t7
        rem = rem // s7
    if NDIM >= 2:
        off += (rem % s6) * t6
        rem = rem // s6
    if NDIM >= 3:
        off += (rem % s5) * t5
        rem = rem // s5
    if NDIM >= 4:
        off += (rem % s4) * t4
        rem = rem // s4
    if NDIM >= 5:
        off += (rem % s3) * t3
        rem = rem // s3
    if NDIM >= 6:
        off += (rem % s2) * t2
        rem = rem // s2
    if NDIM >= 7:
        off += (rem % s1) * t1
        rem = rem // s1
    if NDIM >= 8:
        off += (rem % s0) * t0

    x = tl.load(x_ptr + off, mask=mask)
    tl.store(x_ptr + off, (x.to(tl.float32) * 57.29577951308232).to(x.dtype),
             mask=mask)


# ---------------------------------------------------------------------------
# Host launch path
# ---------------------------------------------------------------------------
# Type spelling used by Triton's specialization: "*<elem>" per pointer dtype.
_DTYPE_TAG = {}
for _name in ('float16', 'bfloat16', 'float32', 'float64', 'int8', 'uint8',
              'int16', 'int32', 'int64', 'bool'):
    try:
        _DTYPE_TAG[getattr(torch, _name)] = '*' + _name
    except AttributeError:  # pragma: no cover
        pass

# Fast-path table: dtype -> (elements per program, Triton type tag).  A single
# lookup replaces the separate _tile_for call and _DTYPE_TAG lookup in run().
_FLAT_CFG = {}
for _dtype in (torch.float16, torch.bfloat16):
    _FLAT_CFG[_dtype] = (2048, '*' + str(_dtype).split('.')[-1])
for _dtype in (torch.float32, torch.float64):
    _FLAT_CFG[_dtype] = (1024, '*' + str(_dtype).split('.')[-1])

# FLAT kernel: (tuple, tag, align, n, block, full, device, dirty) ->
#              (launch, function, packed, annotations, signature, coop, pdl,
#               gx, global_scratch, profile_scratch)
# STRIDED kernel: (tuple, tag, align, n, block, ndim, device, dirty) -> same.
# Direct-mapped and bounded: a stale or evicted entry can only cost a
# recompile of the same immutable artifact, never a wrong launch.
_FLAT_PLANS = [None] * 32
_STRIDED_PLANS = [None] * 32
_DIRTY = [0, 0]  # bumped by the ordinary-dispatch fallback (recompiles plans)


def _tile_for(dtype):
    """Elements per program: a few KiB. Larger tiles measurably slow this path."""
    if dtype == torch.float32 or dtype == torch.float64:
        return 1024
    return 2048


def _stream():
    if _current_raw_stream is not None:
        return _current_raw_stream(-1)
    return triton.runtime.driver.active.get_current_stream(
        triton.runtime.driver.active.get_current_device())


def _plan_slots(compiled):
    """Argument-independent launcher state of an ordinary compiled artifact.

    Returns None for artifacts that must not be launched directly
    (compile-only, tensor registration, instrumentation/debug modes).
    """
    launcher = compiled.run
    for name in ('compile_only', 'is_compile_only', 'enable_msprof_register_tensor',
                 'enable_tensor_register'):
        if getattr(launcher, name, None):
            return None
    if getattr(launcher, 'instrumentation_mode', ''):
        return None
    launch = getattr(launcher, 'launch', None)
    function = getattr(compiled, 'function', None)
    packed = getattr(compiled, 'packed_metadata', None)
    if launch is None or function is None or packed is None:
        return None
    return (launch, function, packed,
            launcher.arg_annotations, launcher.kernel_signature,
            launcher.launch_cooperative_grid, launcher.launch_pdl,
            getattr(launcher, 'global_scratch_size', 0),
            getattr(launcher, 'profile_scratch_size', 0))


def _launch(slots, gx, args):
    """One direct launch of an immutable artifact on the current stream.

    Mirrors the argument-independent parts of Triton's generated launcher: this
    backend reports no global/profile scratch and no cooperative grid for these
    kernels, and a non-zero scratch requirement declines the fast path.
    """
    launch, function, packed, annotations, signature, coop, pdl = slots[:7]
    launch(gx, 1, 1, _stream(), function, coop, pdl, packed, None, None,
           None, None, None, annotations, signature, list(args))


def _compile(kernel, args, grid):
    """Cold call: ordinary JIT compiles (no execution), so the artifact can be
    launched once below. Returns the plan slots or None."""
    compiled = kernel.warmup(*args, grid=grid)
    if compiled is None:
        return None
    return _plan_slots(compiled)


def _fallback(kernel, grid, args):
    """Ordinary dispatch: the one execution when no plan can be launched."""
    kernel[grid](*args)
    _DIRTY[0] += 1
    _DIRTY[1] += 1


def _plan(kernel, slot_cache, tag, align, cs, device, grid, args):
    """Find or build the plan for this specialization; launch it once."""
    dirty = _DIRTY[0] if kernel is _rad2deg_flat_kernel else _DIRTY[1]
    if kernel is _rad2deg_flat_kernel:
        n, block, full = cs
        key = (kernel, tag, align, n, block, full, device, dirty)
    else:
        # Arbitrary strides and offsets define the access map, not just n/rank.
        n, rank, block, layout = cs
        key = (kernel, tag, align, n, block, rank, layout, device, dirty)
    index = ((hash(tag) + (align == 'D') + 2 * (n.bit_length() % 3)
              + 3 * device + dirty) & 31)
    plan = slot_cache[index]
    if plan is not None and plan[0] == key:
        _launch(plan[1], grid[0], args)
        return
    slots = None
    try:
        slots = _compile(kernel, args, grid)
    except Exception:
        slots = None
    if slots is None or slots[7] or slots[8]:
        _fallback(kernel, grid, args)
        return
    slot_cache[index] = (key, slots)
    _launch(slots, grid[0], args)


def _run_flat(a, n):
    block = _tile_for(a.dtype)
    tag = _DTYPE_TAG.get(a.dtype)
    if tag is None:  # exotic dtype: stay on the ordinary dispatch
        _fallback(_rad2deg_flat_kernel, (-(-n // block),),
                  (a, n, block, -(-n // block) * block == n))
        return
    nprog = -(-n // block)
    full = nprog * block == n
    align = 'D' if a.data_ptr() % 16 == 0 else ''
    _plan(_rad2deg_flat_kernel, _FLAT_PLANS, tag, align, (n, block, full),
          a.get_device(), (nprog,), (a, n, block, full))


def _run_view(a):
    """In-place scaling over a view with arbitrary strides and offset."""
    if a.is_contiguous():
        if a.numel():
            _run_flat(a, a.numel())
        return
    shape = list(a.shape)
    strides = list(a.stride())
    # Leading axes above the kernel's unroll width are peeled with views.
    if len(shape) > 8:
        for k in range(shape[0]):
            _run_view(a[k])
        return
    n = a.numel()
    block = _tile_for(a.dtype)
    tag = _DTYPE_TAG.get(a.dtype)
    rank = len(shape)
    layout = (tuple(shape), tuple(strides))
    if tag is None:
        _fallback(_rad2deg_strided_kernel, (-(-n // block),),
                  _strided_args(a, n, shape, strides, block))
        return
    align = 'D' if a.data_ptr() % 16 == 0 else ''
    _plan(_rad2deg_strided_kernel, _STRIDED_PLANS, tag, align,
          (n, rank, block, layout), a.get_device(), (-(-n // block),),
          _strided_args(a, n, shape, strides, block))


def _strided_args(a, n, shape, strides, block):
    rank = len(shape)
    pad_s = [1] * 8
    pad_t = [0] * 8
    for d in range(rank):
        pad_s[8 - rank + d] = shape[d]
        pad_t[8 - rank + d] = strides[d]
    return (a, n,
            pad_s[0], pad_s[1], pad_s[2], pad_s[3],
            pad_s[4], pad_s[5], pad_s[6], pad_s[7],
            pad_t[0], pad_t[1], pad_t[2], pad_t[3],
            pad_t[4], pad_t[5], pad_t[6], pad_t[7],
            rank, block)


# ---------------------------------------------------------------------------
# Single-entry hot path for the host-dispatch regime
# ---------------------------------------------------------------------------
# On this device the flat kernel moves a few KiB in 1.6-2.0 us, while the full
# call is ~5.5 us: the ordinary Python helper chain (_run_flat -> _plan ->
# _launch) and repeated attribute lookups are the limiter for 9 of the 12
# contract cases.  The 32-way plan table below already bypasses the Triton
# driver; this last layer removes the remaining helper-call chain from the hot
# call: one tuple compare against the previous specialization, then the
# generated launcher directly.
#
# The hot key is (n, block, align_class, dtype_tag, device, dirty_generation)
# -- dtype tag and device are part of it (an earlier draft omitted the tag and
# cross-dtype reuse was caught by the alignment-sequence check).  _DIRTY is
# bumped by every ordinary-dispatch fallback, so a stale plan is never launched
# against a differently compiled artifact.  The current stream is still queried
# on every call and the current pointer passed each call: no tensor, pointer or
# stream is cached.
_HOT = [None]  # (key, launch, function, packed, annotations, signature, coop, pdl)


def _hot_refresh(a, n, block, full, tag, align, device):
    """Rebuild the single-entry hot cache from the 32-way plan table."""
    dirty = _DIRTY[0]
    key = (_rad2deg_flat_kernel, tag, align, n, block, full, device, dirty)
    idx = ((hash(tag) + (align == 'D') + 2 * (n.bit_length() % 3)
            + 3 * device + dirty) & 31)
    plan = _FLAT_PLANS[idx]
    if plan is not None and plan[0] == key:
        s = plan[1]
        _HOT[0] = ((n, block, align, tag, device, dirty),
                   s[0], s[1], s[2], s[3], s[4], s[5], s[6])
    else:
        # No plan for this specialization (e.g. ordinary-dispatch fallback):
        # drop any stale entry so the next call re-enters the full path.
        _HOT[0] = None


# Module-local aliases: the hot path is the measured limiter on 9 of the 12
# contract cases (device work 1.6-2.0 us vs 4.5 us full call), so the globals
# it touches are bound once here instead of resolved through the module dict
# on every call.
_run_flat_hot = _run_flat
_run_view_hot = _run_view
_hot_refresh_hot = _hot_refresh
_cfg_get = _FLAT_CFG.get
if _current_raw_stream is not None:
    _raw_stream = _current_raw_stream
else:  # pragma: no cover
    def _raw_stream(device):
        return triton.runtime.driver.active.get_current_stream(device)
_hot_cell = _HOT
_dirty_cell = _DIRTY


def run(A):
    n = A.numel()
    if not n:
        return A
    if A.is_contiguous():
        cfg = _cfg_get(A.dtype)
        if cfg is None:  # exotic dtype: ordinary dispatch path
            _run_flat_hot(A, n)
            return A
        block = cfg[0]
        align = 'D' if A.data_ptr() % 16 == 0 else ''
        device = A.get_device()
        hot = _hot_cell[0]
        if (hot is not None
                and hot[0] == (n, block, align, cfg[1], device, _dirty_cell[0])):
            nprog = (n + block - 1) // block
            _, launch, function, packed, annotations, signature, coop, pdl = hot
            launch(nprog, 1, 1, _raw_stream(device),
                   function, coop, pdl, packed, None, None, None, None, None,
                   annotations, signature, [A, n, block, nprog * block == n])
            return A
        nprog = (n + block - 1) // block
        _run_flat_hot(A, n)
        _hot_refresh_hot(A, n, block, nprog * block == n, cfg[1], align, device)
        return A
    _run_view_hot(A)
    return A
