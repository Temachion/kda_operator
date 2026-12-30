"""Strict-Triton starter for value_selecting_reduction_backward (round 0 candidate).

Semantics: out[o, r, i] = grad[o, i] if idx[o, i] == r else 0, where the output
is viewed as (outer, red, inner) around `dim`.  Single-pass selection kernel,
one output tile per program (stage-1 ncu triage / stage-2 paired profiling:
grid=NT keeps all waves filled on the large cases), with a cached direct
launcher for the host-dispatch regime (small cases are host-bound).

This is the round-0 starter carried through stage 1 (ncu triage) and stage 2
(paired profiling); it is not the performance baseline (baseline.py holds the
pinned FlagGems implementation).
"""

import torch
import triton
import triton.language as tl

_MAX_PROGRAMS = 512
_TILE_ELEMS = 8192


@triton.jit
def _vsrb_inner1_kernel(
    out_ptr,
    g_ptr,
    i_ptr,
    OUTER: tl.constexpr,
    RED: tl.constexpr,
    GSO: tl.constexpr,
    ISO: tl.constexpr,
    NB: tl.constexpr,
    NT: tl.constexpr,
    BO: tl.constexpr,
    BR: tl.constexpr,
    EVEN_O: tl.constexpr,
    EVEN_R: tl.constexpr,
):
    """inner == 1: out[o, r] = grad[o] if idx[o] == r else 0, contiguous rows."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    ao = tl.arange(0, BO)
    ar = tl.arange(0, BR)
    for t in range(pid, NT, nprog):
        o = (t // NB) * BO + ao
        r = (t % NB) * BR + ar
        if EVEN_O:
            v = tl.load(i_ptr + o * ISO).to(tl.int32)
            g = tl.load(g_ptr + o * GSO)
        else:
            mo = o < OUTER
            v = tl.load(i_ptr + o * ISO, mask=mo, other=-1).to(tl.int32)
            g = tl.load(g_ptr + o * GSO, mask=mo, other=0.0)
        g2 = tl.broadcast_to(g[:, None], (BO, BR))
        val = tl.where(r[None, :] == v[:, None], g2, tl.zeros_like(g2))
        off = o[:, None] * RED + r[None, :]
        if EVEN_O and EVEN_R:
            tl.store(out_ptr + off, val)
        elif EVEN_R:
            tl.store(out_ptr + off, val, mask=(o < OUTER)[:, None])
        else:
            tl.store(out_ptr + off, val,
                     mask=(o < OUTER)[:, None] & (r[None, :] < RED))


@triton.jit
def _vsrb_general_kernel(
    out_ptr,
    g_ptr,
    i_ptr,
    n_elem,
    red,
    inner,
    gs_o,
    gs_i,
    is_o,
    is_i,
    n_tiles,
    BLOCK: tl.constexpr,
):
    """inner > 1 or non-collapsible strides: flat pass over contiguous output."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    a = tl.arange(0, BLOCK)
    ri = red * inner
    for t in range(pid, n_tiles, nprog):
        off = t * BLOCK + a
        m = off < n_elem
        o = off // ri
        rem = off % ri
        r = rem // inner
        i = rem % inner
        # grad/indices viewed as (outer, inner) with collapsed strides
        g = tl.load(g_ptr + o * gs_o + i * gs_i, mask=m, other=0.0)
        v = tl.load(i_ptr + o * is_o + i * is_i, mask=m, other=-1).to(tl.int32)
        val = tl.where(r == v, g, tl.zeros_like(g))
        tl.store(out_ptr + off, val, mask=m)


@triton.jit
def _vsrb_strided_general_kernel(
    out_ptr,
    g_ptr,
    i_ptr,
    n_elem,
    s0, s1, s2, s3, s4, s5, s6, s7,
    g0, g1, g2, g3, g4, g5, g6, g7,
    j0, j1, j2, j3, j4, j5, j6, j7,
    NDIM: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Arbitrary-rank layout: decompose the flat output index and gather.

    All metadata is passed as scalar kernel arguments (strict Triton: no
    host tensor construction).  Sys sizes/strides are padded to rank 8.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    a = tl.arange(0, BLOCK)
    for t in range(pid, tl.cdiv(n_elem, BLOCK), nprog):
        off = t * BLOCK + a
        m = off < n_elem
        remaining = off.to(tl.int64)
        goff = tl.zeros((BLOCK,), tl.int64)
        ioff = tl.zeros((BLOCK,), tl.int64)
        red_coord = tl.zeros((BLOCK,), tl.int64)
        for axis in tl.static_range(NDIM - 1, -1, -1):
            if axis == 0:
                size = s0; gs = g0; is_ = j0
            elif axis == 1:
                size = s1; gs = g1; is_ = j1
            elif axis == 2:
                size = s2; gs = g2; is_ = j2
            elif axis == 3:
                size = s3; gs = g3; is_ = j3
            elif axis == 4:
                size = s4; gs = g4; is_ = j4
            elif axis == 5:
                size = s5; gs = g5; is_ = j5
            elif axis == 6:
                size = s6; gs = g6; is_ = j6
            else:
                size = s7; gs = g7; is_ = j7
            coord = remaining % size
            remaining = remaining // size
            if axis == DIM:
                red_coord = coord
            else:
                goff += coord * gs
                ioff += coord * is_
        g = tl.load(g_ptr + goff, mask=m, other=0.0)
        v = tl.load(i_ptr + ioff, mask=m, other=-1).to(tl.int64)
        val = tl.where(red_coord == v, g, tl.zeros_like(g))
        tl.store(out_ptr + off, val, mask=m)


def _collapse(shape, stride):
    """Collapse a dim range into (size, stride) if it is affinely strided."""
    n = len(shape)
    if n == 0:
        return 1, 0
    size = 1
    st = 0
    for j in range(n - 1, -1, -1):
        sj = int(shape[j])
        if j == n - 1 or size == 1:
            st = int(stride[j])
            size = sj
        elif sj == 1:
            continue
        elif int(stride[j]) == st * size:
            size *= sj
        else:
            return None
    return size, st


def _lead_stride(shape, stride, d):
    """Collapsed stride of the leading `d` dims, or None when non-affine."""
    if d <= 0:
        return 0
    st = int(stride[d - 1])
    acc = int(shape[d - 1])
    for j in range(d - 2, -1, -1):
        sj = int(shape[j])
        if sj == 1:
            continue
        if acc == 1:
            st = int(stride[j])
            acc = sj
        elif int(stride[j]) == st * acc:
            acc *= sj
        else:
            return None
    return st


def _npow2(n):
    p = 1
    while p < n:
        p *= 2
    return p



# ---------------------------------------------------------------------------
# Host launch path (r2: the full call is host-dispatch bound on small cases)
# ---------------------------------------------------------------------------
# Measured: device kernel ~2us for 32x64x128 while the full call is ~16.7us;
# the ordinary Triton dispatch rebuilds the cache key and options on each call
# (cProfile: JITFunction.run ~15us/call).  Mirrors the delivered Ascend
# kernel's warmup/launch cache protocol with CUDA equivalents: cache the
# immutable launch plan per (kernel, pointer dtype tag, alignment class,
# constexpr geometry, device, dirty generation) and call the generated
# launcher directly with the current raw stream queried on every call.
try:  # same value as torch.cuda.current_stream().cuda_stream, far cheaper
    from torch._C import _cuda_getCurrentRawStream as _current_raw_stream
except Exception:  # pragma: no cover
    _current_raw_stream = None

_DTYPE_TAG = {}
for _name in ('float16', 'bfloat16', 'float32', 'float64', 'int8', 'uint8',
              'int16', 'int32', 'int64', 'bool'):
    try:
        _DTYPE_TAG[getattr(torch, _name)] = '*' + _name
    except AttributeError:  # pragma: no cover
        pass

_INNER1_PLANS = [None] * 64
_DIRTY = [0]  # bumped by the ordinary-dispatch fallback


def _stream(device):
    if _current_raw_stream is not None:
        return _current_raw_stream(device)
    return triton.runtime.driver.active.get_current_stream(device)


def _plan_slots(compiled):
    """Argument-independent launcher state of an immutable compiled artifact.

    Returns None for artifacts that must not be launched directly.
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


def _direct_launch(slots, gx, device, args):
    """One direct launch of an immutable artifact on the current stream."""
    launch, function, packed, annotations, signature, coop, pdl = slots[:7]
    launch(gx, 1, 1, _stream(device), function, coop, pdl, packed, None, None,
           None, None, None, annotations, signature, list(args))


def _fallback(kernel, grid, args):
    """Ordinary dispatch when no direct plan can be launched."""
    kernel[grid](*args)
    _DIRTY[0] += 1


# Single-entry hot cache for repeated shapes (r3): the resolved launch
# geometry (outer, red, gso, iso, tile, grid, flags, dtype tag, alignment,
# device) is immutable per specialization, so a repeated call can reuse the
# resolved direct-launch plan and skip recomputing metadata.  The current
# stream and the current pointers are queried/passed on every call; nothing
# tensor-derived is cached beyond the immutable geometry.
_HOT = [None]  # (key, slots, grid, outer, red, gso, iso, nb, nt, bo, br, even_o, even_r)


def _HOT_KEY(grad, indices, sizes, dim, keepdim):
    """Cheap identity of one call's immutable launch geometry.

    Includes sizes/dim/keepdim, dtypes, device, pointer alignment classes and
    the grad/indices shapes+strides and pointer chips; pointer addresses are
    NOT part of the key (a fresh tensor with the same geometry reuses the
    plan).  Zero-length and odd layouts are excluded by the resolver.
    """
    return (
        tuple(sizes), dim, keepdim,
        grad.dtype, indices.dtype, grad.device,
        grad.shape, grad.stride(), indices.shape, indices.stride(),
        grad.data_ptr() & 15, indices.data_ptr() & 15,
    )



def _resolve_inner1(grad, indices, sizes, dim, keepdim, out):
    """Resolve inner==1 geometry + direct plan for one call.

    Returns None when the call is not an inner==1 fast-path call; otherwise
    (key, slots_or_None, grid, geometry...) so the hot path can reuse it.
    Zero-element outputs are resolved with grid >= 1 and produce an empty
    store (all tiles masked), so the fast path is safe for them too.
    """
    nd = len(sizes)
    d = dim
    if d < 0:
        d += nd
    red = int(sizes[d])
    outer = 1
    for j in range(d):
        outer *= int(sizes[j])
    inner = 1
    for j in range(d + 1, nd):
        inner *= int(sizes[j])
    if inner != 1:
        return None
    gsh, gst = grad.shape, grad.stride()
    ish, ist = indices.shape, indices.stride()
    gso = _lead_stride(gsh, gst, d)
    iso = _lead_stride(ish, ist, d)
    if gso is None or iso is None:
        return None
    if red >= _TILE_ELEMS:
        br = _TILE_ELEMS
        bo = 1
    else:
        br = _npow2(red)
        bo = max(1, _TILE_ELEMS // br)
        cap = _npow2(outer)
        if bo > cap:
            bo = cap
    nb = (red + br - 1) // br
    nt = ((outer + bo - 1) // bo) * nb
    # Stage-2 paired profiling: one tile per program (grid=NT) lets the HW
    # scheduler fill all waves; the persistent cap serialized 16 tiles/program
    # on 8192x8192 (83.9us -> 80.9us kernel).  Cap only guards grid limits.
    grid = nt if nt < 65535 else 65535
    even_o = (outer % bo == 0)
    even_r = (red == br)
    tag = _DTYPE_TAG.get(grad.dtype)
    if tag is None:
        return None
    align = ('D' if grad.data_ptr() % 16 == 0 else '') + ('D' if indices.data_ptr() % 16 == 0 else '')
    device = grad.get_device()
    dirty = _DIRTY[0]
    lkey = (tag, align, outer, red, gso, iso, nb, nt, bo, br, even_o, even_r,
            device, dirty)
    idx = (hash((tag, align, outer, red, bo, br)) + dirty) & 63
    plan = _INNER1_PLANS[idx]
    if plan is not None and plan[0] == lkey:
        slots = plan[1]
    else:
        args = (out, grad, indices, outer, red, gso, iso, nb, nt, bo, br,
                even_o, even_r)
        slots = None
        try:
            compiled = _vsrb_inner1_kernel.warmup(*args, grid=(grid,))
            slots = _plan_slots(compiled) if compiled is not None else None
        except Exception:
            slots = None
        if slots is not None and not slots[7] and not slots[8]:
            _INNER1_PLANS[idx] = (lkey, slots)
        else:
            slots = None
    return (lkey, slots, grid, outer, red, gso, iso, nb, nt, bo, br,
            even_o, even_r)


def _launch_resolved(resolved, out, grad, indices):
    """Launch a resolved inner==1 plan, or fall back to ordinary dispatch."""
    (lkey, slots, grid, outer, red, gso, iso, nb, nt, bo, br,
     even_o, even_r) = resolved
    args = (out, grad, indices, outer, red, gso, iso, nb, nt, bo, br,
            even_o, even_r)
    if slots is None:
        _fallback(_vsrb_inner1_kernel, (grid,), args)
        return
    device = grad.get_device()
    _direct_launch(slots, grid, device, args)


def value_selecting_reduction_backward(
    grad: torch.Tensor,
    dim: int,
    indices: torch.Tensor,
    sizes,
    keepdim: bool,
) -> torch.Tensor:
    out = torch.empty(sizes, dtype=grad.dtype, device=grad.device)

    # Hot path (r2/r3): repeated (sizes, dim, keepdim, layout, dtype, align,
    # device) reuses the resolved direct-launch plan and skips metadata work.
    hot = _HOT[0]
    if hot is not None and hot[0] == _HOT_KEY(grad, indices, sizes, dim, keepdim):
        resolved = hot[1]
    else:
        resolved = _resolve_inner1(grad, indices, sizes, dim, keepdim, out)
        if resolved is not None:
            _HOT[0] = (_HOT_KEY(grad, indices, sizes, dim, keepdim), resolved)
        else:
            _HOT[0] = None
    if resolved is not None:
        _launch_resolved(resolved, out, grad, indices)
        return out

    nd = len(sizes)
    d = dim
    if d < 0:
        d += nd
    red = int(sizes[d])
    outer = 1
    for j in range(d):
        outer *= int(sizes[j])
    inner = 1
    for j in range(d + 1, nd):
        inner *= int(sizes[j])
    if outer * red * inner == 0:
        return out

    gsh, gst = grad.shape, grad.stride()
    ish, ist = indices.shape, indices.stride()

    n_elem = outer * red * inner
    lo, hi = (d, d + 1) if keepdim else (d, d)
    gl = _collapse(gsh[:lo], gst[:lo])
    gr = _collapse(gsh[hi:], gst[hi:])
    il = _collapse(ish[:lo], ist[:lo])
    ir = _collapse(ish[hi:], ist[hi:])
    if gl is not None and gr is not None and il is not None and ir is not None:
        nt = (n_elem + 255) // 256
        _vsrb_general_kernel[(nt if nt < 65535 else 65535,)](
            out, grad, indices,
            n_elem, red, inner, gl[1], gr[1], il[1], ir[1], nt,
            BLOCK=256,
        )
        return out

    # Arbitrary rank / non-affine strides: per-axis coordinates and strides.
    g_strides = list(gst)
    i_strides = list(ist)
    g_strides.insert(d, 0)
    i_strides.insert(d, 0)
    g_strides = g_strides[:nd] + [0] * (nd - len(g_strides))
    i_strides = i_strides[:nd] + [0] * (nd - len(i_strides))
    sizes_pad = [int(x) for x in sizes] + [1] * (8 - nd)
    g_pad = list(g_strides) + [0] * (8 - nd)
    i_pad = list(i_strides) + [0] * (8 - nd)
    nt = (n_elem + 255) // 256
    _vsrb_strided_general_kernel[(nt if nt < 65535 else 65535,)](
        out, grad, indices, n_elem,
        sizes_pad[0], sizes_pad[1], sizes_pad[2], sizes_pad[3],
        sizes_pad[4], sizes_pad[5], sizes_pad[6], sizes_pad[7],
        g_pad[0], g_pad[1], g_pad[2], g_pad[3], g_pad[4], g_pad[5], g_pad[6], g_pad[7],
        i_pad[0], i_pad[1], i_pad[2], i_pad[3], i_pad[4], i_pad[5], i_pad[6], i_pad[7],
        nd, d, 256,
    )
    return out


run = value_selecting_reduction_backward
