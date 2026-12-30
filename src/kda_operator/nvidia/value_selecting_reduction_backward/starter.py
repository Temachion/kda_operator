"""Strict-Triton starter for value_selecting_reduction_backward (round 0 candidate).

Semantics: out[o, r, i] = grad[o, i] if idx[o, i] == r else 0, where the output
is viewed as (outer, red, inner) around `dim`.  This starter mirrors the
delivered Ascend kernel design: one persistent kernel that writes the whole
output in a single pass over the output tensor.

It is the round-0 candidate, not a performance baseline (the pinned FlagGems
implementation lives in baseline.py).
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


def value_selecting_reduction_backward(
    grad: torch.Tensor,
    dim: int,
    indices: torch.Tensor,
    sizes,
    keepdim: bool,
) -> torch.Tensor:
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

    out = torch.empty(sizes, dtype=grad.dtype, device=grad.device)
    if outer * red * inner == 0:
        return out

    gsh, gst = grad.shape, grad.stride()
    ish, ist = indices.shape, indices.stride()
    gso = iso = None
    if inner == 1:
        gso = _lead_stride(gsh, gst, d)
        iso = _lead_stride(ish, ist, d)

    # inner == 1 fast path requires contiguous rows over the non-reduced
    # coordinates: grad/indices row stride must equal the collapsed inner
    # stride (or the tensors must be dense).  Otherwise fall through to the
    # general strided path (handles permuted/sliced views).
    if gso is not None and iso is not None and inner == 1:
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
        _vsrb_inner1_kernel[(nt if nt < _MAX_PROGRAMS else _MAX_PROGRAMS,)](
            out, grad, indices,
            outer, red, gso, iso, nb, nt, bo, br,
            (outer % bo == 0), (red == br),
        )
        return out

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
    # Grad/indices carry the sample shape (dim removed when keepdim=False or
    # the reduced dim replaced by 1 when keepdim=True); pad zero strides for
    # the reduced axis so all three index spaces share `sizes`.
    nd = len(sizes)
    g_strides = list(gst)
    i_strides = list(ist)
    if keepdim:
        g_strides.insert(d, 0)
        i_strides.insert(d, 0)
    else:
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
