"""Strict-Triton ``_conj_physical`` starter on Hygon BW1000 (DCU).

Round-0 candidate for the trusted ``_conj_physical`` task.  The contract
(oracle = ``torch.ops.aten._conj_physical`` on the target):

* returns a **fresh** tensor (never aliases or returns the input), with the
  ``preserve_format`` layout ATen produces (dense inputs keep their strides,
  non-dense views materialise contiguous);
* conjugates the *logical* value: for complex inputs a clear conjugate bit means
  ``output = conj(storage)`` (negate imaginary) and a set bit means
  ``output = storage`` (the bit cancels the negation); the output conjugate bit
  is always clear;
* for real dtypes the conjugate is the identity but a physical copy is still
  required;
* reads the input through its real strides, writes the output through its own
  strides, works on any current stream, empty tensors and 0-d scalars.

This starter is deliberately the straightforward FlagGems-style element-lane
Triton implementation: contiguous real inputs copy in element-width integer
lanes, contiguous complex inputs copy the interleaved real/imag float stream and
negate odd lanes, and non-contiguous layouts use a rank-generic strided kernel.
Everything is launched through the ordinary Triton kernel metacall.
"""
import torch
import triton
import triton.language as tl

_BLOCK = 1024
_NUM_WARPS = 4

_LANE_BYTES = {
    torch.int8: 1,
    torch.int16: 2,
    torch.int32: 4,
    torch.int64: 8,
    torch.float32: 4,
    torch.float64: 8,
}
_REAL_LANE = {
    torch.bool: torch.int8,
    torch.int8: torch.int8,
    torch.uint8: torch.int8,
    torch.int16: torch.int16,
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
    torch.int32: torch.int32,
    torch.float32: torch.int32,
    torch.int64: torch.int64,
    torch.float64: torch.int64,
}


@triton.jit(do_not_specialize=["n"])
def _copy_flat_kernel(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=mask), mask=mask)


@triton.jit(do_not_specialize=["n"])
def _conj_pair_kernel(src_ptr, dst_ptr, n, NEG: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(src_ptr + offs, mask=mask)
    if NEG:
        v = tl.where((offs & 1) == 1, -v, v)
    tl.store(dst_ptr + offs, v, mask=mask)


@triton.jit(do_not_specialize=["n", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
                               "is0", "is1", "is2", "is3", "is4", "is5", "is6", "is7",
                               "os0", "os1", "os2", "os3", "os4", "os5", "os6", "os7",
                               "base_in", "base_out"])
def _copy_strided_kernel(
    src_ptr, dst_ptr, n,
    s0, s1, s2, s3, s4, s5, s6, s7,
    is0, is1, is2, is3, is4, is5, is6, is7,
    os0, os1, os2, os3, os4, os5, os6, os7,
    base_in, base_out,
    NDIM: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    rem = idx
    in_off = tl.zeros_like(idx)
    out_off = tl.zeros_like(idx)
    if NDIM >= 1:
        c = rem % s7
        rem = rem // s7
        in_off += c * is7
        out_off += c * os7
    if NDIM >= 2:
        c = rem % s6
        rem = rem // s6
        in_off += c * is6
        out_off += c * os6
    if NDIM >= 3:
        c = rem % s5
        rem = rem // s5
        in_off += c * is5
        out_off += c * os5
    if NDIM >= 4:
        c = rem % s4
        rem = rem // s4
        in_off += c * is4
        out_off += c * os4
    if NDIM >= 5:
        c = rem % s3
        rem = rem // s3
        in_off += c * is3
        out_off += c * os3
    if NDIM >= 6:
        c = rem % s2
        rem = rem // s2
        in_off += c * is2
        out_off += c * os2
    if NDIM >= 7:
        c = rem % s1
        rem = rem // s1
        in_off += c * is1
        out_off += c * os1
    if NDIM >= 8:
        c = rem % s0
        in_off += c * is0
        out_off += c * os0
    in_off += base_in
    out_off += base_out
    tl.store(dst_ptr + out_off, tl.load(src_ptr + in_off, mask=mask), mask=mask)


@triton.jit(do_not_specialize=["n", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
                               "is0", "is1", "is2", "is3", "is4", "is5", "is6", "is7",
                               "os0", "os1", "os2", "os3", "os4", "os5", "os6", "os7",
                               "base_in", "base_out"])
def _conj_strided_kernel(
    src_ptr, dst_ptr, n,
    s0, s1, s2, s3, s4, s5, s6, s7,
    is0, is1, is2, is3, is4, is5, is6, is7,
    os0, os1, os2, os3, os4, os5, os6, os7,
    base_in, base_out,
    NEG: tl.constexpr, NDIM: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    rem = idx
    in_off = tl.zeros_like(idx)
    out_off = tl.zeros_like(idx)
    if NDIM >= 1:
        c = rem % s7
        rem = rem // s7
        in_off += c * is7
        out_off += c * os7
    if NDIM >= 2:
        c = rem % s6
        rem = rem // s6
        in_off += c * is6
        out_off += c * os6
    if NDIM >= 3:
        c = rem % s5
        rem = rem // s5
        in_off += c * is5
        out_off += c * os5
    if NDIM >= 4:
        c = rem % s4
        rem = rem // s4
        in_off += c * is4
        out_off += c * os4
    if NDIM >= 5:
        c = rem % s3
        rem = rem // s3
        in_off += c * is3
        out_off += c * os3
    if NDIM >= 6:
        c = rem % s2
        rem = rem // s2
        in_off += c * is2
        out_off += c * os2
    if NDIM >= 7:
        c = rem % s1
        rem = rem // s1
        in_off += c * is1
        out_off += c * os1
    if NDIM >= 8:
        c = rem % s0
        in_off += c * is0
        out_off += c * os0
    in_off += base_in
    out_off += base_out
    re = tl.load(src_ptr + in_off, mask=mask)
    im = tl.load(src_ptr + in_off + 1, mask=mask)
    if NEG:
        im = -im
    tl.store(dst_ptr + out_off, re, mask=mask)
    tl.store(dst_ptr + out_off + 1, im, mask=mask)


def _storage_view(t, lane_dtype, length):
    """1-D view of ``t``'s storage from its storage_offset in ``lane_dtype``."""
    lane_bytes = _LANE_BYTES.get(lane_dtype)
    if lane_bytes is None:
        lane_bytes = torch.empty(0, dtype=lane_dtype).element_size()
    elem = t.element_size()
    offset_lanes = (t.storage_offset() * elem) // lane_bytes
    view = torch.empty(0, dtype=lane_dtype, device=t.device)
    view.set_(t.untyped_storage(), offset_lanes, (length,))
    return view


def _real_lane(dtype):
    lane = _REAL_LANE.get(dtype)
    if lane is None:
        size = torch.empty(0, dtype=dtype).element_size()
        lane = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[size]
    return lane


def _merge_dims(shape, in_strides, out_strides):
    kept = [(s, i, o) for s, i, o in zip(shape, in_strides, out_strides) if s != 1]
    shape = [k[0] for k in kept]
    in_strides = [k[1] for k in kept]
    out_strides = [k[2] for k in kept]
    i = len(shape) - 2
    while i >= 0:
        if (in_strides[i] == in_strides[i + 1] * shape[i + 1]
                and out_strides[i] == out_strides[i + 1] * shape[i + 1]):
            shape[i] = shape[i] * shape[i + 1]
            in_strides[i] = in_strides[i + 1]
            out_strides[i] = out_strides[i + 1]
            del shape[i + 1]
            del in_strides[i + 1]
            del out_strides[i + 1]
        i -= 1
    return shape, in_strides, out_strides


def _launch_strided(src, dst, n, shape, in_strides, out_strides,
                    base_in, base_out, kind, neg):
    while len(shape) > 8:
        s0 = shape[0]
        is0 = in_strides[0]
        os0 = out_strides[0]
        sub_shape = shape[1:]
        sub_in = in_strides[1:]
        sub_out = out_strides[1:]
        sub_n = 1
        for s in sub_shape:
            sub_n *= s
        for i in range(s0):
            _launch_strided(src, dst, sub_n, sub_shape, sub_in, sub_out,
                            base_in + i * is0, base_out + i * os0, kind, neg)
        return
    rank = len(shape)
    sizes = [1] * 8
    pin = [0] * 8
    pout = [0] * 8
    for d in range(rank):
        sizes[8 - rank + d] = shape[d]
        pin[8 - rank + d] = in_strides[d]
        pout[8 - rank + d] = out_strides[d]
    grid = (triton.cdiv(n, _BLOCK),)
    if kind == "complex":
        _conj_strided_kernel[grid](
            src, dst, n,
            sizes[0], sizes[1], sizes[2], sizes[3],
            sizes[4], sizes[5], sizes[6], sizes[7],
            pin[0], pin[1], pin[2], pin[3], pin[4], pin[5], pin[6], pin[7],
            pout[0], pout[1], pout[2], pout[3], pout[4], pout[5], pout[6], pout[7],
            base_in, base_out,
            NEG=neg, NDIM=rank, BLOCK=_BLOCK, num_warps=_NUM_WARPS,
        )
    else:
        _copy_strided_kernel[grid](
            src, dst, n,
            sizes[0], sizes[1], sizes[2], sizes[3],
            sizes[4], sizes[5], sizes[6], sizes[7],
            pin[0], pin[1], pin[2], pin[3], pin[4], pin[5], pin[6], pin[7],
            pout[0], pout[1], pout[2], pout[3], pout[4], pout[5], pout[6], pout[7],
            base_in, base_out,
            NDIM=rank, BLOCK=_BLOCK, num_warps=_NUM_WARPS,
        )


def run(input):
    out = torch.empty_like(input)
    n = input.numel()
    if n == 0:
        return out
    has_bit = input.is_conj()
    if input.is_complex():
        real_dtype = torch.float64 if input.element_size() == 16 else torch.float32
        if input.is_contiguous():
            nf = n + n
            src = _storage_view(input, real_dtype, nf)
            dst = _storage_view(out, real_dtype, nf)
            _conj_pair_kernel[(triton.cdiv(nf, _BLOCK),)](
                src, dst, nf, NEG=(not has_bit), BLOCK=_BLOCK, num_warps=_NUM_WARPS,
            )
            return out
        shape = list(input.shape)
        in_strides = [s * 2 for s in input.stride()]
        out_strides = [s * 2 for s in out.stride()]
        span_in = 1 + sum((sz - 1) * st for sz, st in zip(shape, input.stride()))
        span_out = 1 + sum((sz - 1) * st for sz, st in zip(shape, out.stride()))
        src = _storage_view(input, real_dtype, 2 * span_in)
        dst = _storage_view(out, real_dtype, 2 * span_out)
        shape, in_strides, out_strides = _merge_dims(shape, in_strides, out_strides)
        _launch_strided(src, dst, n, shape, in_strides, out_strides,
                        0, 0, "complex", not has_bit)
        return out
    lane = _real_lane(input.dtype)
    if input.is_contiguous():
        src = _storage_view(input, lane, n)
        dst = _storage_view(out, lane, n)
        _copy_flat_kernel[(triton.cdiv(n, _BLOCK),)](
            src, dst, n, BLOCK=_BLOCK, num_warps=_NUM_WARPS,
        )
        return out
    shape = list(input.shape)
    in_strides = list(input.stride())
    out_strides = list(out.stride())
    span_in = 1 + sum((sz - 1) * st for sz, st in zip(shape, input.stride()))
    span_out = 1 + sum((sz - 1) * st for sz, st in zip(shape, out.stride()))
    src = _storage_view(input, lane, span_in)
    dst = _storage_view(out, lane, span_out)
    shape, in_strides, out_strides = _merge_dims(shape, in_strides, out_strides)
    _launch_strided(src, dst, n, shape, in_strides, out_strides,
                    0, 0, "real", False)
    return out
