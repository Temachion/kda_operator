"""Strict-Triton starter for ``_conj_physical`` on RTX 5090 (round 0).

Semantics implemented against the CUDA ATen oracle:

* the result is a fresh tensor (never aliasing the input);
* for complex inputs the *logical* value is conjugated: with a lazy conjugate
  bit clear the imaginary lane is negated, with the bit set the stored value is
  copied unchanged (``conj(conj(x)) == x``);
* for real dtypes ``_conj_physical`` is an identity-but-fresh copy;
* the output preserves the input layout for dense inputs (transposed /
  channels-last keep their strides) and is contiguous for non-dense views
  (gappy slices, expanded views), matching ATen ``empty_like(preserve_format)``.

Kernels:

* ``_copy_flat_kernel`` — contiguous real-dtype copy (flat, masked);
* ``_conj_pair_kernel`` — contiguous complex conjugate over an interleaved
  ``(real, imag)`` float view, two loads/two stores per complex element
  (the FlagGems pair-kernel design used as the round-0 reference point);
* ``_strided_*_kernel`` — rank-generic strided path for arbitrary layouts,
  writing through the output's actual strides.

This is the round-0 starter, not the performance baseline (``baseline.py``
holds the pinned native-ATen + FlagGems baseline pool).
"""

import torch
import triton
import triton.language as tl

_TINY_MAX = 4096
_BLOCK_SMALL = 1024
_BLOCK_LARGE = 2048
_STRIDED_BLOCK = 256


@triton.jit
def _copy_flat_kernel(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    """Flat contiguous copy (real dtypes)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=mask), mask=mask)


@triton.jit
def _conj_pair_kernel(src_ptr, dst_ptr, n, NEG: tl.constexpr, BLOCK: tl.constexpr):
    """Interleaved complex-pair conjugate: ``n`` counts complex elements."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    base = offs * 2
    re = tl.load(src_ptr + base, mask=mask)
    im = tl.load(src_ptr + base + 1, mask=mask)
    if NEG:
        im = -im
    tl.store(dst_ptr + base, re, mask=mask)
    tl.store(dst_ptr + base + 1, im, mask=mask)


@triton.jit
def _strided_real_kernel(
    src_ptr, dst_ptr, n,
    s0, s1, s2, s3, s4, s5, s6, s7,
    a0, a1, a2, a3, a4, a5, a6, a7,
    b0, b1, b2, b3, b4, b5, b6, b7,
    BLOCK: tl.constexpr,
):
    """Rank-generic strided copy (sizes/src strides/dst strides padded at front)."""
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    rem = idx
    soff = tl.zeros_like(idx)
    doff = tl.zeros_like(idx)
    c = rem % s0
    rem = rem // s0
    soff += c * a0
    doff += c * b0
    c = rem % s1
    rem = rem // s1
    soff += c * a1
    doff += c * b1
    c = rem % s2
    rem = rem // s2
    soff += c * a2
    doff += c * b2
    c = rem % s3
    rem = rem // s3
    soff += c * a3
    doff += c * b3
    c = rem % s4
    rem = rem // s4
    soff += c * a4
    doff += c * b4
    c = rem % s5
    rem = rem // s5
    soff += c * a5
    doff += c * b5
    c = rem % s6
    rem = rem // s6
    soff += c * a6
    doff += c * b6
    c = rem % s7
    soff += c * a7
    doff += c * b7
    tl.store(dst_ptr + doff, tl.load(src_ptr + soff, mask=mask), mask=mask)


@triton.jit
def _strided_complex_kernel(
    src_ptr, dst_ptr, n,
    s0, s1, s2, s3, s4, s5, s6, s7,
    a0, a1, a2, a3, a4, a5, a6, a7,
    b0, b1, b2, b3, b4, b5, b6, b7,
    NEG: tl.constexpr, BLOCK: tl.constexpr,
):
    """Rank-generic strided complex conjugate over underlying real views.

    ``a*`` are source scalar strides and ``b*`` destination scalar strides,
    both in units of the underlying real dtype (already multiplied by 2).
    """
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    rem = idx
    soff = tl.zeros_like(idx)
    doff = tl.zeros_like(idx)
    c = rem % s0
    rem = rem // s0
    soff += c * a0
    doff += c * b0
    c = rem % s1
    rem = rem // s1
    soff += c * a1
    doff += c * b1
    c = rem % s2
    rem = rem // s2
    soff += c * a2
    doff += c * b2
    c = rem % s3
    rem = rem // s3
    soff += c * a3
    doff += c * b3
    c = rem % s4
    rem = rem // s4
    soff += c * a4
    doff += c * b4
    c = rem % s5
    rem = rem // s5
    soff += c * a5
    doff += c * b5
    c = rem % s6
    rem = rem // s6
    soff += c * a6
    doff += c * b6
    c = rem % s7
    soff += c * a7
    doff += c * b7
    re = tl.load(src_ptr + soff, mask=mask)
    im = tl.load(src_ptr + soff + 1, mask=mask)
    if NEG:
        im = -im
    tl.store(dst_ptr + doff, re, mask=mask)
    tl.store(dst_ptr + doff + 1, im, mask=mask)


def _block_for(n):
    return _BLOCK_SMALL if n <= _TINY_MAX else _BLOCK_LARGE


def _pad_front(values, fill):
    values = list(values)
    return [fill] * (8 - len(values)) + values


def _launch_strided(src, out, n, neg, is_complex, block):
    """Launch the rank-generic path; recurse over leading axes when rank > 8."""
    shape = list(src.shape)
    sstride = list(src.stride())
    dstride = list(out.stride())
    if len(shape) > 8:
        step = n // shape[0]
        for k in range(shape[0]):
            _launch_strided(src[k], out[k], step, neg, is_complex, block)
        return
    if len(shape) == 0:
        shape, sstride, dstride = [1], [0], [0]
    pad_s = _pad_front(shape, 1)
    pad_a = _pad_front(sstride, 0)
    pad_b = _pad_front(dstride, 0)
    grid = (triton.cdiv(n, block),)
    if is_complex:
        pad_a = [s * 2 for s in pad_a]
        pad_b = [s * 2 for s in pad_b]
        _strided_complex_kernel[grid](
            torch.view_as_real(src), torch.view_as_real(out), n,
            pad_s[0], pad_s[1], pad_s[2], pad_s[3],
            pad_s[4], pad_s[5], pad_s[6], pad_s[7],
            pad_a[0], pad_a[1], pad_a[2], pad_a[3],
            pad_a[4], pad_a[5], pad_a[6], pad_a[7],
            pad_b[0], pad_b[1], pad_b[2], pad_b[3],
            pad_b[4], pad_b[5], pad_b[6], pad_b[7],
            NEG=neg, BLOCK=block,
        )
    else:
        _strided_real_kernel[grid](
            src, out, n,
            pad_s[0], pad_s[1], pad_s[2], pad_s[3],
            pad_s[4], pad_s[5], pad_s[6], pad_s[7],
            pad_a[0], pad_a[1], pad_a[2], pad_a[3],
            pad_a[4], pad_a[5], pad_a[6], pad_a[7],
            pad_b[0], pad_b[1], pad_b[2], pad_b[3],
            pad_b[4], pad_b[5], pad_b[6], pad_b[7],
            BLOCK=block,
        )


def run(input):
    n = input.numel()
    has_bit = input.is_conj()
    is_complex = input.is_complex()
    out = torch.empty_like(input)
    if n == 0:
        return out

    contig = input.is_contiguous()
    if is_complex:
        src = input.conj() if has_bit else input
        neg = not has_bit
        if contig:
            block = _block_for(n)
            _conj_pair_kernel[(triton.cdiv(n, block),)](
                torch.view_as_real(src), torch.view_as_real(out),
                n, NEG=neg, BLOCK=block,
            )
            return out
        _launch_strided(src, out, n, neg, True, _STRIDED_BLOCK)
        return out

    if contig:
        block = _block_for(n)
        _copy_flat_kernel[(triton.cdiv(n, block),)](input, out, n, BLOCK=block)
        return out
    _launch_strided(input, out, n, False, False, _STRIDED_BLOCK)
    return out
