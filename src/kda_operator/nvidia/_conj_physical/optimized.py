"""Strict-Triton ``_conj_physical`` for RTX 5090 (stage 2, paired-profiling run).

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

* ``_copy_flat_kernel`` — contiguous real-dtype flat copy;
* ``_conj_i64_kernel`` — contiguous complex64/128 conjugate over the integer
  storage lanes (complex64: one int64 lane per complex, XOR bit 63 when NEG;
  complex128: two int64 lanes per complex, XOR bit 63 on odd lanes when NEG);
* ``_conj_flat_kernel`` — flat interleaved scalar fallback for rare complex
  dtypes;
* ``_strided_*_kernel`` — rank-generic strided path for arbitrary layouts.

Host path (stage 2, paired profiling): paired ncu showed the kernels are at
parity with the native ATen kernels while ordinary Triton dispatch adds
~7.5-9.9us to the full call.  Contiguous flat kernels therefore compile once per
specialization through ``kernel.warmup`` and cached immutable launchers are
called directly with this call's pointers and the current raw CUDA stream.  A
complex plan is compiled from ``view_as_real`` int64 carriers and launched with
the complex64/complex128 tensors themselves: the kernel only reads/writes the
underlying integer storage lanes, so per-call carrier views are unnecessary on
the hot path.  Only compiled artifacts
and metadata-keyed launch plans are cached; no tensor, data, result or stream is
cached, and the current stream and current pointers are supplied on every call.
Non-contiguous and rare-dtype paths keep ordinary Triton dispatch.

This is the strict-Triton candidate; ``baseline.py`` holds the pinned
native-ATen + FlagGems baseline pool.
"""

import torch
import triton
import triton.language as tl

try:  # same value as torch.cuda.current_stream().cuda_stream, much cheaper
    from torch._C import _cuda_getCurrentRawStream as _raw_stream
except Exception:  # pragma: no cover
    _raw_stream = None

_empty_like = torch.empty_like
_complex64 = torch.complex64
_complex128 = torch.complex128

_TINY_MAX = 4096
_COPY_BLOCK_SMALL = 1024
_COPY_BLOCK_LARGE = 512
_CONJ_BLOCK = 256
_STRIDED_BLOCK = 256
_COPY_WARPS = 4
_CONJ_WARPS = 4

# Immutable compiled-launch plans keyed by specialization; never tensor data.
_PLANS = {}
_HOT_REAL = [None]   # (dtype, n, align_in, align_out, dev, slots, grid, block)
_HOT_COMPLEX = [None]  # (dtype, lanes, neg, align_in, align_out, dev, slots, grid, block)


@triton.jit
def _copy_flat_kernel(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    """Flat contiguous copy (real dtypes)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=mask), mask=mask)


@triton.jit
def _conj_flat_kernel(src_ptr, dst_ptr, n, NEG: tl.constexpr, BLOCK: tl.constexpr):
    """Flat conjugate over the interleaved real/imag scalar stream.

    ``n`` counts scalar lanes (twice the complex element count), so even
    offsets hold real parts and odd offsets hold imaginary parts.  Negating
    only odd lanes keeps both load and store fully contiguous.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(src_ptr + offs, mask=mask)
    if NEG:
        v = tl.where((offs & 1) == 1, -v, v)
    tl.store(dst_ptr + offs, v, mask=mask)


@triton.jit
def _conj_i64_kernel(
    src_ptr, dst_ptr, n,
    NEG: tl.constexpr, ODD_ONLY: tl.constexpr, BLOCK: tl.constexpr,
):
    """Conjugate contiguous complex storage as int64 lanes.

    complex64 occupies one int64 per element (imaginary sign is bit 63), so
    NEG XORs every lane.  complex128 occupies two int64 lanes per element
    (real then imaginary), so NEG XORs only odd lanes.  The sign flip is exact
    for finite values and signed zeroes and avoids per-float select/predication.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(src_ptr + offs, mask=mask)
    if NEG:
        if ODD_ONLY:
            v = tl.where((offs & 1) == 1, v ^ (-9223372036854775808), v)
        else:
            v = v ^ (-9223372036854775808)
    tl.store(dst_ptr + offs, v, mask=mask)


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


def _stream(device):
    """Current raw CUDA stream handle for the live stream on ``device``."""
    if _raw_stream is not None:
        return _raw_stream(device)
    return triton.runtime.driver.active.get_current_stream(device)


def _plan_slots(compiled):
    """Argument-independent launcher state of an immutable compiled artifact."""
    launcher = compiled.run
    for name in ("compile_only", "is_compile_only", "enable_msprof_register_tensor",
                 "enable_tensor_register"):
        if getattr(launcher, name, None):
            return None
    if getattr(launcher, "instrumentation_mode", ""):
        return None
    if getattr(launcher, "global_scratch_size", 0) or getattr(launcher, "profile_scratch_size", 0):
        return None
    launch = getattr(launcher, "launch", None)
    function = getattr(compiled, "function", None)
    packed = getattr(compiled, "packed_metadata", None)
    if launch is None or function is None or packed is None:
        return None
    return (
        launch, function, launcher.launch_cooperative_grid, launcher.launch_pdl,
        packed, launcher.arg_annotations, launcher.kernel_signature,
    )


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


def _build_copy_plan(dtype, input, out, n, ain, aout, dev):
    """Resolve/create and cache the contiguous real copy direct plan."""
    block = _COPY_BLOCK_SMALL if n <= _TINY_MAX else _COPY_BLOCK_LARGE
    grid = (n + block - 1) // block
    key = (0, dtype, n, block, ain, aout, dev)
    cached = _PLANS.get(key)
    if cached is None:
        compiled = _copy_flat_kernel.warmup(
            input, out, n, block,
            grid=(grid,), num_warps=_COPY_WARPS,
        )
        slots = _plan_slots(compiled)
        if slots is None:
            return None, grid, block
        cached = (slots, grid, block)
        _PLANS[key] = cached
    return cached


def _build_conj_plan(dtype, src, out, lanes, neg, odd, ain, aout, dev):
    """Resolve/create and cache the contiguous complex conjugate direct plan.

    The plan is compiled with int64 carriers (view_as_real().view(int64)), then
    the complex tensors themselves are launched against it as raw storage.
    """
    block = _CONJ_BLOCK
    grid = (lanes + block - 1) // block
    key = (1, dtype, lanes, block, neg, odd, ain, aout, dev)
    cached = _PLANS.get(key)
    if cached is None:
        src_carrier = torch.view_as_real(src)
        src_carrier = src_carrier.view(torch.int64)
        out_carrier = torch.view_as_real(out)
        out_carrier = out_carrier.view(torch.int64)
        compiled = _conj_i64_kernel.warmup(
            src_carrier, out_carrier,
            lanes, NEG=neg, ODD_ONLY=odd, BLOCK=block,
            grid=(grid,), num_warps=_CONJ_WARPS,
        )
        slots = _plan_slots(compiled)
        if slots is None:
            return None, grid, block
        cached = (slots, grid, block)
        _PLANS[key] = cached
    return cached


def _cold_copy(input, out, n, dtype, ain, aout, dev):
    slots, grid, block = _build_copy_plan(dtype, input, out, n, ain, aout, dev)
    if slots is None:
        _copy_flat_kernel[(grid,)](input, out, n, BLOCK=block)
        _HOT_REAL[0] = None
        return False
    _HOT_REAL[0] = (dtype, n, ain, aout, dev, slots, grid, block)
    return True


def _cold_conj(src, out, dtype, lanes, neg, odd, ain, aout, dev):
    slots, grid, block = _build_conj_plan(dtype, src, out, lanes, neg, odd, ain, aout, dev)
    if slots is None:
        src_carrier = torch.view_as_real(src)
        src_carrier = src_carrier.view(torch.int64)
        out_carrier = torch.view_as_real(out)
        out_carrier = out_carrier.view(torch.int64)
        _conj_i64_kernel[(grid,)](
            src_carrier, out_carrier,
            lanes, NEG=neg, ODD_ONLY=odd, BLOCK=block,
        )
        _HOT_COMPLEX[0] = None
        return False
    _HOT_COMPLEX[0] = (dtype, lanes, neg, ain, aout, dev, slots, grid, block)
    return True


def run(input):
    n = input.numel()
    out = _empty_like(input)
    if n == 0:
        return out

    dtype = input.dtype
    if input.is_contiguous():
        dev = input.get_device()
        if dtype.is_complex:
            if dtype is _complex64 or dtype is _complex128:
                has_bit = input.is_conj()
                src = input.conj() if has_bit else input
                neg = not has_bit
                odd = dtype is _complex128
                lanes = n + n if odd else n
                ain = src.data_ptr() & 15
                aout = out.data_ptr() & 15
                hot = _HOT_COMPLEX[0]
                if (hot is not None and hot[0] is dtype and hot[1] == lanes
                        and hot[2] == neg and hot[3] == ain and hot[4] == aout
                        and hot[5] == dev):
                    slots = hot[6]
                    grid = hot[7]
                    block = hot[8]
                else:
                    if not _cold_conj(src, out, dtype, lanes, neg, odd, ain, aout, dev):
                        return out
                    hot = _HOT_COMPLEX[0]
                    slots = hot[6]
                    grid = hot[7]
                    block = hot[8]
                launch, function, coop, pdl, packed, annotations, signature = slots
                launch(grid, 1, 1, _stream(dev), function, coop, pdl, packed,
                       None, None, None, None, None, annotations, signature,
                       (src, out, lanes, neg, odd, block))
                return out

            # Rare complex dtypes: ordinary flat dispatch over view_as_real.
            has_bit = input.is_conj()
            src = input.conj() if has_bit else input
            nf = n + n
            block = _CONJ_BLOCK
            _conj_flat_kernel[(triton.cdiv(nf, block),)](
                torch.view_as_real(src), torch.view_as_real(out),
                nf, NEG=not has_bit, BLOCK=block,
            )
            return out

        ain = input.data_ptr() & 15
        aout = out.data_ptr() & 15
        hot = _HOT_REAL[0]
        if (hot is not None and hot[0] is dtype and hot[1] == n
                and hot[2] == ain and hot[3] == aout and hot[4] == dev):
            slots = hot[5]
            grid = hot[6]
            block = hot[7]
        else:
            if not _cold_copy(input, out, n, dtype, ain, aout, dev):
                return out
            hot = _HOT_REAL[0]
            slots = hot[5]
            grid = hot[6]
            block = hot[7]
        launch, function, coop, pdl, packed, annotations, signature = slots
        launch(grid, 1, 1, _stream(dev), function, coop, pdl, packed,
               None, None, None, None, None, annotations, signature,
               (input, out, n, block))
        return out

    # Non-contiguous layouts (transpose/channels-last/gappy/expanded/rank>8):
    # ordinary Triton rank-generic dispatch, preserving source/dest strides.
    if dtype.is_complex:
        has_bit = input.is_conj()
        src = input.conj() if has_bit else input
        _launch_strided(src, out, n, not has_bit, True, _STRIDED_BLOCK)
    else:
        _launch_strided(input, out, n, False, False, _STRIDED_BLOCK)
    return out
