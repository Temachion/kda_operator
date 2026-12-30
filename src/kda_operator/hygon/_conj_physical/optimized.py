"""Strict-Triton ``_conj_physical`` on Hygon BW1000 (DCU), round-4 candidate.

The contract (oracle = ``torch.ops.aten._conj_physical`` on the target):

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

Round-1 candidate: contiguous inputs now use wide integer word lanes -- one
64-bit lane per float64/int64/complex64 element, two 64-bit lanes per
complex128 element, and the widest lane dividing total bytes and alignment for
narrower real dtypes.  Real copies are a pure word copy; complex conjugation is
an exact XOR of the sign bit of the imaginary word (all lanes for complex64,
only odd lanes for complex128), which preserves every bit including NaN
payloads and signed zeros.  The input/output integer views are metadata-only
(no storage-view tensor allocation).  Non-contiguous layouts keep the
rank-generic strided kernels from round 0.  The contiguous word kernel now
takes integer storage addresses (chosen by lane width and pointer alignment)
and is launched through the compiled HIPLauncher raw C entry point when
available, with the compiled proxy and the reviewed view-based Triton metacall
as fallbacks; the current stream is read on every call and only compiled
launchers are cached, never tensors, streams or results.
"""
import torch
import triton
import triton.language as tl

_BLOCK = 1024
_NUM_WARPS = 4
_WORD_BLOCK = 512
_WORD_WARPS = 8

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


_SIGN_BIT_I64 = tl.constexpr(-9223372036854775808)


@triton.jit(do_not_specialize=["n"])
def _word_flat_kernel(src_ptr, dst_ptr, n, MODE: tl.constexpr, BLOCK: tl.constexpr):
    """Flat copy over integer word lanes.

    ``MODE``: 0 = pure copy (real dtypes and complex inputs with the conjugate
    bit set); 1 = flip every int64 lane's sign bit (complex64: the lane holds
    real in the low 32 bits and imaginary in the high 32 bits); 2 = flip odd
    int64 lanes (complex128: each complex element is two float64 words, the
    imaginary one is the odd lane).  Sign-bit XOR is exact for every value
    including NaN and signed zero.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(src_ptr + offs, mask=mask)
    if MODE == 1:
        v = v ^ _SIGN_BIT_I64
    elif MODE == 2:
        v = v ^ tl.where((offs & 1) == 1, _SIGN_BIT_I64, 0)
    tl.store(dst_ptr + offs, v, mask=mask)


@triton.jit(do_not_specialize=["n", "src_addr", "dst_addr"])
def _word_addr_kernel(src_addr, dst_addr, n, MODE: tl.constexpr,
                      LANE: tl.constexpr, BLOCK: tl.constexpr):
    """Flat word copy over raw storage addresses with a constexpr lane width."""
    if LANE == 8:
        src = src_addr.to(tl.int64).to(tl.pointer_type(tl.int64))
        dst = dst_addr.to(tl.int64).to(tl.pointer_type(tl.int64))
    elif LANE == 4:
        src = src_addr.to(tl.int64).to(tl.pointer_type(tl.int32))
        dst = dst_addr.to(tl.int64).to(tl.pointer_type(tl.int32))
    elif LANE == 2:
        src = src_addr.to(tl.int64).to(tl.pointer_type(tl.int16))
        dst = dst_addr.to(tl.int64).to(tl.pointer_type(tl.int16))
    else:
        src = src_addr.to(tl.int64).to(tl.pointer_type(tl.int8))
        dst = dst_addr.to(tl.int64).to(tl.pointer_type(tl.int8))
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(src + offs, mask=mask)
    if MODE == 1:
        v = v ^ _SIGN_BIT_I64
    elif MODE == 2:
        v = v ^ tl.where((offs & 1) == 1, _SIGN_BIT_I64, 0)
    tl.store(dst + offs, v, mask=mask)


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


_WORD_DRIVER = triton.runtime.driver.active
_GET_STREAM = _WORD_DRIVER.get_current_stream
_WORD_CACHE = {}
_WORD_SLOW = object()


def _word_install(src, dst, n_lanes, mode, grid):
    """Compile once and cache the compiled launcher for this specialization."""
    try:
        compiled = _word_flat_kernel.warmup(
            src, dst, n_lanes, MODE=mode, BLOCK=_WORD_BLOCK,
            grid=grid, num_warps=_WORD_WARPS,
        )
        execute = compiled.run
        metadata = getattr(compiled, "metadata", None)
        if (getattr(compiled, "compile_only", False)
                or getattr(execute, "compile_only", False)
                or getattr(execute, "enable_msprof_register_tensor", False)
                or getattr(metadata, "debug_enabled", False)
                or getattr(metadata, "debug", False)
                or not callable(execute)):
            return _WORD_SLOW
        return (execute, compiled.function, compiled.packed_metadata)
    except Exception:
        return _WORD_SLOW


def _launch_word(src, dst, n_lanes, mode, dev):
    sp = src.data_ptr()
    dp = dst.data_ptr()
    key = (src.dtype, mode, (sp & 15) == 0, (dp & 15) == 0)
    grid = (n_lanes + _WORD_BLOCK - 1) // _WORD_BLOCK
    entry = _WORD_CACHE.get(key)
    if entry is None:
        entry = _word_install(src, dst, n_lanes, mode, grid)
        if len(_WORD_CACHE) >= 256:
            _WORD_CACHE.clear()
        _WORD_CACHE[key] = entry
    if entry is _WORD_SLOW:
        _word_flat_kernel[grid](
            src, dst, n_lanes, MODE=mode, BLOCK=_WORD_BLOCK,
            num_warps=_WORD_WARPS,
        )
        return
    execute, function, packed = entry
    execute(grid, 1, 1, _GET_STREAM(dev), function, packed,
            None, None, None, src, dst, n_lanes, mode, _WORD_BLOCK)


_ADDR_CACHE = {}
_I32_LIMIT = 1 << 31


def _addr_install(src_addr, dst_addr, n_lanes, mode, lane, grid):
    """Compile once; return [raw, execute, function, packed] or _WORD_SLOW."""
    try:
        compiled = _word_addr_kernel.warmup(
            src_addr, dst_addr, n_lanes, MODE=mode, LANE=lane,
            BLOCK=_WORD_BLOCK, grid=grid, num_warps=_WORD_WARPS,
        )
        execute = compiled.run
        metadata = getattr(compiled, "metadata", None)
        if (getattr(compiled, "compile_only", False)
                or getattr(execute, "compile_only", False)
                or getattr(execute, "enable_msprof_register_tensor", False)
                or getattr(metadata, "debug_enabled", False)
                or getattr(metadata, "debug", False)
                or not callable(execute)):
            return _WORD_SLOW
        raw = getattr(execute, "launch", None)
        return [raw if callable(raw) else None, execute,
                compiled.function, compiled.packed_metadata]
    except Exception:
        return _WORD_SLOW


def _launch_addr(src_addr, dst_addr, n_lanes, mode, lane, dev):
    key = (mode, lane, src_addr >= _I32_LIMIT, dst_addr >= _I32_LIMIT)
    grid = (n_lanes + _WORD_BLOCK - 1) // _WORD_BLOCK
    entry = _ADDR_CACHE.get(key)
    if entry is None:
        entry = _addr_install(src_addr, dst_addr, n_lanes, mode, lane, grid)
        if len(_ADDR_CACHE) >= 256:
            _ADDR_CACHE.clear()
        _ADDR_CACHE[key] = entry
    if entry is _WORD_SLOW:
        return False
    raw, execute, function, packed = entry
    stream = _GET_STREAM(dev)
    if raw is not None:
        try:
            raw(False, grid, 1, 1, stream, function, None, packed,
                None, None, None, src_addr, dst_addr, n_lanes, mode, lane,
                _WORD_BLOCK)
            return True
        except TypeError:
            entry[0] = None
    execute(grid, 1, 1, stream, function, packed, None, None, None,
            src_addr, dst_addr, n_lanes, mode, lane, _WORD_BLOCK)
    return True


_LANE_KINDS = (
    (8, torch.int64),
    (4, torch.int32),
    (2, torch.int16),
    (1, torch.int8),
)


def _flat_lane(t, out):
    """Widest integer lane dividing the tensor bytes and both alignments."""
    total = t.numel() * t.element_size()
    offset = t.storage_offset() * t.element_size()
    out_offset = out.storage_offset() * out.element_size()
    for lane_bytes, lane_dtype in _LANE_KINDS:
        if (total % lane_bytes == 0 and offset % lane_bytes == 0
                and out_offset % lane_bytes == 0):
            return lane_bytes, lane_dtype
    return 1, torch.int8


def _lane_view(t, lane_dtype):
    """Metadata-only integer view of ``t``'s storage (conjugate bit cleared)."""
    if t.is_conj():
        t = t.conj()
    try:
        return t.view(lane_dtype)
    except RuntimeError:
        return t.flatten().view(lane_dtype)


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
    if input.is_contiguous():
        esize = input.element_size()
        sp = input.data_ptr()
        dp = out.data_ptr()
        dev = input.get_device()
        if input.is_complex():
            has_bit = input.is_conj()
            scale = esize >> 3
            n_lanes = n * scale
            mode = 0 if has_bit else (1 if scale == 1 else 2)
            if not ((sp | dp) & 7) and _launch_addr(
                    sp, dp, n_lanes, mode, 8, dev):
                return out
            src = _lane_view(input, torch.int64)
            dst = _lane_view(out, torch.int64)
            _launch_word(src, dst, n_lanes, mode, dev)
            return out
        total = n * esize
        both = sp | dp
        if not (total & 7) and not (both & 7):
            lane = 8
        elif not (total & 3) and not (both & 3):
            lane = 4
        elif not (total & 1) and not (both & 1):
            lane = 2
        else:
            lane = 1
        n_lanes = total // lane
        if _launch_addr(sp, dp, n_lanes, 0, lane, dev):
            return out
        lane_bytes, lane_dtype = _flat_lane(input, out)
        n_lanes = total // lane_bytes
        src = _lane_view(input, lane_dtype)
        dst = _lane_view(out, lane_dtype)
        _launch_word(src, dst, n_lanes, 0, dev)
        return out
    has_bit = input.is_conj()
    if input.is_complex():
        real_dtype = torch.float64 if input.element_size() == 16 else torch.float32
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
