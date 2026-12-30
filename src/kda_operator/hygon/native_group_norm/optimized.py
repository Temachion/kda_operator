"""Strict-Triton ``native_group_norm`` on Hygon BW1000 (DCU, round 1).

Trusted task candidate for the frozen ``native_group_norm`` contract of
delivery ``operators/native_group_norm`` (distribution 0.9.1).

``run(input, weight, bias, N, C, HxW, group, eps) -> (out, mean, rstd)``

* out-of-place: a new dense contiguous tensor with ``input.shape`` / dtype;
  ``mean`` / ``rstd`` are new dense tensors ``(N, group)`` with the input dtype
  (the ATen ``native_group_norm`` output layout); no input is mutated and the
  outputs alias no input;
* semantics: per ``(n, g)`` row of ``C // group`` channels x ``HxW`` elements,
  mean/variance in fp32 (biased variance ``E[x^2] - E[x]^2``), ``rstd =
  1/sqrt(var + eps)``; ``out = (x - mean) * rstd * w[c] + b[c]`` (``w``/``b``
  optional, broadcast per channel); NaN/Inf follow IEEE arithmetic like the
  ATen kernel;
* layouts: contiguous inputs use a flat kernel whose per-(n, g) row is
  ``channel_stride = HxW``; non-contiguous inputs (arbitrary strides, e.g.
  ``base[..., 0]`` views with storage gaps) are handled by a rank-generic
  strided kernel that maps each logical element to its storage offset, so gaps
  in the storage are never read or written;
* empty tensors: ``N == 0`` returns empty outputs; ``HxW == 0`` (zero-count
  rows) returns empty ``out`` plus ``mean = 0`` / ``rstd = NaN`` matching the
  ATen oracle on this stack; 0-d / 1-d / 2-d inputs are supported;
* every device computation runs inside the Triton kernels below; kernels use the
  ordinary Triton metacall on the current stream.

Host path: the contiguous flat path caches the compiled kernel's immutable
launch slots once per (dtype, device, HxW, CG, group, strides, weight/bias
flags, 16-byte pointer alignment class) and calls the cached raw HIP launch
entry with the current raw stream and this call's tensor pointers; every other
path falls back to the ordinary Triton metacall.
"""
import torch
import triton
import triton.language as tl

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_BLOCK = 1024
_NUM_WARPS = 4
_LAUNCH_PLANS = {}


def _build_plan(x, out, mean, rstd, wsrc, bsrc, eps, hw, cg, count, ns, cs, group, has_w, has_b, n):
    ck = _gn_flat_kernel.warmup(
        x, out, mean, rstd, wsrc, bsrc, eps,
        HW=hw, CG=cg, COUNT=count, NS=ns, CS=cs, G=group,
        HAS_W=has_w, HAS_B=has_b, BLOCK=_BLOCK, num_warps=_NUM_WARPS,
        grid=(group, n),
    )
    return (ck.run.launch, ck.function, ck.packed_metadata, ck)


@triton.jit
def _gn_empty_rows_kernel(MEAN, RSTD, G: tl.constexpr):
    """Zero-count rows (HxW == 0 or C == 0): mean 0, rstd NaN like ATen."""
    g = tl.program_id(0)
    n = tl.program_id(1)
    midx = n * G + g
    nan = tl.full((), float("nan"), tl.float32)
    tl.store(MEAN + midx, 0.0)
    tl.store(RSTD + midx, nan)


@triton.jit
def _gn_flat_kernel(
    X, OUT, MEAN, RSTD, W, B, eps,
    HW: tl.constexpr, CG: tl.constexpr, COUNT: tl.constexpr,
    NS: tl.constexpr, CS: tl.constexpr, G: tl.constexpr,
    HAS_W: tl.constexpr, HAS_B: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Contiguous per-(group, batch) row: flat last-dim chunked reduction."""
    g = tl.program_id(0)
    n = tl.program_id(1)
    c0 = g * CG
    xb = X + n * NS + c0 * CS
    idx = tl.arange(0, BLOCK)
    acc_s = tl.zeros([BLOCK], dtype=tl.float32)
    acc_q = tl.zeros([BLOCK], dtype=tl.float32)
    for ci in range(0, CG):
        co = ci * CS
        for start in range(0, HW, BLOCK):
            hi = start + idx
            msk = hi < HW
            xf = tl.load(xb + co + hi, mask=msk, other=0.0).to(tl.float32)
            acc_s += xf
            acc_q += xf * xf
    inv = 1.0 / COUNT
    mean = tl.sum(acc_s, 0) * inv
    var = tl.sum(acc_q, 0) * inv - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    midx = n * G + g
    tl.store(MEAN + midx, mean.to(MEAN.dtype.element_ty))
    tl.store(RSTD + midx, rstd.to(RSTD.dtype.element_ty))
    cb = midx * COUNT
    for ci in range(0, CG):
        co = ci * CS
        oo = ci * HW
        a = rstd
        if HAS_W:
            a = rstd * tl.load(W + c0 + ci).to(tl.float32)
        if HAS_B:
            b2 = tl.load(B + c0 + ci).to(tl.float32) - mean * a
        else:
            b2 = -mean * a
        for start in range(0, HW, BLOCK):
            hi = start + idx
            msk = hi < HW
            xf = tl.load(xb + co + hi, mask=msk, other=0.0).to(tl.float32)
            tl.store(OUT + cb + oo + hi, (xf * a + b2).to(OUT.dtype.element_ty), mask=msk)


@triton.jit
def _gn_strided_1d_kernel(
    X, OUT, MEAN, RSTD, W, B, eps,
    HW: tl.constexpr, CG: tl.constexpr, G: tl.constexpr, COUNT: tl.constexpr,
    NS: tl.constexpr, CS: tl.constexpr, SS: tl.constexpr,
    HAS_W: tl.constexpr, HAS_B: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Strided per-(group, batch) row with a 1-D spatial axis (stride SS)."""
    g = tl.program_id(0)
    n = tl.program_id(1)
    c0 = g * CG
    idx = tl.arange(0, BLOCK)
    acc_s = tl.zeros([BLOCK], dtype=tl.float32)
    acc_q = tl.zeros([BLOCK], dtype=tl.float32)
    for ci in range(0, CG):
        c = c0 + ci
        base = X + n.to(tl.int64) * NS + c.to(tl.int64) * CS
        for start in range(0, HW, BLOCK):
            hi = start + idx
            msk = hi < HW
            xf = tl.load(base + hi.to(tl.int64) * SS, mask=msk, other=0.0).to(tl.float32)
            acc_s += xf
            acc_q += xf * xf
    inv = 1.0 / COUNT
    mean = tl.sum(acc_s, 0) * inv
    var = tl.sum(acc_q, 0) * inv - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    midx = n * G + g
    tl.store(MEAN + midx, mean.to(MEAN.dtype.element_ty))
    tl.store(RSTD + midx, rstd.to(RSTD.dtype.element_ty))
    cb = midx * COUNT
    for ci in range(0, CG):
        c = c0 + ci
        a = rstd
        if HAS_W:
            a = rstd * tl.load(W + c).to(tl.float32)
        if HAS_B:
            b2 = tl.load(B + c).to(tl.float32) - mean * a
        else:
            b2 = -mean * a
        base = X + n.to(tl.int64) * NS + c.to(tl.int64) * CS
        for start in range(0, HW, BLOCK):
            hi = start + idx
            msk = hi < HW
            xf = tl.load(base + hi.to(tl.int64) * SS, mask=msk, other=0.0).to(tl.float32)
            tl.store(OUT + cb + ci * HW + hi, (xf * a + b2).to(OUT.dtype.element_ty), mask=msk)


@triton.jit
def _gn_strided_rank_kernel(
    X, OUT, MEAN, RSTD, W, B, eps,
    HW: tl.constexpr, CG: tl.constexpr, G: tl.constexpr, COUNT: tl.constexpr,
    NS: tl.constexpr, CS: tl.constexpr,
    SHAPE_MID: tl.constexpr, STRIDE_MID: tl.constexpr,
    HAS_W: tl.constexpr, HAS_B: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Strided per-(group, batch) row with >=2 spatial dims; the spatial index
    is decomposed over ``SHAPE_MID`` with the matching ``STRIDE_MID``."""
    g = tl.program_id(0)
    n = tl.program_id(1)
    c0 = g * CG
    idx = tl.arange(0, BLOCK)
    acc_s = tl.zeros([BLOCK], dtype=tl.float32)
    acc_q = tl.zeros([BLOCK], dtype=tl.float32)
    for ci in range(0, CG):
        c = c0 + ci
        base = n.to(tl.int64) * NS + c.to(tl.int64) * CS
        for start in range(0, HW, BLOCK):
            hi = start + idx
            msk = hi < HW
            rem = hi.to(tl.int64)
            off = base + tl.zeros([BLOCK], dtype=tl.int64)
            for ax in tl.static_range(len(SHAPE_MID) - 1, -1, -1):
                coord = rem % SHAPE_MID[ax]
                rem = rem // SHAPE_MID[ax]
                off = off + coord * STRIDE_MID[ax]
            xf = tl.load(X + off, mask=msk, other=0.0).to(tl.float32)
            acc_s += xf
            acc_q += xf * xf
    inv = 1.0 / COUNT
    mean = tl.sum(acc_s, 0) * inv
    var = tl.sum(acc_q, 0) * inv - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    midx = n * G + g
    tl.store(MEAN + midx, mean.to(MEAN.dtype.element_ty))
    tl.store(RSTD + midx, rstd.to(RSTD.dtype.element_ty))
    cb = midx * COUNT
    for ci in range(0, CG):
        c = c0 + ci
        a = rstd
        if HAS_W:
            a = rstd * tl.load(W + c).to(tl.float32)
        if HAS_B:
            b2 = tl.load(B + c).to(tl.float32) - mean * a
        else:
            b2 = -mean * a
        base = n.to(tl.int64) * NS + c.to(tl.int64) * CS
        for start in range(0, HW, BLOCK):
            hi = start + idx
            msk = hi < HW
            rem = hi.to(tl.int64)
            off = base + tl.zeros([BLOCK], dtype=tl.int64)
            for ax in tl.static_range(len(SHAPE_MID) - 1, -1, -1):
                coord = rem % SHAPE_MID[ax]
                rem = rem // SHAPE_MID[ax]
                off = off + coord * STRIDE_MID[ax]
            xf = tl.load(X + off, mask=msk, other=0.0).to(tl.float32)
            tl.store(OUT + cb + ci * HW + hi, (xf * a + b2).to(OUT.dtype.element_ty), mask=msk)


def _spatial_strides(x, HxW):
    """Return (flat spatial sizes, flat spatial strides, last stride, rank).

    The flattened spatial index ``hi in [0, HxW)`` maps to a storage offset via
    the per-dim decomposition of the spatial shape (``x.shape[2:]``); this is
    exact for any strides (including gaps), and the fast contiguous case is
    handled separately by the flat kernel.
    """
    shape = tuple(x.shape)
    st = tuple(x.stride())
    dim = len(shape)
    if dim <= 2:
        return (1,), (1,), 1, dim
    return shape[2:], st[2:], st[dim - 1], dim


def _dense_tail(x, HxW):
    """True when the spatial tail is dense (last-dim stride 1, consecutive)."""
    dim = x.dim()
    if dim < 2 or HxW == 0:
        return False
    st = x.stride()
    if dim == 2:
        return st[1] == 1
    if st[dim - 1] != 1:
        return False
    acc = 1
    for d in range(dim - 1, 1, -1):
        if st[d] != acc:
            return False
        acc *= x.shape[d]
    return acc == HxW


def run(input, weight, bias, N, C, HxW, group, eps):
    """Strict-Triton native_group_norm (Hygon BW1000 candidate; trimmed host hot path)."""
    x = input
    dt = x.dtype
    if dt not in _SUPPORTED_DTYPES:
        raise NotImplementedError(f"unsupported dtype {dt}")
    has_w = weight is not None
    has_b = bias is not None
    if has_w and (weight.dtype is not dt or weight.numel() != C):
        raise ValueError("weight must match the input dtype and have C elements")
    if has_b and (bias.dtype is not dt or bias.numel() != C):
        raise ValueError("bias must match the input dtype and have C elements")
    numel = x.numel()
    if type(N) is not int or type(C) is not int or type(HxW) is not int or type(group) is not int:
        N = int(N); C = int(C); HxW = int(HxW); group = int(group)
    if N < 0 or C < 0 or HxW < 0 or group <= 0 or N * C * HxW != numel or (C % group != 0 and C > 0):
        raise ValueError("invalid N/C/HxW/group")
    if type(eps) is not float:
        eps = float(eps)
    shape = x.shape
    dev_obj = x.device
    out = x.new_empty(shape)
    mean = x.new_empty((N, group))
    rstd = x.new_empty((N, group))
    if numel == 0:
        if N > 0 and group > 0 and (HxW == 0 or C == 0):
            with torch.cuda.device(dev_obj):
                _gn_empty_rows_kernel[(group, N)](mean, rstd, G=group)
        return out, mean, rstd
    cg = C // group
    count = cg * HxW
    wsrc = x if not has_w else weight
    bsrc = x if not has_b else bias
    if x.is_contiguous():
        ns = C * HxW
        cs = HxW
        dev = dev_obj.index
        if dev is None:
            dev = torch.cuda.current_device()
        pkey = (
            dt, dev, HxW, cg, group, ns, cs, has_w, has_b,
            x.data_ptr() & 15, out.data_ptr() & 15, mean.data_ptr() & 15,
            rstd.data_ptr() & 15, wsrc.data_ptr() & 15, bsrc.data_ptr() & 15,
        )
        plan = _LAUNCH_PLANS.get(pkey)
        if plan is None:
            try:
                with torch.cuda.device(dev_obj):
                    plan = _build_plan(x, out, mean, rstd, wsrc, bsrc, eps, HxW, cg, count, ns, cs, group, has_w, has_b, N)
            except Exception:
                plan = False
            _LAUNCH_PLANS[pkey] = plan
        if plan is not False:
            launch, fn, packed, _ck = plan
            launch(
                False, group, N, 1, torch._C._cuda_getCurrentRawStream(dev),
                fn, None, packed, None, None, None,
                x, out, mean, rstd, wsrc, bsrc, eps,
                HxW, cg, count, ns, cs, group, has_w, has_b, _BLOCK,
            )
            return out, mean, rstd
        with torch.cuda.device(dev_obj):
            _gn_flat_kernel[(group, N)](
                x, out, mean, rstd, wsrc, bsrc, eps,
                HW=HxW, CG=cg, COUNT=count,
                NS=ns, CS=cs, G=group,
                HAS_W=has_w, HAS_B=has_b,
                BLOCK=_BLOCK, num_warps=_NUM_WARPS,
            )
        return out, mean, rstd
    st = x.stride()
    if len(st) >= 2:
        ns = st[0]; cs = st[1]
    elif len(st) == 1:
        ns = 0; cs = st[0]
    else:
        ns = 0; cs = 0
    if _dense_tail(x, HxW):
        with torch.cuda.device(dev_obj):
            _gn_flat_kernel[(group, N)](
                x, out, mean, rstd, wsrc, bsrc, eps,
                HW=HxW, CG=cg, COUNT=count,
                NS=ns, CS=cs, G=group,
                HAS_W=has_w, HAS_B=has_b,
                BLOCK=_BLOCK, num_warps=_NUM_WARPS,
            )
        return out, mean, rstd
    shape_mid, stride_mid, ss, _ = _spatial_strides(x, HxW)
    with torch.cuda.device(dev_obj):
        if len(shape_mid) == 1:
            _gn_strided_1d_kernel[(group, N)](
                x, out, mean, rstd, wsrc, bsrc, eps,
                HW=HxW, CG=cg, G=group, COUNT=count,
                NS=ns, CS=cs, SS=ss,
                HAS_W=has_w, HAS_B=has_b,
                BLOCK=_BLOCK, num_warps=_NUM_WARPS,
            )
        else:
            _gn_strided_rank_kernel[(group, N)](
                x, out, mean, rstd, wsrc, bsrc, eps,
                HW=HxW, CG=cg, G=group, COUNT=count,
                NS=ns, CS=cs,
                SHAPE_MID=tuple(shape_mid), STRIDE_MID=tuple(stride_mid),
                HAS_W=has_w, HAS_B=has_b,
                BLOCK=_BLOCK, num_warps=_NUM_WARPS,
            )
    return out, mean, rstd


native_group_norm = run
