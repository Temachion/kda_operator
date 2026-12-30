"""Strict-Triton ``native_group_norm`` starter on RTX 5090 (CUDA, round 0).

Trusted task round-0 candidate for the frozen ``native_group_norm`` contract of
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
* empty tensors (``numel == 0`` or ``HxW == 0``) return empty outputs; 0-d /
  1-d / 2-d inputs are supported (``HxW`` is passed by the caller);
* every device computation runs inside the Triton kernels below; kernels use the
  ordinary Triton metacall on the current stream.

Host path: the contiguous flat path caches the compiled kernel's immutable
launch slots once per (dtype, device, HxW, CG, group, strides, weight/bias
flags, 16-byte pointer alignment class) and calls the cached raw launch entry
with the current raw stream and this call's tensor pointers; every other path
falls back to the ordinary Triton metacall.
"""
import torch
import triton
import triton.language as tl

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_BLOCK = 2048
_NUM_WARPS = 8
_LAUNCH_PLANS = {}


def _build_plan(x, out, mean, rstd, wsrc, bsrc, eps, hw, cg, count, ns, cs, group, has_w, has_b, n):
    ck = _gn_flat_kernel.warmup(
        x, out, mean, rstd, wsrc, bsrc, eps,
        HW=hw, CG=cg, COUNT=count, NS=ns, CS=cs, G=group,
        HAS_W=has_w, HAS_B=has_b, BLOCK=_BLOCK, num_warps=_NUM_WARPS,
        grid=(group, n),
    )
    launch = ck.run.launch
    ann = ck.run.arg_annotations
    sig = ck.run.kernel_signature
    packed = ck.packed_metadata
    fn = ck.function
    tail = (eps, hw, cg, group, count, ns, cs, group, 1, 0, 0)
    return (launch, fn, packed, ann, sig, tail)


def _direct_run(x, out, mean, rstd, wsrc, bsrc, eps, hw, cg, count, ns, cs, group, has_w, has_b, n, dev):
    key = (x.dtype, dev, hw, cg, group, ns, cs, has_w, has_b, x.data_ptr() & 15, out.data_ptr() & 15, mean.data_ptr() & 15, rstd.data_ptr() & 15, wsrc.data_ptr() & 15, bsrc.data_ptr() & 15)
    plan = _LAUNCH_PLANS.get(key)
    if plan is None:
        try:
            plan = _build_plan(x, out, mean, rstd, wsrc, bsrc, eps, hw, cg, count, ns, cs, group, has_w, has_b, n)
        except Exception:
            plan = False
        _LAUNCH_PLANS[key] = plan
    if plan is False:
        return False
    launch, fn, packed, ann, sig, tail = plan
    stream = torch._C._cuda_getCurrentRawStream(dev)
    kernel_args = (x, out, mean, rstd, wsrc, bsrc, eps, hw, cg, group, count, ns, cs, group, 1, has_w, has_b)
    launch(group, n, 1, stream, fn, False, False, packed, None, None, None, None, None, ann, sig, kernel_args)
    return True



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


def _check_inputs(input, weight, bias, N, C, HxW, group, eps):
    if input.dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError(f"unsupported dtype {input.dtype}")
    if weight is not None and (weight.dtype != input.dtype or weight.numel() != C):
        raise ValueError("weight must match the input dtype and have C elements")
    if bias is not None and (bias.dtype != input.dtype or bias.numel() != C):
        raise ValueError("bias must match the input dtype and have C elements")
    if int(HxW) < 0:
        raise ValueError("HxW must be non-negative")
    if int(N) * int(C) * int(HxW) != input.numel():
        raise ValueError("N*C*HxW must equal input.numel()")
    if int(N) < 0 or int(C) < 0 or int(group) <= 0 or (int(C) % int(group) != 0 and int(C) > 0):
        raise ValueError("invalid N/C/group")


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
    """Strict-Triton native_group_norm (RTX 5090 candidate; trimmed host hot path)."""
    x = input
    dt = x.dtype
    if dt is not torch.float16 and dt is not torch.bfloat16 and dt is not torch.float32:
        raise NotImplementedError(f"unsupported dtype {dt}")
    has_w = weight is not None
    has_b = bias is not None
    if has_w and (weight.dtype is not dt or weight.numel() != C):
        raise ValueError("weight must match the input dtype and have C elements")
    if has_b and (bias.dtype is not dt or bias.numel() != C):
        raise ValueError("bias must match the input dtype and have C elements")
    numel = x.numel()
    if not (isinstance(N, int) and isinstance(C, int) and isinstance(HxW, int) and isinstance(group, int)):
        N = int(N); C = int(C); HxW = int(HxW); group = int(group)
    if N * C * HxW != numel or HxW < 0 or group <= 0 or (C % group != 0 and C > 0):
        raise ValueError("invalid N/C/HxW/group")
    if not isinstance(eps, float):
        eps = float(eps)
    empty = torch.empty
    shape = x.shape
    dev_obj = x.device
    out = empty(shape, dtype=dt, device=dev_obj)
    mean = empty((N, group), dtype=dt, device=dev_obj)
    rstd = empty((N, group), dtype=dt, device=dev_obj)
    if numel == 0 or HxW == 0:
        return out, mean, rstd
    cg = C // group
    count = cg * HxW
    dev = dev_obj.index
    if dev is None:
        dev = torch.cuda.current_device()
    stride = x.stride()
    if stride[-1] == 1 and x.is_contiguous():
        ns = C * HxW
        cs = HxW
        wsrc = x if not has_w else weight
        bsrc = x if not has_b else bias
        pkey = (dt, dev, HxW, cg, group, has_w, has_b, x.data_ptr() & 15, out.data_ptr() & 15, mean.data_ptr() & 15, rstd.data_ptr() & 15, wsrc.data_ptr() & 15, bsrc.data_ptr() & 15)
        plan = _LAUNCH_PLANS.get(pkey)
        if plan is None:
            try:
                ck = _gn_flat_kernel.warmup(x, out, mean, rstd, wsrc, bsrc, eps, HW=HxW, CG=cg, COUNT=count, NS=ns, CS=cs, G=group, HAS_W=has_w, HAS_B=has_b, BLOCK=_BLOCK, num_warps=_NUM_WARPS, grid=(group, N))
                ro = ck.run
                plan = (ro.launch, ck.function, ck.packed_metadata, ro.arg_annotations, ro.kernel_signature)
            except Exception:
                plan = False
            _LAUNCH_PLANS[pkey] = plan
        if plan is not False:
            plan[0](group, N, 1, torch._C._cuda_getCurrentRawStream(dev), plan[1], False, False, plan[2], None, None, None, None, None, plan[3], plan[4], (x, out, mean, rstd, wsrc, bsrc, eps, HxW, cg, group, count, ns, cs, group, 1, has_w, has_b))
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
    ns = stride[0]
    cs = stride[1]
    wsrc = x if not has_w else weight
    bsrc = x if not has_b else bias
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
