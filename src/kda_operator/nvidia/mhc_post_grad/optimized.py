"""MhcPostGrad strict-Triton candidate (kernel-author v1, RTX 5090).

Operator (CANNBench v2.1.1 level3 `mhc_post_grad`):
    mhc_post_grad(grad_output, x, h_res, h_out, h_post)
        -> (grad_x, grad_h_res, grad_h_out, grad_h_post)
with tokens T = prod(shape[:-2]), n = shape[-2], D = shape[-1]:
    grad_x[k,j]     = sum_i h_res[k,i] * dy[i,j]        (out dtype)
    grad_h_res[k,i] = sum_j x[k,j] * dy[i,j]            (fp32)
    grad_h_out[j]   = sum_i dy[i,j] * h_post[i]         (out dtype)
    grad_h_post[i]  = sum_j dy[i,j] * h_out[j]          (fp32)

Design:
  * Contiguous fast path: code-generated row-split kernel per exact n in 4..8,
    grid=(n+1, T). Programs of one token are adjacent in grid order so they
    share dy through L2. Programs r<n compute grad_x row r and grad_h_res row
    r; program r==n computes grad_h_out and grad_h_post. Each thread owns VEC
    contiguous columns of a [THREADS, VEC] tile.
  * Numerics: products x*dy are exact in fp32 for fp16/bf16 inputs. For
    grad_h_res/grad_h_post the per-thread D-accumulation uses TwoSum
    compensated (hi, lo) fp32 pairs (error ~1e-11 absolute, far below the
    strict small-value/normal-region checker requirements) and the final
    cross-thread reduction is done in fp64. grad_x/grad_h_out are n-term
    fp32 sums cast to input dtype.
  * Non-contiguous uniform-token-stride views (padded/offset layouts): generic
    strided kernel, one program per token, fp64 accumulation.
  * Host: metadata/plan only; fresh torch.empty outputs; compiled Triton
    handles cached and launched directly on the raw current stream.
"""
import linecache

import torch
import triton
import triton.language as tl

_DTYPE_KEY = {torch.float16: 0, torch.bfloat16: 1}
_INT32_MAX = (1 << 31) - 1


# ---------------------------------------------------------------------------
# Kernel source generation
# ---------------------------------------------------------------------------
def _acc_update(A, hi, lo, p, i, vec, acc_mode, threads):
    """Emit code accumulating p (exact fp32 products) into (hi, lo) of i."""
    if acc_mode == 0:
        # fp64 per-product accumulation (reference accuracy)
        if vec == 1:
            A(f"            {hi} += ({p}).to(tl.float64)")
        else:
            A(f"            {hi} += tl.sum(({p}).to(tl.float64), axis=1)")
        return
    # TwoSum compensated fp32 accumulation
    if vec == 1:
        A(f"            _h = {p}")
        A(f"            _s = {hi} + _h")
        A(f"            _v = _s - {hi}")
        A(f"            _e = ({hi} - (_s - _v)) + (_h - _v)")
        A(f"            {hi} = _s")
        A(f"            {lo} = {lo} + _e")
        return
    # vec in {2,4,8}: balanced TwoSum tree over the VEC lanes
    levels = {2: 1, 4: 2, 8: 3}[vec]
    A(f"            _p = tl.reshape({p}, ({threads}, {vec // 2}, 2))")
    A("            _a, _b = tl.split(_p)")
    A("            _h, _l = _twosum(_a, _b)")
    ncur = vec // 2
    for lev in range(1, levels):
        nxt = ncur // 2
        if nxt >= 1:
            A(f"            _h = tl.reshape(_h, ({threads}, {nxt}, 2))")
            A("            _a, _b = tl.split(_h)")
            A("            _h, _e = _twosum(_a, _b)")
            A(f"            _l = tl.reshape(_l, ({threads}, {nxt}, 2))")
            A("            _la, _lb = tl.split(_l)")
            A("            _l = _e + _la + _lb")
            ncur = nxt
    A(f"            _h = tl.reshape(_h, ({threads},))")
    A(f"            _l = tl.reshape(_l, ({threads},))")
    A(f"            _s = {hi} + _h")
    A(f"            _v = _s - {hi}")
    A(f"            _e = ({hi} - (_s - _v)) + (_h - _v)")
    A(f"            {hi} = _s")
    A(f"            {lo} = {lo} + _e + _l")


def _gen_row_src(n, threads, vec, mask_d, acc_mode):
    """Row-split contiguous kernel source for fixed n/threads/vec."""
    bd = threads * vec
    L = []
    A = L.append
    A("@triton.jit")
    A("def kern(dy_ptr, x_ptr, hr_ptr, ho_ptr, hp_ptr,")
    A("         gx_ptr, ghr_ptr, gho_ptr, ghp_ptr, D):")
    A("    grp = tl.program_id(0)")
    A("    pid = tl.program_id(1)")
    A(f"    tid = tl.arange(0, {threads})")
    if vec == 1:
        A("    offs = tid")
    else:
        A(f"    vid = tl.arange(0, {vec})")
        A(f"    offs = tid[:, None] * {vec} + vid[None, :]")
    A("    if grp == %d:" % n)
    # ---- special program: grad_h_out + grad_h_post ----
    for i in range(n):
        A(f"        o_hp_{i} = tl.load(hp_ptr + pid * {n} + {i}).to(tl.float32)")
    A(f"        o_dy_base = dy_ptr + pid * ({n} * D)")
    A("        o_ho_base = ho_ptr + pid * D")
    A("        o_gho_base = gho_ptr + pid * D")
    for i in range(n):
        if acc_mode == 0:
            A(f"        o_hi_{i} = tl.zeros([{threads}], dtype=tl.float64)")
        else:
            A(f"        o_hi_{i} = tl.zeros([{threads}], dtype=tl.float32)")
            A(f"        o_lo_{i} = tl.zeros([{threads}], dtype=tl.float32)")
    A(f"        for o_d0 in range(0, D, {bd}):")
    A("            o_cols = o_d0 + offs")
    if mask_d:
        A("            o_md = o_cols < D")
        A("            o_ho = tl.load(o_ho_base + o_cols, mask=o_md, other=0.0).to(tl.float32)")
        for i in range(n):
            A(f"            o_dy_{i} = tl.load(o_dy_base + {i} * D + o_cols, mask=o_md, other=0.0).to(tl.float32)")
    else:
        A("            o_ho = tl.load(o_ho_base + o_cols).to(tl.float32)")
        for i in range(n):
            A(f"            o_dy_{i} = tl.load(o_dy_base + {i} * D + o_cols).to(tl.float32)")
    expr = " + ".join(f"o_hp_{i} * o_dy_{i}" for i in range(n))
    A(f"            o_gho = {expr}")
    if mask_d:
        A("            tl.store(o_gho_base + o_cols, o_gho.to(gho_ptr.dtype.element_ty), mask=o_md)")
    else:
        A("            tl.store(o_gho_base + o_cols, o_gho.to(gho_ptr.dtype.element_ty))")
    for i in range(n):
        _acc_update(A, f"o_hi_{i}", f"o_lo_{i}", f"o_dy_{i} * o_ho", i, vec,
                    acc_mode, threads)
    for i in range(n):
        if acc_mode == 0:
            A(f"        tl.store(ghp_ptr + pid * {n} + {i}, tl.sum(o_hi_{i}).to(tl.float32))")
        else:
            A(f"        tl.store(ghp_ptr + pid * {n} + {i}, tl.sum(o_hi_{i}.to(tl.float64) + o_lo_{i}.to(tl.float64)).to(tl.float32))")
    # ---- row program: grad_x row grp + grad_h_res row grp ----
    A("    else:")
    for i in range(n):
        A(f"        r_hr_{i} = tl.load(hr_ptr + pid * {n * n} + grp * {n} + {i}).to(tl.float32)")
    A(f"        r_dy_base = dy_ptr + pid * ({n} * D)")
    A(f"        r_x_base = x_ptr + pid * ({n} * D) + grp * D")
    A(f"        r_gx_base = gx_ptr + pid * ({n} * D) + grp * D")
    for i in range(n):
        if acc_mode == 0:
            A(f"        r_hi_{i} = tl.zeros([{threads}], dtype=tl.float64)")
        else:
            A(f"        r_hi_{i} = tl.zeros([{threads}], dtype=tl.float32)")
            A(f"        r_lo_{i} = tl.zeros([{threads}], dtype=tl.float32)")
    A(f"        for r_d0 in range(0, D, {bd}):")
    A("            r_cols = r_d0 + offs")
    if mask_d:
        A("            r_md = r_cols < D")
        A("            r_x = tl.load(r_x_base + r_cols, mask=r_md, other=0.0).to(tl.float32)")
        for i in range(n):
            A(f"            r_dy_{i} = tl.load(r_dy_base + {i} * D + r_cols, mask=r_md, other=0.0).to(tl.float32)")
    else:
        A("            r_x = tl.load(r_x_base + r_cols).to(tl.float32)")
        for i in range(n):
            A(f"            r_dy_{i} = tl.load(r_dy_base + {i} * D + r_cols).to(tl.float32)")
    expr = " + ".join(f"r_hr_{i} * r_dy_{i}" for i in range(n))
    A(f"            r_gx = {expr}")
    if mask_d:
        A("            tl.store(r_gx_base + r_cols, r_gx.to(gx_ptr.dtype.element_ty), mask=r_md)")
    else:
        A("            tl.store(r_gx_base + r_cols, r_gx.to(gx_ptr.dtype.element_ty))")
    for i in range(n):
        _acc_update(A, f"r_hi_{i}", f"r_lo_{i}", f"r_x * r_dy_{i}", i, vec,
                    acc_mode, threads)
    for i in range(n):
        if acc_mode == 0:
            A(f"        tl.store(ghr_ptr + pid * {n * n} + grp * {n} + {i}, tl.sum(r_hi_{i}).to(tl.float32))")
        else:
            A(f"        tl.store(ghr_ptr + pid * {n * n} + grp * {n} + {i}, tl.sum(r_hi_{i}.to(tl.float64) + r_lo_{i}.to(tl.float64)).to(tl.float32))")
    return "\n".join(L) + "\n"


def _gen_strided_src(n, np_, bd):
    """General strided kernel: one program per token, fp64 accumulation."""
    L = []
    A = L.append
    A("@triton.jit")
    A("def kern(dy_ptr, x_ptr, hr_ptr, ho_ptr, hp_ptr,")
    A("         gx_ptr, ghr_ptr, gho_ptr, ghp_ptr, D,")
    A("         s_dy0, s_dy1, s_dy2, s_x0, s_x1, s_x2,")
    A("         s_hr0, s_hr1, s_hr2, s_ho0, s_ho1, s_hp0, s_hp1):")
    A("    pid = tl.program_id(0)")
    A(f"    offs_n = tl.arange(0, {np_})")
    A(f"    mask_n = offs_n < {n}")
    A(f"    offs_d = tl.arange(0, {bd})")
    A("    hr = tl.load(hr_ptr + pid * s_hr0 + offs_n[:, None] * s_hr1 + offs_n[None, :] * s_hr2,")
    A("                 mask=mask_n[:, None] & mask_n[None, :], other=0.0)")
    A("    hp = tl.load(hp_ptr + pid * s_hp0 + offs_n * s_hp1, mask=mask_n, other=0.0)")
    A(f"    ghr_acc = tl.zeros([{np_}, {np_}], dtype=tl.float64)")
    A(f"    ghp_acc = tl.zeros([{np_}], dtype=tl.float64)")
    A(f"    for d0 in range(0, D, {bd}):")
    A("        cols = d0 + offs_d")
    A("        md = cols < D")
    A("        m2 = mask_n[:, None] & md[None, :]")
    A("        dy = tl.load(dy_ptr + pid * s_dy0 + offs_n[:, None] * s_dy1 + cols[None, :] * s_dy2,")
    A("                     mask=m2, other=0.0).to(tl.float32)")
    A("        x = tl.load(x_ptr + pid * s_x0 + offs_n[:, None] * s_x1 + cols[None, :] * s_x2,")
    A("                    mask=m2, other=0.0).to(tl.float32)")
    A("        ho = tl.load(ho_ptr + pid * s_ho0 + cols * s_ho1, mask=md, other=0.0).to(tl.float32)")
    A("        gx = tl.sum(hr[:, :, None] * dy[None, :, :], axis=1)")
    A(f"        tl.store(gx_ptr + pid * ({n} * D) + offs_n[:, None] * D + cols[None, :],")
    A("                 gx.to(gx_ptr.dtype.element_ty), mask=m2)")
    A("        gho = tl.sum(hp[:, None] * dy, axis=0)")
    A("        tl.store(gho_ptr + pid * D + cols, gho.to(gho_ptr.dtype.element_ty), mask=md)")
    A("        ghr_acc += tl.sum((x[:, None, :] * dy[None, :, :]).to(tl.float64), axis=2)")
    A("        ghp_acc += tl.sum((dy * ho[None, :]).to(tl.float64), axis=1)")
    A(f"    tl.store(ghr_ptr + pid * ({n * n}) + offs_n[:, None] * {n} + offs_n[None, :],")
    A("             ghr_acc.to(tl.float32), mask=mask_n[:, None] & mask_n[None, :])")
    A(f"    tl.store(ghp_ptr + pid * {n} + offs_n, ghp_acc.to(tl.float32), mask=mask_n)")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# cache / launch infrastructure
# ---------------------------------------------------------------------------
_KSRC = {}
_PC = {}
_LAST = [None, None, None, False]
_EMPTY_LIKE = torch.empty_like
_RAW_STREAM = torch._C._cuda_getCurrentRawStream


def _get_kernel(src, name):
    kern = _KSRC.get(name)
    if kern is not None:
        return kern
    fname = f"<mhc_{name}>"
    linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
    ns = {"triton": triton, "tl": tl, "_twosum": _twosum}
    exec(compile(src, fname, "exec"), ns)
    _KSRC[name] = ns["kern"]
    return ns["kern"]


@triton.jit
def _twosum(a, b):
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _compile_entry(kern, grid, args, nw):
    """Compile one kernel via warmup and return its cached raw C launcher entry."""
    k = kern.warmup(*args, num_warps=nw, grid=grid)
    run = k.run
    fn = k.function
    pm = k.packed_metadata
    if (getattr(run, "gsan_enabled", False)
            or getattr(run, "global_scratch_size", 0)
            or getattr(run, "profile_scratch_size", 0)):
        raise RuntimeError("unexpected scratch/gsan in MhcPostGrad kernel")
    return (run.launch, run.launch_cooperative_grid, run.launch_pdl,
            fn, pm, run.arg_annotations, run.kernel_signature)


# ---------------------------------------------------------------------------
# Plans and host fast path
# ---------------------------------------------------------------------------
# A ready plan is a flat tuple:
#   (kind, g0, g1, g2, tail, raw, coop, pdl, f, pm, ann, sig)
# where kind=0 (contiguous row kernel) or 1 (generic strided kernel), tail is
# the tuple of scalar kernel arguments after the 9 data pointers (D + strides),
# and (raw, coop, pdl, f, pm, ann, sig) are the cached raw C launcher fields.
_EL = torch.empty_like
_RAW = torch._C._cuda_getCurrentRawStream


def _row_cfg(n, D, dtype):
    if D <= 512:
        return (64, 8, 2, 512)
    if n <= 4:
        if 4000 <= D < 6000:
            return (64, 8, 2, 512)
        return (128, 8, 4, 1024)
    if n <= 7:
        return (128, 8, 2, 1024)
    return (64, 8, 2, 512)


def _strides_from_tensors(dy, x, hres, hout, hpost):
    def ts3(t):
        st = t.stride()
        sh = t.shape
        if t.ndim == 2:
            return 0
        v = st[-3]
        for k in range(t.ndim - 3):
            if st[k] != sh[k + 1] * st[k + 1]:
                raise ValueError("non-uniform leading strides not supported")
        return v

    def ts2(t):
        st = t.stride()
        sh = t.shape
        if t.ndim == 1:
            return 0
        v = st[-2]
        for k in range(t.ndim - 2):
            if st[k] != sh[k + 1] * st[k + 1]:
                raise ValueError("non-uniform leading strides not supported")
        return v

    return (
        ts3(dy), int(dy.stride(-2)), int(dy.stride(-1)),
        ts3(x), int(x.stride(-2)), int(x.stride(-1)),
        ts3(hres), int(hres.stride(-2)), int(hres.stride(-1)),
        ts2(hout), int(hout.stride(-1)),
        ts2(hpost), int(hpost.stride(-1)),
    )


def _align_mask(p0, p1, p2, p3, p4, p5, p6, p7, p8, contig):
    a = 0
    if p0 & 15:
        a |= 1
    if p1 & 15:
        a |= 2
    if p2 & 15:
        a |= 4
    if p3 & 15:
        a |= 8
    if p4 & 15:
        a |= 16
    if not contig:
        if p5 & 15:
            a |= 32
        if p6 & 15:
            a |= 64
        if p7 & 15:
            a |= 128
        if p8 & 15:
            a |= 256
    return a


def _build_row_plan(T, n, D, dtype, align, dy, x, hr, ho, hp, gx, ghres, ghout, ghpost):
    threads, vec, nw, bd = _row_cfg(n, D, dtype)
    mask_d = (D % bd) != 0
    kname = f"row_{n}_{threads}_{vec}_{int(mask_d)}_1"
    grid = (n + 1, T, 1)
    kern = _get_kernel(_gen_row_src(n, threads, vec, mask_d, 1), kname)
    args = (dy, x, hr, ho, hp, gx, ghres, ghout, ghpost, D)
    raw, coop, pdl, f, pm, ann, sig = _compile_entry(kern, grid, args, nw)
    return (0, grid[0], grid[1], grid[2], (D,), raw, coop, pdl, f, pm, ann, sig)


def _build_strided_plan(T, n, D, dtype, strides, dy, x, hr, ho, hp, gx, ghres, ghout, ghpost):
    (s_dy0, s_dy1, s_dy2, s_x0, s_x1, s_x2, s_hr0, s_hr1, s_hr2,
     s_ho0, s_ho1, s_hp0, s_hp1) = strides
    np_ = 4 if n <= 4 else 8
    bd = 128
    kname = f"strided_{n}_{np_}_{bd}"
    ints = (s_dy0, s_dy1, s_dy2, s_x0, s_x1, s_x2,
            s_hr0, s_hr1, s_hr2, s_ho0, s_ho1, s_hp0, s_hp1)
    grid = (T, 1, 1)
    kern = _get_kernel(_gen_strided_src(n, np_, bd), kname)
    args = (dy, x, hr, ho, hp, gx, ghres, ghout, ghpost, D) + ints
    raw, coop, pdl, f, pm, ann, sig = _compile_entry(kern, grid, args, 4)
    return (1, grid[0], grid[1], grid[2], (D,) + ints, raw, coop, pdl, f, pm, ann, sig)


def _build_plan(sh, dtype, contig, align, dy, x, hr, ho, hp, gx, ghres, ghout, ghpost):
    n = int(sh[-2])
    D = int(sh[-1])
    if n < 1 or n > 8:
        raise ValueError(f"unsupported n={n} (supported 1..8)")
    if dtype not in _DTYPE_KEY:
        raise ValueError("grad_output/x/h_out must be fp16 or bf16")
    if (x.dtype != dtype or ho.dtype != dtype
            or hr.dtype != torch.float32 or hp.dtype != torch.float32):
        raise ValueError("unsupported input dtype combination")
    T = int(dy.numel() // (n * D))
    if (hr.numel() != T * n * n or ho.numel() != T * D or hp.numel() != T * n):
        raise ValueError("inconsistent input shapes")
    if contig and 4 <= n <= 8:
        return _build_row_plan(T, n, D, dtype, align, dy, x, hr, ho, hp,
                               gx, ghres, ghout, ghpost)
    st = _strides_from_tensors(dy, x, hr, ho, hp)
    return _build_strided_plan(T, n, D, dtype, st, dy, x, hr, ho, hp,
                               gx, ghres, ghout, ghpost)


def _get_plan(sh, dtype, contig, align, dy, x, hr, ho, hp, gx, ghres, ghout, ghpost):
    """Return a ready plan; cache key includes shape/dtype/layout/alignment."""
    global _LAST
    if contig:
        key = (sh, dtype, 0, align)
    else:
        key = (sh, dtype, 1, _strides_from_tensors(dy, x, hr, ho, hp), align)
    plan = _PC.get(key)
    if plan is None:
        plan = _build_plan(sh, dtype, contig, align, dy, x, hr, ho, hp,
                           gx, ghres, ghout, ghpost)
        _PC[key] = plan
    _LAST = (sh, dtype, contig, align, plan)
    return plan


_PC = {}
_LAST = None


def mhc_post_grad(grad_output, x, h_res, h_out, h_post):
    sh = grad_output.shape
    if sh[-1] <= 0 or grad_output.numel() == 0:
        return (torch.empty_like(grad_output, memory_format=torch.contiguous_format),
                h_res.new_empty(h_res.shape),
                torch.empty_like(h_out, memory_format=torch.contiguous_format),
                h_post.new_empty(h_post.shape))
    dtype = grad_output.dtype
    contig = (grad_output.is_contiguous() and x.is_contiguous()
              and h_res.is_contiguous() and h_out.is_contiguous()
              and h_post.is_contiguous())
    if contig:
        gx = _EL(grad_output)
        ghout = _EL(h_out)
        ghres = _EL(h_res)
        ghpost = _EL(h_post)
    else:
        # Fresh outputs must be contiguous even when inputs are dense but
        # non-contiguous (e.g. transposed h_res / h_post views).
        cf = torch.contiguous_format
        gx = _EL(grad_output, memory_format=cf)
        ghout = _EL(h_out, memory_format=cf)
        ghres = _EL(h_res, memory_format=cf)
        ghpost = _EL(h_post, memory_format=cf)
    p0 = grad_output.data_ptr()
    p1 = x.data_ptr()
    p2 = h_res.data_ptr()
    p3 = h_out.data_ptr()
    p4 = h_post.data_ptr()
    p5 = gx.data_ptr()
    p6 = ghres.data_ptr()
    p7 = ghout.data_ptr()
    p8 = ghpost.data_ptr()
    if contig:
        p = p0 | p1 | p2 | p3 | p4
    else:
        p = p0 | p1 | p2 | p3 | p4 | p5 | p6 | p7 | p8
    align = 0
    if p & 15:
        align = _align_mask(p0, p1, p2, p3, p4, p5, p6, p7, p8, contig)
    last = _LAST
    # The shape-only memo is valid only for contiguous layouts (canonical
    # strides); non-contiguous layouts are always keyed by their exact strides.
    if (contig and last is not None and last[2] and align == last[3]
            and sh == last[0] and dtype == last[1]):
        plan = last[4]
    else:
        plan = _get_plan(sh, dtype, contig, align, grad_output, x, h_res,
                         h_out, h_post, gx, ghres, ghout, ghpost)
    kind, g0, g1, g2, tail, raw, coop, pdl, f, pm, ann, sig = plan
    raw(g0, g1, g2, _RAW(0), f, coop, pdl, pm, None, None, None, None, None,
        ann, sig, (p0, p1, p2, p3, p4, p5, p6, p7, p8) + tail)
    return gx, ghres, ghout, ghpost
