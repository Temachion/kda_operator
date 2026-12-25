"""MhcPostGrad strict-Triton candidate (lead, v11 final).

Operator (CANNBench v2.1.1 level3 `mhc_post_grad`):
    mhc_post_grad(grad_output, x, h_res, h_out, h_post)
        -> (grad_x, grad_h_res, grad_h_out, grad_h_post)
with tokens T = prod(shape[:-2]), n = shape[-2], D = shape[-1]:
    grad_x[k,j]     = sum_i h_res[k,i] * dy[i,j]        (out dtype)
    grad_h_res[k,i] = sum_j x[k,j] * dy[i,j]            (fp32)
    grad_h_out[j]   = sum_i dy[i,j] * h_post[i]         (out dtype)
    grad_h_post[i]  = sum_j dy[i,j] * h_out[j]          (fp32)

Kernel design (strict Triton; all device math/loads/stores/casts are Triton,
no ATen/CANN/HIP-library compute and no torch fallback):
  * Contiguous fast path: code-generated row-split kernel per exact n in 4..8
    (kernel-author design), grid=(n+1, T). Programs of one token are adjacent in
    grid order so they share dy through L2. Programs r<n compute grad_x row r
    and grad_h_res row r; program r==n computes grad_h_out and grad_h_post.
    Each thread owns VEC contiguous columns of a [THREADS, VEC] tile (16B loads
    for fp16/bf16 with VEC=8) and accumulates per-thread fp64 partial sums; one
    cross-thread fp64 tree reduction per output happens after the D loop.
  * Non-contiguous uniform-token-stride views (padded/offset layouts): generic
    strided kernel, one program per token, 3D broadcast fp64 accumulation over
    D blocks, per-tensor token/row/col strides, n in 4..8 (NP=4/8 masking).
  * Numerics: x*dy products are exact in fp32 for fp16/bf16 inputs; products are
    upcast to fp64 before accumulation for grad_h_res/grad_h_post so they match
    the fp64 golden; grad_x/grad_h_out are n-term fp32 sums cast to input dtype.
  * Host: metadata/plan only; fresh torch.empty allocations (empty_like/new_empty);
    caches store metadata + compiled Triton kernel handles only (never tensor
    results); cached handles are keyed by exact Triton specialization (dtype,
    int==1 constexpr, int%16==0 divisibility, 16B tensor alignment, constexprs)
    and launched directly on the raw current HIP stream.
"""
import linecache
import math

import torch
import triton
import triton.language as tl

_DTYPE_KEY = {torch.float16: 0, torch.bfloat16: 1}


def _gen_row_src(n, threads, vec, mask_d):
    """Row-split contiguous kernel source for fixed n/threads/vec/tile width."""
    bd = threads * vec
    L = []
    A = L.append
    A("@triton.jit")
    A("def kern(dy_ptr, x_ptr, hr_ptr, ho_ptr, hp_ptr,")
    A("         gx_ptr, ghr_ptr, gho_ptr, ghp_ptr, D):")
    A("    grp = tl.program_id(0)")
    A("    pid = tl.program_id(1)")
    A(f"    tid = tl.arange(0, {threads})")
    A(f"    vid = tl.arange(0, {vec})")
    A("    offs2 = tid[:, None] * VEC + vid[None, :]".replace("VEC", str(vec)))
    A(f"    r_dy_base = dy_ptr + pid * ({n} * D)")
    A(f"    r_x_base = x_ptr + pid * ({n} * D)")
    A(f"    r_gx_base = gx_ptr + pid * ({n} * D)")
    A(f"    o_dy_base = dy_ptr + pid * ({n} * D)")
    A("    o_ho_base = ho_ptr + pid * D")
    A("    o_gho_base = gho_ptr + pid * D")
    A(f"    if grp == {n}:")
    for i in range(n):
        A(f"        o_hp_{i} = tl.load(hp_ptr + pid * {n} + {i}).to(tl.float32)")
    for i in range(n):
        A(f"        o_b_{i} = tl.zeros([{threads}], dtype=tl.float64)")
    A(f"        for o_d0 in range(0, D, {bd}):")
    A("            o_cols = o_d0 + offs2")
    A("            o_md = o_cols < D" if mask_d else f"            o_md = offs2 < {bd}")
    for i in range(n):
        A(f"            o_dy_{i} = tl.load(o_dy_base + {i} * D + o_cols, mask=o_md, other=0.0).to(tl.float32)")
    A("            o_ho = tl.load(o_ho_base + o_cols, mask=o_md, other=0.0).to(tl.float32)")
    expr = " + ".join(f"o_hp_{i} * o_dy_{i}" for i in range(n))
    A(f"            o_gho = {expr}")
    A("            tl.store(o_gho_base + o_cols, o_gho.to(gho_ptr.dtype.element_ty), mask=o_md)")
    for i in range(n):
        A(f"            o_b_{i} += tl.sum((o_dy_{i} * o_ho).to(tl.float64), axis=1)")
    for i in range(n):
        A(f"        tl.store(ghp_ptr + pid * {n} + {i}, tl.sum(o_b_{i}).to(tl.float32))")
    A("    else:")
    for i in range(n):
        A(f"        r_hr_{i} = tl.load(hr_ptr + pid * {n*n} + grp * {n} + {i}).to(tl.float32)")
    for i in range(n):
        A(f"        r_a_{i} = tl.zeros([{threads}], dtype=tl.float64)")
    A(f"        for r_d0 in range(0, D, {bd}):")
    A("            r_cols = r_d0 + offs2")
    A("            r_md = r_cols < D" if mask_d else f"            r_md = offs2 < {bd}")
    for i in range(n):
        A(f"            r_dy_{i} = tl.load(r_dy_base + {i} * D + r_cols, mask=r_md, other=0.0).to(tl.float32)")
    A("            r_x = tl.load(r_x_base + grp * D + r_cols, mask=r_md, other=0.0).to(tl.float32)")
    expr = " + ".join(f"r_hr_{i} * r_dy_{i}" for i in range(n))
    A(f"            r_gx = {expr}")
    A("            tl.store(r_gx_base + grp * D + r_cols, r_gx.to(gx_ptr.dtype.element_ty), mask=r_md)")
    for i in range(n):
        A(f"            r_a_{i} += tl.sum((r_x * r_dy_{i}).to(tl.float64), axis=1)")
    for i in range(n):
        A(f"        tl.store(ghr_ptr + pid * {n*n} + grp * {n} + {i}, tl.sum(r_a_{i}).to(tl.float32))")
    return "\n".join(L) + "\n"


def _gen_strided_src(n, np_, bd):
    """General strided kernel: one program per token, 3D broadcast fp64 acc."""
    L = []
    A = L.append
    A("@triton.jit")
    A("def kern(dy_ptr, x_ptr, hr_ptr, ho_ptr, hp_ptr,")
    A("         gx_ptr, ghr_ptr, gho_ptr, ghp_ptr, D,")
    A("         s_dy0, s_dy1, s_dy2, s_x0, s_x1, s_x2,")
    A("         s_hr0, s_hr1, s_hr2, s_ho0, s_ho1, s_hp0):")
    A("    pid = tl.program_id(0)")
    A(f"    offs_n = tl.arange(0, {np_})")
    A(f"    mask_n = offs_n < {n}")
    A(f"    offs_d = tl.arange(0, {bd})")
    A("    hr = tl.load(hr_ptr + pid * s_hr0 + offs_n[:, None] * s_hr1 + offs_n[None, :] * s_hr2,")
    A("                 mask=mask_n[:, None] & mask_n[None, :], other=0.0)")
    A("    hp = tl.load(hp_ptr + pid * s_hp0 + offs_n, mask=mask_n, other=0.0)")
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
    A(f"    tl.store(ghr_ptr + pid * ({n*n}) + offs_n[:, None] * {n} + offs_n[None, :],")
    A("             ghr_acc.to(tl.float32), mask=mask_n[:, None] & mask_n[None, :])")
    A(f"    tl.store(ghp_ptr + pid * {n} + offs_n, ghp_acc.to(tl.float32), mask=mask_n)")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# cache / launch infrastructure (lead host wrapper)
# ---------------------------------------------------------------------------
_KSRC = {}       # kernel source name -> triton jit function
_PC = {}         # plan key -> plan dict
_LAST = [None, None, None, False]   # last (shape, dtype, plan, contig) fast path


def _get_kernel(src, name):
    kern = _KSRC.get(name)
    if kern is not None:
        return kern
    fname = f"<mhc_{name}>"
    linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
    ns = {"triton": triton, "tl": tl}
    exec(compile(src, fname, "exec"), ns)
    _KSRC[name] = ns["kern"]
    return ns["kern"]


def _int_spec(v):
    if v == 1:
        return 1
    if v % 16 == 0:
        return 2
    return 0


def _compile_entry(kern, grid, args, nw):
    """Compile (or fetch) one kernel and return its raw C launcher entry."""
    k = kern[grid](*args, num_warps=nw)
    run = k.run
    if getattr(run, "profile_scratch_size", 0):
        raise RuntimeError("unexpected profiling scratch in MhcPostGrad kernel")
    return (run.launch, run.launch_cooperative_grid, k.function, k.packed_metadata)


# contiguous row-kernel config per (n, D): (threads, vec, num_warps, BD).
# Measured on BW1000: for n=4 a 1024-wide [128,8] tile (nw=2) is fastest when
# D is a multiple of 1024 or not divisible by 512; when D is a multiple of 512
# but not 1024 (e.g. 2560) an exact 512-wide [64,8] tile (nw=1) avoids the
# masked tail and is ~13% faster (bf16).  n=5..8 use [64,8]x512 (nw=1) for
# D>=1024 and [64,4]x256 (nw=1) below.
def _row_cfg(n, D):
    if D < 1024:
        return (64, 4, 1, 256)
    if n == 4 and (D % 1024 != 0) and (D % 512 == 0):
        return (64, 8, 1, 512)
    if n == 4:
        return (128, 8, 2, 1024)
    return (64, 8, 1, 512)


def _row_plan(T, n, D, dtype):
    threads, vec, nw, bd = _row_cfg(n, D)
    mask_d = (D % bd) != 0
    kname = f"row_{n}_{threads}_{vec}_{int(mask_d)}"
    return {
        "kind": 0,
        "kname": kname, "src": _gen_row_src(n, threads, vec, mask_d),
        "grid": (n + 1, T, 1), "nw": nw,
        "args_tail": (),
        "ent": {}, "e0": None,
    }


def _strided_plan(T, n, D, dtype, strides):
    (s_dy0, s_dy1, s_dy2, s_x0, s_x1, s_x2, s_hr0, s_hr1, s_hr2,
     s_ho0, s_ho1, s_hp0, s_hp1) = strides
    if s_hp1 != 1:
        raise ValueError("h_post column stride must be 1 (padded views unsupported)")
    np_ = 4 if n <= 4 else 8
    bd = 128
    kname = f"strided_{n}_{np_}_{bd}"
    ints = (s_dy0, s_dy1, s_dy2, s_x0, s_x1, s_x2,
            s_hr0, s_hr1, s_hr2, s_ho0, s_ho1, s_hp0)
    return {
        "kind": 1,
        "kname": kname, "src": _gen_strided_src(n, np_, bd),
        "grid": (T, 1, 1), "nw": 4,
        "args_tail": ints,
        "ent": {}, "e0": None,
    }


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


def mhc_post_grad(grad_output, x, h_res, h_out, h_post):
    sh = grad_output.shape
    n = int(sh[-2])
    D = int(sh[-1])
    if n < 1 or n > 8:
        raise ValueError(f"unsupported n={n} (supported 1..8)")
    dtype = grad_output.dtype
    if D <= 0 or grad_output.numel() == 0:
        return (torch.empty_like(grad_output, memory_format=torch.contiguous_format),
                h_res.new_empty(h_res.shape),
                torch.empty_like(h_out, memory_format=torch.contiguous_format),
                h_post.new_empty(h_post.shape))
    T = int(grad_output.numel() // (n * D))

    contig = (grad_output.is_contiguous() and x.is_contiguous()
              and h_res.is_contiguous() and h_out.is_contiguous()
              and h_post.is_contiguous())
    if contig:
        pkey = (T, n, D, dtype)
        if _LAST[3] and sh == _LAST[0] and dtype == _LAST[1]:
            plan = _LAST[2]
        else:
            plan = _PC.get(pkey)
            if plan is None:
                if dtype not in _DTYPE_KEY:
                    raise ValueError("grad_output/x/h_out must be fp16 or bf16")
                if (x.dtype != dtype or h_out.dtype != dtype
                        or h_res.dtype != torch.float32
                        or h_post.dtype != torch.float32):
                    raise ValueError("unsupported input dtype combination")
                if (h_res.numel() != T * n * n or h_out.numel() != T * D
                        or h_post.numel() != T * n):
                    raise ValueError("inconsistent input shapes")
                if 4 <= n <= 8:
                    plan = _row_plan(T, n, D, dtype)
                else:
                    plan = _strided_plan(
                        T, n, D, dtype,
                        _strides_from_tensors(grad_output, x, h_res, h_out, h_post))
                _PC[pkey] = plan
    else:
        if dtype not in _DTYPE_KEY:
            raise ValueError("grad_output/x/h_out must be fp16 or bf16")
        st = _strides_from_tensors(grad_output, x, h_res, h_out, h_post)
        pkey = (T, n, D, dtype, st)
        plan = _PC.get(pkey)
        if plan is None:
            if (x.dtype != dtype or h_out.dtype != dtype
                    or h_res.dtype != torch.float32
                    or h_post.dtype != torch.float32):
                raise ValueError("unsupported input dtype combination")
            if (h_res.numel() != T * n * n or h_out.numel() != T * D
                    or h_post.numel() != T * n):
                raise ValueError("inconsistent input shapes")
            plan = _strided_plan(T, n, D, dtype, st)
            _PC[pkey] = plan
    _LAST[0], _LAST[1], _LAST[2], _LAST[3] = sh, dtype, plan, contig

    if contig:
        gx = torch.empty_like(grad_output)
        ghout = torch.empty_like(h_out)
    else:
        gx = torch.empty_like(grad_output, memory_format=torch.contiguous_format)
        ghout = torch.empty_like(h_out, memory_format=torch.contiguous_format)
    ghres = h_res.new_empty(h_res.shape)
    ghpost = h_post.new_empty(h_post.shape)

    # Fresh outputs come from the torch caching allocator (>= 256B aligned);
    # check the input alignments explicitly and, on the (correctness-only)
    # strided path, the outputs too.
    p = (int(grad_output.data_ptr()) | int(x.data_ptr()) | int(h_res.data_ptr())
         | int(h_out.data_ptr()) | int(h_post.data_ptr()))
    if plan["kind"]:
        p |= (int(gx.data_ptr()) | int(ghres.data_ptr()) | int(ghout.data_ptr())
              | int(ghpost.data_ptr()))
    if p & 15:
        align = 0
        if int(grad_output.data_ptr()) & 15:
            align |= 1
        if int(x.data_ptr()) & 15:
            align |= 2
        if int(h_res.data_ptr()) & 15:
            align |= 4
        if int(h_out.data_ptr()) & 15:
            align |= 8
        if int(h_post.data_ptr()) & 15:
            align |= 16
        if plan["kind"]:
            if int(gx.data_ptr()) & 15:
                align |= 32
            if int(ghres.data_ptr()) & 15:
                align |= 64
            if int(ghout.data_ptr()) & 15:
                align |= 128
            if int(ghpost.data_ptr()) & 15:
                align |= 256
    else:
        align = 0

    args = (grad_output, x, h_res, h_out, h_post,
            gx, ghres, ghout, ghpost, D) + plan["args_tail"]
    if align:
        ent = plan["ent"].get(align)
    else:
        ent = plan["e0"]
    if ent is None:
        kern = _get_kernel(plan["src"], plan["kname"])
        ent = _compile_entry(kern, plan["grid"], args, plan["nw"])
        if align:
            plan["ent"][align] = ent
        else:
            plan["e0"] = ent
    raw, coop, f, pm = ent
    stream = torch._C._cuda_getCurrentRawStream(0)
    g0, g1, g2 = plan["grid"]
    raw(coop, g0, g1, g2, stream, f, None, pm, None, None, None, *args)
    return gx, ghres, ghout, ghpost
