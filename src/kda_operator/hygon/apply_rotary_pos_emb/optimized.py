"""ApplyRotaryPosEmb - strict Triton candidate v2 for Hygon BW1000 (gfx936).

Highlights
----------
* Fused q+k single-kernel launch (cos/sin loaded once, shared by q and k).
* Contiguous fast path: layout-specialised row-block kernels for half and
  interleaved modes; interleaved loads full rows contiguously and splits
  even/odd lanes via tl.reshape + tl.split (vectorised loads/stores).
* Generic arbitrary-stride fallback kernel (non-contiguous views, offset
  views, stride-0 expand views, non-contiguous cos/sin, 3D cos/sin).
* Low-overhead host path: compiled Triton kernel handles are cached per
  (shape, strides, dtype, device, layout, mode, pointer alignment) and
  launched through Triton's own HIP launcher with a fresh current-stream
  lookup per call.  No tensor values, outputs or streams are cached; outputs
  are freshly allocated (standard contiguous strides) on every call.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from triton import knobs as _triton_knobs

try:
    _GET_RAW_STREAM = torch._C._cuda_getCurrentRawStream
except Exception:  # pragma: no cover
    _GET_RAW_STREAM = None
try:
    _GET_CURRENT_DEVICE = torch._C._cuda_getDevice
except Exception:  # pragma: no cover
    _GET_CURRENT_DEVICE = None

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_INT32_MAX = (1 << 31) - 1

# Triton launch hooks are HookChain objects whose `.calls` list is empty in the
# normal case.  Capture the underlying lists so a later registration is seen.
_HOOK_CALLS = []
for _h in (_triton_knobs.runtime.launch_enter_hook, _triton_knobs.runtime.launch_exit_hook):
    if _h is None:
        continue
    _calls = getattr(_h, "calls", None)
    _HOOK_CALLS.append(_calls if _calls is not None else _h)


def _hooks_active() -> bool:
    for c in _HOOK_CALLS:
        if c:
            return True
    return False


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------


@triton.jit
def _ld(ptr, offs, mask, HAS_MASK: tl.constexpr):
    if HAS_MASK:
        return tl.load(ptr + offs, mask=mask, other=0.0)
    else:
        return tl.load(ptr + offs)


@triton.jit
def _st(ptr, offs, val, mask, HAS_MASK: tl.constexpr):
    if HAS_MASK:
        tl.store(ptr + offs, val, mask=mask)
    else:
        tl.store(ptr + offs, val)


@triton.jit
def _rope_rows_half_kernel(
    q_ptr, k_ptr, cos_ptr, sin_ptr, qo_ptr, ko_ptr,
    total_rows, S, N,
    D_HALF: tl.constexpr,
    ROWS: tl.constexpr,
    BD: tl.constexpr,
    LAYOUT: tl.constexpr,
    D_POW2: tl.constexpr,
    COS_BATCH: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    """Contiguous fast path, half (LLaMA) mode, fused q+k."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)

    if LAYOUT == 0:
        s = (rows // N) % S
    else:
        s = rows % S
    b = rows // (N * S)
    if COS_BATCH:
        cos_row = b * S + s
    else:
        cos_row = s
    cos_base = cos_row * D_HALF

    d = tl.arange(0, BD)
    HAS_MASK: tl.constexpr = NEED_MASK or (not D_POW2)
    if HAS_MASK:
        rmask = rows < total_rows
        if D_POW2:
            m = rmask[:, None]
        else:
            m = rmask[:, None] & (d < D_HALF)[None, :]
    else:
        m = d

    c = _ld(cos_ptr, cos_base[:, None] + d[None, :], m, HAS_MASK).to(tl.float32)
    sn = _ld(sin_ptr, cos_base[:, None] + d[None, :], m, HAS_MASK).to(tl.float32)

    base = rows * (2 * D_HALF)
    off1 = base[:, None] + d[None, :]
    off2 = off1 + D_HALF

    q1 = _ld(q_ptr, off1, m, HAS_MASK).to(tl.float32)
    q2 = _ld(q_ptr, off2, m, HAS_MASK).to(tl.float32)
    _st(qo_ptr, off1, (q1 * c - q2 * sn).to(qo_ptr.dtype.element_ty), m, HAS_MASK)
    _st(qo_ptr, off2, (q2 * c + q1 * sn).to(qo_ptr.dtype.element_ty), m, HAS_MASK)

    k1 = _ld(k_ptr, off1, m, HAS_MASK).to(tl.float32)
    k2 = _ld(k_ptr, off2, m, HAS_MASK).to(tl.float32)
    _st(ko_ptr, off1, (k1 * c - k2 * sn).to(ko_ptr.dtype.element_ty), m, HAS_MASK)
    _st(ko_ptr, off2, (k2 * c + k1 * sn).to(ko_ptr.dtype.element_ty), m, HAS_MASK)


@triton.jit
def _rope_rows_interleaved_kernel(
    q_ptr, k_ptr, cos_ptr, sin_ptr, qo_ptr, ko_ptr,
    total_rows, S, N,
    D_HALF: tl.constexpr,
    ROWS: tl.constexpr,
    BD: tl.constexpr,
    BD_FULL: tl.constexpr,
    LAYOUT: tl.constexpr,
    D_POW2: tl.constexpr,
    COS_BATCH: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    """Contiguous fast path, interleaved (GPT-J) mode, fused q+k."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)

    if LAYOUT == 0:
        s = (rows // N) % S
    else:
        s = rows % S
    b = rows // (N * S)
    if COS_BATCH:
        cos_row = b * S + s
    else:
        cos_row = s
    cos_base = cos_row * D_HALF

    d = tl.arange(0, BD)
    HAS_MASK: tl.constexpr = NEED_MASK or (not D_POW2)
    if HAS_MASK:
        rmask = rows < total_rows
        if D_POW2:
            m = rmask[:, None]
        else:
            m = rmask[:, None] & (d < D_HALF)[None, :]
    else:
        m = d

    c = _ld(cos_ptr, cos_base[:, None] + d[None, :], m, HAS_MASK).to(tl.float32)
    sn = _ld(sin_ptr, cos_base[:, None] + d[None, :], m, HAS_MASK).to(tl.float32)

    D: tl.constexpr = 2 * D_HALF
    dfull = tl.arange(0, BD_FULL)
    HAS_MASK_F: tl.constexpr = NEED_MASK or (not D_POW2)
    if HAS_MASK_F:
        rmask_f = rows < total_rows
        if D_POW2:
            mf = rmask_f[:, None]
        else:
            mf = rmask_f[:, None] & (dfull < D)[None, :]
    else:
        mf = d
    off = rows[:, None] * D + dfull[None, :]

    q = _ld(q_ptr, off, mf, HAS_MASK_F).to(tl.float32)
    qe, qo = tl.split(tl.reshape(q, (ROWS, BD, 2)))
    yqe = qe * c - qo * sn
    yqo = qo * c + qe * sn
    yq = tl.reshape(tl.join(yqe, yqo), (ROWS, BD_FULL))
    _st(qo_ptr, off, yq.to(qo_ptr.dtype.element_ty), mf, HAS_MASK_F)

    k = _ld(k_ptr, off, mf, HAS_MASK_F).to(tl.float32)
    ke, ko = tl.split(tl.reshape(k, (ROWS, BD, 2)))
    yke = ke * c - ko * sn
    yko = ko * c + ke * sn
    yk = tl.reshape(tl.join(yke, yko), (ROWS, BD_FULL))
    _st(ko_ptr, off, yk.to(ko_ptr.dtype.element_ty), mf, HAS_MASK_F)


@triton.jit
def _rope_generic_kernel(
    q_ptr, k_ptr, cos_ptr, sin_ptr, qo_ptr, ko_ptr,
    total_rows, S, N,
    D_HALF: tl.constexpr,
    q_st_b, q_st_s, q_st_n, q_st_d,
    k_st_b, k_st_s, k_st_n, k_st_d,
    c_st_b, c_st_s, c_st_d,
    s_st_b, s_st_s, s_st_d,
    ROWS: tl.constexpr,
    BD: tl.constexpr,
    LAYOUT: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    D_POW2: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    """Arbitrary-stride fallback; outputs contiguous in logical order."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)

    if LAYOUT == 0:
        n = rows % N
        s = (rows // N) % S
    else:
        s = rows % S
        n = (rows // S) % N
    b = rows // (N * S)

    q_base = b * q_st_b + s * q_st_s + n * q_st_n
    k_base = b * k_st_b + s * k_st_s + n * k_st_n
    c_base = b * c_st_b + s * c_st_s
    s_base = b * s_st_b + s * s_st_s

    d = tl.arange(0, BD)
    HAS_MASK: tl.constexpr = NEED_MASK or (not D_POW2)
    if HAS_MASK:
        rmask = rows < total_rows
        if D_POW2:
            m = rmask[:, None]
        else:
            m = rmask[:, None] & (d < D_HALF)[None, :]
    else:
        m = d

    c_off = c_base[:, None] + (d * c_st_d)[None, :]
    s_off = s_base[:, None] + (d * s_st_d)[None, :]
    c = _ld(cos_ptr, c_off, m, HAS_MASK).to(tl.float32)
    sn = _ld(sin_ptr, s_off, m, HAS_MASK).to(tl.float32)

    D: tl.constexpr = 2 * D_HALF
    if INTERLEAVED:
        qo_e = q_base[:, None] + ((2 * d) * q_st_d)[None, :]
        qo_o = qo_e + q_st_d
        ko_e = k_base[:, None] + ((2 * d) * k_st_d)[None, :]
        ko_o = ko_e + k_st_d
        out_e = rows[:, None] * D + (2 * d)[None, :]
        out_o = out_e + 1

        qe = _ld(q_ptr, qo_e, m, HAS_MASK).to(tl.float32)
        qo = _ld(q_ptr, qo_o, m, HAS_MASK).to(tl.float32)
        _st(qo_ptr, out_e, (qe * c - qo * sn).to(qo_ptr.dtype.element_ty), m, HAS_MASK)
        _st(qo_ptr, out_o, (qo * c + qe * sn).to(qo_ptr.dtype.element_ty), m, HAS_MASK)

        ke = _ld(k_ptr, ko_e, m, HAS_MASK).to(tl.float32)
        ko = _ld(k_ptr, ko_o, m, HAS_MASK).to(tl.float32)
        _st(ko_ptr, out_e, (ke * c - ko * sn).to(ko_ptr.dtype.element_ty), m, HAS_MASK)
        _st(ko_ptr, out_o, (ko * c + ke * sn).to(ko_ptr.dtype.element_ty), m, HAS_MASK)
    else:
        qo1 = q_base[:, None] + (d * q_st_d)[None, :]
        qo2 = qo1 + D_HALF * q_st_d
        ko1 = k_base[:, None] + (d * k_st_d)[None, :]
        ko2 = ko1 + D_HALF * k_st_d
        out1 = rows[:, None] * D + d[None, :]
        out2 = out1 + D_HALF

        q1 = _ld(q_ptr, qo1, m, HAS_MASK).to(tl.float32)
        q2 = _ld(q_ptr, qo2, m, HAS_MASK).to(tl.float32)
        _st(qo_ptr, out1, (q1 * c - q2 * sn).to(qo_ptr.dtype.element_ty), m, HAS_MASK)
        _st(qo_ptr, out2, (q2 * c + q1 * sn).to(qo_ptr.dtype.element_ty), m, HAS_MASK)

        k1 = _ld(k_ptr, ko1, m, HAS_MASK).to(tl.float32)
        k2 = _ld(k_ptr, ko2, m, HAS_MASK).to(tl.float32)
        _st(ko_ptr, out1, (k1 * c - k2 * sn).to(ko_ptr.dtype.element_ty), m, HAS_MASK)
        _st(ko_ptr, out2, (k2 * c + k1 * sn).to(ko_ptr.dtype.element_ty), m, HAS_MASK)


# ---------------------------------------------------------------------------
# Host-side configuration / launch cache
# ---------------------------------------------------------------------------

# Plan cache: key -> (launch, coop, gx, gy, gz, function, packed_metadata, tail, compiled_kernel)
_LAUNCH_CACHE: dict = {}
_CACHE_MAX = 4096

# Tuned (ROWS, num_warps) by (dtype_name, D, layout, mode), from the BW1000
# sweep over the official shapes (see experiments/.../scout/sweep*.json).
# Other shapes fall back to a roofline-oriented heuristic below.
_TUNED = {
    ("float16", 128, 0, "half"): (16, 8),    # c1, c7, c16
    ("float32", 64, 0, "half"): (16, 8),     # c2, c11
    ("bfloat16", 128, 0, "half"): (16, 8),   # c3, c18
    ("float16", 128, 1, "half"): (16, 8),    # c4, c19
    ("float32", 128, 0, "int"): (8, 8),      # c5, c20
    ("bfloat16", 64, 1, "int"): (32, 8),     # c6, c12
    ("float32", 128, 0, "half"): (4, 2),     # c8, c14
    ("bfloat16", 128, 1, "half"): (8, 2),    # c9, c15
    ("float16", 128, 0, "int"): (8, 2),      # c10
    ("float16", 64, 0, "half"): (8, 2),      # c13
    ("float32", 64, 1, "int"): (16, 8),      # c17
}

# Per-shape overrides for the official shapes where the shared
# (dtype, D, layout, mode) key forces a compromise.  Measured on BW1000 device 6
# with the candidate's own direct-launch path (probe_configs.json).
_SHAPE_TUNED = {
    # (dtype_name, D, layout, mode, B, S, N): (ROWS, warps)
    ("bfloat16", 128, 0, "half", 31, 251, 7): (8, 2),     # c3  48.4 -> 45.5 us
    ("float16", 128, 0, "half", 13, 511, 13): (8, 2),     # c7  71.5 -> 69.8 us
    ("bfloat16", 64, 1, "int", 17, 1021, 15): (16, 2),    # c6  105.0 -> 103.4 us
    ("float16", 128, 1, "half", 15, 511, 16): (8, 4),     # c4  98.5 -> 98.0 us
    ("float32", 64, 0, "half", 19, 1023, 19): (8, 4),     # c11 285.0 -> 283.9 us
    ("float16", 128, 0, "half", 16, 512, 16): (8, 4),     # c1  marginal (-0.5%)
    ("float32", 128, 0, "int", 8, 2048, 16): (4, 4),      # c5  marginal (-0.3%)
    ("float32", 128, 0, "int", 7, 2047, 7): (4, 4),       # c20 marginal (-0.9%)
}


def _next_pow2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def _heuristic_config(dtype, D, layout, interleaved, total_rows):
    """~1-2K elements per program, 4-8 warps (tuned sweep default)."""
    if D <= 64:
        rows, warps = 16, 8
    elif D <= 128:
        rows, warps = 8, 4
    elif D <= 256:
        rows, warps = 4, 4
    elif D <= 512:
        rows, warps = 2, 4
    elif D <= 1024:
        rows, warps = 1, 4
    else:
        rows, warps = 1, 8
    if total_rows < rows:
        rows = max(1, _next_pow2(total_rows))
    return rows, warps


def _pick_config(dtype, D, layout, interleaved, total_rows,
                 B=None, S=None, N=None):
    dtn = str(dtype).replace("torch.", "")
    mode = "int" if interleaved else "half"
    if B is not None:
        cfg = _SHAPE_TUNED.get((dtn, D, layout, mode, B, S, N))
        if cfg is not None:
            rows, warps = cfg
            if total_rows < rows:
                rows = max(1, _next_pow2(total_rows))
            return rows, warps
    key = (dtn, D, layout, mode)
    cfg = _TUNED.get(key)
    if cfg is not None:
        rows, warps = cfg
    else:
        rows, warps = _heuristic_config(dtype, D, layout, interleaved, total_rows)
    if total_rows < rows:
        rows = max(1, _next_pow2(total_rows))
    return rows, warps


def _plan_from_kernel(kk, grid, args):
    """Build a direct-launch plan from a compiled Triton kernel, or None."""
    if _GET_RAW_STREAM is None or _hooks_active():
        return None
    run = getattr(kk, "run", None)
    if run is None or not hasattr(run, "launch"):
        return None
    if getattr(run, "profile_scratch_size", 0) != 0:
        return None
    kk._init_handles()
    run = kk.run
    gx = grid[0]
    gy = grid[1] if len(grid) > 1 else 1
    gz = grid[2] if len(grid) > 2 else 1
    return (run.launch, run.launch_cooperative_grid, gx, gy, gz,
            kk.function, kk.packed_metadata, tuple(args), kk)


def _cache_plan(key, plan):
    if len(_LAUNCH_CACHE) >= _CACHE_MAX:
        _LAUNCH_CACHE.clear()
    _LAUNCH_CACHE[key] = plan


_empty_like = torch.empty_like
_empty = torch.empty
_CACHE = _LAUNCH_CACHE
_CF = torch.contiguous_format


_DTYPE_SET = frozenset((torch.float16, torch.bfloat16, torch.float32))
_LAYOUT_MAP = {0: 0, 1: 1}
_MODE_MAP = {"half": 0, "interleaved": 1}
_C = _LAUNCH_CACHE
_EMPTY_LIKE = torch.empty_like
_EMPTY = torch.empty
_GET_STREAM = _GET_RAW_STREAM
_GET_DEV = _GET_CURRENT_DEVICE
_HOOKS_ACTIVE = _hooks_active


def _apply_impl(query, key, cos, sin, layout=0, rotaryMode="half",
                rows=None, warps=None, force_jit=False):
    q, k, c, s = query, key, cos, sin
    # --- minimal validation (same contract as candidate_final) ---
    if not isinstance(q, torch.Tensor) or q.dim() != 4:
        raise ValueError("query must be a 4D tensor")
    q_shape = q.shape
    if k.shape != q_shape:
        raise ValueError("query and key must have the same shape")
    D = q_shape[-1]
    if D & 1:
        raise ValueError("head_dim must be even")
    if c.shape != s.shape:
        raise ValueError("cos and sin must have the same shape")
    interleaved = rotaryMode == "interleaved"
    layout_i = 1 if layout == 1 else 0
    if layout_i == 0:
        B, S, N, _ = q_shape
    else:
        B, N, S, _ = q_shape
    D_half = D >> 1
    cos_dim = c.dim()
    if cos_dim == 2:
        if c.shape != (S, D_half):
            raise ValueError("2D cos/sin must have shape (S, D//2)")
    elif cos_dim == 3:
        if c.shape != (B, S, D_half):
            raise ValueError("3D cos/sin must have shape (B, S, D//2)")
    else:
        raise ValueError("cos/sin must be 2D or 3D")

    dt = q.dtype
    dev_idx = q.get_device()
    total_rows = B * S * N
    hooks = _HOOKS_ACTIVE()

    # --- contiguous fast path ---
    if (dt is k.dtype is c.dtype is s.dtype and dt in _DTYPE_SET
            and q.is_contiguous() and k.is_contiguous()
            and c.is_contiguous() and s.is_contiguous()
            and dev_idx == k.get_device() == c.get_device() == s.get_device()
            and total_rows and D_half and total_rows * D <= _INT32_MAX):
        out_q = _EMPTY_LIKE(q)
        out_k = _EMPTY_LIKE(k)
        qp = q.data_ptr()
        kp = k.data_ptr()
        cp = c.data_ptr()
        sp = s.data_ptr()
        oqp = out_q.data_ptr()
        okp = out_k.data_ptr()
        align = ((qp & 15) | ((kp & 15) << 4) | ((cp & 15) << 8)
                 | ((sp & 15) << 12) | ((oqp & 15) << 16) | ((okp & 15) << 20))
        if rows is None and warps is None and not force_jit and not hooks:
            key0 = (interleaved, dev_idx, dt, layout_i, cos_dim, B, S, N, D, align)
            plan = _C.get(key0)
            if plan is not None:
                launch, coop, gx, gy, gz, fn, pm, tail, _kk = plan
                if _GET_DEV is None or _GET_DEV() == dev_idx:
                    launch(coop, gx, gy, gz, _GET_STREAM(dev_idx), fn, None, pm,
                           None, None, None, qp, kp, cp, sp, oqp, okp, *tail)
                    return out_q, out_k
        return _slow_contig(q, k, c, s, out_q, out_k, B, S, N, D, D_half,
                            total_rows, layout_i, interleaved, cos_dim, rows, warps,
                            force_jit, dev_idx, dt, qp, kp, cp, sp, oqp, okp, align)

    # --- generic strided fallback ---
    if total_rows == 0 or D_half == 0:
        out_q = _EMPTY(q_shape, dtype=q.dtype, device=q.device)
        out_k = _EMPTY(k.shape, dtype=k.dtype, device=k.device)
        return out_q, out_k
    return _generic_impl(q, k, c, s, B, S, N, D, D_half, layout_i, interleaved,
                         cos_dim, total_rows, rows, warps, dev_idx, dt, force_jit)


def _slow_contig(q, k, c, s, out_q, out_k, B, S, N, D, D_half,
                 total_rows, layout_i, interleaved, cos_dim, rows, warps, force_jit,
                 dev_idx, dt, qp, kp, cp, sp, oqp, okp, align):
    use_direct = (not force_jit) and not _HOOKS_ACTIVE()
    if use_direct and _GET_DEV is not None:
        try:
            use_direct = _GET_DEV() == dev_idx
        except Exception:
            use_direct = False
    explicit_cfg = (rows is not None) or (warps is not None)
    if explicit_cfg:
        key0 = (interleaved, dev_idx, dt, layout_i, cos_dim,
                B, S, N, D, align, rows, warps)
    else:
        key0 = (interleaved, dev_idx, dt, layout_i, cos_dim,
                B, S, N, D, align)
    plan = _C.get(key0)
    if plan is not None and use_direct:
        launch, coop, gx, gy, gz, fn, pm, tail, _kk = plan
        launch(coop, gx, gy, gz, _GET_STREAM(dev_idx), fn, None, pm,
               None, None, None, qp, kp, cp, sp, oqp, okp, *tail)
        return out_q, out_k
    BD = _next_pow2(D_half)
    BD_FULL = 2 * BD
    D_pow2 = (D_half == BD)
    cos_batch = (cos_dim == 3)
    if rows is None or warps is None:
        r_sel, w_sel = _pick_config(dt, D, layout_i, interleaved, total_rows,
                                    B, S, N)
        if rows is None:
            rows = r_sel
        if warps is None:
            warps = w_sel
    ROWS = rows
    if total_rows < ROWS:
        ROWS = max(1, _next_pow2(total_rows))
    need_mask = (total_rows % ROWS) != 0
    grid = ((total_rows + ROWS - 1) // ROWS,)
    if interleaved:
        args = (total_rows, S, N, D_half, ROWS, BD, BD_FULL,
                layout_i, D_pow2, cos_batch, need_mask)
        jit_kernel = _rope_rows_interleaved_kernel
    else:
        args = (total_rows, S, N, D_half, ROWS, BD,
                layout_i, D_pow2, cos_batch, need_mask)
        jit_kernel = _rope_rows_half_kernel
    if use_direct:
        kk = jit_kernel.run(q, k, c, s, out_q, out_k, *args,
                            grid=grid, warmup=False, num_warps=warps)
        plan = _plan_from_kernel(kk, grid, args) if kk is not None else None
        if plan is not None:
            _cache_plan(key0, plan)
    else:
        jit_kernel[grid](q, k, c, s, out_q, out_k, *args, num_warps=warps)
    return out_q, out_k


def _generic_impl(q, k, c, s, B, S, N, D, D_half, layout_i, interleaved,
                  cos_dim, total_rows, rows, warps, dev_idx, dt, force_jit):
    q_shape = q.shape
    fast = (dt is k.dtype is c.dtype is s.dtype and dt in _DTYPE_SET
            and q.is_contiguous() and k.is_contiguous()
            and c.is_contiguous() and s.is_contiguous()
            and dev_idx == k.get_device() == c.get_device() == s.get_device()
            and total_rows * D <= _INT32_MAX)
    if fast:
        out_q = _EMPTY_LIKE(q)
        out_k = _EMPTY_LIKE(k)
    else:
        out_q = _EMPTY(q_shape, dtype=q.dtype, device=q.device)
        out_k = _EMPTY(k.shape, dtype=k.dtype, device=k.device)
    if q.dtype not in _DTYPES:
        raise ValueError(f"unsupported dtype {q.dtype}; expected float16/bfloat16/float32")
    if not (q.dtype is k.dtype is c.dtype is s.dtype):
        raise ValueError("query/key/cos/sin must all share one dtype")
    if q.get_device() != k.get_device() or q.get_device() != c.get_device() \
            or q.get_device() != s.get_device():
        raise ValueError("query/key/cos/sin must be on the same device")
    qs, ks = q.stride(), k.stride()
    if layout_i == 0:
        q_st_b, q_st_s, q_st_n, q_st_d = qs
        k_st_b, k_st_s, k_st_n, k_st_d = ks
    else:
        q_st_b, q_st_n, q_st_s, q_st_d = qs
        k_st_b, k_st_n, k_st_s, k_st_d = ks
    if cos_dim == 2:
        c_st_b = 0
        c_st_s, c_st_d = c.stride()
        s_st_b = 0
        s_st_s, s_st_d = s.stride()
    else:
        c_st_b, c_st_s, c_st_d = c.stride()
        s_st_b, s_st_s, s_st_d = s.stride()
    BD = _next_pow2(D_half)
    D_pow2 = (D_half == BD)
    if rows is None or warps is None:
        r_sel, w_sel = _pick_config(q.dtype, D, layout_i, interleaved, total_rows,
                                    B, S, N)
        if rows is None:
            rows = r_sel
        if warps is None:
            warps = w_sel
    ROWS = rows
    if total_rows < ROWS:
        ROWS = max(1, _next_pow2(total_rows))
    need_mask = (total_rows % ROWS) != 0
    grid = ((total_rows + ROWS - 1) // ROWS,)
    args = (total_rows, S, N, D_half,
            q_st_b, q_st_s, q_st_n, q_st_d,
            k_st_b, k_st_s, k_st_n, k_st_d,
            c_st_b, c_st_s, c_st_d,
            s_st_b, s_st_s, s_st_d,
            ROWS, BD, layout_i, interleaved, D_pow2, need_mask)
    use_direct = (not force_jit) and not _HOOKS_ACTIVE()
    if use_direct and _GET_DEV is not None:
        try:
            use_direct = _GET_DEV() == dev_idx
        except Exception:
            use_direct = False
    if use_direct:
        qp = q.data_ptr()
        kp = k.data_ptr()
        cp = c.data_ptr()
        sp = s.data_ptr()
        oqp = out_q.data_ptr()
        okp = out_k.data_ptr()
        align = ((qp & 15) | ((kp & 15) << 4) | ((cp & 15) << 8)
                 | ((sp & 15) << 12) | ((oqp & 15) << 16) | ((okp & 15) << 20))
        key0 = ("gen", dev_idx, dt, layout_i, interleaved, cos_dim,
                B, S, N, D, qs, ks, c.stride(), s.stride(), align, rows, warps)
        plan = _C.get(key0)
        if plan is not None:
            launch, coop, gx, gy, gz, fn, pm, tail, _kk = plan
            launch(coop, gx, gy, gz, _GET_STREAM(dev_idx), fn, None, pm,
                   None, None, None, qp, kp, cp, sp, oqp, okp, *tail)
            return out_q, out_k
        kk = _rope_generic_kernel.run(q, k, c, s, out_q, out_k, *args,
                                      grid=grid, warmup=False, num_warps=warps)
        plan = _plan_from_kernel(kk, grid, args) if kk is not None else None
        if plan is not None:
            _cache_plan(key0, plan)
    else:
        _rope_generic_kernel[grid](q, k, c, s, out_q, out_k, *args, num_warps=warps)
    return out_q, out_k


_PLAN_CACHE = _LAUNCH_CACHE
_HOOK_CALLS_L = _HOOK_CALLS
_GET_STREAM_L = _GET_RAW_STREAM
_GET_DEV_L = _GET_CURRENT_DEVICE
_EMPTY_LIKE_L = torch.empty_like
_DTYPE_SET_L = _DTYPE_SET
_ISINST = isinstance
_TENSOR = torch.Tensor


def apply_rotary_pos_emb(query, key, cos, sin, layout=0, rotaryMode="half"):
    # Inlined contiguous fast path: validation + alloc + cached direct launch.
    q = query; k = key; c = cos; s = sin
    if not _ISINST(q, _TENSOR) or q.dim() != 4:
        return _apply_impl(query, key, cos, sin, layout, rotaryMode)
    q_shape = q.shape
    if k.shape != q_shape or c.shape != s.shape:
        return _apply_impl(query, key, cos, sin, layout, rotaryMode)
    D = q_shape[-1]
    if D & 1:
        return _apply_impl(query, key, cos, sin, layout, rotaryMode)
    interleaved = rotaryMode == "interleaved"
    layout_i = 1 if layout == 1 else 0
    if layout_i == 0:
        B, S, N, _ = q_shape
    else:
        B, N, S, _ = q_shape
    D_half = D >> 1
    cos_dim = c.dim()
    if cos_dim == 2:
        if c.shape != (S, D_half):
            return _apply_impl(query, key, cos, sin, layout, rotaryMode)
    elif cos_dim == 3:
        if c.shape != (B, S, D_half):
            return _apply_impl(query, key, cos, sin, layout, rotaryMode)
    else:
        return _apply_impl(query, key, cos, sin, layout, rotaryMode)
    dt = q.dtype
    if dt is not k.dtype or dt is not c.dtype or dt is not s.dtype or dt not in _DTYPE_SET_L:
        return _apply_impl(query, key, cos, sin, layout, rotaryMode)
    dev_idx = q.get_device()
    total_rows = B * S * N
    if (dev_idx != k.get_device() or dev_idx != c.get_device() or dev_idx != s.get_device()
            or not q.is_contiguous() or not k.is_contiguous()
            or not c.is_contiguous() or not s.is_contiguous()
            or not total_rows or not D_half or total_rows * D > _INT32_MAX):
        return _apply_impl(query, key, cos, sin, layout, rotaryMode)
    for hc in _HOOK_CALLS_L:
        if hc:
            return _apply_impl(query, key, cos, sin, layout, rotaryMode)
    out_q = _EMPTY_LIKE_L(q)
    out_k = _EMPTY_LIKE_L(k)
    qp = q.data_ptr(); kp = k.data_ptr(); cp = c.data_ptr(); sp = s.data_ptr()
    oqp = out_q.data_ptr(); okp = out_k.data_ptr()
    align = ((qp & 15) | ((kp & 15) << 4) | ((cp & 15) << 8) | ((sp & 15) << 12)
             | ((oqp & 15) << 16) | ((okp & 15) << 20))
    plan = _PLAN_CACHE.get((interleaved, dev_idx, dt, layout_i, cos_dim,
                            B, S, N, D, align))
    if plan is not None:
        launch, coop, gx, gy, gz, fn, pm, tail, _kk = plan
        if _GET_DEV_L is None or _GET_DEV_L() == dev_idx:
            launch(coop, gx, gy, gz, _GET_STREAM_L(dev_idx), fn, None, pm,
                   None, None, None, qp, kp, cp, sp, oqp, okp, *tail)
            return out_q, out_k
    return _slow_contig(q, k, c, s, out_q, out_k, B, S, N, D, D_half,
                        total_rows, layout_i, interleaved, cos_dim, None, None,
                        False, dev_idx, dt, qp, kp, cp, sp, oqp, okp, align)
