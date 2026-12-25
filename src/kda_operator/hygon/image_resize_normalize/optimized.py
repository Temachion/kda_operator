#!/usr/bin/env python3
"""Strict-Triton fused ImageResizeNormalize for the HG-KDA task harness.

Target: Hygon BW1000 (gfx936, wave64, 80 CUs, FlagTree Triton 3.6.0,
torch 2.9.0 / HIP 6.3).  Contract (CANNBench official-tasks v2.1.1
``level2/image_resize_normalize``):

    image_resize_normalize(x, mean, std, out_h=224, out_w=224,
                           align_corners=False) -> y

* ``x``: ``[B, C, H, W]`` float16 / bfloat16 / float32 (float64 accepted as an
  extension), may be non-contiguous (arbitrary non-negative strides / offset).
* ``mean`` / ``std``: ``[C]`` float dtypes (may be strided and may differ from
  ``x.dtype``; arithmetic is promoted like the golden).
* ``y``: NEW contiguous ``[B, C, out_h, out_w]`` tensor on ``x.device`` with
  ``y.dtype == x.dtype``; inputs are not mutated.
* ``align_corners``: both ``False`` (half-pixel, clamped at 0) and ``True``
  (corner aligned) match ``torch.nn.functional.interpolate(..., mode="bilinear")``.

Math (computed in float32 for fp16/bf16/fp32 inputs and float64 for fp64
inputs, matching the golden's ``calc_dtype``):

    align_corners=False:  scale = in / out; src = scale * (dst + 0.5) - 0.5
                          src = max(src, 0)
    align_corners=True :  scale = (in - 1) / (out - 1) if out > 1 else 0
                          src = scale * dst
    i0 = floor(src); i1 = min(i0 + 1, in - 1); w = src - i0
    val = (1 - wy) * ((1 - wx) * x00 + wx * x01)
        + wy       * ((1 - wx) * x10 + wx * x11)
    y = (val - mean[c]) / std[c]

All divisions that must match PyTorch use IEEE round-to-nearest division
(``_ieee_div``); the rounded source coordinate is materialized behind a no-op
clamp barrier so the compiler cannot contract ``wy = rh*oh - y0`` into an FMA
that differs from PyTorch's rounded-coordinate weight.

Design (single fused kernel launch, no intermediate buffers):

* 3-D grid ``(ceil(OW / BLOCK_OW), ceil(OH / BLOCK_OH), B * C)``; each program
  owns one output tile of one ``(b, c)`` plane and performs 4 gathers + one
  contiguous 2-D store (2 gathers for the H == OH specialization).
* gfx936 tiling policy (``_pick_config``): a wave's 64 lanes cover one
  contiguous output row; BLOCK_OW is chosen wide (64/128) with small BLOCK_OH
  and 1-2 warps.  The original CUDA policy is kept for non-HIP targets.
* Kernel variants: ``_irn_packed_kernel`` (contiguous fast path, non-fp64,
  contract-range shapes) packs C/H/W/OH/OW into one SHAPE int and
  ALIGN_CORNERS/H_SAME/BLOCK_OH/BLOCK_OW into one CONFIG constexpr, cutting the
  HIP launcher argument list to 6 kernel args; ``_irn_contig_kernel`` and
  ``_irn_hsame_kernel`` cover contiguous fp64/out-of-range shapes;
  ``_irn_kernel`` covers arbitrary strides and int64 offsets (WIDE).
* Host path: validation is hoisted to plan build; the hot path builds a compact
  layout key (dtype, align, shapes, OH/OW, devices, pointer-alignment bits),
  looks up a cached plan (single-entry key cache + dict), allocates ``out`` with
  ``x.new_empty`` and calls a bound launch closure.  The plan binds the best
  available launcher ABI: FlagTree HCU ``HIPLauncher.launch`` raw direct
  (coop, gx, gy, gz, stream, fn, None, packed_metadata, None, None, None,
  *args), Triton 3.8 CUDA ``CudaLauncher`` direct, generic Python
  ``ck.run``, or standard Triton JIT.  Direct-launch failures degrade through
  the remaining fallbacks without changing computation.
* Per-element normalize stays exact IEEE division (reciprocal multiply and
  mask-elision variants were measured on DCU: no end-to-end gain, rejected).

The kernel/validation semantics derive from the RTX-verified candidate
(``runs-rtx5090/imageresize-r1``, sha 32ee97c2) and the BW1000 portability
analysis; all device computation is Triton.
"""

import torch
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Stream getter and portable launcher detection
# ---------------------------------------------------------------------------
try:  # Triton 3.6 (FlagTree HCU) and Triton 3.8 both expose this driver API.
    from triton.runtime import driver as _triton_driver

    _DRIVER_STREAM = _triton_driver.active.get_current_stream
except Exception:  # pragma: no cover - import-time environment guard
    _DRIVER_STREAM = None

_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def _torch_stream(dev):
    return torch.cuda.current_stream(dev).cuda_stream


if _DRIVER_STREAM is not None:
    _STREAM_FN = _DRIVER_STREAM
elif _RAW_STREAM is not None:
    _STREAM_FN = _RAW_STREAM
else:  # pragma: no cover
    _STREAM_FN = _torch_stream

_IS_HIP = getattr(torch.version, "hip", None) is not None

_SUPPORTED_DTYPES = frozenset(
    (torch.float16, torch.bfloat16, torch.float32, torch.float64)
)
_INT32_MAX = (1 << 31) - 1

# Launcher modes.
_M_RAW = 1   # FlagTree 3.6 HCU HIPLauncher.launch
_M_CUDA = 2  # Triton 3.8 CUDA C launcher
_M_PY = 3    # Python CompiledKernel.run launcher
_M_JIT = 4   # standard Triton JIT

# key -> (plan_closure, meta_dict)
_PLANS = {}          # slow-path plans (full metadata key)
_FAST_PLANS = {}     # fast-path plans (contiguous x + contiguous mean/std)
_PLAN_GET = _PLANS.get
_FAST_PLAN_GET = _FAST_PLANS.get
# Single-entry key caches: tuple equality is cheaper than dict hashing on the
# hot path when consecutive calls share the same layout (the common case).
_LAST_FAST_KEY = None
_LAST_FAST_ENTRY = None
_LAST_KEY = None
_LAST_ENTRY = None


@triton.jit
def _ieee_div(a, b, IS_FP64: tl.constexpr):
    """IEEE round-to-nearest division.

    fp32: ``tl.fdiv(..., ieee_rounding=True)``.  Verified on FlagTree 3.6 HCU to
    compile to the full IEEE sequence; ``tl.div_rn(a, b)`` is the equivalent
    alternative used by the BW1000 MlaProlog candidates.
    fp64: plain division is already IEEE.
    """
    if IS_FP64:
        return a / b
    return tl.fdiv(a, b, ieee_rounding=True)


@triton.jit
def _irn_body(
    x_ptr,
    mean_ptr,
    std_ptr,
    out_ptr,
    C,
    H,
    W,
    OH,
    OW,
    x_sb,
    x_sc,
    x_sh,
    x_sw,
    m_s,
    s_s,
    ALIGN_CORNERS: tl.constexpr,
    BLOCK_OH: tl.constexpr,
    BLOCK_OW: tl.constexpr,
    IS_FP64: tl.constexpr,
    WIDE: tl.constexpr,
    H_SAME: tl.constexpr,
):
    """Fused bilinear resize (NCHW) + per-channel normalize body.

    Grid: (col tiles, row tiles, B*C).  Offsets are int32 element offsets unless
    WIDE is set (then row/col base offsets are promoted to int64 before
    multiplication).
    """
    pid_w = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_bc = tl.program_id(2)

    if IS_FP64:
        CD = tl.float64
    else:
        CD = tl.float32

    # (b, c) plane from the flattened plane index.
    b = pid_bc // C
    c = pid_bc - b * C

    oh = pid_h * BLOCK_OH + tl.arange(0, BLOCK_OH)
    ow = pid_w * BLOCK_OW + tl.arange(0, BLOCK_OW)
    mask_r = oh < OH
    mask_c = ow < OW
    mask = mask_r[:, None] & mask_c[None, :]

    # --- source coordinates (fp32/fp64, matching F.interpolate) -------------
    # When H == OH, both align modes give rh == 1 and sy == oh exactly, so
    # wy == 0 and the second source row never contributes.  The host selects
    # the dedicated H-same kernel in that case, so all vertical coordinate
    # math, the y1 row and the v10/v11 gathers are compiled away.
    if H_SAME:
        y0 = tl.minimum(oh, H - 1)
    else:
        if ALIGN_CORNERS:
            rh = _ieee_div((H - 1).to(CD), tl.maximum(OH - 1, 1).to(CD), IS_FP64)
            rh = tl.where(OH > 1, rh, 0.0)
            sy = rh * oh.to(CD)
        else:
            rh = _ieee_div(H.to(CD), OH.to(CD), IS_FP64)
            sy = rh * (oh.to(CD) + 0.5) - 0.5
            sy = tl.maximum(sy, 0.0)
        # Materialize the rounded source coordinate before extracting the
        # fractional weight.  Without this clamp barrier the compiler fuses
        # ``wy = rh * oh - y0`` into an FMA, which differs from PyTorch's
        # rounded-coordinate ``wy = sy - floor(sy)`` (RTX stress case G15).
        sy = tl.maximum(tl.minimum(sy, (H - 1).to(CD)), 0.0)
        y0 = sy.to(tl.int32)
        wy = sy - y0.to(CD)
        y0 = tl.minimum(y0, H - 1)
        y1 = tl.minimum(y0 + 1, H - 1)

    if ALIGN_CORNERS:
        rw = _ieee_div((W - 1).to(CD), tl.maximum(OW - 1, 1).to(CD), IS_FP64)
        rw = tl.where(OW > 1, rw, 0.0)
        sx = rw * ow.to(CD)
    else:
        rw = _ieee_div(W.to(CD), OW.to(CD), IS_FP64)
        sx = rw * (ow.to(CD) + 0.5) - 0.5
        sx = tl.maximum(sx, 0.0)
    sx = tl.maximum(tl.minimum(sx, (W - 1).to(CD)), 0.0)
    x0 = sx.to(tl.int32)
    wx = sx - x0.to(CD)
    # Clamp for out-of-range (masked) tile lanes; valid lanes already satisfy
    # 0 <= src <= in - 1, so this never changes a valid sample.
    x0 = tl.minimum(x0, W - 1)
    x1 = tl.minimum(x0 + 1, W - 1)

    # --- gather the bilinear corners ----------------------------------------
    if WIDE:
        plane = b.to(tl.int64) * x_sb + c.to(tl.int64) * x_sc
        row0 = plane + y0.to(tl.int64) * x_sh
        col0 = x0.to(tl.int64) * x_sw
        col1 = x1.to(tl.int64) * x_sw
        if not H_SAME:
            row1 = plane + y1.to(tl.int64) * x_sh
    else:
        plane = b * x_sb + c * x_sc
        row0 = plane + y0 * x_sh
        col0 = x0 * x_sw
        col1 = x1 * x_sw
        if not H_SAME:
            row1 = plane + y1 * x_sh

    if H_SAME:
        v00 = tl.load(x_ptr + row0[:, None] + col0[None, :], mask=mask, other=0.0)
        v01 = tl.load(x_ptr + row0[:, None] + col1[None, :], mask=mask, other=0.0)
        if not IS_FP64:
            v00 = v00.to(tl.float32)
            v01 = v01.to(tl.float32)
        w0 = 1.0 - wx
        val = w0[None, :] * v00 + wx[None, :] * v01
    else:
        v00 = tl.load(x_ptr + row0[:, None] + col0[None, :], mask=mask, other=0.0)
        v01 = tl.load(x_ptr + row0[:, None] + col1[None, :], mask=mask, other=0.0)
        v10 = tl.load(x_ptr + row1[:, None] + col0[None, :], mask=mask, other=0.0)
        v11 = tl.load(x_ptr + row1[:, None] + col1[None, :], mask=mask, other=0.0)
        if not IS_FP64:
            v00 = v00.to(tl.float32)
            v01 = v01.to(tl.float32)
            v10 = v10.to(tl.float32)
            v11 = v11.to(tl.float32)
        w0 = 1.0 - wx
        h0 = 1.0 - wy
        top = w0[None, :] * v00 + wx[None, :] * v01
        bot = w0[None, :] * v10 + wx[None, :] * v11
        val = h0[:, None] * top + wy[:, None] * bot

    # --- per-channel normalize (scalar loads, once per program) -------------
    mean_c = tl.load(mean_ptr + c * m_s)
    std_c = tl.load(std_ptr + c * s_s)
    if IS_FP64:
        mean_c = mean_c.to(tl.float64)
        std_c = std_c.to(tl.float64)
    else:
        mean_c = mean_c.to(tl.float32)
        std_c = std_c.to(tl.float32)
    res = _ieee_div(val - mean_c, std_c, IS_FP64)

    # Output is contiguous [B, C, OH, OW]; plane offset == pid_bc * OH * OW.
    out_off = pid_bc * (OH * OW) + oh[:, None] * OW + ow[None, :]
    tl.store(
        out_ptr + out_off,
        res.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit(do_not_specialize=["C", "H", "W", "OH", "OW"])
def _irn_contig_kernel(
    x_ptr,
    mean_ptr,
    std_ptr,
    out_ptr,
    C,
    H,
    W,
    OH,
    OW,
    ALIGN_CORNERS: tl.constexpr,
    BLOCK_OH: tl.constexpr,
    BLOCK_OW: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    """Contiguous fast path: canonical x strides and unit mean/std strides."""
    _irn_body(
        x_ptr, mean_ptr, std_ptr, out_ptr,
        C, H, W, OH, OW,
        C * H * W, H * W, W, 1, 1, 1,
        ALIGN_CORNERS, BLOCK_OH, BLOCK_OW, IS_FP64, False, False,
    )


@triton.jit(do_not_specialize=["SHAPE"])
def _irn_packed_kernel(
    x_ptr,
    mean_ptr,
    std_ptr,
    out_ptr,
    SHAPE,
    CONFIG: tl.constexpr,
):
    """Contiguous fast kernel with shape and tile/flag config bit-packed.

    SHAPE packs C-1 (5 bits), H (14), W (14), OH (13), OW (13) into one int;
    CONFIG packs ALIGN_CORNERS (bit 0), H_SAME (bit 1), BLOCK_OH (bits 8-15)
    and BLOCK_OW (bits 16-23) into one constexpr.  This cuts the HIP launcher
    argument list from 14 kernel args to 6: 4 pointers + SHAPE + CONFIG.
    Field ranges match the task contract: C 1..16, H/W <= 16383, OH/OW <= 8191.
    """
    S = SHAPE.to(tl.int64)
    C = ((S & 31) + 1).to(tl.int32)
    H = ((S >> 5) & 16383).to(tl.int32)
    W = ((S >> 19) & 16383).to(tl.int32)
    OH = ((S >> 33) & 8191).to(tl.int32)
    OW = ((S >> 46) & 8191).to(tl.int32)
    ALIGN_CORNERS: tl.constexpr = (CONFIG & 1) != 0
    H_SAME: tl.constexpr = (CONFIG & 2) != 0
    BLOCK_OH: tl.constexpr = (CONFIG >> 8) & 255
    BLOCK_OW: tl.constexpr = (CONFIG >> 16) & 255
    _irn_body(
        x_ptr, mean_ptr, std_ptr, out_ptr,
        C, H, W, OH, OW,
        C * H * W, H * W, W, 1, 1, 1,
        ALIGN_CORNERS, BLOCK_OH, BLOCK_OW, False, False, H_SAME,
    )


@triton.jit(do_not_specialize=["C", "H", "W", "OH", "OW"])
def _irn_hsame_kernel(
    x_ptr,
    mean_ptr,
    std_ptr,
    out_ptr,
    C,
    H,
    W,
    OH,
    OW,
    ALIGN_CORNERS: tl.constexpr,
    BLOCK_OH: tl.constexpr,
    BLOCK_OW: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    """Contiguous H == OH path (wy == 0): 2 gathers, horizontal blend only."""
    _irn_body(
        x_ptr, mean_ptr, std_ptr, out_ptr,
        C, H, W, OH, OW,
        C * H * W, H * W, W, 1, 1, 1,
        ALIGN_CORNERS, BLOCK_OH, BLOCK_OW, IS_FP64, False, True,
    )


@triton.jit(do_not_specialize=["C", "H", "W", "OH", "OW", "x_sb", "x_sc",
                               "x_sh", "x_sw", "m_s", "s_s"])
def _irn_kernel(
    x_ptr,
    mean_ptr,
    std_ptr,
    out_ptr,
    C,
    H,
    W,
    OH,
    OW,
    x_sb,
    x_sc,
    x_sh,
    x_sw,
    m_s,
    s_s,
    ALIGN_CORNERS: tl.constexpr,
    BLOCK_OH: tl.constexpr,
    BLOCK_OW: tl.constexpr,
    IS_FP64: tl.constexpr,
    WIDE: tl.constexpr,
):
    """General strided path (non-contiguous x / mean / std, or int64 offsets)."""
    _irn_body(
        x_ptr, mean_ptr, std_ptr, out_ptr,
        C, H, W, OH, OW,
        x_sb, x_sc, x_sh, x_sw, m_s, s_s,
        ALIGN_CORNERS, BLOCK_OH, BLOCK_OW, IS_FP64, WIDE, False,
    )


# ---------------------------------------------------------------------------
# Host configuration (identical to the RTX candidate in v1)
# ---------------------------------------------------------------------------
def _pick_config(out_h, out_w, planes):
    """Pick (BLOCK_OH, BLOCK_OW, num_warps) for an output of shape OH x OW.

    Two target policies: FlagTree HCU/gfx936 (wave64, 80 CUs) measured by a
    20-case config sweep, and the original 512-element/2-warp CUDA policy.
    """
    cap = 1 << (out_h - 1).bit_length()  # next_power_of_2(out_h)
    if _IS_HIP:
        # gfx936: a warp's 64 lanes should cover one contiguous output row;
        # tall tiles (e.g. 16x32) split a wave across rows and lose ~2x.
        if out_w < 64:
            bow = 16 if out_w % 16 == 0 else 32
        elif out_w <= 256:
            waste = ((out_w + 127) // 128 * 128 - out_w) / out_w
            bow = 128 if waste <= 0.35 else 64
        else:
            bow = 64
        total = planes * out_h * out_w
        if bow == 128:
            boh = 2 if total < 65536 else 4
            warps = 2
        else:
            boh = 4
            warps = 1
        if boh > cap:
            boh = cap
        return boh, bow, warps

    # Prefer the largest BLOCK_OW in {16,32,64,128} that tiles OW cleanly.
    best_bow, best_eff = 16, -1.0
    for bow in (16, 32, 64, 128):
        tiles = (out_w + bow - 1) // bow
        eff = out_w / (tiles * bow)
        if eff > best_eff + 1e-9 or (eff >= best_eff - 1e-9 and bow > best_bow):
            best_bow, best_eff = bow, eff

    total = planes * out_h * out_w
    target = 512 if total >= (1 << 16) else 256
    boh = target // best_bow
    if boh < 4:
        boh = 4
    if boh > cap:
        boh = cap

    elems = boh * best_bow
    if elems >= 1024:
        warps = 4
    elif elems >= 256:
        warps = 2
    else:
        warps = 1
    return boh, best_bow, warps


# ---------------------------------------------------------------------------
# Launch plan
# ---------------------------------------------------------------------------
def _bind_launcher(kernel, ptr_args, kargs, grid, constexprs, num_warps):
    """Compile/warm up the kernel and bind the best available launcher.

    ABI notes (verified on FlagTree 3.6.0 / torch 2.9.0 ROCm):
      * `ck.run` is a property that calls `_init_handles()`; after accessing it,
        `ck.function` and `ck.packed_metadata` are populated.
      * FlagTree `HIPLauncher` attributes: `launch`, `launch_cooperative_grid`,
        `profile_scratch_align`, `profile_scratch_size`.
      * FlagTree raw launch ABI (11 leading args + all kernel args including
        constexpr placeholders):
            launch(coop, gx, gy, gz, stream, fn, scratch, packed_metadata,
                   None, None, None, *all_kernel_args)
      * Triton 3.8 CUDA C launcher (RTX path) is kept for portability.
    """
    ck = kernel.warmup(*(ptr_args + kargs), grid=grid, num_warps=num_warps,
                       **constexprs)
    launcher = ck.run  # property: triggers _init_handles()
    fn = ck.function
    pm = ck.packed_metadata
    fallback = (kernel, kargs, constexprs, grid, num_warps)

    if (hasattr(launcher, "gsan_enabled")
            and not launcher.gsan_enabled
            and getattr(launcher, "global_scratch_size", 0) == 0
            and getattr(launcher, "profile_scratch_size", 0) == 0
            and hasattr(launcher, "arg_annotations")
            and hasattr(launcher, "kernel_signature")
            and hasattr(launcher, "launch_pdl")):
        return _M_CUDA, {
            "launcher": launcher,
            "c_launch": launcher.launch,
            "fn": fn,
            "pm": pm,
            "coop": launcher.launch_cooperative_grid,
            "pdl": launcher.launch_pdl,
            "aa": launcher.arg_annotations,
            "ks": launcher.kernel_signature,
        }, fallback
    if (hasattr(launcher, "launch")
            and hasattr(launcher, "launch_cooperative_grid")
            and hasattr(ck, "packed_metadata")
            and getattr(launcher, "profile_scratch_size", 0) == 0):
        return _M_RAW, {
            "launcher": launcher,
            "launch": launcher.launch,
            "fn": fn,
            "pm": pm,
            "coop": bool(launcher.launch_cooperative_grid),
            "scratch": None,
        }, fallback
    if callable(launcher):
        return _M_PY, {"launcher": launcher, "fn": fn, "pm": pm}, fallback
    return _M_JIT, {}, fallback


def _make_plan(mode, payload, fallback, tail, grid):
    """Build the hot-path closure for one plan."""
    gx, gy, gz = grid
    if mode == _M_RAW:
        launch = payload["launch"]
        fn = payload["fn"]
        pm = payload["pm"]
        coop = payload["coop"]
        scratch = payload["scratch"]

        def plan(xp, mp, sp, op, stream,
                 _l=launch, _fn=fn, _pm=pm, _coop=coop, _scratch=scratch,
                 _gx=gx, _gy=gy, _gz=gz, _tail=tail):
            # Raw ints skip the per-pointer data_ptr()/hipPointerGetAttribute
            # path used for tensor arguments; unpack *tail positionally (the
            # HIP launcher expects flat positional args, not a tuple).
            _l(_coop, _gx, _gy, _gz, stream, _fn, _scratch, _pm,
               None, None, None, xp, mp, sp, op, *_tail)

    elif mode == _M_CUDA:
        c_launch = payload["c_launch"]
        fn = payload["fn"]
        pm = payload["pm"]
        coop = payload["coop"]
        pdl = payload["pdl"]
        aa = payload["aa"]
        ks = payload["ks"]

        def plan(xp, mp, sp, op, stream,
                 _l=c_launch, _fn=fn, _pm=pm, _coop=coop, _pdl=pdl,
                 _aa=aa, _ks=ks, _gx=gx, _gy=gy, _gz=gz, _tail=tail):
            _l(_gx, _gy, _gz, stream, _fn, _coop, _pdl, _pm,
               None, None, None, None, None, _aa, _ks,
               (xp, mp, sp, op) + _tail)

    elif mode == _M_PY:
        launcher = payload["launcher"]
        fn = payload["fn"]
        pm = payload["pm"]

        def plan(xp, mp, sp, op, stream,
                 _l=launcher, _fn=fn, _pm=pm,
                 _gx=gx, _gy=gy, _gz=gz, _tail=tail):
            _l(_gx, _gy, _gz, stream, _fn, _pm, None, None, None,
               xp, mp, sp, op, *_tail)
    else:
        kernel, kargs, constexprs, grid_, num_warps = fallback

        def plan(x, mean, std, out, stream=None,
                 _k=kernel, _ca=kargs, _ce=constexprs, _g=grid_, _nw=num_warps):
            _k[_g](x, mean, std, out, *_ca, **_ce, num_warps=_nw)
        return plan, _M_JIT, fallback

    return plan, mode, fallback


def _make_entry(key, plans, kernel, ptr_args, kargs, grid, constexprs, tail,
                warps):
    mode = _M_JIT
    payload = {}
    fallback = (kernel, kargs, constexprs, grid, warps)
    try:
        mode, payload, fallback = _bind_launcher(
            kernel, ptr_args, kargs, grid, constexprs, warps,
        )
    except Exception:
        mode = _M_JIT
    plan, mode, fallback = _make_plan(mode, payload, fallback, tail, grid)
    entry = (plan, mode, fallback, tail, grid, payload)
    if len(plans) > 4096:
        plans.clear()
    plans[key] = entry
    return entry


def _validate_common(x, mean, std, sh, msh, ssh, OH, OW, dev, mdev, sdev):
    if (not isinstance(x, torch.Tensor) or not isinstance(mean, torch.Tensor)
            or not isinstance(std, torch.Tensor)):
        raise TypeError("x, mean and std must be torch.Tensor")
    if x.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"unsupported x dtype {x.dtype}")
    if mean.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"unsupported mean dtype {mean.dtype}")
    if std.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f"unsupported std dtype {std.dtype}")
    B, C, H, W = sh
    if B < 0 or C <= 0 or H <= 0 or W <= 0:
        raise ValueError("x must have positive dimensions")
    if OH <= 0 or OW <= 0:
        raise ValueError("out_h/out_w must be positive")
    if tuple(msh) != (C,) or tuple(ssh) != (C,):
        raise ValueError("mean/std must be [C]")
    if dev < 0 or mdev != dev or sdev != dev:
        raise ValueError("x, mean and std must be CUDA tensors on the same device")


def _build_fast_plan(key, x, mean, std, out, sh, msh, ssh, OH, OW, align,
                     dev, mdev, sdev):
    """Cold builder for the contiguous fast path (16-field key)."""
    _validate_common(x, mean, std, sh, msh, ssh, OH, OW, dev, mdev, sdev)
    B, C, H, W = sh
    if max(C, H, W, OH, OW) > _INT32_MAX:
        raise ValueError("shape metadata exceeds the supported int32 range")
    if B * C * H * W - 1 > _INT32_MAX:
        raise ValueError("shape metadata exceeds the supported int32 range")
    # The fast-path predicate already checked contiguity; re-check here for a
    # direct callers / cache-miss safety.
    if not x.is_contiguous() or (C != 1 and not (mean.is_contiguous()
                                                 and std.is_contiguous())):
        raise ValueError("fast plan requires contiguous x and mean/std")
    is_fp64 = x.dtype == torch.float64
    planes = B * C
    boh, bow, warps = _pick_config(OH, OW, planes)
    gx = (OW + bow - 1) // bow
    gy = (OH + boh - 1) // boh
    grid = (gx, gy, planes)
    h_same = H == OH
    packable = (not is_fp64 and 1 <= C <= 16 and H <= 16383 and W <= 16383
                and OH <= 8191 and OW <= 8191)
    if packable:
        shape_arg = ((C - 1) | (H << 5) | (W << 19) | (OH << 33) | (OW << 46))
        config = ((1 if align else 0) | (2 if h_same else 0)
                  | (boh << 8) | (bow << 16))
        kargs = (shape_arg,)
        constexprs = dict(CONFIG=config)
        tail = (shape_arg, config)
        kernel = _irn_packed_kernel
    else:
        kernel = _irn_hsame_kernel if h_same else _irn_contig_kernel
        kargs = (C, H, W, OH, OW)
        constexprs = dict(ALIGN_CORNERS=align, BLOCK_OH=boh, BLOCK_OW=bow,
                          IS_FP64=is_fp64)
        tail = (C, H, W, OH, OW, align, boh, bow, is_fp64)
    return _make_entry(key, _FAST_PLANS, kernel, (x, mean, std, out), kargs,
                       grid, constexprs, tail, warps)


def _build_plan(key, x, mean, std, out, sh, msh, ssh, OH, OW,
                x_sb, x_sc, x_sh, x_sw, m_s, s_s, align, wide,
                dev, mdev, sdev):
    """Cold builder for the general (slow) path (23-field key)."""
    _validate_common(x, mean, std, sh, msh, ssh, OH, OW, dev, mdev, sdev)
    B, C, H, W = sh
    if max(C, H, W, OH, OW, x_sb, x_sc, x_sh, x_sw, m_s, s_s) > _INT32_MAX:
        raise ValueError("shape/stride metadata exceeds the supported int32 range")
    if min(x_sb, x_sc, x_sh, x_sw, m_s, s_s) < 0:
        raise ValueError("negative strides are not supported")

    is_fp64 = x.dtype == torch.float64
    planes = B * C
    boh, bow, warps = _pick_config(OH, OW, planes)
    gx = (OW + bow - 1) // bow
    gy = (OH + boh - 1) // boh
    grid = (gx, gy, planes)
    fast = (x_sb == C * H * W and x_sc == H * W and x_sh == W and x_sw == 1
            and m_s == 1 and s_s == 1 and not wide)

    if fast:
        h_same = H == OH
        packable = (not is_fp64 and 1 <= C <= 16 and H <= 16383 and W <= 16383
                    and OH <= 8191 and OW <= 8191)
        if packable:
            shape_arg = ((C - 1) | (H << 5) | (W << 19) | (OH << 33) | (OW << 46))
            config = ((1 if align else 0) | (2 if h_same else 0)
                      | (boh << 8) | (bow << 16))
            kernel = _irn_packed_kernel
            kargs = (shape_arg,)
            constexprs = dict(CONFIG=config)
            tail = (shape_arg, config)
        else:
            kernel = _irn_hsame_kernel if h_same else _irn_contig_kernel
            kargs = (C, H, W, OH, OW)
            constexprs = dict(ALIGN_CORNERS=align, BLOCK_OH=boh, BLOCK_OW=bow,
                              IS_FP64=is_fp64)
            tail = (C, H, W, OH, OW, align, boh, bow, is_fp64)
    else:
        kernel = _irn_kernel
        kargs = (C, H, W, OH, OW, x_sb, x_sc, x_sh, x_sw, m_s, s_s)
        constexprs = dict(ALIGN_CORNERS=align, BLOCK_OH=boh, BLOCK_OW=bow,
                          IS_FP64=is_fp64, WIDE=wide)
        tail = (C, H, W, OH, OW, x_sb, x_sc, x_sh, x_sw, m_s, s_s,
                align, boh, bow, is_fp64, wide)
    return _make_entry(key, _PLANS, kernel, (x, mean, std, out), kargs, grid,
                       constexprs, tail, warps)


def _degrade(key, entry, plans):
    """Downgrade a failing plan: raw/3.8 -> Python launcher -> JIT."""
    _, mode, fallback, tail, grid, payload = entry
    if mode in (_M_RAW, _M_CUDA):
        launcher = payload.get("launcher")
        fn = payload.get("fn")
        pm = payload.get("pm")
        if launcher is not None and fn is not None and pm is not None:
            try:
                plan, _, fb = _make_plan(
                    _M_PY, {"launcher": launcher, "fn": fn, "pm": pm},
                    fallback, tail, grid,
                )
                entry = (plan, _M_PY, fb, tail, grid, {})
                plans[key] = entry
                return entry
            except Exception:
                pass
    plan, _, fb = _make_plan(_M_JIT, {}, fallback, tail, grid)
    entry = (plan, _M_JIT, fb, tail, grid, {})
    plans[key] = entry
    return entry


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def image_resize_normalize(
    x: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    out_h: int = 224,
    out_w: int = 224,
    align_corners: bool = False,
) -> torch.Tensor:
    """Fused bilinear resize + channel normalize, strict Triton (lean hot path)."""
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    try:
        sh = x.shape
        B, C, H, W = sh
    except ValueError:
        raise ValueError("x must be [B,C,H,W]") from None
    OH = out_h if type(out_h) is int else int(out_h)
    OW = out_w if type(out_w) is int else int(out_w)
    if OH <= 0 or OW <= 0:
        raise ValueError("out_h/out_w must be positive")
    try:
        msh = mean.shape
        ssh = std.shape
    except AttributeError:
        raise TypeError("mean and std must be torch.Tensor") from None
    align = align_corners if type(align_corners) is bool else bool(align_corners)

    out = x.new_empty(B, C, OH, OW)
    if B == 0 or C == 0:
        return out

    xp = x.data_ptr()
    mp = mean.data_ptr()
    sp = std.data_ptr()
    op = out.data_ptr()
    dev = x.get_device()
    mdev = mean.get_device()
    sdev = std.get_device()

    # ---- fast path: contiguous x, canonical mean/std strides, int32 offsets --
    if (x.is_contiguous() and B * C * H * W - 1 <= _INT32_MAX
            and (C == 1 or (mean.is_contiguous() and std.is_contiguous()))):
        key = (
            x.dtype, mean.dtype, std.dtype, align,
            sh, msh, ssh, OH, OW,
            dev, mdev, sdev,
            xp & 15 == 0, mp & 15 == 0, sp & 15 == 0, op & 15 == 0,
        )
        global _LAST_FAST_KEY, _LAST_FAST_ENTRY
        if key == _LAST_FAST_KEY:
            entry = _LAST_FAST_ENTRY
        else:
            entry = _FAST_PLAN_GET(key)
            if entry is None:
                entry = _build_fast_plan(
                    key, x, mean, std, out, sh, msh, ssh, OH, OW, align,
                    dev, mdev, sdev,
                )
            _LAST_FAST_KEY = key
            _LAST_FAST_ENTRY = entry
        plan, mode, fallback, tail, grid, payload = entry
        try:
            if mode == _M_JIT:
                plan(x, mean, std, out)
            else:
                plan(xp, mp, sp, op, _STREAM_FN(dev))
            return out
        except Exception:
            entry = _degrade(key, entry, _FAST_PLANS)
            _LAST_FAST_ENTRY = entry
            plan, mode, fallback, tail, grid, payload = entry
            if mode == _M_JIT:
                plan(x, mean, std, out)
            else:
                plan(xp, mp, sp, op, _STREAM_FN(dev))
            return out

    # ---- slow path: arbitrary strides / non-contiguous mean/std / wide -------
    if x.is_contiguous():
        x_sb = C * H * W
        x_sc = H * W
        x_sh = W
        x_sw = 1
        x_max = B * C * H * W - 1
    else:
        x_sb, x_sc, x_sh, x_sw = x.stride()
        x_max = ((B - 1) * x_sb + (C - 1) * x_sc
                 + (H - 1) * x_sh + (W - 1) * x_sw)
    if C == 1:
        m_s = s_s = 1
        wide = x_max > _INT32_MAX
    else:
        m_s = mean.stride(0)
        s_s = std.stride(0)
        wide = (x_max > _INT32_MAX or (C - 1) * m_s > _INT32_MAX
                or (C - 1) * s_s > _INT32_MAX)

    key = (
        x.dtype, mean.dtype, std.dtype, align,
        sh, x_sb, x_sc, x_sh, x_sw, m_s, s_s, msh, ssh,
        OH, OW, wide, dev, mdev, sdev,
        xp & 15 == 0, mp & 15 == 0, sp & 15 == 0, op & 15 == 0,
    )
    global _LAST_KEY, _LAST_ENTRY
    if key == _LAST_KEY:
        entry = _LAST_ENTRY
    else:
        entry = _PLAN_GET(key)
        if entry is None:
            entry = _build_plan(
                key, x, mean, std, out, sh, msh, ssh, OH, OW,
                x_sb, x_sc, x_sh, x_sw, m_s, s_s, align, wide,
                dev, mdev, sdev,
            )
        _LAST_KEY = key
        _LAST_ENTRY = entry
    plan, mode, fallback, tail, grid, payload = entry
    try:
        if mode == _M_JIT:
            plan(x, mean, std, out)
        else:
            plan(xp, mp, sp, op, _STREAM_FN(dev))
        return out
    except Exception:
        entry = _degrade(key, entry, _PLANS)
        _LAST_ENTRY = entry
        plan, mode, fallback, tail, grid, payload = entry
        if mode == _M_JIT:
            plan(x, mean, std, out)
        else:
            plan(xp, mp, sp, op, _STREAM_FN(dev))
        return out
