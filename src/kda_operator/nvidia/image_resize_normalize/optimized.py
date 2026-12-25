#!/usr/bin/env python3
"""Strict-Triton fused ImageResizeNormalize for the HG-KDA task harness.

Contract (CANNBench official-tasks v2.1.1 ``level2/image_resize_normalize``):

    image_resize_normalize(x, mean, std, out_h=224, out_w=224,
                           align_corners=False) -> y

* ``x``: ``[B, C, H, W]`` float16 / bfloat16 / float32 (float64 accepted as an
  extension), may be non-contiguous (arbitrary strides / storage offset).
* ``mean`` / ``std``: ``[C]`` float dtypes (each may be strided and may differ
  from ``x.dtype``; arithmetic is promoted like the golden).
* ``y``: NEW contiguous ``[B, C, out_h, out_w]`` tensor on ``x.device`` with
  ``y.dtype == x.dtype``.
* ``align_corners``: both ``False`` (half-pixel, clamped at 0) and ``True``
  (corner aligned) match ``torch.nn.functional.interpolate(..., mode="bilinear")``.

Math (computed in float32 for fp16/bf16/fp32 inputs, float64 for fp64 inputs,
exactly like the golden's ``calc_dtype``):

    align_corners=False:  scale = in / out; src = scale * (dst + 0.5) - 0.5
                          src = max(src, 0)
    align_corners=True :  scale = (in - 1) / (out - 1) if out > 1 else 0
                          src = scale * dst
    i0 = floor(src); i1 = min(i0 + 1, in - 1); w = src - i0
    val = (1 - wy) * ((1 - wx) * x00 + wx * x01)
        + wy       * ((1 - wx) * x10 + wx * x11)
    y = (val - mean[c]) / std[c]

All divisions that must match PyTorch use IEEE round-to-nearest division
(``_ieee_div``); Triton's plain fp32 ``/`` is an approximate division whose
~1-2 ulp scale error is amplified by the output index and breaks exact-integer
source coordinates (official cases 15 and 20 failed with it).

Design (single fused kernel launch, no intermediate buffers):

* 3-D grid ``(ceil(OW / BLOCK_OW), ceil(OH / BLOCK_OH), B * C)``.  Each program
  owns one output tile of one ``(b, c)`` plane; no integer div/mod is needed to
  recover the output coordinates (only one scalar ``// C`` for the channel).
* Row coordinates (``y0, y1, wy``) are computed once per tile row and column
  coordinates (``x0, x1, wx``) once per tile column, then broadcast over the
  tile: a ``BLOCK_OH x BLOCK_OW`` tile performs 4 gathers and one 2-D store.
  The store is contiguous along ``ow``.
* ``mean`` / ``std`` are loaded once per program as scalars (channel-constant).
* ``BLOCK_OW`` is picked to divide the output width cleanly when possible;
  ``BLOCK_OH`` / ``num_warps`` keep roughly 512 elements per program with
  enough programs to fill the GPU.
* Two kernel entry points share one body: ``_irn_contig_kernel`` (13 args) for
  contiguous ``x`` / ``mean`` / ``std`` (the common case; canonical strides are
  derived in-kernel) and ``_irn_kernel`` (20 args) for arbitrary strides.

Host side only reads tensor metadata (shape, stride, dtype, device,
data_ptr alignment), allocates the output with ``x.new_empty``, and launches
Triton.  The compiled Triton launcher is cached per shape/stride/specialization
with its grid and scalar argument tail; the hot path is one dict lookup, one
tuple concat, and one direct call to Triton's compiled C launcher with the
current raw stream and raw data pointers.  The standard Triton JIT launch path
is the fallback.
"""

import torch
import triton
import triton.language as tl

# Triton 3.8 exposes the compiled launcher and a raw current-stream getter.
# The direct-launch fast path is used only when both are available.
_FAST_OK = hasattr(torch._C, "_cuda_getCurrentRawStream")
_RAW_STREAM = torch._C._cuda_getCurrentRawStream if _FAST_OK else None

_SUPPORTED_DTYPES = frozenset(
    (torch.float16, torch.bfloat16, torch.float32, torch.float64)
)
_INT32_MAX = (1 << 31) - 1

# Launch-plan cache: (dtypes, align, shape, strides, wide, device, ptr 16B
# alignment bits) -> (c_launch, launcher, fn, pm, arg_annotations,
#                      kernel_signature, coop, pdl, gx, gy, gz, tail, fallback)
# where ``tail`` holds the scalar/constexpr kernel args after the 4 pointers
# and ``fallback = (boh, bow, warps, fast)`` drives the standard JIT fallback.
_PLANS = {}
_PLAN_GET = _PLANS.get


@triton.jit
def _ieee_div(a, b, IS_FP64: tl.constexpr):
    """IEEE round-to-nearest division (fp32: precise div; fp64: default div)."""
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
):
    """Fused bilinear resize (NCHW) + per-channel normalize body.

    Grid: (col tiles, row tiles, B*C).  All offsets are int32 element offsets
    unless WIDE is set (then row/col base offsets are promoted to int64 before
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
    if ALIGN_CORNERS:
        rh = _ieee_div((H - 1).to(CD), tl.maximum(OH - 1, 1).to(CD), IS_FP64)
        rw = _ieee_div((W - 1).to(CD), tl.maximum(OW - 1, 1).to(CD), IS_FP64)
        rh = tl.where(OH > 1, rh, 0.0)
        rw = tl.where(OW > 1, rw, 0.0)
        sy = rh * oh.to(CD)
        sx = rw * ow.to(CD)
    else:
        rh = _ieee_div(H.to(CD), OH.to(CD), IS_FP64)
        rw = _ieee_div(W.to(CD), OW.to(CD), IS_FP64)
        sy = rh * (oh.to(CD) + 0.5) - 0.5
        sx = rw * (ow.to(CD) + 0.5) - 0.5
        sy = tl.maximum(sy, 0.0)
        sx = tl.maximum(sx, 0.0)

    # Materialize the rounded source coordinate before extracting the
    # fractional weight.  Without this clamp barrier the compiler fuses
    # ``wy = rh * oh - y0`` (and ``sx - x0``) into an FMA, which differs from
    # PyTorch's rounded-coordinate ``wy = sy - floor(sy)``; that weight error
    # is amplified by the intensity gradient and can fail near-zero
    # normalized outputs (e.g. transpose x, fp32, align_corners=True).  Valid
    # coordinates already lie in [0, in - 1], so the clamp is a no-op.
    sy = tl.maximum(tl.minimum(sy, (H - 1).to(CD)), 0.0)
    sx = tl.maximum(tl.minimum(sx, (W - 1).to(CD)), 0.0)

    y0 = sy.to(tl.int32)
    x0 = sx.to(tl.int32)
    wy = sy - y0.to(CD)
    wx = sx - x0.to(CD)
    # Clamp for out-of-range (masked) tile lanes; valid lanes already satisfy
    # 0 <= src <= in - 1, so this never changes a valid sample.
    y0 = tl.minimum(y0, H - 1)
    x0 = tl.minimum(x0, W - 1)
    y1 = tl.minimum(y0 + 1, H - 1)
    x1 = tl.minimum(x0 + 1, W - 1)

    # --- gather the four bilinear corners -----------------------------------
    if WIDE:
        # Promote to int64 before multiplying so large strided views cannot
        # overflow int32 in the intermediate offsets.
        plane = b.to(tl.int64) * x_sb + c.to(tl.int64) * x_sc
        row0 = plane + y0.to(tl.int64) * x_sh
        row1 = plane + y1.to(tl.int64) * x_sh
        col0 = x0.to(tl.int64) * x_sw
        col1 = x1.to(tl.int64) * x_sw
    else:
        plane = b * x_sb + c * x_sc
        row0 = plane + y0 * x_sh
        row1 = plane + y1 * x_sh
        col0 = x0 * x_sw
        col1 = x1 * x_sw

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
        ALIGN_CORNERS, BLOCK_OH, BLOCK_OW, IS_FP64, False,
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
        ALIGN_CORNERS, BLOCK_OH, BLOCK_OW, IS_FP64, WIDE,
    )


# ---------------------------------------------------------------------------
# Host configuration
# ---------------------------------------------------------------------------
def _pick_config(out_h, out_w, planes):
    """Pick (BLOCK_OH, BLOCK_OW, num_warps) for an output of shape OH x OW."""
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
    cap = 1 << (out_h - 1).bit_length()  # next_power_of_2(out_h)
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
# Launch plan (compiled launcher + grid + scalar tail cache)
# ---------------------------------------------------------------------------
def _build_plan(key, x, mean, std, out, sh, msh, ssh, OH, OW,
                x_sb, x_sc, x_sh, x_sw, m_s, s_s, align, wide,
                dev, mdev, sdev):
    """Validate on cache miss, compile the Triton kernel, cache plan.

    A cache hit guarantees every structural input matches a validated call
    (shapes, strides, dtypes, devices, align_corners, output size, wide flag
    and pointer 16B alignment), so the hot path does not repeat validation.
    """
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
    if max(C, H, W, OH, OW, x_sb, x_sc, x_sh, x_sw, m_s, s_s) > _INT32_MAX:
        raise ValueError("shape/stride metadata exceeds the supported int32 range")
    if min(x_sb, x_sc, x_sh, x_sw, m_s, s_s) < 0:
        raise ValueError("negative strides are not supported")

    is_fp64 = x.dtype == torch.float64
    planes = B * C
    boh, bow, warps = _pick_config(OH, OW, planes)
    gx = (OW + bow - 1) // bow
    gy = (OH + boh - 1) // boh
    gz = planes
    grid = (gx, gy, gz)
    fast = (x_sb == C * H * W and x_sc == H * W and x_sh == W and x_sw == 1
            and m_s == 1 and s_s == 1 and not wide)
    fallback = (boh, bow, warps, fast)

    plan = (None, None, None, None, None, None, None, None,
            gx, gy, gz, None, fallback)
    if _FAST_OK:
        try:
            if fast:
                ck = _irn_contig_kernel.warmup(
                    x, mean, std, out, C, H, W, OH, OW,
                    ALIGN_CORNERS=align, BLOCK_OH=boh, BLOCK_OW=bow,
                    IS_FP64=is_fp64, num_warps=warps, grid=grid,
                )
                tail = (C, H, W, OH, OW, align, boh, bow, is_fp64)
            else:
                ck = _irn_kernel.warmup(
                    x, mean, std, out, C, H, W, OH, OW,
                    x_sb, x_sc, x_sh, x_sw, m_s, s_s,
                    ALIGN_CORNERS=align, BLOCK_OH=boh, BLOCK_OW=bow,
                    IS_FP64=is_fp64, WIDE=wide, num_warps=warps, grid=grid,
                )
                tail = (C, H, W, OH, OW, x_sb, x_sc, x_sh, x_sw, m_s, s_s,
                        align, boh, bow, is_fp64, wide)
            launcher = ck.run  # triggers _init_handles(); sets ck.function
            fn = ck.function
            pm = ck.packed_metadata
            c_launch = None
            arg_annotations = None
            kernel_signature = None
            coop = pdl = None
            if (not launcher.gsan_enabled
                    and launcher.global_scratch_size == 0
                    and launcher.profile_scratch_size == 0):
                # Same compiled C helper CudaLauncher calls; skips the Python
                # launcher wrapper when no scratch buffers are needed.
                c_launch = launcher.launch
                arg_annotations = launcher.arg_annotations
                kernel_signature = launcher.kernel_signature
                coop = launcher.launch_cooperative_grid
                pdl = launcher.launch_pdl
            plan = (c_launch, launcher, fn, pm, arg_annotations,
                    kernel_signature, coop, pdl, gx, gy, gz,
                    tail, fallback)
        except Exception:
            plan = (None, None, None, None, None, None, None, None,
                    gx, gy, gz, None, fallback)
    if len(_PLANS) > 4096:
        _PLANS.clear()
    _PLANS[key] = plan
    return plan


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
    """Fused bilinear resize + channel normalize, strict Triton."""
    global _FAST_OK, _RAW_STREAM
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

    # Layout metadata: canonical strides for contiguous x (a size-1 dim's
    # stride is multiplied by index 0, so it never matters); real strides
    # otherwise.  mean/std only need their channel stride.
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

    xp = x.data_ptr()
    mp = mean.data_ptr()
    sp = std.data_ptr()
    op = out.data_ptr()
    dev = x.get_device()
    mdev = mean.get_device()
    sdev = std.get_device()
    key = (
        x.dtype, mean.dtype, std.dtype, align,
        sh, x_sb, x_sc, x_sh, x_sw, m_s, s_s, msh, ssh,
        OH, OW, wide, dev, mdev, sdev,
        xp & 15 == 0, mp & 15 == 0, sp & 15 == 0, op & 15 == 0,
    )
    plan = _PLAN_GET(key)
    if plan is None:
        plan = _build_plan(
            key, x, mean, std, out, sh, msh, ssh, OH, OW,
            x_sb, x_sc, x_sh, x_sw, m_s, s_s, align, wide,
            dev, mdev, sdev,
        )
    (c_launch, launcher, fn, pm, arg_annotations, kernel_signature,
     coop, pdl, gx, gy, gz, tail, fallback) = plan

    if c_launch is not None:
        try:
            c_launch(
                gx, gy, gz, _RAW_STREAM(dev), fn, coop, pdl, pm,
                None, None, None, None, None, arg_annotations,
                kernel_signature, (xp, mp, sp, op) + tail,
            )
            return out
        except Exception:
            # Internal launcher mismatch: drop to the Python launcher below.
            _PLANS[key] = (None, launcher, fn, pm, None, None, None, None,
                           gx, gy, gz, tail, fallback)

    if launcher is not None:
        try:
            launcher(
                gx, gy, gz, _RAW_STREAM(dev), fn, pm,
                None, None, None, xp, mp, sp, op, *tail,
            )
            return out
        except Exception:
            # Internal launcher mismatch: fall back to the standard JIT launch.
            _FAST_OK = False
            _RAW_STREAM = None
            _PLANS[key] = (None, None, None, None, None, None, None, None,
                           gx, gy, gz, tail, fallback)

    boh, bow, warps, fast = fallback
    is_fp64 = x.dtype == torch.float64
    if fast:
        _irn_contig_kernel[(gx, gy, gz)](
            x, mean, std, out, C, H, W, OH, OW,
            ALIGN_CORNERS=align, BLOCK_OH=boh, BLOCK_OW=bow,
            IS_FP64=is_fp64, num_warps=warps,
        )
    else:
        _irn_kernel[(gx, gy, gz)](
            x, mean, std, out, C, H, W, OH, OW,
            x_sb, x_sc, x_sh, x_sw, m_s, s_s,
            ALIGN_CORNERS=align, BLOCK_OH=boh, BLOCK_OW=bow,
            IS_FP64=is_fp64, WIDE=wide, num_warps=warps,
        )
    return out
