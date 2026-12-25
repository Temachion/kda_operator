#!/usr/bin/env python3
"""Trusted task-mode evaluator for the ImageResizeNormalize optimization task.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>   # writes <dir>/preflight.json
  python eval.py evaluate  --source <candidate.py> --output <dir>   # writes <dir>/result.json

Semantics follow CANNBench official-tasks v2.1.1 `level2/image_resize_normalize`:

  * Operator: `image_resize_normalize(x, mean, std, out_h=224, out_w=224,
    align_corners=False) -> y`, where
        x    : [B, C, H, W]   float16 / bfloat16 / float32
        mean : [C]            same dtype as x
        std  : [C]            same dtype as x, strictly positive
        y    : [B, C, out_h, out_w], dtype == x.dtype
        y = (bilinear_resize(x, [out_h, out_w], align_corners) - mean[c]) / std[c]
  * Official cases: `cases.json` is a byte-identical copy of the imported
    v2.1.1 `cases.json` (sha256 pinned below), itself a lossless conversion of
    the frozen v2.1.1 `cases.yaml`.  `reference.py` is a byte-identical copy of
    the imported v2.1.1 `golden.py` (sha256 pinned below).
  * Official input generation mirrors `kernel_eval.data.data_generator.DataGenerator`
    for official cases (eval_seed = 0):
        case_id_str = "level2/image_resize_normalize_<case_id>"
        seed = (eval_seed + int.from_bytes(sha256(case_id_str)[:8], "big") % 2**31) % 2**31
    for each input in proto order (x, mean, std), exactly as `_gen_float`:
        finfo = torch.finfo(dtype)
        lo = max(lo, finfo.min); hi = min(hi, finfo.max)
        t = torch.rand(shape, dtype=torch.float64, generator=gen) * (hi - lo) + lo
        t = torch.clamp(t, finfo.min, finfo.max).to(dtype)
    All official value ranges are finite so the convex-combination overflow
    branch of `_gen_float` is never reached (the plain affine branch is used,
    which is bit-identical for finite spans).
    Supplementary cases (correctness only) carry frozen explicit `seed` values
    and optional layout specs; see `supplementary_cases.json` and PROVENANCE.md.
  * Correctness mirrors CANNBench with golden_precision=fp64_cpu and
    checker=relative_error:
        golden_fp64 = reference.image_resize_normalize called on CPU with all
                      inputs upcast to float64 (reference computes in float64
                      for float64 input, so the oracle is a true fp64 result);
        native_cpu  = the same reference on the original-dtype CPU inputs
                      (CANNBench's same-precision reference: no
                      `<op>_bench` hook exists, so `native` is the golden
                      executed in the case dtype on CPU; for fp16/bf16 input the
                      reference itself casts to fp32 for compute and rounds the
                      result back to x.dtype);
        candidate   = loaded `image_resize_normalize`, called on cuda:0 with the
                      original-dtype inputs (including any non-contiguous layout
                      of a supplementary case) and required to return one
                      contiguous torch.Tensor on cuda:0 with dtype == x.dtype and
                      shape (B, C, out_h, out_w); inputs must be unmutated.
    Per-output acceptance is a faithful port of `kernel_eval.utils.compare`
    (`_compare_single_tensor`, float path), parameterized by dtype with the
    CANNBench thresholds:
        float16:  precision 2^-10, small_value 2^-11, small_error 2^-16,
                  cancel_boundary/zero 2^-5
        bfloat16: precision 2^-7,  small_value 2^-8,  small_error 2^-16,
                  cancel_boundary/zero 2^-3
        float32:  precision 2^-13, small_value 2^-14, small_error 2^-30,
                  cancel_boundary/zero 2^-8
    The full fallback logic (small-value count ratio <= 2, cancellation count
    ratio <= 2, normal-region native ratio MARE <= 5 / MERE <= 1.5, native
    NaN/Inf handling, display rules) is preserved verbatim.
  * Timing: full-call CUDA-event latency on cuda:0.
        baseline = correctness-preserving golden-faithful PyTorch CUDA path:
            calc = float64 if x.dtype == float64 else float32
            r = F.interpolate(x.to(calc), size=(out_h, out_w), mode="bilinear",
                              align_corners=align_corners)
            y = (r - mean.to(calc).reshape(1, C, 1, 1)) / std.to(calc).reshape(1, C, 1, 1)
            return y.to(x.dtype)
        This is the imported golden's compute path executed on cuda:0 (without
        the golden's input-validation reductions, which are not part of the
        operator contract and are not timed).  The fp32 compute cast for
        non-fp64 input is required by the golden semantics (reference.py
        computes in fp32 for fp16/bf16/fp32 and in fp64 only for fp64 input).
        A direct fp16/bf16 F.interpolate (no cast) fails the official checker
        on fp16 case 10: overall MARE 1.479e-2 exceeds the stage-1 limit
        9.77e-3 (10 * 2^-10) and the fallback normal-region MARE ratio is
        13.34 > 5, so the output is rejected; it also fails supplementary case
        S10 (fp16 cancellation).  The other official fp16/bf16 cases pass a
        direct path only through the checker's fallback (e.g. case 12:
        overall MARE 0.792, normal-region MARE 1.78e-2, native-ratio fallback
        passes); see PROVENANCE.md.
        Candidate: the loaded `image_resize_normalize`.
        Warmup 10 calls of each; 7 trials of batched iterations, baseline and
        candidate interleaved per trial (order alternates); per-iteration ms =
        CUDA elapsed / iters; reported value = median over 7 trials.
        Iterations are chosen from input bytes so each baseline batch is >=~15 ms
        (2000 iters for input_bytes <= 8e6, 400 for the two 17.3 MB cases 12/14).
        Input mutation (x/mean/std values, and for strided layouts also the
        padding backing storage) during timing is detected and fails the case.
        Score = geometric mean of baseline_ms / candidate_ms over the 20
        official cases, reported only when `full_passed` is true.

Exit code is 0 only when every official and supplementary case passes (and,
for evaluate, all 20 official cases were timed).  `full_passed` requires the
same.
"""

import sys

sys.dont_write_bytecode = True  # keep the task directory free of __pycache__

import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DEVICE = "cuda:0"
DEVICE_INDEX = 0
EVAL_SEED = 0
GOLDEN_PRECISION = "fp64_cpu"
NATIVE_PRECISION = "native_cpu"
CHECKER = "relative_error"
OP_NAME = "ImageResizeNormalize"
FUNCTION_NAME = "image_resize_normalize"
OFFICIAL_CASE_PREFIX = "level2/image_resize_normalize"

# Integrity pins for imported, immutable reference artifacts in this directory.
CASES_SHA256 = "ec1dd75285fc37951296816e99689f824997791163c9a6b2f93831e0ed5c3417"
REFERENCE_SHA256 = "a76677e173f43c4493943991c2c4d81d893e77500baa373973d569e81cc0aad0"

DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}
FLOAT_DTYPE_NAMES = ("float16", "bfloat16", "float32")

# CANNBench kernel_eval/utils/thresholds.py values, verbatim.
# `threshold` is PRECISION_THRESHOLDS; the rest are the per-dtype tables used
# by the relative_error checker fallback.
DTYPE_CHECKER = {
    "float16": {
        "threshold": 2.0 ** -10,
        "small_value_threshold": 2.0 ** -11,
        "small_value_error": 2.0 ** -16,
        "cancel_boundary": 2.0 ** -5,
        "cancel_zero_threshold": 2.0 ** -5,
    },
    "bfloat16": {
        "threshold": 2.0 ** -7,
        "small_value_threshold": 2.0 ** -8,
        "small_value_error": 2.0 ** -16,
        "cancel_boundary": 2.0 ** -3,
        "cancel_zero_threshold": 2.0 ** -3,
    },
    "float32": {
        "threshold": 2.0 ** -13,
        "small_value_threshold": 2.0 ** -14,
        "small_value_error": 2.0 ** -30,
        "cancel_boundary": 2.0 ** -8,
        "cancel_zero_threshold": 2.0 ** -8,
    },
}

# CANNBench compare.py constants (dtype-independent).
_RELATIVE_ERROR_EPSILON = 1e-7
_MARE_THRESHOLD_MULTIPLIER = 10
_NORMAL_MARE_RATIO_LIMIT = 5.0
_NORMAL_MERE_RATIO_LIMIT = 1.5
_NORMAL_RATIO_REL_TOL = 1e-12
_MASKED_CHUNK = 1 << 22

# Fixed timing settings (documented in PROVENANCE.md).
TIMING_WARMUP = 10
TIMING_TRIALS = 7
# (max_input_bytes, iters) applied in order.  Every baseline batch is >= ~15 ms
# on the RTX 5090 (measured baseline latency 30-70 us/call); the two 17.3 MB
# official cases (12, 14) use 400 iters, all others 2000.
TIMING_ITERS_BY_INPUT_BYTES = [
    (8_000_000, 2000),
    (1 << 62, 400),
]

# Supplementary layouts supported by `_layout_pair`.
_LAYOUT_KINDS = ("contiguous", "channels_last", "strided_pad", "interleaved")


# ---------------------------------------------------------------------------
# CANNBench compare port (kernel_eval/utils/compare.py, float path only)
# ---------------------------------------------------------------------------
class _MaskedStats:
    """count / mean / max of ``values[mask]`` without materializing the gather.

    Same chunked reduction (chunk = 4Mi elements) as CANNBench compare.py.
    """

    __slots__ = ("count", "_sum", "_max")

    def __init__(self, values, mask, chunk=_MASKED_CHUNK):
        flat_values = values.reshape(-1)
        flat_mask = mask.reshape(-1)
        self.count = 0
        self._sum = 0.0
        self._max = None
        for start in range(0, flat_values.numel(), chunk):
            selected = flat_values[start:start + chunk][flat_mask[start:start + chunk]]
            if selected.numel() == 0:
                continue
            self.count += selected.numel()
            self._sum += float(selected.sum())
            block_max = float(selected.max())
            self._max = block_max if self._max is None else max(self._max, block_max)
            del selected

    def __len__(self):
        return self.count

    def mean(self):
        return self._sum / self.count if self.count else 0.0

    def max(self):
        return self._max if self._max is not None else 0.0


def _normal_error_ratio(candidate, native, floor):
    if not math.isfinite(candidate) or not math.isfinite(native):
        return None
    if candidate == 0 and native == 0:
        return 1.0
    denominator = max(native, floor)
    if denominator <= 0:
        return None
    ratio = candidate / denominator
    return ratio if math.isfinite(ratio) else None


def _normal_ratio_passed(ratio, limit):
    return (
        ratio is not None
        and math.isfinite(ratio)
        and (
            ratio <= limit
            or math.isclose(ratio, limit, rel_tol=_NORMAL_RATIO_REL_TOL, abs_tol=0.0)
        )
    )


def _normal_failure_message(mare_ratio, mere_ratio):
    """Same wording as CANNBench compare.py `_normal_failure_message`."""
    mare = f"{mare_ratio:.6g}" if mare_ratio is not None else "不可用（非有限比值）"
    mere = f"{mere_ratio:.6g}" if mere_ratio is not None else "不可用（非有限比值）"
    return (
        f"正常值域三方比对失败: MARE_ratio={mare} "
        f"(limit={_NORMAL_MARE_RATIO_LIMIT}), MERE_ratio={mere} "
        f"(limit={_NORMAL_MERE_RATIO_LIMIT})"
    )


def _normal_inf_reference_failure(
    candidate_error, golden, native_output, mask, target_dtype, ratio_floor
):
    """Per-block check for normal-region positions where native is +/-Inf."""
    errors = candidate_error.reshape(-1)
    selected = mask.reshape(-1)
    maximum = float(torch.finfo(target_dtype).max)
    denominator_floor = max(ratio_floor, torch.finfo(torch.float64).tiny)

    def gather(tensor, indices):
        indices = indices.to(tensor.device)
        if tensor.is_contiguous():
            return tensor.view(-1)[indices]
        return tensor[torch.unravel_index(indices, tensor.shape)]

    for start in range(0, errors.numel(), _MASKED_CHUNK):
        block_mask = selected[start:start + _MASKED_CHUNK]
        if not block_mask.any().item():
            continue
        indices = torch.nonzero(block_mask, as_tuple=False).flatten() + start
        golden_block = (
            gather(golden, indices).to(device="cpu", dtype=target_dtype).double()
        )
        golden_block = golden_block.clamp(min=-maximum, max=maximum)
        native_block = gather(native_output, indices).to(device="cpu", dtype=torch.float64)
        saturated_native = native_block.sign() * maximum
        reference_error = (saturated_native - golden_block).abs_()
        reference_error.div_(golden_block.abs() + _RELATIVE_ERROR_EPSILON)
        reference_error.clamp_min_(denominator_floor)
        ratios = errors[start:start + _MASKED_CHUNK][block_mask] / reference_error
        failed = ~(torch.isfinite(ratios) & (ratios <= _NORMAL_MARE_RATIO_LIMIT))
        if failed.any().item():
            position = int(torch.nonzero(failed, as_tuple=False)[0, 0])
            index = int(indices[position])
            return {"index": index, "ratio": float(ratios[position])}
    return None


def compare_single_tensor(
    output, golden, native_output=None, dtype_name=None, threshold=None, name="y"
):
    """Faithful port of CANNBench ``_compare_single_tensor`` for float outputs.

    Args:
        output: candidate tensor (any device); shape/contiguity are validated by
            the caller and again here before any device->host copy.
        golden: fp64 golden reference on CPU (untruncated fp64 oracle).
        native_output: same-precision reference on CPU (original dtype), or None.
        dtype_name: CANNBench dtype string; inferred from ``output.dtype`` if None.
        threshold: precision threshold; default per-dtype CANNBench value.
        name: output name for messages.

    Returns dict with ``passed``, ``mere``/``mare``, fallback diagnostics and
    ``error_msg``.
    """
    if dtype_name is None:
        dtype_name = str(output.dtype).replace("torch.", "")
    if dtype_name not in DTYPE_CHECKER:
        raise ValueError(f"unsupported output dtype {dtype_name!r}")
    consts = DTYPE_CHECKER[dtype_name]
    if threshold is None:
        threshold = consts["threshold"]
    res = {
        "name": name,
        "passed": False,
        "dtype": dtype_name,
        "threshold": float(threshold),
        "mere": 0.0,
        "mare": 0.0,
        "error_msg": None,
    }

    def fail(msg):
        res["error_msg"] = msg
        return res

    # Shape check (metadata only).
    if tuple(output.shape) != tuple(golden.shape):
        return fail(f"形状不匹配: output={tuple(output.shape)}, golden={tuple(golden.shape)}")

    # Layout check must happen before the cross-device copy (issue #146).
    if not output.is_contiguous():
        return fail(
            f"输出内存布局非连续 (non-contiguous): shape={tuple(output.shape)}, "
            f"stride={tuple(output.stride())}, 算子须返回 contiguous 张量, "
            f"不能用 view / transpose / expand 等元数据操作包装输入返回"
        )

    if golden.is_cuda:
        golden = golden.cpu()

    target_dtype = output.dtype
    golden_truncated = golden.to(target_dtype).double()
    output_fp64 = output.to(device="cpu", dtype=torch.float64)

    # --- NaN handling ------------------------------------------------------
    if torch.any(torch.isnan(output_fp64)) or torch.any(torch.isnan(golden_truncated)):
        nan_out = torch.isnan(output_fp64)
        nan_gold = torch.isnan(golden_truncated)
        if not torch.all(nan_out == nan_gold):
            return fail("NaN位置不匹配")

    # --- Inf handling (saturate one-sided Inf to dtype max finite) ---------
    inf_match_mask = torch.zeros_like(output_fp64, dtype=torch.bool)
    if torch.any(torch.isinf(output_fp64)) or torch.any(torch.isinf(golden_truncated)):
        inf_out = torch.isinf(output_fp64)
        inf_gold = torch.isinf(golden_truncated)
        inf_mismatch = inf_out != inf_gold
        if torch.any(inf_mismatch):
            max_finite = float(torch.finfo(target_dtype).max)
            if torch.any(inf_out & ~inf_gold):
                mask = inf_out & ~inf_gold
                output_fp64[mask] = torch.sign(output_fp64[mask]) * max_finite
            if torch.any(inf_gold & ~inf_out):
                mask = inf_gold & ~inf_out
                golden_truncated[mask] = torch.sign(golden_truncated[mask]) * max_finite
        both_inf = inf_out & inf_gold
        if torch.any(both_inf):
            if not torch.all(
                torch.sign(output_fp64[both_inf]) == torch.sign(golden_truncated[both_inf])
            ):
                return fail("Inf符号不匹配")
            inf_match_mask[both_inf] = True

    # --- Relative error statistics ----------------------------------------
    diff = (output_fp64 - golden_truncated).abs_()
    golden_abs = torch.abs(golden_truncated)
    denominator = golden_abs + _RELATIVE_ERROR_EPSILON
    relative_error = diff / denominator
    del denominator

    valid_mask = ~(torch.isnan(relative_error) | torch.isinf(relative_error) | inf_match_mask)
    del inf_match_mask
    valid_relative_error = _MaskedStats(relative_error, valid_mask)

    if len(valid_relative_error) == 0:
        # All positions are matched NaN/Inf; CANNBench treats this as passed.
        res.update(
            passed=True,
            mere=0.0,
            mare=0.0,
            overall_mere=0.0,
            overall_mare=0.0,
            total_count=int(output_fp64.numel()),
            normal_passed=True,
            small_value_passed=True,
            cancel_passed=True,
            no_valid_positions=True,
            error_msg=None,
        )
        return res

    mere = float(valid_relative_error.mean())
    mare = float(valid_relative_error.max())
    valid_diff = _MaskedStats(diff, valid_mask)
    max_diff = valid_diff.max() if len(valid_diff) > 0 else 0.0
    mean_diff = valid_diff.mean() if len(valid_diff) > 0 else 0.0
    total_count = output_fp64.numel()

    mare_threshold = _MARE_THRESHOLD_MULTIPLIER * threshold
    overall_mere = mere
    overall_mare = mare
    del valid_relative_error

    # Stage 1: overall relative error passes -> accept immediately.
    if overall_mere < threshold and overall_mare < mare_threshold:
        res.update(
            passed=True,
            mere=float(overall_mere),
            mare=float(overall_mare),
            overall_mere=float(overall_mere),
            overall_mare=float(overall_mare),
            max_diff=float(max_diff),
            mean_diff=float(mean_diff),
            mismatch_count=0,
            total_count=int(total_count),
            small_value_passed=True,
            small_value_total_count=0,
            small_value_error_count=0,
            small_value_cpu_error_count=0,
            cancel_passed=True,
            cancel_total_count=0,
            cancel_error_count=0,
            cancel_cpu_error_count=0,
            normal_passed=True,
            normal_total_count=0,
            normal_mere=0.0,
            normal_mare=0.0,
            normal_mare_ratio=None,
            normal_mere_ratio=None,
            normal_native_nan_mare=None,
            normal_native_nan_mere=None,
            normal_inf_failure_site=None,
            error_msg=None,
        )
        return res

    # Stage 2: fallback per-value-region criteria against native reference.
    mismatch_mask = relative_error > mare_threshold
    mismatch_mask[~valid_mask] = False
    mismatch_count = int(mismatch_mask.sum())
    del mismatch_mask

    small_value_threshold = consts["small_value_threshold"]
    small_value_error = consts["small_value_error"]

    small_value_mask = golden_abs < small_value_threshold
    small_value_mask[~valid_mask] = False
    small_value_total_count = int(small_value_mask.sum())
    small_value_error_count = int((small_value_mask & (diff > small_value_error)).sum())
    del diff

    native_finite_mask = native_inf_mask = None
    if native_output is not None:
        cpu_output_fp64 = native_output.to(device="cpu", dtype=torch.float64)
        native_finite_mask = torch.isfinite(cpu_output_fp64)
        native_inf_mask = torch.isinf(cpu_output_fp64)
        cpu_diff = (cpu_output_fp64 - golden_truncated).abs_()
    else:
        cpu_output_fp64 = golden.to(target_dtype).double()
        cpu_diff = (cpu_output_fp64 - golden_truncated).abs_()
    del cpu_output_fp64

    cpu_small_value_error_mask = small_value_mask & (cpu_diff > small_value_error)
    small_value_cpu_error_count = int(cpu_small_value_error_mask.sum())
    del cpu_small_value_error_mask

    if small_value_total_count > 0:
        small_value_passed = (
            small_value_error_count / max(small_value_cpu_error_count, 1) <= 2
        )
    else:
        small_value_passed = True

    # --- Cancellation region ----------------------------------------------
    cancel_boundary = consts["cancel_boundary"]
    cancel_zero_threshold = consts["cancel_zero_threshold"]
    output_near_zero = torch.abs(output_fp64) < cancel_zero_threshold
    del output_fp64
    golden_in_cancel_range = (golden_abs < cancel_boundary) & (
        golden_abs >= small_value_threshold
    )
    cancel_mask = output_near_zero & golden_in_cancel_range & valid_mask
    del output_near_zero, golden_in_cancel_range
    cancel_total_count = int(cancel_mask.sum())
    cancel_error_count = int((cancel_mask & (relative_error > mare_threshold)).sum())

    cpu_relative_error = cpu_diff.div_(golden_abs + _RELATIVE_ERROR_EPSILON)
    del cpu_diff, golden_abs
    cancel_cpu_error_count = int((cancel_mask & (cpu_relative_error > mare_threshold)).sum())
    if cancel_total_count > 0:
        cancel_passed = cancel_error_count / max(cancel_cpu_error_count, 1) <= 2
    else:
        cancel_passed = True

    # --- Normal region -----------------------------------------------------
    normal_region_mask = ~small_value_mask & ~cancel_mask & valid_mask
    del small_value_mask, cancel_mask, valid_mask
    finite_region_mask = (
        normal_region_mask & native_finite_mask
        if native_finite_mask is not None
        else normal_region_mask
    )
    normal_stats = _MaskedStats(relative_error, finite_region_mask)
    normal_total_count = len(normal_stats)
    normal_mare = normal_stats.max()
    normal_mere = normal_stats.mean()
    del normal_stats
    normal_mare_ratio = normal_mere_ratio = None
    normal_native_nan_mare = normal_native_nan_mere = None
    normal_inf_failure_site = None
    normal_error_msg = None
    failure_type = None

    ratio_floor = small_value_threshold
    default_threshold = DTYPE_CHECKER[dtype_name]["threshold"]
    if 0 < threshold < default_threshold:
        ratio_floor *= threshold / default_threshold

    if normal_total_count == 0:
        normal_passed = True
    elif native_finite_mask is None:
        normal_passed = normal_mare <= mare_threshold
    elif normal_mere < threshold and normal_mare < mare_threshold:
        normal_passed = True
    else:
        native_stats = _MaskedStats(cpu_relative_error, finite_region_mask)
        native_mare = native_stats.max()
        native_mere = native_stats.mean()
        del native_stats
        if not math.isfinite(native_mare) or not math.isfinite(native_mere):
            normal_passed = False
            failure_type = "reference_invalid"
            normal_error_msg = (
                "正常值域同精度参考失效: native MARE/MERE 含 NaN/Inf "
                f"(MARE={native_mare}, MERE={native_mere})，无法进行三方比对"
            )
        else:
            normal_mare_ratio = _normal_error_ratio(normal_mare, native_mare, ratio_floor)
            normal_mere_ratio = _normal_error_ratio(normal_mere, native_mere, ratio_floor)
            normal_passed = _normal_ratio_passed(
                normal_mare_ratio, _NORMAL_MARE_RATIO_LIMIT
            ) and _normal_ratio_passed(normal_mere_ratio, _NORMAL_MERE_RATIO_LIMIT)
            if not normal_passed:
                normal_error_msg = _normal_failure_message(
                    normal_mare_ratio, normal_mere_ratio
                )
    del finite_region_mask, cpu_relative_error

    normal_nan_failed = False
    if normal_passed and native_finite_mask is not None:
        native_nan_mask = normal_region_mask & ~(native_finite_mask | native_inf_mask)
        if native_nan_mask.any().item():
            nan_stats = _MaskedStats(relative_error, native_nan_mask)
            normal_native_nan_mare = nan_stats.max()
            normal_native_nan_mere = nan_stats.mean()
            normal_passed = (
                normal_native_nan_mere < threshold
                and normal_native_nan_mare < mare_threshold
            )
            if not normal_passed:
                normal_nan_failed = True
                normal_error_msg = (
                    "正常值域两方比对失败 (native NaN): "
                    f"MARE={normal_native_nan_mare:.6g} (要求 < {mare_threshold:.6g}), "
                    f"MERE={normal_native_nan_mere:.6g} (要求 < {threshold:.6g})"
                )
        del native_nan_mask
    del native_finite_mask

    if normal_passed and native_inf_mask is not None:
        native_inf_mask &= normal_region_mask
        if native_inf_mask.any().item():
            point_failure = _normal_inf_reference_failure(
                relative_error,
                golden,
                native_output,
                native_inf_mask,
                target_dtype,
                ratio_floor,
            )
            normal_passed = point_failure is None
            if point_failure is not None:
                normal_inf_failure_site = point_failure
                normal_error_msg = (
                    "正常值域同精度参考 Inf 逐点比对失败: "
                    f"index={point_failure['index']}, ratio={point_failure['ratio']!r} "
                    f"(要求 <= {_NORMAL_MARE_RATIO_LIMIT})"
                )
    del native_inf_mask

    passed = normal_passed and small_value_passed and cancel_passed

    del relative_error, normal_region_mask
    if normal_nan_failed:
        display_mere = normal_native_nan_mere
        display_mare = normal_native_nan_mare
    elif not normal_passed:
        if normal_total_count > 0:
            display_mere = normal_mere
            display_mare = normal_mare
        else:
            display_mere = overall_mere
            display_mare = overall_mare
    elif passed:
        if normal_total_count > 0:
            display_mere = normal_mere
            display_mare = normal_mare
        elif normal_native_nan_mere is not None:
            display_mere = normal_native_nan_mere
            display_mare = normal_native_nan_mare
        else:
            display_mere = 0.0
            display_mare = 0.0
    else:
        display_mere = overall_mere
        display_mare = overall_mare

    res.update(
        passed=bool(passed),
        mere=float(display_mere),
        mare=float(display_mare),
        overall_mere=float(overall_mere),
        overall_mare=float(overall_mare),
        max_diff=float(max_diff),
        mean_diff=float(mean_diff),
        mismatch_count=int(mismatch_count),
        total_count=int(total_count),
        small_value_passed=bool(small_value_passed),
        small_value_total_count=int(small_value_total_count),
        small_value_error_count=int(small_value_error_count),
        small_value_cpu_error_count=int(small_value_cpu_error_count),
        cancel_passed=bool(cancel_passed),
        cancel_total_count=int(cancel_total_count),
        cancel_error_count=int(cancel_error_count),
        cancel_cpu_error_count=int(cancel_cpu_error_count),
        normal_passed=bool(normal_passed),
        normal_total_count=int(normal_total_count),
        normal_mere=float(normal_mere),
        normal_mare=float(normal_mare),
        normal_mare_ratio=normal_mare_ratio,
        normal_mere_ratio=normal_mere_ratio,
        normal_native_nan_mare=normal_native_nan_mare,
        normal_native_nan_mere=normal_native_nan_mere,
        normal_inf_failure_site=normal_inf_failure_site,
        normal_error_msg=normal_error_msg,
        error_msg=normal_error_msg,
        failure_type=failure_type,
    )
    return res


# ---------------------------------------------------------------------------
# Case loading, input generation, reference loading
# ---------------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cases():
    """Load and integrity-check the official and supplementary case lists."""
    cases_path = HERE / "cases.json"
    actual = sha256_file(cases_path)
    if actual != CASES_SHA256:
        raise RuntimeError(
            f"cases.json sha256 mismatch: expected {CASES_SHA256}, got {actual}; "
            "cases.json must be the byte-identical imported v2.1.1 file"
        )
    official = json.loads(cases_path.read_text())
    if not isinstance(official, list) or len(official) != 20:
        raise RuntimeError("cases.json must be the imported list of 20 official cases")
    supplementary_path = HERE / "supplementary_cases.json"
    supplementary = json.loads(supplementary_path.read_text())
    if not isinstance(supplementary, list) or not supplementary:
        raise RuntimeError("supplementary_cases.json must be a non-empty list")
    for case in official:
        if case.get("operator") != OP_NAME:
            raise RuntimeError(f"official case {case.get('case_id')} operator mismatch")
    seen = set()
    for case in supplementary:
        cid = case.get("case_id")
        if cid in seen:
            raise RuntimeError(f"duplicate supplementary case_id {cid!r}")
        seen.add(cid)
        if case.get("operator") != OP_NAME:
            raise RuntimeError(f"supplementary case {cid} operator mismatch")
        if case.get("seed") is None:
            raise RuntimeError(f"supplementary case {cid} missing frozen seed")
    return {"cases": official, "supplementary": supplementary}


def load_reference():
    ref_path = HERE / "reference.py"
    actual = sha256_file(ref_path)
    if actual != REFERENCE_SHA256:
        raise RuntimeError(
            f"reference.py sha256 mismatch: expected {REFERENCE_SHA256}, got {actual}; "
            "reference.py must be the byte-identical imported v2.1.1 golden.py"
        )
    spec = importlib.util.spec_from_file_location("image_resize_normalize_reference", str(ref_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, FUNCTION_NAME, None)):
        raise RuntimeError(f"reference.py must define {FUNCTION_NAME}")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("image_resize_normalize_candidate", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    func = getattr(module, FUNCTION_NAME, None)
    if not callable(func):
        raise RuntimeError(f"candidate must define callable {FUNCTION_NAME}(...)")
    return func


def official_case_id_str(case):
    return f"{OFFICIAL_CASE_PREFIX}_{case['case_id']}"


def case_seed(case, suite):
    if suite == "supplementary":
        seed = case.get("seed")
        if seed is None:
            raise RuntimeError(f"supplementary case {case['case_id']} missing frozen seed")
        return int(seed)
    digest = hashlib.sha256(official_case_id_str(case).encode("utf-8")).digest()
    deterministic_hash = int.from_bytes(digest[:8], byteorder="big") % (2 ** 31)
    return (EVAL_SEED + deterministic_hash) % (2 ** 31)


def _gen_float_tensor(shape, dtype_str, lo, hi, gen):
    """CANNBench DataGenerator._gen_float (uniform path), bit-faithful.

    For the finite value ranges used by all official and supplementary cases,
    ``max_val - min_val`` is finite and the affine fp64 path is taken; the
    finfo clamp mirrors `_gen_float` exactly.
    """
    if dtype_str not in DTYPE_MAP:
        raise RuntimeError(f"unsupported dtype {dtype_str!r}")
    dt = DTYPE_MAP[dtype_str]
    finfo = torch.finfo(dt)
    lo_f = max(float(lo), finfo.min)
    hi_f = min(float(hi), finfo.max)
    span = hi_f - lo_f
    if not math.isfinite(span):
        raise RuntimeError(
            f"value_range [{lo}, {hi}] has non-finite span; convex-combination "
            "branch of DataGenerator._gen_float is not used by this task"
        )
    t = torch.rand(tuple(int(s) for s in shape), dtype=torch.float64, generator=gen) * span + lo_f
    t = torch.clamp(t, finfo.min, finfo.max)
    return t.to(dt)


def _normalize_layout_spec(spec, tensor_name):
    """Return a normalized layout spec dict for one input tensor."""
    if spec is None:
        spec = {"kind": "contiguous"}
    elif isinstance(spec, str):
        spec = {"kind": spec}
    elif not isinstance(spec, dict):
        raise RuntimeError(f"invalid layout spec for {tensor_name}: {spec!r}")
    kind = spec.get("kind", "contiguous")
    if kind not in _LAYOUT_KINDS:
        raise RuntimeError(f"unknown layout kind {kind!r} for {tensor_name}")
    if kind == "strided_pad":
        if "dim" not in spec or "pad" not in spec:
            raise RuntimeError(f"strided_pad layout for {tensor_name} needs dim and pad")
        if int(spec["pad"]) <= 0:
            raise RuntimeError(f"strided_pad layout for {tensor_name} needs pad > 0")
    return {"kind": kind, **{k: v for k, v in spec.items() if k != "kind"}}


def _layout_pair(base_cpu, spec, tensor_name):
    """Build the logical CPU tensor and the cuda:0 tensor with the given layout.

    Returns ``(cpu_view, dev_view, dev_backing)``.  ``dev_backing`` is the full
    storage tensor that the view is sliced from (identical to ``dev_view`` for
    contiguous/channels_last); it is kept so the evaluator can detect writes
    into the padding region of a strided layout.

    Device views are created by moving a contiguous backing tensor to cuda:0
    and slicing there, so the candidate really receives a non-contiguous tensor
    (``tensor.to("cuda")`` would silently materialize a contiguous copy).
    """
    spec = _normalize_layout_spec(spec, tensor_name)
    kind = spec["kind"]
    if kind == "contiguous":
        dev = base_cpu.to(DEVICE)
        return base_cpu, dev, dev
    if kind == "channels_last":
        if base_cpu.dim() != 4:
            raise RuntimeError("channels_last layout is only valid for a 4-D [B,C,H,W] tensor")
        cpu = base_cpu.to(memory_format=torch.channels_last)
        dev = cpu.to(DEVICE)  # `.to(device)` preserves channels_last strides
        return cpu, dev, dev
    if kind == "strided_pad":
        dim = int(spec["dim"])
        pad = int(spec["pad"])
        if not (0 <= dim < base_cpu.dim()):
            raise RuntimeError(f"strided_pad dim {dim} out of range for shape {tuple(base_cpu.shape)}")
        shape = list(base_cpu.shape)
        shape[dim] += pad
        backing = torch.zeros(shape, dtype=base_cpu.dtype)
        sl = [slice(None)] * len(shape)
        sl[dim] = slice(0, base_cpu.shape[dim])
        backing[tuple(sl)] = base_cpu
        cpu = backing[tuple(sl)]
        dev_backing = backing.to(DEVICE)
        dev = dev_backing[tuple(sl)]
        return cpu, dev, dev_backing
    if kind == "interleaved":
        if base_cpu.dim() != 1:
            raise RuntimeError("interleaved layout is only valid for a 1-D [C] tensor")
        c = int(base_cpu.shape[0])
        backing = torch.zeros(2 * c, dtype=base_cpu.dtype)
        backing[0::2] = base_cpu
        cpu = backing[0::2]
        dev_backing = backing.to(DEVICE)
        dev = dev_backing[0::2]
        return cpu, dev, dev_backing
    raise RuntimeError(f"unknown layout kind {kind!r}")


def _validate_attrs(case):
    attrs = case.get("attrs") or {}
    for key in ("out_h", "out_w", "align_corners"):
        if key not in attrs:
            raise RuntimeError(f"case {case['case_id']} attrs missing {key!r}")
    out_h = int(attrs["out_h"])
    out_w = int(attrs["out_w"])
    align_corners = bool(attrs["align_corners"])
    if out_h <= 0 or out_w <= 0:
        raise RuntimeError(f"case {case['case_id']} out_h/out_w must be positive")
    return {"out_h": out_h, "out_w": out_w, "align_corners": align_corners}


def build_case_tensors(case, suite):
    """Generate the deterministic CPU and cuda:0 inputs for one case.

    Returns ``(cpu_inputs, dev_inputs, dev_backings, attrs, seed)`` where each
    input list is ``[x, mean, std]`` in proto order.
    """
    seed = case_seed(case, suite)
    gen = torch.Generator()
    gen.manual_seed(seed)

    attrs = _validate_attrs(case)
    shapes = case["input_shape"]
    dtypes = case["dtype"]
    ranges = case["value_range"]
    if not (len(shapes) == len(dtypes) == len(ranges) == 3):
        raise RuntimeError(f"case {case['case_id']} must define x/mean/std shapes, dtypes, ranges")
    if tuple(int(s) for s in shapes[0]).__len__() != 4:
        raise RuntimeError(f"case {case['case_id']} x must be 4-D [B,C,H,W]")
    channels = int(shapes[0][1])
    if tuple(int(s) for s in shapes[1]) != (channels,) or tuple(int(s) for s in shapes[2]) != (channels,):
        raise RuntimeError(f"case {case['case_id']} mean/std shapes must be [C] with C={channels}")
    if not (dtypes[0] == dtypes[1] == dtypes[2]):
        raise RuntimeError(f"case {case['case_id']} x/mean/std dtypes must match")
    if dtypes[0] not in FLOAT_DTYPE_NAMES:
        raise RuntimeError(f"case {case['case_id']} unsupported dtype {dtypes[0]!r}")

    layouts = case.get("layout") or {}
    cpu_inputs, dev_inputs, dev_backings = [], [], []
    for idx, (name, shape, dtype_str, vr) in enumerate(
        zip(("x", "mean", "std"), shapes, dtypes, ranges)
    ):
        if len(vr) != 2:
            raise RuntimeError(f"case {case['case_id']} {name} value_range must be [lo, hi]")
        base = _gen_float_tensor(shape, dtype_str, vr[0], vr[1], gen)
        cpu_v, dev_v, dev_b = _layout_pair(base, layouts.get(name), name)
        cpu_inputs.append(cpu_v)
        dev_inputs.append(dev_v)
        dev_backings.append(dev_b)
    return cpu_inputs, dev_inputs, dev_backings, attrs, seed


def expected_output_shape(case):
    x_shape = tuple(int(s) for s in case["input_shape"][0])
    attrs = case["attrs"]
    return (x_shape[0], x_shape[1], int(attrs["out_h"]), int(attrs["out_w"]))


def case_geometry(case):
    x_shape = tuple(int(s) for s in case["input_shape"][0])
    b, c, h, w = x_shape
    attrs = case["attrs"]
    oh, ow = int(attrs["out_h"]), int(attrs["out_w"])
    dtype_str = case["dtype"][0]
    itemsize = torch.empty((), dtype=DTYPE_MAP[dtype_str]).element_size()
    return {
        "B": int(b),
        "C": int(c),
        "H": int(h),
        "W": int(w),
        "x_shape": x_shape,
        "input_dtype": dtype_str,
        "mean_dtype": case["dtype"][1],
        "std_dtype": case["dtype"][2],
        "out_h": oh,
        "out_w": ow,
        "align_corners": bool(attrs["align_corners"]),
        "input_numel": int(b * c * h * w),
        "output_numel": int(b * c * oh * ow),
        "input_bytes": int(b * c * h * w * itemsize),
        "expected_output_shape": (int(b), int(c), oh, ow),
    }


# ---------------------------------------------------------------------------
# Candidate invocation + correctness
# ---------------------------------------------------------------------------
def call_candidate(func, inputs, attrs):
    return func(
        inputs[0],
        inputs[1],
        inputs[2],
        out_h=int(attrs["out_h"]),
        out_w=int(attrs["out_w"]),
        align_corners=bool(attrs["align_corners"]),
    )


def inputs_unchanged(a, b):
    """Value equality (matching NaNs treated as equal) for the mutation guard."""
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    if torch.equal(a, b):
        return True
    if a.is_floating_point():
        return bool(torch.all((a == b) | (torch.isnan(a) & torch.isnan(b))).item())
    return False


def validate_output_structure(cand_out, geom):
    """Return (tensor_or_None, error_or_None).

    Contract: one Tensor, dtype == input dtype, shape (B,C,out_h,out_w),
    contiguous, on cuda:0.
    """
    if not isinstance(cand_out, torch.Tensor):
        return None, (
            f"candidate returned {type(cand_out).__name__}, expected a single torch.Tensor"
        )
    errors = []
    expected_dtype = DTYPE_MAP[geom["input_dtype"]]
    if cand_out.dtype != expected_dtype:
        errors.append(
            f"输出 dtype 不匹配: 期望 {geom['input_dtype']}，实际 "
            f"{str(cand_out.dtype).replace('torch.', '')}"
        )
    expected_shape = tuple(geom["expected_output_shape"])
    if tuple(cand_out.shape) != expected_shape:
        errors.append(
            f"输出 shape 不匹配: output={tuple(cand_out.shape)}, expected={expected_shape}"
        )
    target_device = torch.device(DEVICE)
    if cand_out.device != target_device:
        errors.append(f"输出 device {cand_out.device} != {target_device}")
    if not cand_out.is_contiguous():
        errors.append(
            f"输出内存布局非连续 (non-contiguous): shape={tuple(cand_out.shape)}, "
            f"stride={tuple(cand_out.stride())}"
        )
    if errors:
        return None, " | ".join(errors)
    return cand_out, None


def _check_mutation(dev_inputs, pristine_dev, dev_backings, pristine_backings):
    """True if any input view or its backing storage changed."""
    if not all(inputs_unchanged(a, b) for a, b in zip(dev_inputs, pristine_dev)):
        return True
    if not all(inputs_unchanged(a, b) for a, b in zip(dev_backings, pristine_backings)):
        return True
    return False


def check_case(case, reference, suite, cand_func):
    """Run one case's correctness check against golden fp64 + native_cpu."""
    t0 = time.time()
    geom = case_geometry(case)
    cpu_inputs, dev_inputs, dev_backings, attrs, seed = build_case_tensors(case, suite)
    x_cpu, mean_cpu, std_cpu = cpu_inputs
    out_h, out_w, ac = attrs["out_h"], attrs["out_w"], attrs["align_corners"]

    # Golden fp64: all inputs upcast to float64; reference computes in fp64.
    golden_fp64 = reference.image_resize_normalize(
        x_cpu.double(), mean_cpu.double(), std_cpu.double(), out_h, out_w, ac
    )
    if tuple(golden_fp64.shape) != tuple(geom["expected_output_shape"]):
        raise RuntimeError(
            f"golden shape {tuple(golden_fp64.shape)} != expected "
            f"{geom['expected_output_shape']} (case {case['case_id']})"
        )

    # Same-precision reference: reference executed on the original-dtype CPU
    # inputs (CANNBench native_cpu semantics; no <op>_bench hook exists).
    native_cpu = reference.image_resize_normalize(
        x_cpu, mean_cpu, std_cpu, out_h, out_w, ac
    )
    if tuple(native_cpu.shape) != tuple(geom["expected_output_shape"]):
        raise RuntimeError(
            f"native_cpu shape {tuple(native_cpu.shape)} != expected "
            f"{geom['expected_output_shape']} (case {case['case_id']})"
        )

    pristine_dev = [t.clone() for t in dev_inputs]
    pristine_backings = [b.clone() for b in dev_backings]
    out = {
        "case_id": case["case_id"],
        "suite": suite,
        "geometry": geom,
        "attrs": attrs,
        "seed": seed,
        "outputs_pass": False,
        "outputs": [],
        "structure_error": None,
        "error": None,
        "candidate_call_ok": False,
        "elapsed_s": 0.0,
    }

    cand_out = None
    try:
        with torch.no_grad():
            cand_out = call_candidate(cand_func, dev_inputs, attrs)
        torch.cuda.synchronize()
        out["candidate_call_ok"] = True
    except Exception as exc:  # noqa: BLE001 - report failure site
        out["error"] = f"candidate 执行失败: {type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc(limit=4)
        out["elapsed_s"] = time.time() - t0
        return out

    if _check_mutation(dev_inputs, pristine_dev, dev_backings, pristine_backings):
        out["error"] = "candidate mutated input tensors during execution"
        out["mutated"] = True
        out["elapsed_s"] = time.time() - t0
        return out

    tensor, structure_error = validate_output_structure(cand_out, geom)
    if structure_error is not None:
        out["structure_error"] = structure_error
        out["error"] = structure_error
        out["elapsed_s"] = time.time() - t0
        return out

    native_has_nan = bool(torch.isnan(native_cpu).any().item()) if native_cpu.numel() else False
    native_has_inf = bool(torch.isinf(native_cpu).any().item()) if native_cpu.numel() else False

    r = compare_single_tensor(
        tensor,
        golden_fp64,
        native_output=native_cpu,
        dtype_name=geom["input_dtype"],
        threshold=DTYPE_CHECKER[geom["input_dtype"]]["threshold"],
        name="y",
    )
    summary = {
        "name": "y",
        "dtype": r["dtype"],
        "passed": bool(r["passed"]),
        "threshold": r["threshold"],
        "mere": r["mere"],
        "mare": r["mare"],
        "native_has_nan": native_has_nan,
        "native_has_inf": native_has_inf,
    }
    for key in (
        "overall_mere",
        "overall_mare",
        "max_diff",
        "mean_diff",
        "mismatch_count",
        "total_count",
        "small_value_passed",
        "small_value_total_count",
        "small_value_error_count",
        "small_value_cpu_error_count",
        "cancel_passed",
        "cancel_total_count",
        "cancel_error_count",
        "cancel_cpu_error_count",
        "normal_passed",
        "normal_total_count",
        "normal_mere",
        "normal_mare",
        "normal_mare_ratio",
        "normal_mere_ratio",
        "normal_native_nan_mare",
        "normal_native_nan_mere",
        "normal_inf_failure_site",
        "no_valid_positions",
        "failure_type",
    ):
        if key in r and r[key] is not None:
            summary[key] = r[key]
    if r.get("error_msg"):
        summary["error"] = r["error_msg"]
    out["outputs"].append(summary)
    out["outputs_pass"] = bool(r["passed"])
    out["elapsed_s"] = time.time() - t0
    return out


# ---------------------------------------------------------------------------
# Timing baseline (correctness-preserving golden-faithful PyTorch CUDA path)
# ---------------------------------------------------------------------------
def baseline_image_resize_normalize(x, mean, std, out_h, out_w, align_corners):
    """Golden-faithful PyTorch CUDA baseline (timed).

    Mirrors the imported golden's compute path (calc dtype fp64 for fp64 input,
    fp32 for all other dtypes; bilinear F.interpolate; channel normalize; cast
    back to x.dtype) without the golden's input-validation reductions, which
    are not part of the operator contract.

    The fp32 compute cast for fp16/bf16 input is required by the golden
    semantics (reference.py computes in fp32 for non-fp64 input).  A direct
    fp16/bf16 F.interpolate (no cast) fails the official checker on fp16 case
    10 (overall MARE 1.479e-2 > 9.77e-3; fallback normal-region MARE ratio
    13.34 > 5) and on supplementary S10; see PROVENANCE.md.
    """
    calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    resized = F.interpolate(
        x.to(calc_dtype),
        size=(int(out_h), int(out_w)),
        mode="bilinear",
        align_corners=bool(align_corners),
    )
    channels = x.shape[1]
    denom = std.to(calc_dtype).reshape(1, channels, 1, 1)
    y = (resized - mean.to(calc_dtype).reshape(1, channels, 1, 1)) / denom
    return y.to(x.dtype)


def timing_iters_for_case(case):
    in_bytes = case_geometry(case)["input_bytes"]
    for max_bytes, iters in TIMING_ITERS_BY_INPUT_BYTES:
        if in_bytes <= max_bytes:
            return iters
    return TIMING_ITERS_BY_INPUT_BYTES[-1][1]


def _batch_ms(fn, iters):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def bench_interleaved(base_fn, cand_fn, iters, warmup=TIMING_WARMUP, trials=TIMING_TRIALS):
    """Interleaved full-call latency; returns (median base_ms, median cand_ms, raw)."""
    for _ in range(warmup):
        base_fn()
        cand_fn()
    torch.cuda.synchronize()
    base_samples, cand_samples = [], []
    for t in range(trials):
        if t % 2 == 0:
            base_samples.append(_batch_ms(base_fn, iters))
            cand_samples.append(_batch_ms(cand_fn, iters))
        else:
            cand_samples.append(_batch_ms(cand_fn, iters))
            base_samples.append(_batch_ms(base_fn, iters))
    return (
        statistics.median(base_samples),
        statistics.median(cand_samples),
        {"baseline_ms": base_samples, "cand_ms": cand_samples},
    )


# ---------------------------------------------------------------------------
# Preflight / evaluate
# ---------------------------------------------------------------------------
def device_info():
    try:
        import triton

        triton_version = getattr(triton, "__version__", None)
    except Exception:  # noqa: BLE001 - triton is optional for the evaluator
        triton_version = None
    return {
        "device": torch.cuda.get_device_name(DEVICE_INDEX),
        "device_index": DEVICE_INDEX,
        "compute_capability": ".".join(
            str(x) for x in torch.cuda.get_device_capability(DEVICE_INDEX)
        ),
        "torch": torch.__version__,
        "triton": triton_version,
    }


def checker_metadata():
    return {
        "golden_precision": GOLDEN_PRECISION,
        "native_precision": NATIVE_PRECISION,
        "golden_reference_device": "cpu_fp64",
        "native_reference_device": "cpu",
        "checker": CHECKER,
        "cases_sha256": CASES_SHA256,
        "reference_sha256": REFERENCE_SHA256,
        "thresholds": {
            name: {k: float(v) for k, v in consts.items()}
            for name, consts in DTYPE_CHECKER.items()
        },
        "eval_seed": EVAL_SEED,
    }


def _compact_fail(row, suite, cid):
    fail_entry = {
        "case_id": cid,
        "suite": suite,
        "error": row.get("error") or row.get("structure_error") or "output mismatch",
    }
    if row.get("structure_error"):
        fail_entry["structure_error"] = row["structure_error"]
    if row.get("mutated"):
        fail_entry["mutated"] = True
    failed_outputs = [o for o in row.get("outputs", []) if not o.get("passed")]
    if failed_outputs:
        fail_entry["outputs"] = failed_outputs
    if row.get("traceback"):
        fail_entry["traceback"] = row["traceback"]
    return fail_entry


def run_preflight(args):
    doc = load_cases()
    reference = load_reference()
    source_path = Path(args.source).resolve()
    n_official = len(doc["cases"])
    n_supp = len(doc["supplementary"])
    result = {
        "mode": "preflight",
        "status": "failed",
        "passed": 0,
        "total": n_official + n_supp,
        "official": {"passed": 0, "total": n_official},
        "supplementary": {"passed": 0, "total": n_supp},
        "failed_cases": [],
        "cases": [],
        "source_sha256": sha256_file(source_path),
        **checker_metadata(),
        **device_info(),
    }

    try:
        cand_func = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate 加载失败: {type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=4)
        result["failed_cases"].append(
            {"case_id": None, "suite": "load", "error": result["error"]}
        )
        _write_output(args.output, "preflight.json", result)
        _print_preflight_summary(result)
        return 1

    t0 = time.time()
    for suite, cases in (("official", doc["cases"]), ("supplementary", doc["supplementary"])):
        for case in cases:
            cid = case["case_id"]
            try:
                row = check_case(case, reference, suite, cand_func)
            except Exception as exc:  # noqa: BLE001 - harness-side failure on a case
                row = {
                    "case_id": cid,
                    "suite": suite,
                    "outputs_pass": False,
                    "error": f"evaluator error: {type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=4),
                    "outputs": [],
                }
            ok = bool(row.get("outputs_pass"))
            result["cases"].append(
                {
                    "case_id": cid,
                    "suite": suite,
                    "passed": ok,
                    "error": None if ok else (row.get("error") or "output mismatch"),
                    "elapsed_s": row.get("elapsed_s"),
                    "outputs": row.get("outputs", []),
                }
            )
            if ok:
                result[suite]["passed"] += 1
                result["passed"] += 1
                print(
                    f"[preflight] {suite:13s} case {str(cid):>4s}: PASS "
                    f"({row.get('elapsed_s', 0.0):.2f}s)"
                )
            else:
                fail_entry = _compact_fail(row, suite, cid)
                result["failed_cases"].append(fail_entry)
                print(
                    f"[preflight] {suite:13s} case {str(cid):>4s}: FAIL "
                    f"{fail_entry['error']}"
                )
            result["elapsed_s"] = round(time.time() - t0, 3)

    both_ok = (
        result["official"]["passed"] == n_official
        and result["supplementary"]["passed"] == n_supp
    )
    result["status"] = "passed" if both_ok else "failed"
    result["elapsed_s"] = round(time.time() - t0, 3)
    _write_output(args.output, "preflight.json", result)
    _print_preflight_summary(result)
    return 0 if both_ok else 1


def _print_preflight_summary(result):
    print(
        "[preflight] SUMMARY "
        f"status={result['status']} passed={result['passed']}/{result['total']} "
        f"official={result['official']['passed']}/{result['official']['total']} "
        f"supplementary={result['supplementary']['passed']}/{result['supplementary']['total']} "
        f"failed_cases={len(result['failed_cases'])} "
        f"elapsed_s={result.get('elapsed_s')} source_sha256={result['source_sha256'][:16]}"
    )


def _case_row_base(case, geom):
    return {
        "case_id": case["case_id"],
        "suite": "official",
        "note": case.get("note", ""),
        "input_shape": list(geom["x_shape"]),
        "input_dtype": geom["input_dtype"],
        "out_h": geom["out_h"],
        "out_w": geom["out_w"],
        "align_corners": geom["align_corners"],
        "B": geom["B"],
        "C": geom["C"],
        "H": geom["H"],
        "W": geom["W"],
        "input_numel": geom["input_numel"],
        "output_numel": geom["output_numel"],
        "input_bytes": geom["input_bytes"],
        "expected_output_shape": list(geom["expected_output_shape"]),
        "baseline_ms": None,
        "cand_ms": None,
        "speedup": None,
        "timing_iters": None,
        "timing_raw_ms": None,
        "mutation_detected": False,
        "outputs_pass": False,
        "correctness": "failed",
    }


def run_evaluate(args):
    doc = load_cases()
    reference = load_reference()
    source_path = Path(args.source).resolve()
    n_official = len(doc["cases"])
    n_supp = len(doc["supplementary"])
    result = {
        "mode": "evaluate",
        "status": "failed",
        "full_passed": False,
        "score": 0.0,
        "raw_score": 0.0,
        "score_definition": (
            "geometric mean of baseline_ms / candidate_ms over the 20 official cases; "
            "reported only when full_passed (all 20 official + all supplementary pass "
            "and all 20 official cases were timed)"
        ),
        "cases": [],
        "supplementary_cases": [],
        "failed_cases": [],
        "official": {"passed": 0, "total": n_official},
        "supplementary": {
            "passed": 0,
            "total": n_supp,
            "failed_cases": [],
        },
        "timed_cases": 0,
        "source_sha256": sha256_file(source_path),
        "device": device_info(),
        **checker_metadata(),
        "timing": {
            "warmup": TIMING_WARMUP,
            "trials": TIMING_TRIALS,
            "iters_by_input_bytes": TIMING_ITERS_BY_INPUT_BYTES,
            "metric": (
                "median full-call CUDA-event latency (ms); baseline and candidate "
                "interleaved per trial (order alternates)"
            ),
            "baseline": (
                "golden-faithful PyTorch CUDA path: calc=float64 if fp64 else float32; "
                "F.interpolate(x.to(calc), (out_h,out_w), mode='bilinear', "
                "align_corners=ac); (r-mean)/std in calc; .to(x.dtype)"
            ),
        },
        "reason": "",
    }

    try:
        cand_func = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate 加载失败: {type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=4)
        result["failed_cases"].append(
            {"case_id": None, "suite": "load", "error": result["error"]}
        )
        result["reason"] = "candidate failed to load; no timing performed"
        _write_output(args.output, "result.json", result)
        _print_evaluate_summary(result)
        return 1

    t_start = time.time()
    speedups = []
    official_passed = 0
    supplementary_passed = 0

    # ---- Official cases: correctness + timing ----------------------------
    for case in doc["cases"]:
        cid = case["case_id"]
        geom = case_geometry(case)
        row = _case_row_base(case, geom)
        try:
            check = check_case(case, reference, "official", cand_func)
        except Exception as exc:  # noqa: BLE001 - harness-side failure
            check = {
                "case_id": cid,
                "outputs_pass": False,
                "outputs": [],
                "candidate_call_ok": False,
                "error": f"evaluator error: {type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=4),
            }
        row["outputs_pass"] = bool(check.get("outputs_pass"))
        row["correctness"] = "passed" if row["outputs_pass"] else "failed"
        if check.get("seed") is not None:
            row["seed"] = check["seed"]
        if check.get("outputs"):
            row["outputs"] = check["outputs"]
        if not row["outputs_pass"]:
            fail_entry = _compact_fail(check, "official", cid)
            result["failed_cases"].append(fail_entry)
        else:
            official_passed += 1

        # ---- Timing (only when the candidate call itself succeeded) ------
        if check.get("candidate_call_ok"):
            try:
                _, timing_inputs, timing_backings, attrs, _ = build_case_tensors(
                    case, "official"
                )
                pristine_inputs = [t.clone() for t in timing_inputs]
                pristine_backings = [b.clone() for b in timing_backings]
                base_fn = lambda: baseline_image_resize_normalize(  # noqa: E731
                    timing_inputs[0],
                    timing_inputs[1],
                    timing_inputs[2],
                    attrs["out_h"],
                    attrs["out_w"],
                    attrs["align_corners"],
                )
                cand_fn = lambda: call_candidate(cand_func, timing_inputs, attrs)  # noqa: E731
                iters = timing_iters_for_case(case)
                with torch.no_grad():
                    base_ms, cand_ms, raw = bench_interleaved(base_fn, cand_fn, iters)
                mutated = _check_mutation(
                    timing_inputs, pristine_inputs, timing_backings, pristine_backings
                )
                row["mutation_detected"] = bool(mutated)
                if mutated:
                    if row["outputs_pass"]:
                        # Correctness had passed, but a mutating candidate invalidates
                        # the case (and its timing); take it back out of the pass count.
                        official_passed -= 1
                    row["outputs_pass"] = False
                    row["correctness"] = "failed"
                    row["error"] = "candidate mutated input tensors during execution"
                    if not any(
                        f.get("case_id") == cid and f.get("suite") == "official"
                        for f in result["failed_cases"]
                    ):
                        result["failed_cases"].append(
                            {"case_id": cid, "suite": "official", "error": row["error"]}
                        )
                row["baseline_ms"] = round(base_ms, 6)
                row["cand_ms"] = round(cand_ms, 6)
                speedup = base_ms / cand_ms if cand_ms > 0 else float("inf")
                row["speedup"] = round(speedup, 6)
                row["timing_iters"] = iters
                row["timing_raw_ms"] = {
                    "baseline": [round(x, 6) for x in raw["baseline_ms"]],
                    "cand": [round(x, 6) for x in raw["cand_ms"]],
                }
                if (
                    row["outputs_pass"]
                    and math.isfinite(speedup)
                    and cand_ms > 0
                    and not mutated
                ):
                    speedups.append(speedup)
                print(
                    f"[evaluate] case {cid:>2d} {geom['input_dtype']:>8s} "
                    f"B={geom['B']} C={geom['C']} {geom['H']}x{geom['W']}"
                    f"->{geom['out_h']}x{geom['out_w']} "
                    f"base={base_ms:8.4f}ms cand={cand_ms:8.4f}ms "
                    f"speedup={speedup:7.3f}x pass={row['outputs_pass']}"
                )
            except Exception as exc:  # noqa: BLE001 - timing failure
                row["error"] = f"timing failed: {type(exc).__name__}: {exc}"
                row["traceback"] = traceback.format_exc(limit=4)
                if not any(
                    f.get("case_id") == cid and f.get("suite") == "official"
                    for f in result["failed_cases"]
                ):
                    result["failed_cases"].append(
                        {"case_id": cid, "suite": "official", "error": row["error"]}
                    )
                print(f"[evaluate] case {cid:>2d}: TIMING FAILED {row['error']}")
        else:
            print(
                f"[evaluate] case {cid:>2d} {geom['input_dtype']}: "
                f"CANDIDATE FAILED: {check.get('error')}"
            )
        result["cases"].append(row)
        result["elapsed_s"] = round(time.time() - t_start, 3)

    # ---- Supplementary cases: correctness only ---------------------------
    for case in doc["supplementary"]:
        cid = case["case_id"]
        try:
            check = check_case(case, reference, "supplementary", cand_func)
        except Exception as exc:  # noqa: BLE001
            check = {
                "case_id": cid,
                "outputs_pass": False,
                "outputs": [],
                "error": f"evaluator error: {type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=4),
            }
        ok = bool(check.get("outputs_pass"))
        supp_row = {
            "case_id": cid,
            "suite": "supplementary",
            "note": case.get("note", ""),
            "purpose": case.get("purpose", ""),
            "seed": case.get("seed"),
            "passed": ok,
            "error": None if ok else (check.get("error") or "output mismatch"),
            "elapsed_s": check.get("elapsed_s"),
            "outputs": check.get("outputs", []),
        }
        if not ok:
            if check.get("traceback"):
                supp_row["traceback"] = check["traceback"]
        result["supplementary_cases"].append(supp_row)
        if ok:
            supplementary_passed += 1
            print(
                f"[evaluate] supplementary case {cid}: PASS "
                f"({check.get('elapsed_s', 0.0):.2f}s)"
            )
        else:
            fail_entry = _compact_fail(check, "supplementary", cid)
            result["failed_cases"].append(fail_entry)
            result["supplementary"]["failed_cases"].append(fail_entry)
            print(
                f"[evaluate] supplementary case {cid}: FAIL "
                f"{fail_entry['error']}"
            )
        result["elapsed_s"] = round(time.time() - t_start, 3)

    result["supplementary"]["passed"] = supplementary_passed
    result["official"] = {"passed": official_passed, "total": n_official}
    result["timed_cases"] = len(speedups)

    # Raw score (diagnostic): geomean over passing+timed official cases.
    if speedups:
        raw_score = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    else:
        raw_score = 0.0
    result["raw_score"] = float(raw_score) if math.isfinite(raw_score) else 0.0

    official_ok = official_passed == n_official
    supplementary_ok = supplementary_passed == n_supp
    timed_ok = len(speedups) == n_official
    result["full_passed"] = bool(official_ok and supplementary_ok and timed_ok)
    result["status"] = "passed" if result["full_passed"] else "failed"
    result["score"] = result["raw_score"] if result["full_passed"] else 0.0
    if result["full_passed"]:
        result["reason"] = (
            f"20 official cases + {n_supp} supplementary cases passed; score is the "
            "geometric mean of per-case speedups vs the golden-faithful PyTorch CUDA "
            "baseline (fp32 compute cast for fp16/bf16 input)"
        )
    else:
        result["reason"] = (
            f"FAILED: official {official_passed}/{n_official}, supplementary "
            f"{supplementary_passed}/{n_supp}, timed {len(speedups)}/{n_official}; "
            "raw_score over the timed+passing official cases is diagnostic only; "
            "full_passed requires all official + supplementary cases to pass and all "
            "20 official cases to be timed"
        )
    result["elapsed_s"] = round(time.time() - t_start, 3)
    _write_output(args.output, "result.json", result)
    _print_evaluate_summary(result)
    return 0 if result["full_passed"] else 1


def _print_evaluate_summary(result):
    print(
        "[evaluate] SUMMARY "
        f"status={result['status']} full_passed={result['full_passed']} "
        f"score={result['score']:.6f} raw_score={result.get('raw_score', 0.0):.6f} "
        f"official={result['official']['passed']}/{result['official']['total']} "
        f"supplementary={result['supplementary']['passed']}/{result['supplementary']['total']} "
        f"timed_cases={result.get('timed_cases', 0)} elapsed_s={result.get('elapsed_s')} "
        f"source_sha256={result['source_sha256'][:16]}"
    )


def _write_output(output_dir, filename, payload):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / filename).write_text(json.dumps(payload, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="ImageResizeNormalize CANNBench-faithful task evaluator"
    )
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True, help="path to candidate python file")
    parser.add_argument("--output", required=True, help="output directory")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device is required for ImageResizeNormalize task evaluation")
    if args.mode == "preflight":
        return run_preflight(args)
    return run_evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
