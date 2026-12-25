#!/usr/bin/env python3
"""Trusted task-mode evaluator for the CrossEntropyLoss optimization task.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>   # writes <dir>/preflight.json
  python eval.py evaluate  --source <candidate.py> --output <dir>   # writes <dir>/result.json

Semantics follow CANNBench official-tasks v2.1.1 `level2/cross_entropy_loss`:

  * Case definitions: 20 official cases are a verbatim copy of the imported
    v2.1.1 `cases.json` (lossless conversion of the frozen v2.1.1 `cases.yaml`).
  * Input generation mirrors `kernel_eval.data.data_generator.DataGenerator`
    for official cases (eval_seed = 0):
        seed = (eval_seed + int.from_bytes(sha256(
                  f"level2/cross_entropy_loss_{case_id}")[:8], "big") % 2**31) % 2**31
    float inputs: torch.rand(shape, dtype=torch.float64, generator=gen) * (hi-lo) + lo
                  then cast to the case dtype (float16/bfloat16/float32);
    int targets:  torch.randint(lo, hi + 1, shape, generator=gen, dtype=torch.int64)
                  (cast to int32 for supplementary int32-target cases).
    Supplementary cases use frozen explicit seeds and documented generator
    kinds (`uniform`, `softmax`, `ignore_heavy`, `all_ignored`, `special_rows`,
    `near_zero`); see cases.json and PROVENANCE.md.
  * Correctness mirrors CANNBench with golden_precision=fp64_cpu and
    checker=relative_error:
        golden_fp64  = reference.cross_entropy_loss on CPU fp64 inputs
                       (floating inputs/targets upcast to fp64; integer targets
                       keep their dtype, with int32 -> int64 inside reference);
        native_cpu   = the same reference on the original-dtype CPU inputs
                       (CANNBench's same-precision reference: no `<op>_bench`
                       hook exists, so `native` is golden executed in the case
                       dtype on CPU);
        candidate runs on cuda:0 with the original-dtype inputs and must return
        one contiguous tensor on cuda:0 with dtype == input dtype and shape
        () for mean/sum, or `(input.shape[0],) + input.shape[2:]` for
        reduction="none" (class dim 1 removed, for both hard and soft labels).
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
    NaN/Inf handling, display rules) is preserved.  In particular, case 17
    (fp32, reduction="none", C=511, logits in [-1000, 1000]) legitimately has
    one near-zero row whose fp32 log-sum-exp error gives MARE ~ 6.66e-3; it
    passes through the small/cancel/normal fallback against native_cpu, not
    through the strict stage-1 check.
  * Timing: full-call CUDA-event latency on cuda:0.
        baseline = correctness-preserving PyTorch CUDA reference:
            rank == 2 hard labels: F.cross_entropy(x, target, reduction,
                                                   ignore_index) directly;
            rank > 2 hard labels: class-last flatten
                x.permute(0, *range(2, ndim), 1).reshape(-1, C)
                target.reshape(-1)
                F.cross_entropy(...) on CUDA
            (soft-label fallback only for supplementary/correctness, never timed
             because all 20 official cases are hard-label).
        The direct PyTorch CUDA high-rank path is numerically wrong on this
        environment (case 9 gives 64.0 vs golden 75.98; case 13 gives NaN vs
        golden 11.11) and is therefore not used as baseline.  The flattened
        path matches the fp64 golden within dtype rounding for all 20 official
        cases and is documented as a deliberate deviation in PROVENANCE.md.
        Candidate: the loaded `cross_entropy_loss`.
        Warmup 10 calls of each; 7 trials of batched iterations, baseline and
        candidate interleaved per trial (order alternates); per-iteration ms =
        CUDA elapsed / iters; reported value = median over 7 trials.
        Input mutation during timing is detected and fails the case.
        Score = geometric mean of baseline_ms / candidate_ms over the 20
        official cases.

Exit code is 0 only when all 20 official outputs and all supplementary
outputs pass under the strict CANNBench relative_error checker.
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
OP_NAME = "CrossEntropyLoss"
OFFICIAL_CASE_PREFIX = "level2/cross_entropy_loss"

DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "int32": torch.int32,
    "int64": torch.int64,
}
FLOAT_DTYPE_NAMES = ("float16", "bfloat16", "float32")
INT_DTYPE_NAMES = ("int32", "int64")
VALID_REDUCTIONS = ("mean", "sum", "none")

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
# (max_x_numel, iters) applied in order.  v2: batches are long enough that
# CPU-side enqueue jitter and GPU clock ramping do not bias the median.  The v1
# table used 5-8 iterations for the largest cases, which made case 9 alternate
# between ~46us (candidate immediately after candidate) and ~65us (candidate
# immediately after the 670us baseline), biasing its median to ~65us; 30
# iterations gives a stable ~45us.  The baseline/candidate interleaving and
# 7-trial median are unchanged.
TIMING_ITERS_BY_NUMEL = [
    (1 << 20, 100),
    (1 << 22, 100),
    (1 << 24, 50),
    (1 << 26, 30),
    (1 << 62, 15),
]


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
    output, golden, native_output=None, dtype_name=None, threshold=None, name="loss"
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
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cases():
    doc = json.loads((HERE / "cases.json").read_text())
    if not isinstance(doc, dict) or "cases" not in doc or "supplementary" not in doc:
        raise RuntimeError("cases.json must contain cases and supplementary lists")
    return doc


def load_reference():
    spec = importlib.util.spec_from_file_location(
        "cross_entropy_loss_reference", str(HERE / "reference.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "cross_entropy_loss", None)):
        raise RuntimeError("reference.py must define cross_entropy_loss")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("cross_entropy_loss_candidate", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    func = getattr(module, "cross_entropy_loss", None)
    if not callable(func):
        raise RuntimeError("candidate must define callable cross_entropy_loss(...)")
    return func


def _prod(shape):
    p = 1
    for s in shape:
        p *= int(s)
    return p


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


def _gen_uniform_tensor(shape, dtype_str, lo, hi, gen):
    """CANNBench DataGenerator uniform path (float64 intermediate for floats)."""
    if dtype_str not in DTYPE_MAP:
        raise RuntimeError(f"unsupported frozen dtype {dtype_str!r}")
    dt = DTYPE_MAP[dtype_str]
    if dtype_str in FLOAT_DTYPE_NAMES:
        lo_f, hi_f = float(lo), float(hi)
        return (
            torch.rand(tuple(shape), dtype=torch.float64, generator=gen) * (hi_f - lo_f) + lo_f
        ).to(dt)
    if dtype_str in INT_DTYPE_NAMES:
        lo_i, hi_i = int(lo), int(hi)
        t = torch.randint(lo_i, hi_i + 1, tuple(shape), generator=gen, dtype=torch.int64)
        return t.to(dt) if dtype_str == "int32" else t
    raise RuntimeError(f"unsupported frozen dtype {dtype_str!r}")


def _gen_softmax_target(shape, dtype_str, lo, hi, gen):
    """Soft-label target: uniform fp64 logits -> softmax(dim=1) -> dtype."""
    if dtype_str not in FLOAT_DTYPE_NAMES:
        raise RuntimeError("softmax generator requires a floating target dtype")
    lo_f, hi_f = float(lo), float(hi)
    z = torch.rand(tuple(shape), dtype=torch.float64, generator=gen) * (hi_f - lo_f) + lo_f
    return torch.softmax(z, dim=1).to(DTYPE_MAP[dtype_str])


def _apply_special_rows_x(x, pattern):
    """Deterministic special-value rows for pattern 'mixed_v1' (see PROVENANCE.md)."""
    if pattern != "mixed_v1":
        raise RuntimeError(f"unknown special_rows pattern {pattern!r}")
    if x.ndim != 2 or x.shape[0] < 10 or x.shape[1] < 8:
        raise RuntimeError("special_rows mixed_v1 requires shape (R>=10, C>=8)")
    inf = float("inf")
    nan = float("nan")
    x[0, 0] = nan
    x[1, 2] = nan
    x[2, 0] = inf
    x[3, 0] = inf
    x[4, 0] = -inf
    x[5, 3] = -inf
    x[6, :] = -inf
    x[7, 1] = nan
    x[8, 1] = inf
    row9 = [1.0, -inf, 2.0, 3.0, 0.0, -inf, 1.0, 2.0]
    if x.shape[1] > 8:
        row9 = row9 + [0.5] * (x.shape[1] - 8)
    x[9, :] = torch.tensor(row9, dtype=x.dtype)
    return x


def _apply_special_rows_target(target, pattern, ignore_index):
    if pattern != "mixed_v1":
        raise RuntimeError(f"unknown special_rows pattern {pattern!r}")
    if target.ndim != 1 or target.shape[0] < 10:
        raise RuntimeError("special_rows mixed_v1 requires target shape (R>=10,)")
    col = target.dtype
    values = [0, 1, 2, 0, 2, 3, 0, int(ignore_index), int(ignore_index), 4]
    target[:10] = torch.tensor(values, dtype=torch.int64).to(col)
    return target


def _apply_near_zero(shape, dtype_str, index, params):
    """Near-zero C=2 loss generator: x[:,0]=high, x[:,1]=low; target=target_col."""
    high = float(params.get("high", 10.0))
    low = float(params.get("low", 0.0))
    target_col = int(params.get("target_col", 0))
    dt = DTYPE_MAP[dtype_str]
    if index == 0:
        if len(shape) != 2 or int(shape[1]) != 2:
            raise RuntimeError("near_zero x generator requires shape (R, 2)")
        t = torch.empty(tuple(shape), dtype=dt)
        t[:, 0] = high
        t[:, 1] = low
        return t
    if dtype_str not in INT_DTYPE_NAMES:
        raise RuntimeError("near_zero target generator requires an integer target dtype")
    return torch.full(tuple(shape), target_col, dtype=dt)


def generate_case_inputs(case, suite):
    """Generate the deterministic CPU input tensors for a case.

    Returns (list[x, target], attrs, seed).
    """
    seed = case_seed(case, suite)
    gen = torch.Generator()
    gen.manual_seed(seed)

    x_shape = tuple(int(s) for s in case["input_shape"][0])
    target_shape = tuple(int(s) for s in case["input_shape"][1])
    attrs = dict(case["attrs"])
    if "reduction" not in attrs or "ignore_index" not in attrs:
        raise RuntimeError(f"case {case['case_id']} attrs must define reduction and ignore_index")
    reduction = attrs["reduction"]
    ignore_index = int(attrs["ignore_index"])
    if reduction not in VALID_REDUCTIONS:
        raise RuntimeError(f"case {case['case_id']} has invalid reduction {reduction!r}")

    generators = list(case.get("generators") or ["uniform"] * len(case["input_shape"]))
    if len(generators) != len(case["input_shape"]):
        raise RuntimeError(f"case {case['case_id']} generators length mismatch")
    params = dict(case.get("generator_params") or {})

    tensors = []
    for i, (shape, dtype_str, value_range) in enumerate(
        zip(case["input_shape"], case["dtype"], case["value_range"])
    ):
        shape = tuple(int(s) for s in shape)
        kind = generators[i]
        lo, hi = value_range[0], value_range[1]
        if kind == "uniform":
            t = _gen_uniform_tensor(shape, dtype_str, lo, hi, gen)
        elif kind == "softmax":
            t = _gen_softmax_target(shape, dtype_str, lo, hi, gen)
        elif kind == "ignore_heavy":
            if dtype_str not in INT_DTYPE_NAMES:
                raise RuntimeError("ignore_heavy generator requires an integer target dtype")
            t = _gen_uniform_tensor(shape, dtype_str, lo, hi, gen)
            keep_rows = int(params.get("keep_rows", 5))
            ign = int(params.get("ignore_index", ignore_index))
            flat = t.view(-1)
            if keep_rows < 0 or keep_rows > flat.numel():
                raise RuntimeError(f"invalid keep_rows={keep_rows} for target numel {flat.numel()}")
            flat[keep_rows:] = ign
        elif kind == "all_ignored":
            if dtype_str not in INT_DTYPE_NAMES:
                raise RuntimeError("all_ignored generator requires an integer target dtype")
            ign = int(params.get("ignore_index", ignore_index))
            t = torch.full(shape, ign, dtype=DTYPE_MAP[dtype_str])
        elif kind == "near_zero":
            t = _apply_near_zero(shape, dtype_str, i, params)
        elif kind == "special_rows":
            if dtype_str in FLOAT_DTYPE_NAMES:
                if i != 0:
                    raise RuntimeError("special_rows x generator must be input 0")
                t = _gen_uniform_tensor(shape, dtype_str, lo, hi, gen)
                t = _apply_special_rows_x(t, params.get("pattern", "mixed_v1"))
            elif dtype_str in INT_DTYPE_NAMES:
                t = _gen_uniform_tensor(shape, dtype_str, lo, hi, gen)
                t = _apply_special_rows_target(
                    t, params.get("pattern", "mixed_v1"), ignore_index
                )
            else:
                raise RuntimeError(f"unsupported target dtype {dtype_str} for special_rows")
        else:
            raise RuntimeError(f"unknown generator kind {kind!r}")

        tensors.append(t)

    x, target = tensors[0], tensors[1]
    # Sanity-check the frozen shapes against the operator contract.
    if target.is_floating_point():
        if tuple(target.shape) != tuple(x.shape):
            raise RuntimeError(
                f"case {case['case_id']}: soft target shape {tuple(target.shape)} != "
                f"input shape {tuple(x.shape)}"
            )
    else:
        expected_target_shape = (x.shape[0],) + tuple(x.shape[2:])
        if tuple(target.shape) != expected_target_shape:
            raise RuntimeError(
                f"case {case['case_id']}: hard target shape {tuple(target.shape)} != "
                f"{expected_target_shape}"
            )
    return [x, target], attrs, seed


def expected_output_shape(case):
    """Contract output shape: () for mean/sum; (N,)+input.shape[2:] for none."""
    x_shape = tuple(int(s) for s in case["input_shape"][0])
    reduction = case["attrs"]["reduction"]
    if reduction in ("mean", "sum"):
        return ()
    if reduction == "none":
        return (x_shape[0],) + x_shape[2:]
    raise RuntimeError(f"unsupported reduction {reduction!r}")


def case_geometry(case):
    x_shape = tuple(int(s) for s in case["input_shape"][0])
    n, c = x_shape[0], x_shape[1]
    spatial = x_shape[2:]
    d = _prod(spatial)
    return {
        "N": int(n),
        "C": int(c),
        "spatial": spatial,
        "D": int(d),
        "rows": int(n * d),
        "numel": int(_prod(x_shape)),
        "x_shape": x_shape,
        "target_shape": tuple(int(s) for s in case["input_shape"][1]),
        "input_dtype": case["dtype"][0],
        "target_dtype": case["dtype"][1],
        "reduction": case["attrs"]["reduction"],
        "ignore_index": int(case["attrs"]["ignore_index"]),
        "expected_output_shape": expected_output_shape(case),
    }


# ---------------------------------------------------------------------------
# Candidate invocation + correctness
# ---------------------------------------------------------------------------
def call_candidate(func, inputs, attrs):
    return func(
        inputs[0],
        inputs[1],
        reduction=attrs["reduction"],
        ignore_index=int(attrs["ignore_index"]),
    )


def inputs_unchanged(a, b):
    """Bitwise-ish equality that treats matching NaNs as equal (for mutation guard)."""
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    if torch.equal(a, b):
        return True
    if a.is_floating_point():
        return bool(torch.all((a == b) | (torch.isnan(a) & torch.isnan(b))).item())
    return False


def validate_output_structure(cand_out, geom):
    """Return (tensor_or_None, error_or_None).

    Contract: one Tensor, dtype == input dtype, expected shape, contiguous,
    on cuda:0.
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
            f"输出 shape 不匹配: output={tuple(cand_out.shape)}, expected={expected_shape} "
            f"(reduction={geom['reduction']!r})"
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


def check_case(case, reference, suite, cand_func):
    """Run one case's correctness check against golden fp64 + native_cpu."""
    t0 = time.time()
    geom = case_geometry(case)
    cpu_inputs, attrs, seed = generate_case_inputs(case, suite)
    x_cpu, t_cpu = cpu_inputs
    reduction = attrs["reduction"]
    ignore_index = int(attrs["ignore_index"])

    # Golden fp64: floating inputs/targets upcast to fp64; integer targets keep
    # their dtype (reference converts int32 -> int64).
    x_golden = x_cpu.double()
    t_golden = t_cpu.double() if t_cpu.is_floating_point() else t_cpu
    golden_fp64 = reference.cross_entropy_loss(
        x_golden, t_golden, reduction=reduction, ignore_index=ignore_index
    )
    if tuple(golden_fp64.shape) != tuple(geom["expected_output_shape"]):
        raise RuntimeError(
            f"golden shape {tuple(golden_fp64.shape)} != expected "
            f"{geom['expected_output_shape']} (case {case['case_id']})"
        )

    # Same-precision reference: reference executed on the original-dtype CPU
    # inputs (CANNBench native_cpu semantics; no <op>_bench hook exists).
    native_cpu = reference.cross_entropy_loss(
        x_cpu, t_cpu, reduction=reduction, ignore_index=ignore_index
    )
    if tuple(native_cpu.shape) != tuple(geom["expected_output_shape"]):
        raise RuntimeError(
            f"native_cpu shape {tuple(native_cpu.shape)} != expected "
            f"{geom['expected_output_shape']} (case {case['case_id']})"
        )

    dev_inputs = [x_cpu.to(DEVICE), t_cpu.to(DEVICE)]
    pristine_dev_inputs = [t.clone() for t in dev_inputs]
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

    if not all(inputs_unchanged(a, b) for a, b in zip(dev_inputs, pristine_dev_inputs)):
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
        name="loss",
    )
    summary = {
        "name": "loss",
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
# Timing baseline (correctness-preserving PyTorch CUDA reference)
# ---------------------------------------------------------------------------
def baseline_cross_entropy(input, target, reduction="mean", ignore_index=-100):
    """Correctness-preserving PyTorch CUDA reference used as timing baseline.

    Hard labels:
      * rank == 2: F.cross_entropy(x, target, reduction, ignore_index) directly.
      * rank > 2: class-last flatten
          xf = x.permute(0, *range(2, ndim), 1).reshape(-1, C)
          tf = target.reshape(-1)
        then F.cross_entropy(xf, tf, ...).  This avoids the PyTorch 2.14.1 CUDA
        high-rank reduction bug (case 9 -> 64.0 vs golden 75.98; case 13 ->
        NaN vs golden 11.11); the direct high-rank path is never timed.
      * reduction="none": flattened result is reshaped to target.shape.
    Soft labels: not present among the 20 official cases (never timed); a
    correctness-preserving flat implementation is provided for completeness.
    """
    if target.is_floating_point():
        if input.dim() == 2:
            return F.cross_entropy(
                input, target, reduction=reduction, ignore_index=ignore_index
            )
        ndim = input.dim()
        xf = input.permute(0, *range(2, ndim), 1).reshape(-1, input.shape[1]).contiguous()
        tf = target.permute(0, *range(2, ndim), 1).reshape(-1, target.shape[1]).contiguous()
        out = F.cross_entropy(xf, tf, reduction=reduction, ignore_index=ignore_index)
        if reduction == "none":
            out = out.reshape((input.shape[0],) + tuple(input.shape[2:])).contiguous()
        return out

    t = target.to(torch.int64) if target.dtype != torch.int64 else target
    ndim = input.dim()
    if ndim == 2:
        return F.cross_entropy(input, t, reduction=reduction, ignore_index=ignore_index)
    xf = input.permute(0, *range(2, ndim), 1).reshape(-1, input.shape[1]).contiguous()
    tf = t.reshape(-1).contiguous()
    out = F.cross_entropy(xf, tf, reduction=reduction, ignore_index=ignore_index)
    if reduction == "none":
        out = out.reshape(t.shape).contiguous()
    return out


def timing_iters_for_numel(numel):
    for max_numel, iters in TIMING_ITERS_BY_NUMEL:
        if numel <= max_numel:
            return iters
    return TIMING_ITERS_BY_NUMEL[-1][1]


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
    return {
        "device": torch.cuda.get_device_name(DEVICE_INDEX),
        "device_index": DEVICE_INDEX,
        "compute_capability": ".".join(
            str(x) for x in torch.cuda.get_device_capability(DEVICE_INDEX)
        ),
        "torch": torch.__version__,
        "triton": getattr(__import__("triton"), "__version__", None),
    }


def checker_metadata():
    return {
        "golden_precision": GOLDEN_PRECISION,
        "native_precision": NATIVE_PRECISION,
        "golden_reference_device": "cpu_fp64",
        "native_reference_device": "cpu",
        "checker": CHECKER,
        "thresholds": {
            name: {k: float(v) for k, v in consts.items()}
            for name, consts in DTYPE_CHECKER.items()
        },
        "eval_seed": EVAL_SEED,
    }


def run_preflight(args):
    doc = load_cases()
    reference = load_reference()
    baseline = load_baseline()
    source_path = Path(args.source).resolve()
    result = {
        "mode": "preflight",
        "status": "failed",
        "passed": 0,
        "total": len(doc["cases"]),
        "official": {"passed": 0, "total": len(doc["cases"])},
        "supplementary": {"passed": 0, "total": len(doc["supplementary"])},
        "failed_cases": [],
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
            try:
                row = check_case(case, reference, suite, cand_func)
            except Exception as exc:  # noqa: BLE001 - harness-side failure on a case
                row = {
                    "case_id": case["case_id"],
                    "suite": suite,
                    "outputs_pass": False,
                    "error": f"evaluator error: {type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=4),
                    "outputs": [],
                }
            ok = bool(row.get("outputs_pass"))
            if ok:
                result[suite]["passed"] += 1
                if suite == "official":
                    result["passed"] += 1
                print(
                    f"[preflight] {suite:13s} case {str(case['case_id']):>6s}: PASS "
                    f"({row.get('elapsed_s', 0.0):.2f}s)"
                )
            else:
                fail_entry = {
                    "case_id": case["case_id"],
                    "suite": suite,
                    "error": row.get("error") or row.get("structure_error") or "output mismatch",
                }
                if row.get("structure_error"):
                    fail_entry["structure_error"] = row["structure_error"]
                failed_outputs = [o for o in row.get("outputs", []) if not o.get("passed")]
                if failed_outputs:
                    fail_entry["outputs"] = failed_outputs
                result["failed_cases"].append(fail_entry)
                print(
                    f"[preflight] {suite:13s} case {str(case['case_id']):>6s}: FAIL "
                    f"{fail_entry['error']}"
                )
            result["elapsed_s"] = round(time.time() - t0, 3)

    both_ok = (
        result["official"]["passed"] == result["official"]["total"]
        and result["supplementary"]["passed"] == result["supplementary"]["total"]
    )
    result["status"] = "passed" if both_ok else "failed"
    result["elapsed_s"] = round(time.time() - t0, 3)
    _write_output(args.output, "preflight.json", result)
    _print_preflight_summary(result)
    return 0 if both_ok else 1


def _print_preflight_summary(result):
    print(
        "[preflight] SUMMARY "
        f"status={result['status']} official={result['official']['passed']}/{result['official']['total']} "
        f"supplementary={result['supplementary']['passed']}/{result['supplementary']['total']} "
        f"failed_cases={len(result['failed_cases'])} source_sha256={result['source_sha256'][:16]}"
    )


def load_baseline():
    """Load the timed performance baseline adapter (quack-kernels 0.6.5).

    The correctness oracle stays `reference.py` (CANNBench v2.1.1 golden); this
    module is the timed denominator for `score` / `speedup` (see
    `references/performance-baseline.md` and `baseline.py`).  Imported lazily
    by `run_evaluate` only, so `preflight` (correctness only) does not depend
    on the baseline.
    """
    base_path = HERE / "baseline.py"
    if not base_path.is_file():
        raise RuntimeError(f"baseline.py missing at {base_path}")
    spec = importlib.util.spec_from_file_location("cross_entropy_loss_baseline", str(base_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import baseline from {base_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "cross_entropy_loss", None)):
        raise RuntimeError("baseline.py must define callable cross_entropy_loss(...)")
    if not callable(getattr(module, "provenance", None)):
        raise RuntimeError("baseline.py must define callable provenance()")
    return module


def _case_row_base(case, geom):
    return {
        "case_id": case["case_id"],
        "suite": "official",
        "input_shape": list(geom["x_shape"]),
        "target_shape": list(geom["target_shape"]),
        "input_dtype": geom["input_dtype"],
        "target_dtype": geom["target_dtype"],
        "reduction": geom["reduction"],
        "ignore_index": geom["ignore_index"],
        "N": geom["N"],
        "C": geom["C"],
        "spatial": list(geom["spatial"]),
        "rows": geom["rows"],
        "numel": geom["numel"],
        "expected_output_shape": list(geom["expected_output_shape"]),
        "golden_ms": None,
        "cand_ms": None,
        "speedup": None,
        "outputs_pass": False,
        "correctness": "failed",
    }


def run_evaluate(args):
    doc = load_cases()
    reference = load_reference()
    baseline = load_baseline()
    source_path = Path(args.source).resolve()
    result = {
        "mode": "evaluate",
        "status": "failed",
        "full_passed": False,
        "score": 0.0,
        "cases": [],
        "failed_cases": [],
        "supplementary": {
            "passed": 0,
            "total": len(doc["supplementary"]),
            "failed_cases": [],
        },
        "official": {"passed": 0, "total": len(doc["cases"])},
        "timed_cases": 0,
        "source_sha256": sha256_file(source_path),
        "device": torch.cuda.get_device_name(DEVICE_INDEX),
        "baseline_provenance": baseline.provenance(),
        "score_definition": (
            "geometric mean of baseline_ms / candidate_ms over the 20 official cases; "
            "baseline = pinned community SOTA quack-kernels 0.6.5 CrossEntropy full-call "
            "baseline via baseline.py; correctness oracle remains CANNBench v2.1.1 "
            "golden (reference.py)"
        ),
        **checker_metadata(),
        "timing": {
            "warmup": TIMING_WARMUP,
            "trials": TIMING_TRIALS,
            "iters_by_numel": TIMING_ITERS_BY_NUMEL,
            "metric": (
                "median full-call CUDA-event latency (ms); baseline and candidate "
                "interleaved per trial (order alternates)"
            ),
            "baseline": (
                "community SOTA quack-kernels 0.6.5 CrossEntropy forward via "
                "baseline.py (full quack call incl. layout flatten/padding adapter "
                "and quack's own mean/sum reduction)"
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
            fail_entry = {
                "case_id": cid,
                "suite": "official",
                "error": check.get("error") or check.get("structure_error") or "output mismatch",
            }
            if check.get("structure_error"):
                fail_entry["structure_error"] = check["structure_error"]
            failed_outputs = [o for o in check.get("outputs", []) if not o.get("passed")]
            if failed_outputs:
                fail_entry["outputs"] = failed_outputs
            if check.get("traceback"):
                fail_entry["traceback"] = check["traceback"]
            result["failed_cases"].append(fail_entry)
        else:
            official_passed += 1

        # ---- Timing (only when the candidate call itself succeeded) ------
        if check.get("candidate_call_ok"):
            try:
                cpu_inputs, attrs, _ = generate_case_inputs(case, "official")
                timing_inputs = [t.to(DEVICE) for t in cpu_inputs]
                baseline_inputs = [t.to(DEVICE) for t in cpu_inputs]
                base_fn = lambda: baseline.cross_entropy_loss(  # noqa: E731
                    timing_inputs[0],
                    timing_inputs[1],
                    reduction=attrs["reduction"],
                    ignore_index=int(attrs["ignore_index"]),
                )
                cand_fn = lambda: call_candidate(cand_func, timing_inputs, attrs)  # noqa: E731
                iters = timing_iters_for_numel(geom["numel"])
                with torch.no_grad():
                    base_ms, cand_ms, raw = bench_interleaved(base_fn, cand_fn, iters)
                mutated = any(
                    not inputs_unchanged(a, b)
                    for a, b in zip(timing_inputs, baseline_inputs)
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
                row["golden_ms"] = round(base_ms, 6)
                row["cand_ms"] = round(cand_ms, 6)
                speedup = base_ms / cand_ms if cand_ms > 0 else float("inf")
                row["speedup"] = round(speedup, 6)
                row["timing_iters"] = iters
                row["timing_raw_ms"] = {
                    "baseline": [round(x, 6) for x in raw["baseline_ms"]],
                    "cand": [round(x, 6) for x in raw["cand_ms"]],
                }
                if math.isfinite(speedup) and cand_ms > 0 and not mutated:
                    speedups.append(speedup)
                print(
                    f"[evaluate] case {cid:>2d} r{len(geom['x_shape'])} "
                    f"{geom['input_dtype']:>8s} {geom['reduction']:4s} "
                    f"rows={geom['rows']:>7d} C={geom['C']:>5d} "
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
                f"[evaluate] case {cid:>2d} {geom['input_dtype']} {geom['reduction']}: "
                f"CANDIDATE FAILED: {check.get('error')}"
            )
        result["cases"].append(row)
        result["elapsed_s"] = round(time.time() - t_start, 3)

    # ---- Supplementary cases: correctness only ---------------------------
    for case in doc["supplementary"]:
        try:
            check = check_case(case, reference, "supplementary", cand_func)
        except Exception as exc:  # noqa: BLE001
            check = {
                "case_id": case["case_id"],
                "outputs_pass": False,
                "outputs": [],
                "error": f"evaluator error: {type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=4),
            }
        ok = bool(check.get("outputs_pass"))
        if ok:
            supplementary_passed += 1
            print(
                f"[evaluate] supplementary case {case['case_id']}: PASS "
                f"({check.get('elapsed_s', 0.0):.2f}s)"
            )
        else:
            fail_entry = {
                "case_id": case["case_id"],
                "suite": "supplementary",
                "error": check.get("error") or check.get("structure_error") or "output mismatch",
            }
            if check.get("structure_error"):
                fail_entry["structure_error"] = check["structure_error"]
            failed_outputs = [o for o in check.get("outputs", []) if not o.get("passed")]
            if failed_outputs:
                fail_entry["outputs"] = failed_outputs
            if check.get("traceback"):
                fail_entry["traceback"] = check["traceback"]
            result["failed_cases"].append(fail_entry)
            result["supplementary"]["failed_cases"].append(fail_entry)
            print(
                f"[evaluate] supplementary case {case['case_id']}: FAIL "
                f"{fail_entry['error']}"
            )
        result["elapsed_s"] = round(time.time() - t_start, 3)

    result["supplementary"]["passed"] = supplementary_passed
    result["official"] = {"passed": official_passed, "total": len(doc["cases"])}

    # Score = geometric mean of baseline_ms / cand_ms over the timed official cases.
    if speedups:
        score = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    else:
        score = 0.0
    result["score"] = float(score) if math.isfinite(score) else 0.0
    result["timed_cases"] = len(speedups)

    official_ok = official_passed == len(doc["cases"])
    supplementary_ok = supplementary_passed == len(doc["supplementary"])
    result["full_passed"] = bool(official_ok and supplementary_ok)
    result["status"] = "passed" if result["full_passed"] else "failed"
    if result["full_passed"]:
        result["reason"] = (
            "20 official cases + 16 supplementary cases passed; score is the geometric "
            "mean of per-case speedups vs the pinned community SOTA quack-kernels "
            "0.6.5 CrossEntropy baseline (baseline.py); correctness oracle remains "
            "CANNBench v2.1.1 golden reference.py"
        )
    else:
        result["reason"] = (
            f"FAILED: official {official_passed}/{len(doc['cases'])}, supplementary "
            f"{supplementary_passed}/{len(doc['supplementary'])}; score over "
            f"{len(speedups)} timed official cases vs the community SOTA quack-kernels "
            f"0.6.5 CrossEntropy baseline (baseline.py); full_passed requires all 20 official + all "
            f"supplementary outputs to pass the strict CANNBench relative_error checker"
        )
    result["elapsed_s"] = round(time.time() - t_start, 3)
    _write_output(args.output, "result.json", result)
    _print_evaluate_summary(result)
    return 0 if result["full_passed"] else 1


def _print_evaluate_summary(result):
    print(
        "[evaluate] SUMMARY "
        f"status={result['status']} full_passed={result['full_passed']} "
        f"score={result['score']:.6f} official={result['official']['passed']}/{result['official']['total']} "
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
        description="CrossEntropyLoss CANNBench-faithful task evaluator"
    )
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True, help="path to candidate python file")
    parser.add_argument("--output", required=True, help="output directory")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device is required for CrossEntropyLoss task evaluation")
    if args.mode == "preflight":
        return run_preflight(args)
    return run_evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
