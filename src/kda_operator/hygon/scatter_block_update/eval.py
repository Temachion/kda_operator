#!/usr/bin/env python3
"""Trusted task-mode evaluator for the ScatterBlockUpdate optimization task (Hygon BW1000).

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>   # -> <dir>/preflight.json
  python eval.py evaluate  --source <candidate.py> --output <dir>   # -> <dir>/result.json

Semantics follow CANNBench official-tasks v2.1.1 `level3/scatter_block_update`:

  * Input generation mirrors `kernel_eval.data.data_generator.DataGenerator`
    for the frozen official cases and the v2.1.1 golden `get_input` hook:
      seed = (eval_seed + int.from_bytes(sha256(f"level3/scatter_block_update_{case_id}")[:8], "big") % 2**31) % 2**31
      generate [input, indices, update] in order with one shared torch.Generator
      (float: fp64 uniform in [lo,hi] then cast; int: randint(lo, hi+1)),
      then replace indices with the structured int32 mapping (k // bs, k % bs).
    The random indices tensor is still generated first, so the RNG stream matches
    CANNBench exactly for the `update` values.
  * Correctness mirrors CANNBench with golden_precision=fp64_cpu and
    checker=relative_error.  The v2.1.1 golden is a pure copy, so the same-dtype
    CPU golden is bit-identical to the fp64_cpu golden truncated to the case
    dtype (deviation D6); it is used as both golden and native reference.
    The candidate must return the updated `input` in place (same data_ptr and
    untyped_storage().data_ptr()), with input shape/dtype/device, and must not
    mutate `indices`/`update`.  Float outputs use the CANNBench MERE/MARE
    thresholds (fp16 2^-10, bf16 2^-7, fp32 2^-13, MARE < 10x threshold) with
    small-value / cancellation / normal-region fallbacks; int8 is exact.  A
    bit-exact fast path passes immediately (MERE=MARE=0).
  * Timing is full-call HIP-event latency on cuda:0.  The formal baseline is the
    contract-equivalent in-place PyTorch advanced-indexing assignment
    `inp[idx[:,0], idx[:,1]] = upd`; the full v2.1.1 golden clone implementation
    is measured per case as auxiliary `golden_clone_ms`.  Warmup 10, 7
    interleaved trials, batched iters from moved bytes, median reported.
    Score = geometric mean of baseline_ms / cand_ms over the 20 official cases.
    Post-timing checks verify cand/base timing buffers equal golden and that
    indices/update were not mutated.

Exit code is 0 only when the run is fully correct (all 20 official cases and all
supplementary cases pass) and, for evaluate, all 20 official cases are timed with
no failed cases.
"""

import sys

sys.dont_write_bytecode = True  # keep the task directory free of __pycache__

import argparse
import hashlib
import importlib.util
import json
import math
import os
import statistics
import time
import traceback
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DEVICE = "cuda:0"
DEVICE_INDEX = 0
EVAL_SEED = 0
GOLDEN_PRECISION = "same_dtype_cpu"
GOLDEN_PRECISION_NOTE = (
    "v2.1.1 golden is a pure copy; same-dtype CPU golden is bit-identical to the "
    "fp64_cpu golden truncated to the case dtype (deviation D6)"
)
CHECKER = "relative_error"
OFFICIAL_CASE_PREFIX = "level3/scatter_block_update"

DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "int8": torch.int8,
    "int32": torch.int32,
    "int64": torch.int64,
}
DTYPE_ITEMSIZE = {
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "int8": 1,
    "int32": 4,
    "int64": 8,
}

# CANNBench precision thresholds (kernel_eval/utils/thresholds.py).
PRECISION_THRESHOLDS = {
    "float16": 2.0 ** -10,
    "bfloat16": 2.0 ** -7,
    "float32": 2.0 ** -13,
    "int8": 0.0,
}
SMALL_VALUE_THRESHOLDS = {
    "float16": 2.0 ** -11,
    "bfloat16": 2.0 ** -8,
    "float32": 2.0 ** -14,
}
SMALL_VALUE_ERRORS = {
    "float16": 2.0 ** -16,
    "bfloat16": 2.0 ** -16,
    "float32": 2.0 ** -30,
}
CANCEL_BOUNDARY_THRESHOLDS = {
    "float16": 2.0 ** -5,
    "bfloat16": 2.0 ** -3,
    "float32": 2.0 ** -8,
}
CANCEL_ZERO_THRESHOLDS = {
    "float16": 2.0 ** -5,
    "bfloat16": 2.0 ** -3,
    "float32": 2.0 ** -8,
}

_MARE_THRESHOLD_MULTIPLIER = 10
_RELATIVE_ERROR_EPSILON = 1e-7
# Normal-region three-way MARE/MERE ratio limits (compare.py).
_NORMAL_MARE_RATIO_LIMIT = 5.0
_NORMAL_MERE_RATIO_LIMIT = 1.5
_NORMAL_RATIO_REL_TOL = 1e-12
_MASKED_CHUNK = 1 << 22

# Fixed timing settings (SPEC section 4, documented in PROVENANCE.md).
TIMING_WARMUP = 10
TIMING_TRIALS = 7
TIMING_NBYTES_BUDGET = 6e10
TIMING_ITERS_MIN = 20
TIMING_ITERS_MAX = 1500
TIMING_METRIC = (
    "median full-call HIP-event latency (ms); baseline (in-place PyTorch) and "
    "candidate interleaved per trial with alternating order; auxiliary "
    "golden_clone (v2.1.1 clone implementation) also timed per trial"
)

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


def _normal_inf_reference_failure(
    candidate_error, golden, native_output, mask, ratio_floor, target_dtype
):
    """Per-block check for normal-region positions where the native reference is +/-Inf.

    CANNBench's ratio rule compares candidate error against the error of the
    saturated native reference.  That is only meaningful when ``golden`` is
    actually near the dtype saturation boundary (one-sided Inf saturation):
    when the native reference is non-finite while the golden value is far
    below ``max_finite / 2``, the reference itself is broken (e.g. a
    low-precision reduction overflow such as official case 10 fp16 mean), and
    the ratio rule would accept an arbitrarily wrong finite candidate.  In that
    case the candidate must satisfy the direct golden thresholds instead, so
    this returns a failure marker.
    """
    errors = candidate_error.reshape(-1)
    selected = mask.reshape(-1)
    maximum = float(torch.finfo(target_dtype).max)
    denominator_floor = max(ratio_floor, torch.finfo(torch.float64).tiny)

    def gather(tensor, indices):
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
        below_saturation = golden_block.abs() < (0.5 * maximum)
        if below_saturation.any().item():
            position = int(torch.nonzero(below_saturation, as_tuple=False)[0, 0])
            return {
                "index": int(indices[position]),
                "ratio": None,
                "reason": "native_reference_nonfinite_below_saturation",
            }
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


def _compare_single_float(output, golden, dtype_str, native_output=None, name="input",
                          require_contiguous=True):
    """Faithful port of CANNBench ``_compare_single_tensor`` for float outputs.

    Args:
        output: candidate tensor (case dtype, any device); contiguity is checked
            before any device->host copy, like CANNBench.
        golden: golden reference, float64 on CPU (untruncated fp64 oracle).
        dtype_str: case output dtype string ('float16'|'bfloat16'|'float32').
        native_output: same-precision reference on CPU (or None).
        name: output name for messages.

    Returns dict with ``passed``, ``mere``/``mare`` (CANNBench display values),
    overall/normal/small/cancel diagnostics and ``error_msg``.
    """
    threshold = PRECISION_THRESHOLDS[dtype_str]
    small_value_threshold = SMALL_VALUE_THRESHOLDS[dtype_str]
    small_value_error = SMALL_VALUE_ERRORS[dtype_str]
    cancel_boundary = CANCEL_BOUNDARY_THRESHOLDS[dtype_str]
    cancel_zero_threshold = CANCEL_ZERO_THRESHOLDS[dtype_str]

    res = {
        "name": name,
        "passed": False,
        "dtype": dtype_str,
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
    if require_contiguous and not output.is_contiguous():
        return fail(
            f"输出内存布局非连续 (non-contiguous): shape={tuple(output.shape)}, "
            f"stride={tuple(output.stride())}, 算子须返回 contiguous 张量, "
            f"不能用 view / transpose / expand 等元数据操作包装输入返回"
        )

    if golden.is_cuda:
        golden = golden.cpu()

    target_dtype = getattr(torch, dtype_str)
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
        )
        return res

    # Stage 2: fallback per-value-region criteria against native reference.
    mismatch_mask = relative_error > mare_threshold
    mismatch_mask[~valid_mask] = False
    mismatch_count = int(mismatch_mask.sum())
    del mismatch_mask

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
    default_threshold = PRECISION_THRESHOLDS[dtype_str]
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
                normal_error_msg = (
                    "正常值域三方比对失败: "
                    f"MARE_ratio={normal_mare_ratio:.6g} "
                    f"(limit={_NORMAL_MARE_RATIO_LIMIT}), "
                    f"MERE_ratio={normal_mere_ratio:.6g} "
                    f"(limit={_NORMAL_MERE_RATIO_LIMIT})"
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
                relative_error, golden, native_output, native_inf_mask,
                ratio_floor, target_dtype,
            )
            normal_passed = point_failure is None
            if point_failure is not None:
                normal_inf_failure_site = point_failure
                if point_failure.get("ratio") is None:
                    normal_error_msg = (
                        "正常值域同精度参考在远低于饱和边界的有限 golden 位置为 Inf: "
                        f"index={point_failure['index']}, "
                        f"reason={point_failure.get('reason')}; 候选须直接满足 "
                        "MERE < threshold 且 MARE < 10*threshold"
                    )
                else:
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
        failure_type=failure_type,
        error_msg=normal_error_msg,
    )
    return res


# ---------------------------------------------------------------------------
# Bitwise / exact helpers and compare wrapper
# ---------------------------------------------------------------------------
def _contig_cpu(tensor):
    return tensor if tensor.is_contiguous() else tensor.contiguous()


def _bitwise_equal_cpu(a, b):
    """Raw-byte equality of two CPU tensors (logical row-major element order)."""
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        return False
    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return False
    ac = _contig_cpu(a).reshape(-1)
    bc = _contig_cpu(b).reshape(-1)
    if ac.numel() == 0:
        return True
    return bool(torch.equal(ac.view(torch.uint8), bc.view(torch.uint8)))


def _bitwise_mismatch_count_cpu(a, b):
    """Number of elements whose raw bytes differ between two CPU tensors."""
    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return int(max(a.numel(), b.numel()))
    if a.numel() == 0:
        return 0
    ac = _contig_cpu(a).reshape(-1)
    bc = _contig_cpu(b).reshape(-1)
    ab = ac.view(torch.uint8)
    bb = bc.view(torch.uint8)
    if torch.equal(ab, bb):
        return 0
    itemsize = a.element_size()
    return int((ab != bb).reshape(-1, itemsize).any(dim=1).sum())


def _device_bitwise_equal(a, b):
    """Raw-byte equality of two same-device tensors (logical element order)."""
    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return False
    ac = a if a.is_contiguous() else a.contiguous()
    bc = b if b.is_contiguous() else b.contiguous()
    if ac.numel() == 0:
        return True
    return bool(torch.equal(ac.reshape(-1).view(torch.uint8),
                            bc.reshape(-1).view(torch.uint8)))


def compare_tensor(output, golden, dtype_str, native_output=None, name="input",
                   require_contiguous=True):
    """Compare a candidate output tensor with the golden reference.

    Faithful CANNBench semantics:
      * integer dtypes (int8): exact equality required (threshold 0);
      * float dtypes: CANNBench MERE/MARE thresholds with the small-value,
        cancellation and normal-region fallbacks (`_compare_single_float`).
    A fast exact/bitwise-equality shortcut passes with MERE=MARE=0 (valid for a
    pure copy kernel).  Bitwise equality and mismatch counts are recorded as
    diagnostics regardless of the gate used.
    """
    threshold = PRECISION_THRESHOLDS.get(dtype_str, 0.0)
    res = {
        "name": name,
        "passed": False,
        "dtype": dtype_str,
        "threshold": float(threshold),
        "mere": 0.0,
        "mare": 0.0,
        "exact_equal": False,
        "bitwise_equal": False,
        "bitwise_mismatch_count": 0,
        "mismatch_count": 0,
        "fast_path": None,
        "error_msg": None,
    }

    def fail(msg):
        res["error_msg"] = msg
        return res

    if not isinstance(output, torch.Tensor):
        return fail(f"output is {type(output).__name__}, expected torch.Tensor")
    if tuple(output.shape) != tuple(golden.shape):
        return fail(f"形状不匹配: output={tuple(output.shape)}, golden={tuple(golden.shape)}")
    if output.dtype != golden.dtype:
        return fail(f"dtype 不匹配: output={output.dtype}, golden={golden.dtype}")
    if require_contiguous and not output.is_contiguous():
        return fail(
            f"输出内存布局非连续 (non-contiguous): shape={tuple(output.shape)}, "
            f"stride={tuple(output.stride())}, 算子须返回 contiguous 张量, "
            f"不能用 view / transpose / expand 等元数据操作包装输入返回"
        )

    if golden.is_cuda:
        golden = golden.cpu()
    output_cpu = output.to(device="cpu")

    exact = bool(torch.equal(output_cpu, golden))
    bitwise = _bitwise_equal_cpu(output_cpu, golden)
    if bitwise:
        res.update(
            passed=True, exact_equal=exact, bitwise_equal=True,
            bitwise_mismatch_count=0, mismatch_count=0,
            mere=0.0, mare=0.0, fast_path="bitwise_equal",
        )
        return res
    if exact:
        res.update(
            passed=True, exact_equal=True, bitwise_equal=False,
            bitwise_mismatch_count=_bitwise_mismatch_count_cpu(output_cpu, golden),
            mismatch_count=0, mere=0.0, mare=0.0, fast_path="exact_value_equal",
        )
        return res

    bit_mismatch = _bitwise_mismatch_count_cpu(output_cpu, golden)
    if not output_cpu.is_floating_point():
        res.update(
            passed=False, exact_equal=False, bitwise_equal=False,
            bitwise_mismatch_count=bit_mismatch, mismatch_count=bit_mismatch,
            error_msg=(
                f"整数类型精确比较失败: {bit_mismatch}/{output_cpu.numel()} "
                f"个元素字节不匹配"
            ),
        )
        return res

    # Float path: faithful CANNBench MERE/MARE + region fallbacks.
    fallback = _compare_single_float(
        output_cpu, golden, dtype_str,
        native_output=native_output, name=name, require_contiguous=False,
    )
    res.update(
        passed=bool(fallback["passed"]),
        mere=float(fallback["mere"]),
        mare=float(fallback["mare"]),
        error_msg=fallback.get("error_msg"),
        exact_equal=False,
        bitwise_equal=False,
        bitwise_mismatch_count=bit_mismatch,
        mismatch_count=int(fallback.get("mismatch_count", 0)),
        fast_path="cannbench_fallback",
    )
    for key in (
        "overall_mere", "overall_mare", "normal_mere", "normal_mare",
        "normal_mare_ratio", "normal_mere_ratio", "small_value_passed",
        "cancel_passed", "normal_passed", "total_count", "max_diff", "mean_diff",
    ):
        if key in fallback:
            res[key] = fallback[key]
    return res


# ---------------------------------------------------------------------------
# Case loading, input generation, reference/candidate loading
# ---------------------------------------------------------------------------
def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cases():
    return json.loads((HERE / "cases.json").read_text())


def load_reference():
    spec = importlib.util.spec_from_file_location("sbu_reference", str(HERE / "reference.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "scatter_block_update", None)):
        raise RuntimeError("reference.py must define scatter_block_update")
    if not callable(getattr(module, "baseline_scatter", None)):
        raise RuntimeError("reference.py must define baseline_scatter")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("sbu_candidate", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    func = getattr(module, "scatter_block_update", None)
    if not callable(func):
        raise RuntimeError("candidate must define callable scatter_block_update(input, indices, update)")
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


def _gen_float(shape, dtype_str, value_range, generator):
    """DataGenerator._gen_float uniform path (float64 intermediate, clamp, cast)."""
    dtype = DTYPE_MAP[dtype_str]
    finfo = torch.finfo(dtype)
    lo = max(float(value_range[0]), float(finfo.min))
    hi = min(float(value_range[1]), float(finfo.max))
    rand = torch.rand(tuple(shape), dtype=torch.float64, generator=generator)
    tensor = rand * (hi - lo) + lo
    tensor = torch.clamp(tensor, finfo.min, finfo.max)
    return tensor.to(dtype)


def _gen_int(shape, dtype_str, value_range, generator):
    """DataGenerator integer path (inclusive upper bound; full shortcut when lo==hi)."""
    dtype = DTYPE_MAP[dtype_str]
    lo, hi = int(value_range[0]), int(value_range[1])
    if lo == hi:
        return torch.full(tuple(shape), lo, dtype=dtype)
    return torch.randint(lo, hi + 1, tuple(shape), generator=generator, dtype=dtype)


def _make_noncontig(tensor, pad, dim=1):
    """Mirror v2.1.1 golden `make_noncontig` (pad after `dim`, return strided view)."""
    shape = list(tensor.shape)
    shape[dim] += pad
    padded = torch.zeros(shape, dtype=tensor.dtype, device=tensor.device)
    slices = [slice(None)] * tensor.dim()
    slices[dim] = slice(0, tensor.shape[dim])
    padded[tuple(slices)] = tensor
    return padded[tuple(slices)]


def _inject_special(inp, upd):
    """Inject deterministic special float values (inf/-inf/nan/-0.0/tiny/max)."""
    if not inp.is_floating_point():
        return
    maxf = float(torch.finfo(inp.dtype).max)
    tiny = float(torch.finfo(inp.dtype).tiny)
    in_vals = [float("inf"), float("-inf"), float("nan"), -0.0, 0.0, tiny, -tiny, maxf]
    up_vals = [float("nan"), float("inf"), float("-inf"), -0.0, 0.0, -tiny, tiny, -maxf]
    fi = inp.reshape(-1)
    for i, v in enumerate(in_vals[: min(len(in_vals), fi.numel())]):
        fi[i] = v
    fu = upd.reshape(-1)
    for i, v in enumerate(up_vals[: min(len(up_vals), fu.numel())]):
        fu[i] = v


def generate_case_inputs(case, suite):
    """Generate (input, indices, update) CPU tensors for one case.

    Official cases mirror CANNBench `DataGenerator.generate_input_tensors_from_case`
    plus the v2.1.1 golden `get_input` structured-index override.  Supplementary
    cases use their frozen seed and the `index_mode` / `layout` / `pad` / `special`
    hooks documented in PROVENANCE.md.
    """
    seed = case_seed(case, suite)
    gen = torch.Generator()
    gen.manual_seed(seed)
    shapes = case["input_shape"]
    dtypes = case["dtype"]
    ranges = case["value_range"]
    tensors = []
    for shape, dtype_str, value_range in zip(shapes, dtypes, ranges):
        dtype = DTYPE_MAP[dtype_str]
        if dtype.is_floating_point:
            tensors.append(_gen_float(shape, dtype_str, value_range, gen))
        else:
            tensors.append(_gen_int(shape, dtype_str, value_range, gen))
    inp, idx, upd = tensors
    bn, bs, D = (int(x) for x in inp.shape)
    T = int(idx.shape[0])

    if suite == "supplementary" and case.get("special"):
        _inject_special(inp, upd)

    index_mode = "structured" if suite == "official" else case.get("index_mode", "structured")
    idx_decl_dtype = DTYPE_MAP[dtypes[1]]
    if index_mode in ("structured", "int64_structured"):
        flat = torch.arange(T, dtype=torch.int32)
        col1 = flat // bs
        col2 = flat % bs
        idx = torch.stack([col1, col2], dim=1)
        if index_mode == "int64_structured":
            idx = idx.to(torch.int64)
    elif index_mode == "random_distinct":
        if T > bn * bs:
            raise RuntimeError(
                f"case {case['case_id']}: T={T} exceeds distinct destinations bn*bs={bn * bs}"
            )
        perm = torch.randperm(bn * bs, generator=gen)[:T]
        rows = perm // bs
        cols = perm % bs
        idx = torch.stack([rows, cols], dim=1).to(idx_decl_dtype)
    elif index_mode == "negative":
        if T > bn * bs:
            raise RuntimeError(
                f"case {case['case_id']}: T={T} exceeds distinct destinations bn*bs={bn * bs}"
            )
        perm = torch.randperm(bn * bs, generator=gen)[:T]
        rows = perm // bs
        cols = perm % bs
        neg_r = torch.rand((T,), generator=gen) < 0.5
        neg_c = torch.rand((T,), generator=gen) < 0.5
        rows = torch.where(neg_r, rows - bn, rows)
        cols = torch.where(neg_c, cols - bs, cols)
        idx = torch.stack([rows, cols], dim=1).to(idx_decl_dtype)
    else:
        raise RuntimeError(f"case {case['case_id']}: unknown index_mode {index_mode!r}")

    layout = "contiguous" if suite == "official" else case.get("layout", "contiguous")
    pad = int(case.get("pad", 37))
    if layout in ("noncontiguous_input", "noncontiguous_all"):
        inp = _make_noncontig(inp, pad, dim=1)
    if layout in ("noncontiguous_indices", "noncontiguous_all"):
        if T < 2:
            raise RuntimeError("noncontiguous_indices layout requires T >= 2")
        storage = torch.empty((2, T), dtype=idx.dtype)
        storage[0] = idx[:, 0]
        storage[1] = idx[:, 1]
        idx = storage.t()
    if layout in ("noncontiguous_update", "noncontiguous_all"):
        if T < 2 or D < 2:
            raise RuntimeError("noncontiguous_update layout requires T >= 2 and D >= 2")
        storage = torch.empty((D, T), dtype=upd.dtype)
        storage.copy_(upd.t())
        upd = storage.t()
    elif layout not in ("contiguous", "noncontiguous_input", "noncontiguous_indices"):
        raise RuntimeError(f"case {case['case_id']}: unknown layout {layout!r}")
    return inp, idx, upd


def _to_device_preserve(tensor):
    """Move a CPU tensor to DEVICE preserving its shape/stride/layout."""
    if tensor.is_contiguous():
        return tensor.to(DEVICE)
    out = torch.empty_strided(
        tuple(tensor.shape), tuple(tensor.stride()),
        dtype=tensor.dtype, device=DEVICE,
    )
    out.copy_(tensor)
    return out


def _actual_index_dtype(case, suite):
    if suite == "official":
        return "int32"  # get_input always replaces indices with int32
    mode = case.get("index_mode", "structured")
    if mode == "structured":
        return "int32"
    if mode == "int64_structured":
        return "int64"
    return case["dtype"][1]


def _case_geometry(case, suite):
    bn, bs, D = (int(x) for x in case["input_shape"][0])
    T = int(case["input_shape"][1][0])
    dtype = case["dtype"][0]
    idx_actual = _actual_index_dtype(case, suite)
    itemsize = DTYPE_ITEMSIZE[dtype]
    index_itemsize = DTYPE_ITEMSIZE[idx_actual]
    nbytes = T * D * itemsize * 2 + T * 2 * index_itemsize + T * 8
    iters = int(TIMING_NBYTES_BUDGET // max(nbytes, 1))
    iters = max(TIMING_ITERS_MIN, min(TIMING_ITERS_MAX, iters))
    elems = bn * bs * D
    return {
        "bn": bn,
        "bs": bs,
        "D": D,
        "T": T,
        "dtype": dtype,
        "indices_dtype": idx_actual,
        "indices_dtype_declared": case["dtype"][1],
        "update_dtype": case["dtype"][2],
        "input_shape": [bn, bs, D],
        "indices_shape": [T, 2],
        "update_shape": [T, D],
        "elems": int(elems),
        "nbytes": int(nbytes),
        "timing_iters": int(iters),
        "layout": "contiguous" if suite == "official" else case.get("layout", "contiguous"),
    }


# ---------------------------------------------------------------------------
# Candidate invocation + correctness
# ---------------------------------------------------------------------------
def _validate_structure(ret, inp, require_contiguous):
    if not isinstance(ret, torch.Tensor):
        return f"candidate returned {type(ret).__name__}, expected a torch.Tensor"
    if tuple(ret.shape) != tuple(inp.shape):
        return f"输出 shape 不匹配: {tuple(ret.shape)} != {tuple(inp.shape)}"
    if ret.dtype != inp.dtype:
        return (
            f"输出 dtype 不匹配: 期望 {str(inp.dtype).replace('torch.', '')}, "
            f"实际 {str(ret.dtype).replace('torch.', '')}"
        )
    if ret.device != torch.device(DEVICE):
        return f"输出 device 不匹配: {ret.device} != {DEVICE}"
    if require_contiguous and not ret.is_contiguous():
        return (
            f"输出内存布局非连续 (non-contiguous): shape={tuple(ret.shape)}, "
            f"stride={tuple(ret.stride())}, 算子须返回 contiguous 张量"
        )
    return None


def check_case(case, reference, suite, cand_func, cpu_inputs=None, golden_cpu=None):
    """Run one case's correctness + in-place/integrity gate."""
    t0 = time.time()
    geom = _case_geometry(case, suite)
    out = {
        "case_id": case["case_id"],
        "suite": suite,
        "geometry": geom,
        "seed": case_seed(case, suite),
        "outputs_pass": False,
        "candidate_call_ok": False,
        "structure_ok": False,
        "inplace_ok": False,
        "integrity_ok": False,
        "out_is_input": False,
        "input_mutated": False,
        "indices_unchanged": False,
        "update_unchanged": False,
        "value_pass": False,
        "outputs": [],
        "compare": None,
        "structure_error": None,
        "integrity_error": None,
        "error": None,
        "elapsed_s": 0.0,
    }

    try:
        if cpu_inputs is None:
            cpu_inputs = generate_case_inputs(case, suite)
        cpu_inp, cpu_idx, cpu_upd = cpu_inputs
        if golden_cpu is None:
            golden_cpu = reference.scatter_block_update(
                cpu_inp, cpu_idx, cpu_upd
            ).detach().cpu()
    except Exception as exc:  # noqa: BLE001 - harness/reference failure
        out["error"] = f"reference/input generation failed: {type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc(limit=6)
        out["elapsed_s"] = time.time() - t0
        return out

    dev_inp = _to_device_preserve(cpu_inp)
    dev_idx = _to_device_preserve(cpu_idx)
    dev_upd = _to_device_preserve(cpu_upd)
    idx_ref = dev_idx.clone()
    upd_ref = dev_upd.clone()
    inp_ptr = dev_inp.data_ptr()
    inp_storage = dev_inp.untyped_storage().data_ptr()

    ret = None
    try:
        with torch.no_grad():
            ret = cand_func(dev_inp, dev_idx, dev_upd)
        torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001 - candidate failure
        out["error"] = f"candidate 执行失败: {type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc(limit=6)
        out["elapsed_s"] = time.time() - t0
        return out

    out_is_input = (
        isinstance(ret, torch.Tensor)
        and ret.data_ptr() == inp_ptr
        and ret.untyped_storage().data_ptr() == inp_storage
    )
    out["out_is_input"] = bool(out_is_input)
    structure_error = _validate_structure(
        ret, dev_inp, require_contiguous=bool(dev_inp.is_contiguous())
    )
    out["structure_error"] = structure_error
    out["structure_ok"] = structure_error is None
    out["inplace_ok"] = bool(out_is_input and structure_error is None)

    idx_unchanged = _device_bitwise_equal(dev_idx, idx_ref)
    upd_unchanged = _device_bitwise_equal(dev_upd, upd_ref)
    out["indices_unchanged"] = bool(idx_unchanged)
    out["update_unchanged"] = bool(upd_unchanged)
    if not idx_unchanged:
        out["integrity_error"] = "candidate mutated the indices tensor"
    elif not upd_unchanged:
        out["integrity_error"] = "candidate mutated the update tensor"
    integrity_ok = bool(idx_unchanged and upd_unchanged)
    out["integrity_ok"] = integrity_ok

    out_cpu = None
    if isinstance(ret, torch.Tensor):
        try:
            out_cpu = ret.detach().to("cpu")
        except Exception as exc:  # noqa: BLE001
            out["error"] = f"candidate output host copy failed: {type(exc).__name__}: {exc}"
    if out_is_input and structure_error is None and out_cpu is not None:
        out["input_mutated"] = not _bitwise_equal_cpu(out_cpu, cpu_inp)
    else:
        try:
            inp_after = dev_inp.detach().to("cpu")
            out["input_mutated"] = not _bitwise_equal_cpu(inp_after, cpu_inp)
            del inp_after
        except Exception:  # noqa: BLE001 - diagnostic only
            pass

    value_pass = False
    compare_summary = None
    if out_cpu is not None and structure_error is None:
        try:
            r = compare_tensor(
                out_cpu, golden_cpu, dtype_str=geom["dtype"],
                native_output=golden_cpu, name="input",
                require_contiguous=False,
            )
            compare_summary = {
                "name": "input",
                "passed": bool(r["passed"]),
                "mere": r["mere"],
                "mare": r["mare"],
                "exact_equal": bool(r["exact_equal"]),
                "bitwise_equal": bool(r["bitwise_equal"]),
                "bitwise_mismatch_count": int(r["bitwise_mismatch_count"]),
                "mismatch_count": int(r["mismatch_count"]),
                "fast_path": r.get("fast_path"),
            }
            if not r["passed"]:
                compare_summary["error"] = r.get("error_msg")
                for key in (
                    "overall_mere", "overall_mare", "normal_mare_ratio",
                    "normal_mere_ratio", "small_value_passed",
                    "cancel_passed", "normal_passed",
                ):
                    if key in r:
                        compare_summary[key] = r[key]
            value_pass = bool(r["passed"])
        except Exception as exc:  # noqa: BLE001
            out["error"] = f"compare failed: {type(exc).__name__}: {exc}"
            out["traceback"] = traceback.format_exc(limit=6)
            compare_summary = {"name": "input", "passed": False, "error": out["error"]}
    out["compare"] = compare_summary
    out["outputs"] = [compare_summary] if compare_summary is not None else []
    out["value_pass"] = bool(value_pass)
    out["candidate_call_ok"] = bool(
        out["structure_ok"] and out["inplace_ok"] and integrity_ok
    )
    out["outputs_pass"] = bool(out["candidate_call_ok"] and out["value_pass"])
    if not out["outputs_pass"]:
        if not out["structure_ok"]:
            out["error"] = structure_error or out["error"] or "candidate output structure invalid"
        elif not out["inplace_ok"]:
            out["error"] = (
                "candidate did not update input in place: returned tensor does not "
                "share the input storage (data_ptr/untyped_storage)"
            )
        elif not integrity_ok:
            out["error"] = out["integrity_error"] or "candidate mutated indices/update"
        elif not out["value_pass"]:
            out["error"] = "output value mismatch vs golden"
    out["elapsed_s"] = time.time() - t0
    return out


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
def _batch_ms(fn, iters):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def time_case(case, reference, cand_func, cpu_inputs, golden_cpu, geom):
    """Interleaved baseline / candidate / golden-clone timing + post checks."""
    cpu_inp, cpu_idx, cpu_upd = cpu_inputs
    idx_dev = _to_device_preserve(cpu_idx)
    upd_dev = _to_device_preserve(cpu_upd)
    cand_inp = _to_device_preserve(cpu_inp)
    base_inp = _to_device_preserve(cpu_inp)
    idx_ref = idx_dev.clone()
    upd_ref = upd_dev.clone()
    iters = int(geom["timing_iters"])

    def base_fn():
        return reference.baseline_scatter(base_inp, idx_dev, upd_dev)

    def cand_fn():
        return cand_func(cand_inp, idx_dev, upd_dev)

    def gc_fn():
        return reference.scatter_block_update(base_inp, idx_dev, upd_dev)

    fns = {"baseline": base_fn, "candidate": cand_fn, "golden_clone": gc_fn}
    samples = {"baseline": [], "candidate": [], "golden_clone": []}

    with torch.no_grad():
        for _ in range(TIMING_WARMUP):
            base_fn()
            cand_fn()
            gc_fn()
        torch.cuda.synchronize()
        for t in range(TIMING_TRIALS):
            order = (
                ("baseline", "candidate", "golden_clone")
                if t % 2 == 0
                else ("golden_clone", "candidate", "baseline")
            )
            for key in order:
                samples[key].append(_batch_ms(fns[key], iters))

    base_ms = statistics.median(samples["baseline"])
    cand_ms = statistics.median(samples["candidate"])
    gc_ms = statistics.median(samples["golden_clone"])

    # Post-timing content verification (D3): both timing buffers must hold the
    # golden output, and indices/update must be unchanged.
    cand_cpu = cand_inp.detach().to("cpu")
    base_cpu = base_inp.detach().to("cpu")
    cand_matches = bool(torch.equal(cand_cpu, golden_cpu))
    base_matches = bool(torch.equal(base_cpu, golden_cpu))
    del cand_cpu, base_cpu
    idx_unchanged = _device_bitwise_equal(idx_dev, idx_ref)
    upd_unchanged = _device_bitwise_equal(upd_dev, upd_ref)

    speedup = base_ms / cand_ms if cand_ms > 0 else float("inf")
    gc_speedup = gc_ms / cand_ms if cand_ms > 0 else float("inf")
    timing_checks = {
        "cand_buffer_matches_golden": cand_matches,
        "base_buffer_matches_golden": base_matches,
        "indices_unchanged": bool(idx_unchanged),
        "update_unchanged": bool(upd_unchanged),
    }
    timing_ok = bool(
        cand_matches and base_matches and idx_unchanged and upd_unchanged
        and cand_ms > 0 and math.isfinite(speedup)
    )
    return {
        "baseline_ms": float(base_ms),
        "cand_ms": float(cand_ms),
        "golden_clone_ms": float(gc_ms),
        "speedup": float(speedup),
        "golden_clone_speedup": float(gc_speedup),
        "timing_iters": iters,
        "timing_raw_ms": {k: [round(x, 6) for x in v] for k, v in samples.items()},
        "timing_checks": timing_checks,
        "timing_ok": timing_ok,
    }


# ---------------------------------------------------------------------------
# Preflight / evaluate
# ---------------------------------------------------------------------------
def device_info():
    props = torch.cuda.get_device_properties(DEVICE_INDEX)
    return {
        "device": torch.cuda.get_device_name(DEVICE_INDEX),
        "device_index": DEVICE_INDEX,
        "device_count": int(torch.cuda.device_count()),
        "compute_capability": f"{props.major}.{props.minor}",
        "gcn_arch": getattr(props, "gcnArchName", None),
        "total_memory_gb": round(float(props.total_memory) / (1024 ** 3), 2),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "device_env": {
            "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES"),
            "ROCR_VISIBLE_DEVICES": os.environ.get("ROCR_VISIBLE_DEVICES"),
            "DTK_VISIBLE_DEVICES": os.environ.get("DTK_VISIBLE_DEVICES"),
        },
    }


def run_preflight(args):
    doc = load_cases()
    reference = load_reference()
    source_path = Path(args.source).resolve()
    total = len(doc["cases"]) + len(doc["supplementary"])
    result = {
        "mode": "preflight",
        "status": "failed",
        "passed": 0,
        "total": total,
        "official": {"passed": 0, "total": len(doc["cases"])},
        "supplementary": {"passed": 0, "total": len(doc["supplementary"])},
        "failed_cases": [],
        "source_sha256": sha256_file(source_path),
        "golden_precision": GOLDEN_PRECISION,
        "golden_precision_note": GOLDEN_PRECISION_NOTE,
        "checker": CHECKER,
        "thresholds": PRECISION_THRESHOLDS,
        "eval_seed": EVAL_SEED,
        **device_info(),
    }

    try:
        cand_func = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate 加载失败: {type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=6)
        result["failed_cases"].append(
            {"case_id": None, "suite": "load", "error": result["error"]}
        )
        _write_output(args.output, "preflight.json", result)
        _print_preflight_summary(result)
        return 1

    t0 = time.time()
    for suite, cases in (
        ("official", doc["cases"]),
        ("supplementary", doc["supplementary"]),
    ):
        for case in cases:
            try:
                row = check_case(case, reference, suite, cand_func)
            except Exception as exc:  # noqa: BLE001 - harness-side failure on a case
                row = {
                    "case_id": case["case_id"],
                    "suite": suite,
                    "outputs_pass": False,
                    "outputs": [],
                    "error": f"evaluator error: {type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(limit=6),
                }
            ok = bool(row.get("outputs_pass"))
            if ok:
                result[suite]["passed"] += 1
                result["passed"] += 1
                print(
                    f"[preflight] {suite:13s} case {str(case['case_id']):>8s}: PASS "
                    f"(inplace={row.get('inplace_ok')} bitwise={row.get('compare', {}).get('bitwise_equal')} "
                    f"{row.get('elapsed_s', 0.0):.2f}s)"
                )
            else:
                fail_entry = {
                    "case_id": case["case_id"],
                    "suite": suite,
                    "error": row.get("error") or row.get("structure_error") or "output mismatch",
                }
                if row.get("structure_error"):
                    fail_entry["structure_error"] = row["structure_error"]
                if row.get("integrity_error"):
                    fail_entry["integrity_error"] = row["integrity_error"]
                for diag_key in ("inplace_ok", "integrity_ok", "out_is_input",
                                 "input_mutated", "indices_unchanged",
                                 "update_unchanged"):
                    if row.get(diag_key) is not None:
                        fail_entry[diag_key] = bool(row[diag_key])
                failed_outputs = [o for o in row.get("outputs", []) if not o.get("passed")]
                if failed_outputs:
                    fail_entry["outputs"] = failed_outputs
                result["failed_cases"].append(fail_entry)
                print(
                    f"[preflight] {suite:13s} case {str(case['case_id']):>8s}: FAIL "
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
        f"status={result['status']} passed={result['passed']}/{result['total']} "
        f"official={result['official']['passed']}/{result['official']['total']} "
        f"supplementary={result['supplementary']['passed']}/{result['supplementary']['total']} "
        f"failed_cases={len(result['failed_cases'])} "
        f"source_sha256={result['source_sha256'][:16]}"
    )


def run_evaluate(args):
    doc = load_cases()
    reference = load_reference()
    source_path = Path(args.source).resolve()
    result = {
        "mode": "evaluate",
        "status": "failed",
        "full_passed": False,
        "score": 0.0,
        "score_basis": "in-place PyTorch baseline (contract-equivalent)",
        "auxiliary_golden_clone_geomean_speedup": 0.0,
        "cases": [],
        "failed_cases": [],
        "supplementary": {
            "passed": 0,
            "total": len(doc["supplementary"]),
            "failed_cases": [],
        },
        "supplementary_cases": [],
        "checks": {},
        "official": {"passed": 0, "total": len(doc["cases"])},
        "timed_cases": 0,
        "source_sha256": sha256_file(source_path),
        "golden_precision": GOLDEN_PRECISION,
        "golden_precision_note": GOLDEN_PRECISION_NOTE,
        "checker": CHECKER,
        "thresholds": PRECISION_THRESHOLDS,
        "eval_seed": EVAL_SEED,
        "timing": {
            "warmup": TIMING_WARMUP,
            "trials": TIMING_TRIALS,
            "metric": TIMING_METRIC,
            "iters_formula": "clamp(6e10 // nbytes, 20, 1500), nbytes = T*D*itemsize*2 + T*2*index_itemsize + T*8",
            "formal_baseline": "in-place PyTorch advanced-indexing assignment: input[indices[:,0], indices[:,1]] = update; return input",
            "auxiliary_baseline": "v2.1.1 golden clone implementation: input.clone() + vectorized distinct-index assignment + unique duplicate check",
            "order": "baseline/candidate order alternates per trial; golden_clone alternates first/last",
        },
        "reason": "",
        **device_info(),
    }

    try:
        cand_func = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate 加载失败: {type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=6)
        result["failed_cases"].append(
            {"case_id": None, "suite": "load", "error": result["error"]}
        )
        result["reason"] = "candidate failed to load; no timing performed"
        _write_output(args.output, "result.json", result)
        _print_evaluate_summary(result)
        return 1

    t_start = time.time()
    speedups = []
    gc_speedups = []
    official_passed = 0
    timed_cases = 0

    # ---- Official cases: correctness + in-place gate + timing ------------
    for case in doc["cases"]:
        cid = case["case_id"]
        geom = _case_geometry(case, "official")
        row = {
            "case_id": cid,
            "suite": "official",
            "note": case.get("note", ""),
            "geometry": geom,
            "seed": case_seed(case, "official"),
            "baseline_ms": None,
            "cand_ms": None,
            "speedup": None,
            "golden_clone_ms": None,
            "golden_clone_speedup": None,
            "timing_raw_ms": None,
            "timing_iters": geom["timing_iters"],
            "timing_checks": None,
            "outputs_pass": False,
            "correctness": "failed",
            "candidate_call_ok": False,
            "inplace_ok": False,
            "integrity_ok": False,
            "out_is_input": False,
            "input_mutated": False,
            "indices_unchanged": False,
            "update_unchanged": False,
            "value_pass": False,
            "bitwise_equal": False,
            "mismatch_count": 0,
            "bitwise_mismatch_count": 0,
            "mere": None,
            "mare": None,
            "outputs": [],
        }
        cpu_inputs = None
        golden_cpu = None
        try:
            cpu_inputs = generate_case_inputs(case, "official")
            golden_cpu = reference.scatter_block_update(*cpu_inputs).detach().cpu()
            check = check_case(
                case, reference, "official", cand_func,
                cpu_inputs=cpu_inputs, golden_cpu=golden_cpu,
            )
        except Exception as exc:  # noqa: BLE001 - harness-side failure
            check = {
                "case_id": cid,
                "outputs_pass": False,
                "candidate_call_ok": False,
                "outputs": [],
                "error": f"evaluator error: {type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=6),
            }

        row["outputs_pass"] = bool(check.get("outputs_pass"))
        row["correctness"] = "passed" if row["outputs_pass"] else "failed"
        row["candidate_call_ok"] = bool(check.get("candidate_call_ok"))
        row["inplace_ok"] = bool(check.get("inplace_ok"))
        row["integrity_ok"] = bool(check.get("integrity_ok"))
        row["out_is_input"] = bool(check.get("out_is_input"))
        row["input_mutated"] = bool(check.get("input_mutated"))
        row["indices_unchanged"] = bool(check.get("indices_unchanged"))
        row["update_unchanged"] = bool(check.get("update_unchanged"))
        row["value_pass"] = bool(check.get("value_pass"))
        cmp = check.get("compare") or {}
        row["bitwise_equal"] = bool(cmp.get("bitwise_equal", False))
        row["mismatch_count"] = int(cmp.get("mismatch_count", 0))
        row["bitwise_mismatch_count"] = int(cmp.get("bitwise_mismatch_count", 0))
        row["mere"] = cmp.get("mere")
        row["mare"] = cmp.get("mare")
        if cmp.get("error"):
            row["compare_error"] = cmp["error"]
        if check.get("outputs"):
            row["outputs"] = [
                {k: v for k, v in o.items() if k in (
                    "name", "passed", "mere", "mare", "error",
                    "exact_equal", "bitwise_equal",
                    "bitwise_mismatch_count", "mismatch_count", "fast_path",
                )}
                for o in check["outputs"]
            ]
        if check.get("structure_error"):
            row["structure_error"] = check["structure_error"]
        if check.get("integrity_error"):
            row["integrity_error"] = check["integrity_error"]
        if check.get("error"):
            row["error"] = check["error"]

        timing_ok = False
        if (
            check.get("candidate_call_ok")
            and cpu_inputs is not None
            and golden_cpu is not None
        ):
            try:
                timing = time_case(
                    case, reference, cand_func, cpu_inputs, golden_cpu, geom
                )
                row["baseline_ms"] = round(timing["baseline_ms"], 6)
                row["cand_ms"] = round(timing["cand_ms"], 6)
                row["speedup"] = round(timing["speedup"], 6)
                row["golden_clone_ms"] = round(timing["golden_clone_ms"], 6)
                row["golden_clone_speedup"] = round(timing["golden_clone_speedup"], 6)
                row["timing_iters"] = timing["timing_iters"]
                row["timing_raw_ms"] = timing["timing_raw_ms"]
                row["timing_checks"] = timing["timing_checks"]
                timing_ok = bool(timing["timing_ok"])
                if not timing_ok:
                    row["outputs_pass"] = False
                    row["correctness"] = "failed"
                    row["error"] = (
                        "post-timing verification failed: "
                        + json.dumps(timing["timing_checks"], sort_keys=True)
                    )
                else:
                    timed_cases += 1
                print(
                    f"[evaluate] case {cid:>2d} {geom['dtype']:>8s} "
                    f"bn={geom['bn']:>6d} bs={geom['bs']:>4d} D={geom['D']:>4d} T={geom['T']:>7d} "
                    f"base={timing['baseline_ms']:9.5f}ms cand={timing['cand_ms']:9.5f}ms "
                    f"speedup={timing['speedup']:8.3f}x clone={timing['golden_clone_ms']:9.5f}ms "
                    f"clone_sp={timing['golden_clone_speedup']:8.3f}x "
                    f"pass={row['outputs_pass']} timed={timing_ok}"
                )
            except Exception as exc:  # noqa: BLE001 - timing failure
                row["outputs_pass"] = False
                row["correctness"] = "failed"
                row["error"] = f"timing failed: {type(exc).__name__}: {exc}"
                row["traceback"] = traceback.format_exc(limit=6)
                print(f"[evaluate] case {cid:>2d}: TIMING FAILED {row['error']}")
        else:
            print(
                f"[evaluate] case {cid:>2d} {geom['dtype']:>8s} "
                f"bn={geom['bn']:>6d} bs={geom['bs']:>4d} D={geom['D']:>4d} T={geom['T']:>7d} "
                f"CANDIDATE FAILED: {check.get('error')}"
            )

        if (
            row["outputs_pass"]
            and timing_ok
            and row["speedup"] is not None
            and math.isfinite(row["speedup"])
            and row["cand_ms"] is not None
            and row["cand_ms"] > 0
        ):
            speedups.append(row["speedup"])
            if (
                row["golden_clone_speedup"] is not None
                and math.isfinite(row["golden_clone_speedup"])
                and row["golden_clone_ms"] is not None
                and row["golden_clone_ms"] > 0
            ):
                gc_speedups.append(row["golden_clone_speedup"])
            official_passed += 1

        if not row["outputs_pass"]:
            fail_entry = {
                "case_id": cid,
                "suite": "official",
                "error": check.get("error") or row.get("error") or "output mismatch",
            }
            for key in ("structure_error", "integrity_error", "traceback"):
                if check.get(key):
                    fail_entry[key] = check[key]
            for diag_key in ("inplace_ok", "integrity_ok", "out_is_input",
                             "input_mutated", "indices_unchanged",
                             "update_unchanged"):
                if row.get(diag_key) is not None:
                    fail_entry[diag_key] = bool(row[diag_key])
            if check.get("structure_error") and "structure_error" not in fail_entry:
                fail_entry["structure_error"] = check["structure_error"]
            failed_outputs = [
                o for o in (check.get("outputs") or []) if not o.get("passed")
            ]
            if failed_outputs:
                fail_entry["outputs"] = failed_outputs
            if row.get("timing_checks") is not None:
                fail_entry["timing_checks"] = row["timing_checks"]
            if row.get("traceback") and "traceback" not in fail_entry:
                fail_entry["traceback"] = row["traceback"]
            result["failed_cases"].append(fail_entry)

        result["cases"].append(row)
        result["elapsed_s"] = round(time.time() - t_start, 3)
        del cpu_inputs, golden_cpu, check

    # ---- Supplementary cases: correctness + in-place/integrity only ------
    supplementary_passed = 0
    for case in doc["supplementary"]:
        try:
            check = check_case(case, reference, "supplementary", cand_func)
        except Exception as exc:  # noqa: BLE001
            check = {
                "case_id": case["case_id"],
                "outputs_pass": False,
                "candidate_call_ok": False,
                "outputs": [],
                "error": f"evaluator error: {type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=6),
            }
        ok = bool(check.get("outputs_pass"))
        cmp = check.get("compare") or {}
        supp_row = {
            "case_id": case["case_id"],
            "outputs_pass": ok,
            "inplace_ok": bool(check.get("inplace_ok")),
            "integrity_ok": bool(check.get("integrity_ok")),
            "out_is_input": bool(check.get("out_is_input")),
            "input_mutated": bool(check.get("input_mutated")),
            "indices_unchanged": bool(check.get("indices_unchanged")),
            "update_unchanged": bool(check.get("update_unchanged")),
            "value_pass": bool(check.get("value_pass")),
            "bitwise_equal": bool(cmp.get("bitwise_equal", False)),
            "mere": cmp.get("mere"),
            "mare": cmp.get("mare"),
            "layout": case.get("layout", "contiguous"),
            "index_mode": case.get("index_mode", "structured"),
        }
        if not ok:
            supp_row["error"] = (
                check.get("error") or check.get("structure_error")
                or check.get("integrity_error") or "output mismatch"
            )
        result["supplementary_cases"].append(supp_row)
        if ok:
            supplementary_passed += 1
            print(
                f"[evaluate] supplementary case {case['case_id']}: PASS "
                f"(layout={supp_row['layout']} mode={supp_row['index_mode']} "
                f"bitwise={supp_row['bitwise_equal']})"
            )
        else:
            fail_entry = {
                "case_id": case["case_id"],
                "suite": "supplementary",
                "error": supp_row["error"],
            }
            for key in ("structure_error", "integrity_error", "traceback"):
                if check.get(key):
                    fail_entry[key] = check[key]
            failed_outputs = [
                o for o in (check.get("outputs") or []) if not o.get("passed")
            ]
            if failed_outputs:
                fail_entry["outputs"] = failed_outputs
            result["failed_cases"].append(fail_entry)
            result["supplementary"]["failed_cases"].append(fail_entry)
            print(
                f"[evaluate] supplementary case {case['case_id']}: FAIL "
                f"{fail_entry['error']}"
            )
        result["elapsed_s"] = round(time.time() - t_start, 3)

    result["supplementary"]["passed"] = supplementary_passed
    result["official"] = {"passed": official_passed, "total": len(doc["cases"])}
    result["timed_cases"] = int(timed_cases)

    if speedups:
        score = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    else:
        score = 0.0
    if gc_speedups:
        gc_score = math.exp(
            sum(math.log(s) for s in gc_speedups) / len(gc_speedups)
        )
    else:
        gc_score = 0.0
    result["score"] = float(score) if math.isfinite(score) else 0.0
    result["auxiliary_golden_clone_geomean_speedup"] = (
        float(gc_score) if math.isfinite(gc_score) else 0.0
    )

    official_ok = official_passed == len(doc["cases"])
    supplementary_ok = supplementary_passed == len(doc["supplementary"])
    timed_ok = timed_cases == len(doc["cases"])
    failed_ok = len(result["failed_cases"]) == 0
    score_ok = math.isfinite(result["score"])
    result["full_passed"] = bool(
        official_ok and supplementary_ok and timed_ok and failed_ok and score_ok
    )
    result["status"] = "passed" if result["full_passed"] else "failed"
    result["checks"] = {
        "official_correctness": {
            "passed": official_passed, "total": len(doc["cases"]),
        },
        "supplementary": {
            "passed": supplementary_passed, "total": len(doc["supplementary"]),
        },
        "timed_official": {"passed": timed_cases, "total": len(doc["cases"])},
        "failed_cases": {"count": len(result["failed_cases"])},
        "in_place": {
            "passed": sum(1 for c in result["cases"] if c.get("inplace_ok")),
            "total": len(result["cases"]),
        },
        "score_finite": bool(math.isfinite(result["score"])),
        "score": result["score"],
        "threshold": 1.0,
        "accepted": bool(result["full_passed"] and result["score"] > 1.0),
    }
    if result["full_passed"]:
        result["reason"] = (
            "20 official + "
            f"{len(doc['supplementary'])} supplementary cases passed "
            "(in-place storage + integrity + CANNBench value criteria); formal score is "
            "the geometric mean of in-place PyTorch baseline_ms / cand_ms over the 20 "
            "official cases; auxiliary golden_clone geomean reported separately"
        )
    else:
        result["reason"] = (
            f"FAILED: official {official_passed}/{len(doc['cases'])}, supplementary "
            f"{supplementary_passed}/{len(doc['supplementary'])}, timed "
            f"{timed_cases}/{len(doc['cases'])}, failed_cases "
            f"{len(result['failed_cases'])}; score over {len(speedups)} timed passed "
            f"official cases; full_passed requires all 20 official + all "
            f"{len(doc['supplementary'])} supplementary cases to pass the in-place, "
            f"integrity and CANNBench value criteria with no timing failures"
        )
    result["elapsed_s"] = round(time.time() - t_start, 3)
    _write_output(args.output, "result.json", result)
    _print_evaluate_summary(result)
    return 0 if result["full_passed"] else 1


def _print_evaluate_summary(result):
    print(
        "[evaluate] SUMMARY "
        f"status={result['status']} full_passed={result['full_passed']} "
        f"score={result['score']:.6f} "
        f"aux_golden_clone_score={result['auxiliary_golden_clone_geomean_speedup']:.6f} "
        f"official={result['official']['passed']}/{result['official']['total']} "
        f"supplementary={result['supplementary']['passed']}/{result['supplementary']['total']} "
        f"timed_cases={result.get('timed_cases', 0)} "
        f"failed_cases={len(result['failed_cases'])} "
        f"elapsed_s={result.get('elapsed_s')} "
        f"source_sha256={result['source_sha256'][:16]}"
    )


def _write_output(output_dir, filename, payload):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / filename).write_text(json.dumps(payload, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="ScatterBlockUpdate CANNBench-faithful task evaluator (Hygon BW1000)"
    )
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True, help="path to candidate python file")
    parser.add_argument("--output", required=True, help="output directory")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA (HIP) device is required for ScatterBlockUpdate task evaluation")
    if torch.cuda.device_count() < 1:
        raise SystemExit("no visible CUDA/HIP device for ScatterBlockUpdate task evaluation")
    if args.mode == "preflight":
        return run_preflight(args)
    return run_evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
