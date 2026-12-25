#!/usr/bin/env python3
"""Trusted task-mode evaluator for the CrossEntropyLoss optimization task.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>   # -> <dir>/preflight.json
  python eval.py evaluate  --source <candidate.py> --output <dir>   # -> <dir>/result.json

Semantics follow CANNBench official-tasks v2.1.1 `level2/cross_entropy_loss`:

  * Input generation mirrors `kernel_eval.data.data_generator.DataGenerator`
    for the frozen official cases (lossless conversion of the v2.1.1
    `cases.yaml` in `provenance/cases.official.v2.1.1.json`):
        float inputs: uniform float64 in [lo, hi] then cast to the case dtype
        int targets : torch.randint(lo, hi + 1) with the case integer dtype
    The per-case seed is
        seed = (eval_seed + int.from_bytes(sha256(f"level2/cross_entropy_loss_{case_id}")[:8], "big") % 2**31) % 2**31
    with eval_seed = 0.  Supplementary cases carry their own frozen `seed`.
  * Correctness mirrors CANNBench with golden_precision=fp64_cpu and
    checker=relative_error:
        golden   = reference.cross_entropy_loss on CPU fp64 inputs
        native   = reference.cross_entropy_loss on CPU inputs in the case dtype
        candidate runs on cuda:0 with the case dtype inputs and must return a
        contiguous tensor of the case output dtype and golden shape.
    Per-output acceptance is a faithful port of `kernel_eval.utils.compare`
    (`_compare_single_tensor` for float tensors) with the CANNBench
    dtype-specific thresholds (float16 2^-10, bfloat16 2^-7, float32 2^-13).
    See PROVENANCE.md for the deviation list.
  * Timing is full-call CUDA-event latency on the same cuda:0 inputs:
    golden = reference.cross_entropy_loss (PyTorch `F.cross_entropy` path in the
    case dtype), candidate = loaded `cross_entropy_loss`.  Warmup + interleaved
    batched trials, median reported.  Score = geometric mean of golden_ms/cand_ms
    over the 20 official cases.

Exit code is 0 only when the run is fully correct (all 20 official cases and all
12 supplementary cases pass under the strict CANNBench criterion).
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

HERE = Path(__file__).resolve().parent
DEVICE = "cuda:0"
DEVICE_INDEX = 0
EVAL_SEED = 0
GOLDEN_PRECISION = "fp64_cpu"
CHECKER = "relative_error"

INPUT_NAMES = ["input", "target"]
OUTPUT_NAMES = ["loss"]

# CANNBench precision thresholds (kernel_eval/utils/thresholds.py).
PRECISION_THRESHOLDS = {
    "float16": 2.0 ** -10,
    "bfloat16": 2.0 ** -7,
    "float32": 2.0 ** -13,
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

# Fixed timing settings (documented in PROVENANCE.md).
TIMING_WARMUP = 10
TIMING_TRIALS = 7
TIMING_ITERS_BY_ELEMS = [  # (max input elements, iters) applied in order
    (1 << 20, 100),
    (1 << 22, 100),
    (1 << 24, 50),
    (1 << 26, 30),
    (1 << 40, 15),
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


def compare_single(output, golden, dtype_str, native_output=None, name="loss"):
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
    if not output.is_contiguous():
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
# Case loading, input generation, reference loading
# ---------------------------------------------------------------------------
def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cases():
    return json.loads((HERE / "cases.json").read_text())


def load_reference():
    spec = importlib.util.spec_from_file_location("ce_reference", str(HERE / "reference.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "cross_entropy_loss", None)):
        raise RuntimeError("reference.py must define cross_entropy_loss")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("ce_candidate", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    func = getattr(module, "cross_entropy_loss", None)
    if not callable(func):
        raise RuntimeError("candidate must define callable cross_entropy_loss(...)")
    return func


def official_case_id_str(case):
    return f"level2/cross_entropy_loss_{case['case_id']}"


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
    dtype = getattr(torch, dtype_str)
    finfo = torch.finfo(dtype)
    lo = max(float(value_range[0]), finfo.min)
    hi = min(float(value_range[1]), finfo.max)
    rand = torch.rand(tuple(shape), dtype=torch.float64, generator=generator)
    tensor = rand * (hi - lo) + lo
    tensor = torch.clamp(tensor, finfo.min, finfo.max)
    return tensor.to(dtype)


def _gen_int(shape, dtype_str, value_range, generator):
    """DataGenerator integer path (inclusive upper bound)."""
    dtype = getattr(torch, dtype_str)
    lo, hi = int(value_range[0]), int(value_range[1])
    return torch.randint(lo, hi + 1, tuple(shape), generator=generator, dtype=dtype)


def generate_case_inputs(case, reference, suite):
    """Mirror CANNBench DataGenerator input generation (+ supplementary hooks).

    Returns (cpu_tensors[input, target], attrs).
    """
    seed = case_seed(case, suite)
    gen = torch.Generator()
    gen.manual_seed(seed)
    shapes = case["input_shape"]
    dtypes = case["dtype"]
    ranges = case["value_range"]
    soft_target = bool(case.get("soft_target"))
    tensors = []
    for index, (shape, dtype_str, value_range) in enumerate(zip(shapes, dtypes, ranges)):
        if soft_target and index == 1:
            # Supplementary soft-label cases: a deterministic probability
            # distribution over the class dim (dim=1), built from uniform
            # float64 logits in [-2, 2] via softmax.
            raw = torch.rand(tuple(shape), dtype=torch.float64, generator=gen) * 4.0 - 2.0
            probs = torch.softmax(raw, dim=1).to(getattr(torch, dtype_str))
            tensors.append(probs)
        elif getattr(torch, dtype_str).is_floating_point:
            tensors.append(_gen_float(shape, dtype_str, value_range, gen))
        else:
            tensors.append(_gen_int(shape, dtype_str, value_range, gen))

    force_ignore = case.get("force_ignore_rows")
    if force_ignore:
        if soft_target:
            raise RuntimeError("force_ignore_rows is only valid for hard labels")
        target = tensors[1]
        flat = target.reshape(-1)
        flat[: int(force_ignore)] = int(case["attrs"]["ignore_index"])

    if case.get("layout") == "strided":
        x, target = tensors
        if x.ndim != 2 or target.ndim != 1:
            raise RuntimeError("strided layout currently supports 2D input / 1D target")
        rows, classes = x.shape
        xbase = torch.empty((rows, 2 * classes), dtype=x.dtype)
        xbase[:, ::2].copy_(x)
        tbase = torch.empty((2 * rows,), dtype=target.dtype)
        tbase[::2].copy_(target)
        tensors = [xbase[:, ::2], tbase[::2]]

    attrs = dict(case["attrs"])
    return tensors, attrs


def _cast_float_to_fp64(tensors):
    return [t.double() if t.is_floating_point() else t for t in tensors]


def _call_reference(reference, tensors, attrs):
    return reference.cross_entropy_loss(
        tensors[0], tensors[1],
        reduction=attrs["reduction"],
        ignore_index=attrs["ignore_index"],
    )


def _to_device_preserve(tensor):
    """Move CPU tensor to DEVICE preserving its shape/stride/layout."""
    if tensor.is_contiguous():
        return tensor.to(DEVICE)
    out = torch.empty_strided(
        tuple(tensor.shape), tuple(tensor.stride()),
        dtype=tensor.dtype, device=DEVICE,
    )
    out.copy_(tensor)
    return out


def _case_geometry(case):
    shapes = [tuple(s) for s in case["input_shape"]]
    input_shape = shapes[0]
    target_shape = shapes[1]
    classes = int(input_shape[1]) if len(input_shape) > 1 else 1
    reduction = case["attrs"]["reduction"]
    if reduction == "none":
        expected_shape = target_shape
    else:
        expected_shape = ()
    elems = 1
    for dim in input_shape:
        elems *= int(dim)
    n_rows = int(elems // max(classes, 1))
    return {
        "input_shape": input_shape,
        "target_shape": target_shape,
        "N": int(input_shape[0]) if input_shape else 1,
        "C": classes,
        "rows": int(n_rows),
        "reduction": reduction,
        "ignore_index": int(case["attrs"]["ignore_index"]),
        "dtype": case["dtype"][0],
        "target_dtype": case["dtype"][1],
        "expected_shape": expected_shape,
        "elems": int(elems),
    }


# ---------------------------------------------------------------------------
# Candidate invocation + correctness
# ---------------------------------------------------------------------------
def call_candidate(func, inputs, attrs):
    return func(
        inputs[0], inputs[1],
        reduction=attrs["reduction"],
        ignore_index=attrs["ignore_index"],
    )


def validate_output_structure(cand_out, expected_shape, expected_dtype):
    """Return (tensor_or_None, error_or_None): contiguous one-output tensor."""
    if not isinstance(cand_out, torch.Tensor):
        return None, (
            f"candidate returned {type(cand_out).__name__}, expected a torch.Tensor"
        )
    if cand_out.dtype != expected_dtype:
        return None, (
            f"输出 dtype 不匹配: 期望 {str(expected_dtype).replace('torch.', '')}, "
            f"实际 {str(cand_out.dtype).replace('torch.', '')}"
        )
    if tuple(cand_out.shape) != tuple(expected_shape):
        return None, f"输出 shape 不匹配: {tuple(cand_out.shape)} != {tuple(expected_shape)}"
    if cand_out.device != torch.device(DEVICE):
        return None, f"输出 device 不匹配: {cand_out.device} != {DEVICE}"
    if not cand_out.is_contiguous():
        return None, (
            f"输出内存布局非连续 (non-contiguous): shape={tuple(cand_out.shape)}, "
            f"stride={tuple(cand_out.stride())}"
        )
    return cand_out, None


def check_case(case, reference, suite, cand_func):
    """Run one case's correctness check."""
    t0 = time.time()
    geom = _case_geometry(case)
    cpu_inputs, attrs = generate_case_inputs(case, reference, suite)
    expected_dtype = getattr(torch, geom["dtype"])

    out = {
        "case_id": case["case_id"],
        "suite": suite,
        "geometry": geom,
        "attrs": attrs,
        "outputs_pass": False,
        "outputs": [],
        "structure_error": None,
        "error": None,
        "candidate_call_ok": False,
        "elapsed_s": 0.0,
    }

    try:
        golden = _call_reference(reference, _cast_float_to_fp64(cpu_inputs), attrs)
        native = _call_reference(reference, cpu_inputs, attrs)
        golden = golden.detach().cpu()
        native = native.detach().cpu()
        if tuple(native.shape) != tuple(geom["expected_shape"]):
            # Soft-label reduction='none' and similar shapes are authoritative
            # from the reference itself; keep geometry in sync for validation.
            geom = dict(geom, expected_shape=tuple(native.shape))
            out["geometry"] = geom
    except Exception as exc:  # noqa: BLE001 - harness/reference failure
        out["error"] = f"reference 执行失败: {type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc(limit=4)
        out["elapsed_s"] = time.time() - t0
        return out

    dev_inputs = [_to_device_preserve(t) for t in cpu_inputs]
    cand_out = None
    try:
        with torch.no_grad():
            cand_out = call_candidate(cand_func, dev_inputs, attrs)
        torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001 - report failure site
        out["error"] = f"candidate 执行失败: {type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc(limit=4)
        out["elapsed_s"] = time.time() - t0
        return out

    tensor, structure_error = validate_output_structure(
        cand_out, geom["expected_shape"], expected_dtype
    )
    if structure_error is not None:
        out["structure_error"] = structure_error
        out["error"] = structure_error
        out["elapsed_s"] = time.time() - t0
        return out
    # Only structurally valid outputs are eligible for timing; a malformed
    # candidate must not contribute a speedup to the geometric mean.
    out["candidate_call_ok"] = True

    r = compare_single(
        tensor, golden, dtype_str=geom["dtype"],
        native_output=native, name=OUTPUT_NAMES[0],
    )
    summary = {
        "name": OUTPUT_NAMES[0],
        "passed": bool(r["passed"]),
        "mere": r["mere"],
        "mare": r["mare"],
    }
    if not r["passed"]:
        summary["error"] = r.get("error_msg")
        summary["overall_mere"] = r.get("overall_mere")
        summary["overall_mare"] = r.get("overall_mare")
        summary["normal_mare_ratio"] = r.get("normal_mare_ratio")
        summary["normal_mere_ratio"] = r.get("normal_mere_ratio")
        summary["small_value_passed"] = r.get("small_value_passed")
        summary["cancel_passed"] = r.get("cancel_passed")
        summary["normal_passed"] = r.get("normal_passed")
    out["outputs"].append(summary)
    out["outputs_pass"] = bool(r["passed"])
    out["elapsed_s"] = time.time() - t0
    return out


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
def timing_iters_for_elems(elems):
    for max_elems, iters in TIMING_ITERS_BY_ELEMS:
        if elems <= max_elems:
            return iters
    return TIMING_ITERS_BY_ELEMS[-1][1]


def _batch_ms(fn, iters):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def bench_interleaved(gold_fn, cand_fn, iters, warmup=TIMING_WARMUP, trials=TIMING_TRIALS):
    """Interleaved full-call latency; returns (median golden_ms, median cand_ms, raw)."""
    for _ in range(warmup):
        gold_fn()
        cand_fn()
    torch.cuda.synchronize()
    gold_samples, cand_samples = [], []
    for t in range(trials):
        if t % 2 == 0:
            gold_samples.append(_batch_ms(gold_fn, iters))
            cand_samples.append(_batch_ms(cand_fn, iters))
        else:
            cand_samples.append(_batch_ms(cand_fn, iters))
            gold_samples.append(_batch_ms(gold_fn, iters))
    return (
        statistics.median(gold_samples),
        statistics.median(cand_samples),
        {"golden_ms": gold_samples, "cand_ms": cand_samples},
    )


# ---------------------------------------------------------------------------
# Preflight / evaluate
# ---------------------------------------------------------------------------
def device_info():
    props = torch.cuda.get_device_properties(DEVICE_INDEX)
    return {
        "device": torch.cuda.get_device_name(DEVICE_INDEX),
        "device_index": DEVICE_INDEX,
        "compute_capability": ".".join(str(x) for x in torch.cuda.get_device_capability(DEVICE_INDEX)),
        "total_memory_gb": round(float(props.total_memory) / (1024 ** 3), 2),
        "torch": torch.__version__,
        "hip": torch.version.hip,
    }


def run_preflight(args):
    doc = load_cases()
    reference = load_reference()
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
        "golden_precision": GOLDEN_PRECISION,
        "checker": CHECKER,
        "thresholds": PRECISION_THRESHOLDS,
        "eval_seed": EVAL_SEED,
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


def run_evaluate(args):
    doc = load_cases()
    reference = load_reference()
    source_path = Path(args.source).resolve()
    result = {
        "mode": "evaluate",
        "status": "failed",
        "full_passed": False,
        "score": 0.0,
        "cases": [],
        "failed_cases": [],
        "supplementary": {"passed": 0, "total": len(doc["supplementary"]), "failed_cases": []},
        "source_sha256": sha256_file(source_path),
        "device": torch.cuda.get_device_name(DEVICE_INDEX),
        "golden_precision": GOLDEN_PRECISION,
        "checker": CHECKER,
        "thresholds": PRECISION_THRESHOLDS,
        "eval_seed": EVAL_SEED,
        "timing": {
            "warmup": TIMING_WARMUP,
            "trials": TIMING_TRIALS,
            "iters_by_elems": TIMING_ITERS_BY_ELEMS,
            "metric": "median full-call CUDA-event latency (ms), golden and candidate interleaved per case",
        },
        "reason": "",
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
        geom = _case_geometry(case)
        row = {
            "case_id": cid,
            "N": geom["N"],
            "C": geom["C"],
            "rows": geom["rows"],
            "dtype": geom["dtype"],
            "reduction": geom["reduction"],
            "ignore_index": geom["ignore_index"],
            "golden_ms": None,
            "cand_ms": None,
            "speedup": None,
            "outputs_pass": False,
        }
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
        if check.get("outputs"):
            row["outputs"] = [
                {k: v for k, v in o.items() if k in ("name", "passed", "mere", "mare", "error")}
                for o in check["outputs"]
            ]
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

        # ---- Timing (only when the candidate call + output structure are ok)
        timing_ok = False
        if check.get("candidate_call_ok"):
            try:
                cpu_inputs, attrs = generate_case_inputs(case, reference, "official")
                timing_inputs = [_to_device_preserve(t) for t in cpu_inputs]
                baseline_inputs = [_to_device_preserve(t) for t in cpu_inputs]
                gold_fn = lambda: _call_reference(reference, timing_inputs, attrs)  # noqa: E731
                cand_fn = lambda: call_candidate(cand_func, timing_inputs, attrs)  # noqa: E731
                iters = timing_iters_for_elems(geom["elems"])
                with torch.no_grad():
                    gold_ms, cand_ms, raw = bench_interleaved(gold_fn, cand_fn, iters)
                mutated = any(
                    not torch.equal(a, b) for a, b in zip(timing_inputs, baseline_inputs)
                )
                if mutated:
                    row["outputs_pass"] = False
                    row["correctness"] = "failed"
                    row["error"] = "candidate mutated input tensors during execution"
                    result["failed_cases"].append(
                        {"case_id": cid, "suite": "official", "error": row["error"]}
                    )
                row["golden_ms"] = round(gold_ms, 6)
                row["cand_ms"] = round(cand_ms, 6)
                speedup = gold_ms / cand_ms if cand_ms > 0 else float("inf")
                row["speedup"] = round(speedup, 6)
                row["timing_iters"] = iters
                row["timing_raw_ms"] = {
                    "golden": [round(x, 6) for x in raw["golden_ms"]],
                    "cand": [round(x, 6) for x in raw["cand_ms"]],
                }
                timing_ok = True
                print(
                    f"[evaluate] case {cid:>2d} N={geom['N']:>7d} C={geom['C']:>5d} "
                    f"rows={geom['rows']:>7d} dtype={geom['dtype']:8s} red={geom['reduction']:4s} "
                    f"gold={gold_ms:8.4f}ms cand={cand_ms:8.4f}ms speedup={speedup:7.3f}x "
                    f"pass={row['outputs_pass']}"
                )
                if row["outputs_pass"] and timing_ok and math.isfinite(speedup) and cand_ms > 0:
                    speedups.append(speedup)
                    official_passed += 1
            except Exception as exc:  # noqa: BLE001 - timing failure
                row["outputs_pass"] = False
                row["correctness"] = "failed"
                row["error"] = f"timing failed: {type(exc).__name__}: {exc}"
                row["traceback"] = traceback.format_exc(limit=4)
                result["failed_cases"].append(
                    {"case_id": cid, "suite": "official", "error": row["error"]}
                )
                print(f"[evaluate] case {cid:>2d}: TIMING FAILED {row['error']}")
        else:
            print(
                f"[evaluate] case {cid:>2d} N={geom['N']:>7d} C={geom['C']:>5d} "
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
            print(f"[evaluate] supplementary case {case['case_id']}: PASS")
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

    # Score = geometric mean of golden_ms/cand_ms over the 20 official cases.
    if speedups:
        score = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    else:
        score = 0.0
    result["score"] = float(score) if math.isfinite(score) else 0.0
    result["timed_cases"] = len(speedups)

    official_ok = official_passed == len(doc["cases"])
    supplementary_ok = supplementary_passed == len(doc["supplementary"])
    timed_ok = len(speedups) == len(doc["cases"])
    failed_ok = len(result["failed_cases"]) == 0
    result["full_passed"] = bool(official_ok and supplementary_ok and timed_ok and failed_ok)
    result["status"] = "passed" if result["full_passed"] else "failed"
    result["checks"] = {
        "official_correctness": {"passed": official_passed, "total": len(doc["cases"])},
        "supplementary": {
            "passed": supplementary_passed,
            "total": len(doc["supplementary"]),
        },
        "timed_official": {"passed": len(speedups), "total": len(doc["cases"])},
        "failed_cases": {"count": len(result["failed_cases"])},
    }
    if result["full_passed"]:
        result["reason"] = (
            "20 official cases, geometric mean speedup vs CANNBench v2.1.1 golden "
            "PyTorch reference on Hygon BW1000"
        )
    else:
        result["reason"] = (
            f"FAILED: official {official_passed}/{len(doc['cases'])}, supplementary "
            f"{supplementary_passed}/{len(doc['supplementary'])}, timed "
            f"{len(speedups)}/{len(doc['cases'])}, failed_cases "
            f"{len(result['failed_cases'])}; score over {len(speedups)} timed official "
            f"cases; full_passed requires all 20 official + all "
            f"{len(doc['supplementary'])} supplementary cases to pass the strict "
            f"CANNBench relative_error criterion with no mutation/timing failures"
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
    parser = argparse.ArgumentParser(description="CrossEntropyLoss CANNBench-faithful task evaluator")
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True, help="path to candidate python file")
    parser.add_argument("--output", required=True, help="output directory")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA (HIP) device is required for CrossEntropyLoss task evaluation")
    if args.mode == "preflight":
        return run_preflight(args)
    return run_evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
