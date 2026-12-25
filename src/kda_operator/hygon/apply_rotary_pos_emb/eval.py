#!/usr/bin/env python3
"""Trusted task-mode evaluator for CANNBench v2.1.1 ApplyRotaryPosEmb on BW1000.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Semantics follow the CANNBench official-tasks v2.1.1 ApplyRotaryPosEmb operator
(https://cannbench.com/benchmarks/official-tasks/ApplyRotaryPosEmb?package_version=2.1.1):

  * rotate_half(x) = concat(-x[..., D/2:], x[..., :D/2])       (half)
    rotate_half(x) = stack([-x[..., 1::2], x[..., ::2]], -1)    (interleaved)
    y = x * cos + rotate_half(x) * sin
  * query/key: 4D, layout=0 -> (B,S,N,D), layout=1 -> (B,N,S,D), same shape.
  * cos/sin: (S, D/2) or (B, S, D/2), same shape; D even.
  * dtypes float16 / bfloat16 / float32; all four inputs share one dtype.
  * `reference.py` is the byte-identical frozen CANNBench golden.

Official input generation replicates CANNBench kernel_eval exactly:
  * DataGenerator.generate_input_tensors_from_case with eval_seed=0 and
    case_seed = (0 + int.from_bytes(sha256("level2/apply_rotary_pos_emb_<id>")[:8],
    "big") % 2**31) % 2**31;
  * finite uniform path: float64 rand * span + lo, clamp to dtype range, cast;
  * special paths: ["-inf","inf"] -> float32 rand base (rand*2-1), first/last
    5% set to -inf/+inf; ["nan","nan"] -> float32 base (rand*2-1) plus
    independent rand<0.5 NaN mask; [0,0] -> torch.full zeros (no RNG consumed);
  * then golden.get_input is called on the raw CPU tensors with proto input
    names + case attrs + skip2_exist=True, restoring the global RNG state
    around it.  Case 14 (all NaN) and case 15 (all zero) pass through; finite
    non-constant cos/sin are rebuilt as unit-circle (cos t, sin t) with
    torch.Generator seed 0.
Supplementary cases use explicit frozen generator specs and bypass get_input
(documented in cases.json / PROVENANCE.md).

Precision checking is a faithful port of CANNBench kernel_eval relative_error
(`compare.py` + `thresholds.py`) for float16/bfloat16/float32, including the
NaN/Inf handling, the overall MERE/MARE stage, and the small-value /
cancellation / normal three-way fallback with the native CPU reference.  The
effective pass/fail MERE threshold is the operator-level proto.yaml override
that official evaluator._get_merged_thresholds applies over the default table:
float16 0.01, bfloat16 0.01, float32 0.005 (MARE limit = 10 * threshold);
small-value and cancellation constants remain the thresholds.py defaults.

Contract checks (preflight and evaluate): 2-tuple of fresh contiguous CUDA
tensors matching golden shape/dtype, no aliasing with inputs/backings, inputs
unmutated, no writes outside non-contiguous input views/backings, fresh output
storage across calls, fresh values in the same storage, fresh TensorImpl
objects sharing storage (version-keyed caches), and execution on a non-default
CUDA stream.

Timing (evaluate only): interleaved full-call CUDA-event latency on fresh
deterministic inputs per official case; performance baseline = the pinned
community SOTA adapter `baseline.apply_rotary_pos_emb` (flash_attn 2.8.3
Triton `apply_rotary`, see baseline.py / baseline-notes.md) on the same device
inputs in original dtype; candidate = `candidate.apply_rotary_pos_emb`;
adaptive per-side iteration counts targeting ~50 ms batches; 7 interleaved
trials with alternating order; median.  The CANNBench golden-faithful PyTorch
`reference.apply_rotary_pos_emb` is also timed with the same protocol as a
diagnostic (`golden_ms` / `golden_speedup`) but is NOT the speedup
denominator and NOT a performance baseline.  Score = geometric mean of
baseline_ms / cand_ms over the 20 official cases; score is 0 unless
full_passed (all 20 official + all supplementary + all contract checks + all
20 timed with no mutation, post-timing verify and
fresh-values-at-official-shape check).
"""

import sys

sys.dont_write_bytecode = True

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
CPU_THREADS = 4

OP_NAME = "ApplyRotaryPosEmb"
FUNCTION_NAME = "apply_rotary_pos_emb"
OFFICIAL_CASE_PREFIX = "level2/apply_rotary_pos_emb"
# Correctness oracle kind (golden, diagnostic only for timing) and the
# performance-baseline kind (speedup denominator).  They are deliberately
# distinct so history/dashboard never mix SOTA-relative scores with
# golden-PyTorch-relative scores.
GOLDEN_REFERENCE_KIND = "dcu_cannbench_applyrotaryposemb_golden_v2.1.1"
REFERENCE_KIND = "dcu_cannbench_applyrotaryposemb_sota_flash_attn2.8.3_v2.1.1"
BASELINE_LABEL = (
    "flash_attn 2.8.3 apply_rotary (Triton) on Hygon BW1000 (full-call: "
    "layout/mode/rank mapping + output allocation; fallback to flag_gems 5.4.0 "
    "for D>256 or batch-varying 3D cos/sin; no golden fallback)"
)
BASELINE_SOURCE = (
    "flash_attn 2.8.3+das.opt1.dtk2604.torch290 "
    "flash_attn/ops/triton/rotary.py apply_rotary "
    "(sha256 fae316921d8385b8596116363de31667cc779436ee629d258ec8076183f73589); "
    "secondary flag_gems 5.4.0 (g6ed2f3907) "
    "fused/rotary_embedding.py apply_rotary_pos_emb "
    "(sha256 3921b115b70d211a70b4495ec33b16dd3cf23f3147b0e9ad6b552539bae918c7)"
)
GOLDEN_PRECISION = "fp64_cpu"
NATIVE_PRECISION = "native_cpu"
CHECKER = "relative_error"

# Integrity pins for imported, immutable reference/baseline artifacts in this
# directory.  reference.py is byte-identical to the official CANNBench v2.1.1
# golden.py; baseline.py is the frozen SOTA adapter, pinned by sha256.
REFERENCE_SHA256 = "1ca6534ef87e89bdbee87844866188e3d1bbb1fcd338e8ada7c0cdc4d7162f7a"
BASELINE_SHA256 = "bbf88c05ba13dde219cffe76cd210e9af793e02d041e7e0026a21913572227c7"
CASES_SHA256 = "f22a9fd12d438e18e756cfb28d2aa978f1367dd4d692ebb5540591f6924b15d1"

INPUT_NAMES = ("query", "key", "cos", "sin")
ATTR_DEFAULTS = {"layout": 0, "rotaryMode": "half"}
VALID_LAYOUTS = (0, 1)
VALID_MODES = ("half", "interleaved")

FLOAT_DTYPE_NAMES = ("float16", "bfloat16", "float32")
DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

# CANNBench kernel_eval/utils/thresholds.py values, verbatim.  "threshold" is
# the dtype default table value (used only for the ratio_floor scaling rule);
# the effective per-op pass/fail threshold comes from the operator proto.yaml
# override below, exactly as official kernel_eval evaluator._get_merged_thresholds
# merges op_info.precision_thresholds over the default table.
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

# Operator-level precision thresholds from the authoritative official
# /tmp/cann-bench/tasks/level2/apply_rotary_pos_emb/proto.yaml
# (precision_thresholds: float32 0.005, float16 0.01, bfloat16 0.01).
# Official kernel_eval evaluator._get_merged_thresholds merges these over the
# default PRECISION_THRESHOLDS table and passes them as custom_thresholds to
# compare_tensors, so they are the effective MERE threshold (MARE limit =
# 10 * threshold).  Small-value and cancellation constants are unaffected.
OP_PRECISION_THRESHOLDS = {
    "float16": 0.01,
    "bfloat16": 0.01,
    "float32": 0.005,
}

# CANNBench compare.py constants (dtype-independent).
_RELATIVE_ERROR_EPSILON = 1e-7
_MARE_THRESHOLD_MULTIPLIER = 10
_NORMAL_MARE_RATIO_LIMIT = 5.0
_NORMAL_MERE_RATIO_LIMIT = 1.5
_NORMAL_RATIO_REL_TOL = 1e-12
_MASKED_CHUNK = 1 << 22

# Timing settings (documented in PROVENANCE.md).
TIMING_TRIALS = 7
TIMING_TARGET_BATCH_MS = 50.0
TIMING_MAX_ITERS_BASE = 2000
TIMING_MAX_ITERS_CAND = 6000
TIMING_WARMUP_TARGET_MS = 100.0
TIMING_WARMUP_BASE_MIN = 2
TIMING_WARMUP_BASE_MAX = 8
TIMING_WARMUP_CAND_MIN = 3
TIMING_WARMUP_CAND_MAX = 12
PILOT_TARGET_MS = 10.0
PILOT_MAX_ITERS = 200

# Contract check rows (fresh_values x3 + large fresh_values + fresh_realloc x3
# + fresh_output x3 + non_default_stream).
CONTRACT_CHECKS = 11
CONTRACT_SHAPE = (4, 128, 8, 64)
CONTRACT_SHAPE_LARGE = (8, 512, 8, 64)
CONTRACT_STREAM_SHAPE = (8, 128, 8, 64)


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


class _NormalInfFailure:
    """Same payload/message as CANNBench compare.py `_NormalInfFailure`."""

    __slots__ = ("index", "ratio")

    def __init__(self, index, ratio):
        self.index = int(index)
        self.ratio = float(ratio)

    def to_dict(self):
        return {
            "index": self.index,
            # JSON has no NaN/Infinity literals; keep a readable non-finite repr.
            "ratio": self.ratio if math.isfinite(self.ratio) else str(self.ratio),
            "ratio_limit": _NORMAL_MARE_RATIO_LIMIT,
        }

    def format_error(self):
        return (
            "正常值域同精度参考 Inf 逐点比对失败: "
            f"index={self.index}, ratio={self.ratio!r} "
            f"(要求 <= {_NORMAL_MARE_RATIO_LIMIT})"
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
            return _NormalInfFailure(index=index, ratio=float(ratios[position]))
    return None


def compare_single_tensor(
    output, golden, native_output=None, dtype_name=None, threshold=None, name="output"
):
    """Faithful port of CANNBench ``_compare_single_tensor`` for float outputs.

    Args:
        output: candidate tensor (CPU copy); shape/contiguity are validated by
            the caller and again here before any device->host copy.
        golden: fp64 golden reference on CPU (untruncated fp64 oracle).
        native_output: same-precision reference on CPU (original dtype), or None.
        dtype_name: CANNBench dtype string; inferred from ``output.dtype`` if None.
        threshold: precision threshold; defaults to the operator-level proto.yaml
            override in ``OP_PRECISION_THRESHOLDS``.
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
        threshold = OP_PRECISION_THRESHOLDS[dtype_name]
    res = {
        "name": name,
        "passed": False,
        "dtype": dtype_name,
        "threshold": float(threshold),
        "mere": 0.0,
        "mare": 0.0,
        "max_diff": 0.0,
        "mean_diff": 0.0,
        "mismatch_count": 0,
        "total_count": 0,
        "small_value_passed": True,
        "small_value_error_count": 0,
        "small_value_cpu_error_count": 0,
        "small_value_total_count": 0,
        "cancel_passed": True,
        "cancel_error_count": 0,
        "cancel_cpu_error_count": 0,
        "cancel_total_count": 0,
        "normal_passed": True,
        "normal_total_count": 0,
        "normal_mare": 0.0,
        "normal_mere": 0.0,
        "normal_native_nan_mare": None,
        "normal_native_nan_mere": None,
        "normal_mare_ratio": None,
        "normal_mere_ratio": None,
        "normal_inf_failure_site": None,
        "error_msg": None,
    }

    def fail(msg):
        res["error_msg"] = msg
        return res

    # Shape check (metadata only).
    if tuple(output.shape) != tuple(golden.shape):
        return fail(f"形状不匹配: output={output.shape}, golden={golden.shape}")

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
                normal_inf_failure_site = point_failure.to_dict()
                normal_error_msg = point_failure.format_error()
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
# Generic helpers
# ---------------------------------------------------------------------------
def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def _rng_snapshot():
    try:
        return torch.get_rng_state()
    except Exception:  # pragma: no cover - defensive
        return None


def _rng_restore(state):
    if state is not None:
        try:
            torch.set_rng_state(state)
        except Exception:  # pragma: no cover - defensive
            pass


def _tensor_equal(a, b):
    """NaN-aware elementwise equality (torch.equal treats NaN != NaN)."""
    if a is None or b is None:
        return a is b
    if tuple(a.shape) != tuple(b.shape):
        return False
    if a.is_floating_point() and b.is_floating_point():
        same = (a == b) | (torch.isnan(a) & torch.isnan(b))
        return bool(same.all().item())
    return bool(torch.equal(a, b))


def device_info():
    try:
        import triton

        triton_version = getattr(triton, "__version__", None)
    except Exception:  # noqa: BLE001 - triton is optional for the evaluator
        triton_version = None
    try:
        props = torch.cuda.get_device_properties(DEVICE_INDEX)
        gcn_arch = getattr(props, "gcnArchName", None)
        total_memory = int(getattr(props, "total_memory", 0))
        multi_processor_count = int(getattr(props, "multi_processor_count", 0))
    except Exception:  # noqa: BLE001
        gcn_arch = None
        total_memory = None
        multi_processor_count = None
    try:
        name = torch.cuda.get_device_name(DEVICE_INDEX)
    except Exception:  # noqa: BLE001
        name = None
    visible = {}
    for key in ("HIP_VISIBLE_DEVICES", "DTK_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        visible[key] = os.environ.get(key)
    return {
        "name": name,
        "model": name,
        "device": name,
        "device_index": DEVICE_INDEX,
        "device_count": torch.cuda.device_count(),
        "gcn_arch": gcn_arch,
        "multi_processor_count": multi_processor_count,
        "total_memory_bytes": total_memory,
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "triton": triton_version,
        "visible_env": visible,
        "cpu_threads": CPU_THREADS,
        "hostname": os.uname().nodename if hasattr(os, "uname") else None,
    }


def checker_metadata():
    return {
        "operator": OP_NAME,
        "function": FUNCTION_NAME,
        "reference_kind": REFERENCE_KIND,
        "reference_path": "reference.py",
        "reference_sha256": REFERENCE_SHA256,
        "cases_sha256": CASES_SHA256,
        "baseline_kind": REFERENCE_KIND,
        "baseline_label": BASELINE_LABEL,
        "baseline_path": "baseline.py",
        "baseline_sha256": BASELINE_SHA256,
        "baseline_source": BASELINE_SOURCE,
        "baseline_mode": "sota_full_call",
        "golden_diagnostic_reference_kind": GOLDEN_REFERENCE_KIND,
        "golden_diagnostic_note": (
            "reference.py golden PyTorch is the correctness oracle only; its "
            "full-call latency is reported as golden_ms/golden_speedup "
            "diagnostic and is NOT the speedup denominator"
        ),
        "golden_precision": GOLDEN_PRECISION,
        # Effective pass/fail MERE threshold: operator proto.yaml override merged
        # over the kernel_eval default table by evaluator._get_merged_thresholds.
        "thresholds": {
            name: float(OP_PRECISION_THRESHOLDS[name]) for name in FLOAT_DTYPE_NAMES
        },
        "threshold_source": (
            "operator proto.yaml precision_thresholds (float32=0.005, "
            "float16=0.01, bfloat16=0.01), merged over kernel_eval default "
            "PRECISION_THRESHOLDS by evaluator._get_merged_thresholds; MARE limit "
            "= 10 * threshold"
        ),
        "default_thresholds": {
            name: float(DTYPE_CHECKER[name]["threshold"]) for name in FLOAT_DTYPE_NAMES
        },
        "small_value_cancel_constants": {
            name: {
                k: float(v)
                for k, v in DTYPE_CHECKER[name].items()
                if k != "threshold"
            }
            for name in FLOAT_DTYPE_NAMES
        },
        "eval_seed": EVAL_SEED,
        "official_case_id_prefix": OFFICIAL_CASE_PREFIX,
        "candidate_call": (
            "apply_rotary_pos_emb(query, key, cos, sin, layout=..., rotaryMode=...) "
            "on cuda:0 with original-dtype inputs"
        ),
        "value_range_restoration": (
            "cases 13/14 special value_range strings restored from official "
            "cases.yaml/cases.csv (-inf/inf/nan) because the JSON importer wrote null"
        ),
    }


def load_cases():
    return json.loads((HERE / "cases.json").read_text(encoding="utf8"))


def load_reference():
    path = HERE / "reference.py"
    spec = importlib.util.spec_from_file_location("applyrotaryposemb_reference", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for attr in ("apply_rotary_pos_emb", "get_input"):
        if not callable(getattr(module, attr, None)):
            raise RuntimeError(f"reference.py must define callable {attr}")
    return module


def load_baseline():
    """Load the pinned community SOTA baseline adapter (performance baseline)."""
    path = HERE / "baseline.py"
    spec = importlib.util.spec_from_file_location("applyrotaryposemb_baseline", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    func = getattr(module, "apply_rotary_pos_emb", None)
    if not callable(func):
        raise RuntimeError("baseline.py must define callable apply_rotary_pos_emb")
    return module, func


def load_candidate(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("applyrotaryposemb_candidate", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    func = getattr(module, "apply_rotary_pos_emb", None)
    if not callable(func):
        raise RuntimeError("candidate must define callable apply_rotary_pos_emb")
    return func


def verify_integrity():
    errors = []
    ref_path = HERE / "reference.py"
    cases_path = HERE / "cases.json"
    baseline_path = HERE / "baseline.py"
    if not ref_path.is_file():
        errors.append(f"missing reference.py at {ref_path}")
    else:
        digest = sha256_file(ref_path)
        if digest != REFERENCE_SHA256:
            errors.append(
                f"reference.py sha256 mismatch: got {digest}, pinned {REFERENCE_SHA256}"
            )
    if not cases_path.is_file():
        errors.append(f"missing cases.json at {cases_path}")
    else:
        digest = sha256_file(cases_path)
        if digest != CASES_SHA256:
            errors.append(
                f"cases.json sha256 mismatch: got {digest}, pinned {CASES_SHA256}"
            )
    if not baseline_path.is_file():
        errors.append(f"missing baseline.py at {baseline_path}")
    else:
        digest = sha256_file(baseline_path)
        if digest != BASELINE_SHA256:
            errors.append(
                f"baseline.py sha256 mismatch: got {digest}, pinned {BASELINE_SHA256}"
            )
    return errors


# ---------------------------------------------------------------------------
# Official input generation (faithful DataGenerator port) + get_input hook
# ---------------------------------------------------------------------------
def official_case_id_str(case):
    return f"{OFFICIAL_CASE_PREFIX}_{int(case['case_id'])}"


def official_seed(case):
    digest = hashlib.sha256(official_case_id_str(case).encode("utf8")).digest()
    deterministic_hash = int.from_bytes(digest[:8], byteorder="big") % (2 ** 31)
    return (EVAL_SEED + deterministic_hash) % (2 ** 31)


def _coerce_endpoint(val):
    """Port of DataGenerator._coerce_endpoint (YAML numeric strings -> float)."""
    if not isinstance(val, str):
        return val
    if val.strip().lower() in ("nan", "inf", "-inf", "+inf"):
        return val
    try:
        return float(val)
    except ValueError:
        return val


def _is_special_float(val):
    return isinstance(val, float) and (math.isnan(val) or math.isinf(val))


def _parse_range(value_range, dtype_str):
    """Port of DataGenerator._parse_range."""
    if value_range is None:
        return (0.0, 1.0)
    if isinstance(value_range, list):
        if len(value_range) >= 2:
            return (_coerce_endpoint(value_range[0]), _coerce_endpoint(value_range[1]))
        if len(value_range) == 1:
            v = _coerce_endpoint(value_range[0])
            return (v, v)
    v = _coerce_endpoint(value_range)
    return (v, v)


def _special_to_float(value):
    if isinstance(value, str):
        key = value.strip().lower()
        if key in ("inf", "+inf"):
            return float("inf")
        if key == "-inf":
            return float("-inf")
        if key == "nan":
            return float("nan")
    return float(value)


def _gen_special(shape, dtype, min_val, max_val, generator):
    """Port of DataGenerator._gen_special for the three official special cases."""
    min_f = _special_to_float(min_val)
    max_f = _special_to_float(max_val)

    if math.isnan(min_f) and math.isnan(max_f):
        # Case 14: two float32 rand draws; ~50% NaN mixed with U[-1, 1].
        rand_base = torch.rand(shape, dtype=torch.float32, generator=generator)
        tensor = (rand_base * 2 - 1).to(dtype)
        nan_rand = torch.rand(shape, dtype=torch.float32, generator=generator)
        nan_mask = nan_rand < 0.5
        tensor[nan_mask] = float("nan")
        return tensor

    if min_f == max_f and (math.isinf(min_f) or math.isinf(max_f)):
        return torch.full(shape, min_f, dtype=dtype)

    # Case 13: float32 rand base U[-1, 1] cast to dtype, first/last 5% = -inf/+inf.
    rand_base = torch.rand(shape, dtype=torch.float32, generator=generator)
    tensor = (rand_base * 2 - 1).to(dtype)
    finite_min = min_f if math.isfinite(min_f) else None
    finite_max = max_f if math.isfinite(max_f) else None
    if finite_min is not None or finite_max is not None:
        tensor = torch.clamp(tensor, min=finite_min, max=finite_max)
    flat = tensor.flatten()
    n = max(1, len(flat) // 20)
    if min_f == float("-inf"):
        flat[:n] = float("-inf")
    if max_f == float("inf"):
        flat[-n:] = float("inf")
    return tensor


def _gen_float(shape, dtype, min_val, max_val, generator):
    """Port of DataGenerator._gen_float finite uniform path (float64 intermediate)."""
    finfo = torch.finfo(dtype)
    dmin = finfo.min
    dmax = finfo.max
    min_val = max(min_val, dmin)
    max_val = min(max_val, dmax)
    range_val = max_val - min_val
    rand_f64 = torch.rand(shape, dtype=torch.float64, generator=generator)
    if math.isfinite(range_val):
        tensor_f64 = rand_f64 * range_val + min_val
    else:
        tensor_f64 = (1.0 - rand_f64) * min_val + rand_f64 * max_val
    tensor_f64 = torch.clamp(tensor_f64, dmin, dmax)
    return tensor_f64.to(dtype)


def _generate_input_tensor(shape, dtype_str, value_range, generator):
    """Port of DataGenerator.generate_input_tensor for float dtypes."""
    dtype = DTYPE_MAP[dtype_str]
    shape = tuple(int(x) for x in shape)
    min_val, max_val = _parse_range(value_range, dtype_str)
    if isinstance(min_val, str) or isinstance(max_val, str):
        return _gen_special(shape, dtype, min_val, max_val, generator)
    if _is_special_float(min_val) or _is_special_float(max_val):
        return _gen_special(shape, dtype, min_val, max_val, generator)
    if min_val == max_val:
        return torch.full(shape, float(min_val), dtype=dtype)
    return _gen_float(shape, dtype, float(min_val), float(max_val), generator)


def generate_official_raw_cpu(case):
    """Raw DataGenerator output for one official case (before get_input)."""
    seed = official_seed(case)
    gen = torch.Generator().manual_seed(seed)
    tensors = []
    for shape, dtype_str, value_range in zip(
        case["input_shape"], case["dtype"], case["value_range"]
    ):
        tensors.append(_generate_input_tensor(shape, dtype_str, value_range, gen))
    return tensors, seed


def apply_get_input(reference, raw_inputs, attrs):
    """Call golden.get_input on raw CPU tensors with proto names + attrs.

    Mirrors CANNBench evaluator: params = {input_name: tensor} + case attrs +
    skip2_exist=True.  Global RNG state is restored around the call.
    """
    params = {name: raw_inputs[i] for i, name in enumerate(INPUT_NAMES)}
    params.update(attrs)
    params["skip2_exist"] = True
    state = _rng_snapshot()
    try:
        result = reference.get_input(**params)
    finally:
        _rng_restore(state)
    if isinstance(result, tuple):
        result = list(result)
    if not isinstance(result, list) or len(result) != 4:
        raise RuntimeError(
            f"golden.get_input must return 4 tensors, got {type(result).__name__} "
            f"len={len(result) if hasattr(result, '__len__') else '?'}"
        )
    return result


# ---------------------------------------------------------------------------
# Supplementary input generation
# ---------------------------------------------------------------------------
def apply_ops(tensor, ops):
    """Apply metadata-only view ops to build a non-contiguous/offset view."""
    for op in ops:
        kind = op["op"]
        if kind == "transpose":
            tensor = tensor.transpose(int(op["dim0"]), int(op["dim1"]))
        elif kind == "permute":
            tensor = tensor.permute(*[int(d) for d in op["dims"]])
        elif kind == "slice":
            index = []
            for spec in op["slices"]:
                if spec is None:
                    index.append(slice(None))
                else:
                    index.append(
                        slice(spec.get("start"), spec.get("stop"), spec.get("step", 1))
                    )
            tensor = tensor[tuple(index)]
        elif kind == "offset_slice":
            flat = tensor.reshape(-1)
            start = int(op["offset"])
            tensor = flat[start:start + int(op["length"])]
        elif kind == "reshape":
            tensor = tensor.reshape(tuple(int(x) for x in op["shape"]))
        elif kind == "unsqueeze":
            tensor = tensor.unsqueeze(int(op["dim"]))
        else:
            raise ValueError(f"unsupported view op: {kind!r}")
    return tensor


def _values_tensor(values, dtype, shape):
    converted = []
    for v in values:
        if isinstance(v, str):
            key = v.strip().lower()
            if key in ("inf", "+inf"):
                converted.append(float("inf"))
            elif key == "-inf":
                converted.append(float("-inf"))
            elif key == "nan":
                converted.append(float("nan"))
            else:
                converted.append(float(v))
        else:
            converted.append(float(v))
    tensor = torch.tensor(converted, dtype=dtype)
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(
            f"values generator length {tensor.numel()} does not match shape {tuple(shape)}"
        )
    return tensor.reshape(tuple(shape))


def _generate_from_generator(shape, dtype, spec):
    """Deterministic tensor from one frozen supplementary generator spec."""
    kind = spec["type"]
    if kind == "uniform":
        lo, hi = float(spec["range"][0]), float(spec["range"][1])
        gen = torch.Generator().manual_seed(int(spec["seed"]))
        return _gen_float(tuple(shape), dtype, lo, hi, gen)
    if kind == "unit_circle":
        lo, hi = float(spec["theta_range"][0]), float(spec["theta_range"][1])
        gen = torch.Generator().manual_seed(int(spec["seed"]))
        rand = torch.rand(tuple(shape), dtype=torch.float64, generator=gen)
        theta = rand * (hi - lo) + lo
        value = torch.cos(theta) if spec["component"] == "cos" else torch.sin(theta)
        return value.to(dtype)
    if kind == "inf_range":
        gen = torch.Generator().manual_seed(int(spec["seed"]))
        return _gen_special(tuple(shape), dtype, "-inf", "inf", gen)
    if kind == "nan_mix":
        gen = torch.Generator().manual_seed(int(spec["seed"]))
        return _gen_special(tuple(shape), dtype, "nan", "nan", gen)
    if kind == "fill":
        raw = spec["value"]
        if isinstance(raw, str):
            value = _special_to_float(raw)
        else:
            value = float(raw)
        return torch.full(tuple(shape), value, dtype=dtype)
    if kind == "values":
        return _values_tensor(spec["values"], dtype, tuple(shape))
    if kind == "view":
        base = _generate_from_generator(
            tuple(int(x) for x in spec["base_shape"]), dtype, spec["base_generator"]
        )
        return apply_ops(base, spec["ops"])
    raise ValueError(f"unsupported generator type: {kind!r}")


def _validate_generator_spec(spec, where):
    if not isinstance(spec, dict) or "type" not in spec:
        raise ValueError(f"{where}: generator spec must be an object with 'type'")
    kind = spec["type"]
    if kind in ("uniform", "unit_circle", "inf_range", "nan_mix"):
        if not isinstance(spec.get("seed"), int):
            raise ValueError(f"{where}: {kind} generator requires integer 'seed'")
    if kind == "uniform":
        rng = spec.get("range")
        if not (isinstance(rng, list) and len(rng) == 2):
            raise ValueError(f"{where}: uniform requires 'range' [lo, hi]")
        if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in rng):
            raise ValueError(f"{where}: uniform range must be finite numbers")
    if kind == "unit_circle":
        if spec.get("component") not in ("cos", "sin"):
            raise ValueError(f"{where}: unit_circle requires component cos|sin")
        rng = spec.get("theta_range")
        if not (isinstance(rng, list) and len(rng) == 2):
            raise ValueError(f"{where}: unit_circle requires 'theta_range' [lo, hi]")
        if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in rng):
            raise ValueError(f"{where}: theta_range must be finite numbers")
    if kind == "fill":
        if "value" not in spec:
            raise ValueError(f"{where}: fill requires 'value'")
        raw = spec["value"]
        if isinstance(raw, str):
            if raw.strip().lower() not in ("nan", "inf", "-inf", "+inf"):
                raise ValueError(f"{where}: invalid fill string {raw!r}")
        elif not isinstance(raw, (int, float)):
            raise ValueError(f"{where}: fill value must be a number or special string")
    if kind == "values":
        if not isinstance(spec.get("values"), list):
            raise ValueError(f"{where}: values requires a list")
    if kind == "view":
        if not (isinstance(spec.get("base_shape"), list) and spec["base_shape"]):
            raise ValueError(f"{where}: view requires 'base_shape'")
        if not all(isinstance(x, int) and x >= 0 for x in spec["base_shape"]):
            raise ValueError(f"{where}: view base_shape must be non-negative ints")
        _validate_generator_spec(spec.get("base_generator"), where + ".base_generator")
        if not isinstance(spec.get("ops"), list):
            raise ValueError(f"{where}: view requires 'ops' list")
        for j, op in enumerate(spec["ops"]):
            if not isinstance(op, dict) or "op" not in op:
                raise ValueError(f"{where}.ops[{j}]: malformed op")
            if op["op"] not in (
                "transpose", "permute", "slice", "offset_slice", "reshape", "unsqueeze"
            ):
                raise ValueError(f"{where}.ops[{j}]: unsupported op {op['op']!r}")
    if kind not in (
        "uniform", "unit_circle", "inf_range", "nan_mix", "fill", "values", "view"
    ):
        raise ValueError(f"{where}: unsupported generator type {kind!r}")


def validate_supplementary_case(case):
    if not isinstance(case.get("case_id"), str):
        raise ValueError("supplementary case_id must be a string")
    if case.get("dtype") not in DTYPE_MAP:
        raise ValueError(f"supplementary case {case['case_id']}: bad dtype {case.get('dtype')!r}")
    if not isinstance(case.get("seed"), int):
        raise ValueError(f"supplementary case {case['case_id']}: requires integer 'seed'")
    attrs = dict(ATTR_DEFAULTS)
    raw_attrs = case.get("attrs") or {}
    if not isinstance(raw_attrs, dict):
        raise ValueError(f"supplementary case {case['case_id']}: attrs must be an object")
    for key, value in raw_attrs.items():
        if key not in ATTR_DEFAULTS:
            raise ValueError(f"supplementary case {case['case_id']}: unknown attr {key!r}")
        attrs[key] = value
    if attrs["layout"] not in VALID_LAYOUTS:
        raise ValueError(f"supplementary case {case['case_id']}: bad layout {attrs['layout']!r}")
    if attrs["rotaryMode"] not in VALID_MODES:
        raise ValueError(
            f"supplementary case {case['case_id']}: bad rotaryMode {attrs['rotaryMode']!r}"
        )
    inputs = case.get("inputs")
    if not isinstance(inputs, dict) or set(inputs) != set(INPUT_NAMES):
        raise ValueError(
            f"supplementary case {case['case_id']}: inputs must have exactly {INPUT_NAMES}"
        )
    for name in INPUT_NAMES:
        entry = inputs[name]
        if not isinstance(entry, dict):
            raise ValueError(f"supplementary case {case['case_id']}: {name} spec must be object")
        shape = entry.get("shape")
        if not (isinstance(shape, list) and shape and all(isinstance(x, int) and x >= 0 for x in shape)):
            raise ValueError(f"supplementary case {case['case_id']}: {name} shape must be ints")
        _validate_generator_spec(entry.get("generator"), f"{case['case_id']}.{name}")
    return attrs


def generate_supplementary_cpu_inputs(case):
    dtype = DTYPE_MAP[case["dtype"]]
    inputs, backings, ops_list = [], [], []
    for name in INPUT_NAMES:
        entry = case["inputs"][name]
        spec = entry["generator"]
        shape = tuple(int(x) for x in entry["shape"])
        if spec["type"] == "view":
            base = _generate_from_generator(
                tuple(int(x) for x in spec["base_shape"]), dtype, spec["base_generator"]
            )
            view = apply_ops(base, spec["ops"])
            if tuple(view.shape) != shape:
                raise ValueError(
                    f"supplementary case {case['case_id']} {name}: view shape "
                    f"{tuple(view.shape)} != declared {shape}"
                )
            inputs.append(view)
            backings.append(base)
            ops_list.append(list(spec["ops"]))
        else:
            tensor = _generate_from_generator(shape, dtype, spec)
            if tuple(tensor.shape) != shape:
                raise ValueError(
                    f"supplementary case {case['case_id']} {name}: shape "
                    f"{tuple(tensor.shape)} != declared {shape}"
                )
            inputs.append(tensor)
            backings.append(tensor)
            ops_list.append(None)
    return inputs, backings, ops_list


# ---------------------------------------------------------------------------
# Case geometry / validation / stats
# ---------------------------------------------------------------------------
def effective_attrs(case):
    attrs = dict(ATTR_DEFAULTS)
    raw = case.get("attrs") or {}
    if not isinstance(raw, dict):
        raise ValueError(f"case {case.get('case_id')}: attrs must be an object")
    for key, value in raw.items():
        if key not in ATTR_DEFAULTS:
            raise ValueError(f"case {case.get('case_id')}: unknown attr {key!r}")
        attrs[key] = value
    if attrs["layout"] not in VALID_LAYOUTS:
        raise ValueError(f"case {case.get('case_id')}: bad layout {attrs['layout']!r}")
    if attrs["rotaryMode"] not in VALID_MODES:
        raise ValueError(
            f"case {case.get('case_id')}: bad rotaryMode {attrs['rotaryMode']!r}"
        )
    return attrs


def validate_inputs(inputs, attrs, suite, case):
    cid = case.get("case_id")
    if not isinstance(inputs, (list, tuple)) or len(inputs) != 4:
        raise ValueError(f"{suite} case {cid}: expected 4 input tensors")
    q, k, cos, sin = inputs
    for name, t in zip(INPUT_NAMES, inputs):
        if not isinstance(t, torch.Tensor):
            raise ValueError(f"{suite} case {cid}: input {name} is not a tensor")
    dtype_name = str(q.dtype).replace("torch.", "")
    if dtype_name not in DTYPE_CHECKER:
        raise ValueError(f"{suite} case {cid}: unsupported input dtype {q.dtype}")
    if any(t.dtype != q.dtype for t in (k, cos, sin)):
        raise ValueError(f"{suite} case {cid}: all four inputs must share one dtype")
    if q.dim() != 4 or k.dim() != 4:
        raise ValueError(f"{suite} case {cid}: query/key must be 4D")
    if tuple(q.shape) != tuple(k.shape):
        raise ValueError(f"{suite} case {cid}: query/key shapes differ")
    layout = int(attrs["layout"])
    mode = attrs["rotaryMode"]
    if layout == 0:
        B, S, N, D = (int(x) for x in q.shape)
    else:
        B, N, S, D = (int(x) for x in q.shape)
    if D % 2 != 0:
        raise ValueError(f"{suite} case {cid}: head_dim {D} is not even")
    D2 = D // 2
    if cos.dim() not in (2, 3) or tuple(cos.shape) != tuple(sin.shape):
        raise ValueError(f"{suite} case {cid}: cos/sin must share a 2D or 3D shape")
    if cos.dim() == 2:
        if tuple(cos.shape) != (S, D2):
            raise ValueError(
                f"{suite} case {cid}: 2D cos/sin shape {tuple(cos.shape)} != {(S, D2)}"
            )
    else:
        if tuple(cos.shape) != (B, S, D2):
            raise ValueError(
                f"{suite} case {cid}: 3D cos/sin shape {tuple(cos.shape)} != {(B, S, D2)}"
            )
    q_numel = int(q.numel())
    input_numel = int(sum(t.numel() for t in inputs))
    return {
        "B": B,
        "S": S,
        "N": N,
        "D": D,
        "D2": D2,
        "layout": layout,
        "rotaryMode": mode,
        "input_dtype": dtype_name,
        "q_shape": [int(x) for x in q.shape],
        "k_shape": [int(x) for x in k.shape],
        "cos_shape": [int(x) for x in cos.shape],
        "cos_rank": int(cos.dim()),
        "input_shapes": [[int(x) for x in t.shape] for t in inputs],
        "output_numel": q_numel,
        "output_elements": 2 * q_numel,
        "input_numel": input_numel,
    }


def input_stats(cpu_inputs):
    stats = {}
    for name, t in zip(INPUT_NAMES, cpu_inputs):
        numel = int(t.numel())
        if numel == 0:
            stats[name] = {"numel": 0, "nan": 0, "posinf": 0, "neginf": 0, "zero": 0}
            continue
        stats[name] = {
            "numel": numel,
            "nan": int(torch.isnan(t).sum().item()),
            "posinf": int(torch.isposinf(t).sum().item()),
            "neginf": int(torch.isneginf(t).sum().item()),
            "zero": int((t == 0).sum().item()),
        }
    cos, sin = cpu_inputs[2], cpu_inputs[3]
    if (
        cos.dim() in (2, 3)
        and tuple(cos.shape) == tuple(sin.shape)
        and bool(torch.isfinite(cos).all().item())
        and bool(torch.isfinite(sin).all().item())
    ):
        c64 = cos.double()
        s64 = sin.double()
        err = float(((c64 * c64 + s64 * s64 - 1.0).abs()).max().item())
        stats["cos_sin_unit_circle_max_err"] = err if math.isfinite(err) else None
    else:
        stats["cos_sin_unit_circle_max_err"] = None
    return stats


# ---------------------------------------------------------------------------
# CPU / device preparation
# ---------------------------------------------------------------------------
def generate_cpu_case(case, suite, reference):
    if suite == "official":
        attrs = effective_attrs(case)
        raw, seed = generate_official_raw_cpu(case)
        inputs = apply_get_input(reference, raw, attrs)
        backings = list(inputs)
        ops_list = [None] * 4
    elif suite == "supplementary":
        attrs = validate_supplementary_case(case)
        inputs, backings, ops_list = generate_supplementary_cpu_inputs(case)
        seed = int(case["seed"])
    else:
        raise ValueError(f"unknown suite {suite!r}")
    geom = validate_inputs(inputs, attrs, suite, case)
    stats = input_stats(inputs)
    return {
        "cpu_inputs": inputs,
        "cpu_backings": backings,
        "ops": ops_list,
        "attrs": attrs,
        "geom": geom,
        "seed": seed,
        "input_stats": stats,
    }


def prepare_case(case, suite, reference):
    cpu = generate_cpu_case(case, suite, reference)
    dev_inputs, dev_backings = [], []
    for i in range(4):
        base_dev = cpu["cpu_backings"][i].to(DEVICE)
        ops = cpu["ops"][i]
        view_dev = apply_ops(base_dev, ops) if ops else base_dev
        if tuple(view_dev.shape) != tuple(cpu["cpu_inputs"][i].shape):
            raise RuntimeError(
                f"{suite} case {case.get('case_id')}: device view shape mismatch "
                f"for {INPUT_NAMES[i]}"
            )
        dev_backings.append(base_dev)
        dev_inputs.append(view_dev)
    cpu.update({"dev_inputs": dev_inputs, "dev_backings": dev_backings})
    return cpu


def call_candidate(func, dev_inputs, attrs):
    q, k, cos, sin = dev_inputs
    return func(
        q, k, cos, sin, layout=int(attrs["layout"]), rotaryMode=attrs["rotaryMode"]
    )


def call_reference(reference, tensors, attrs):
    q, k, cos, sin = tensors
    return reference.apply_rotary_pos_emb(
        q, k, cos, sin, layout=int(attrs["layout"]), rotaryMode=attrs["rotaryMode"]
    )


def call_baseline(baseline_func, dev_inputs, attrs):
    q, k, cos, sin = dev_inputs
    return baseline_func(
        q, k, cos, sin, layout=int(attrs["layout"]), rotaryMode=attrs["rotaryMode"]
    )


# ---------------------------------------------------------------------------
# Output contract validation / mutation helpers
# ---------------------------------------------------------------------------
def _storage_range(t):
    try:
        storage = t.untyped_storage()
        base = int(storage.data_ptr())
        nbytes = int(storage.nbytes())
    except Exception:  # pragma: no cover - fallback for exotic storage
        base = int(t.data_ptr())
        nbytes = int(t.numel() * t.element_size())
    return base, base + nbytes


def _storage_overlap(a, b):
    ar = _storage_range(a)
    br = _storage_range(b)
    if ar[1] <= ar[0] or br[1] <= br[0]:
        return False
    return ar[0] < br[1] and br[0] < ar[1]


def validate_candidate_output(cand_out, dev_inputs, dev_backings):
    """Validate output structure/identity; return (q_out, k_out, info, error)."""
    info = {
        "is_tuple": isinstance(cand_out, tuple),
        "num_outputs": len(cand_out) if isinstance(cand_out, (tuple, list)) else None,
        "q_out_contiguous": None,
        "k_out_contiguous": None,
        "q_out_aliasing": None,
        "k_out_aliasing": None,
    }
    if not isinstance(cand_out, tuple):
        return None, None, info, (
            f"candidate returned {type(cand_out).__name__}, expected a 2-tuple "
            "(query_out, key_out)"
        )
    if len(cand_out) != 2:
        return None, None, info, (
            f"candidate returned {len(cand_out)} outputs, expected 2 (query_out, key_out)"
        )
    q_out, k_out = cand_out[0], cand_out[1]
    errors = []
    if not isinstance(q_out, torch.Tensor):
        errors.append(f"query_out must be a torch.Tensor, got {type(q_out).__name__}")
    if not isinstance(k_out, torch.Tensor):
        errors.append(f"key_out must be a torch.Tensor, got {type(k_out).__name__}")
    if errors:
        return (
            q_out if isinstance(q_out, torch.Tensor) else None,
            k_out if isinstance(k_out, torch.Tensor) else None,
            info,
            " | ".join(errors),
        )

    target_device = torch.device(DEVICE)
    for name, out, inp in (("query_out", q_out, dev_inputs[0]), ("key_out", k_out, dev_inputs[1])):
        if tuple(out.shape) != tuple(inp.shape):
            errors.append(
                f"{name} shape mismatch: output={tuple(out.shape)}, expected={tuple(inp.shape)}"
            )
        if out.dtype != inp.dtype:
            errors.append(f"{name} dtype mismatch: expected {inp.dtype}, got {out.dtype}")
        if out.device != target_device:
            errors.append(f"{name} device {out.device} != {target_device}")
        contiguous = bool(out.is_contiguous())
        if name == "query_out":
            info["q_out_contiguous"] = contiguous
        else:
            info["k_out_contiguous"] = contiguous
        if not contiguous:
            errors.append(
                f"{name} is not contiguous: shape={tuple(out.shape)} stride={tuple(out.stride())}"
            )
        if out is inp:
            errors.append(f"{name} is the input tensor itself")
        alias = None
        for in_name, inp_t in zip(INPUT_NAMES, dev_inputs):
            if _storage_overlap(out, inp_t):
                alias = in_name
                break
        if alias is None:
            for in_name, base_t in zip(INPUT_NAMES, dev_backings):
                if _storage_overlap(out, base_t):
                    alias = in_name + " backing"
                    break
        if name == "query_out":
            info["q_out_aliasing"] = alias
        else:
            info["k_out_aliasing"] = alias
        if alias is not None:
            errors.append(
                f"{name} aliases input {alias} storage (output must be a fresh tensor, "
                "not a view wrapping an input)"
            )
    if errors:
        return q_out, k_out, info, " | ".join(errors)
    return q_out, k_out, info, None


def _compare_outputs(cand_cpu, g64, native, dtype_name, names=("query_out", "key_out")):
    results = []
    for out, g, n, nm in zip(cand_cpu, g64, native, names):
        results.append(
            compare_single_tensor(
                out,
                g,
                native_output=n,
                dtype_name=dtype_name,
                threshold=OP_PRECISION_THRESHOLDS[dtype_name],
                name=nm,
            )
        )
    return results


def _compare_summary(r):
    summary = {
        "name": r["name"],
        "dtype": r["dtype"],
        "passed": bool(r["passed"]),
        "threshold": r["threshold"],
        "mere": r["mere"],
        "mare": r["mare"],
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
    return summary


def _prepare_expected(reference, cpu_inputs, attrs):
    """Golden fp64 (all inputs upcast to float64) + native CPU (original dtype)."""
    g64_inputs = [t.double() for t in cpu_inputs]
    with torch.no_grad():
        g64 = list(call_reference(reference, g64_inputs, attrs))
        native = list(call_reference(reference, [t.clone() for t in cpu_inputs], attrs))
    for name, out in zip(("query_out", "key_out"), g64):
        if out.dtype != torch.float64:
            raise RuntimeError(f"golden fp64 {name} dtype is {out.dtype}, expected float64")
    for name, out in zip(("query_out", "key_out"), native):
        if out.dtype != cpu_inputs[0].dtype:
            raise RuntimeError(
                f"native cpu {name} dtype {out.dtype} != input dtype {cpu_inputs[0].dtype}"
            )
    if tuple(g64[0].shape) != tuple(cpu_inputs[0].shape):
        raise RuntimeError("golden fp64 query_out shape mismatch")
    if tuple(g64[1].shape) != tuple(cpu_inputs[1].shape):
        raise RuntimeError("golden fp64 key_out shape mismatch")
    return g64, native


def _call_validate_compare(
    cand_func, reference, dev_inputs, dev_backings, cpu_inputs, attrs, dtype_name,
    expected=None,
):
    """Call candidate once, validate structure, check mutation, compare to golden."""
    pristine = [t.clone() for t in dev_inputs]
    pristine_backings = []
    for i, b in enumerate(dev_backings):
        if b is dev_inputs[i]:
            pristine_backings.append(pristine[i])
        else:
            pristine_backings.append(b.clone())
    try:
        with torch.no_grad():
            out = call_candidate(cand_func, dev_inputs, attrs)
        torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001
        return False, f"candidate execution failed: {type(exc).__name__}: {exc}", None, None
    q_out, k_out, info, err = validate_candidate_output(out, dev_inputs, dev_backings)
    if err is not None:
        return False, err, out, info
    mut_errors = []
    for i, name in enumerate(INPUT_NAMES):
        if not _tensor_equal(dev_inputs[i], pristine[i]):
            mut_errors.append(f"candidate mutated input {name}")
        if dev_backings[i] is not dev_inputs[i] and not _tensor_equal(
            dev_backings[i], pristine_backings[i]
        ):
            mut_errors.append(f"candidate wrote outside input {name} view/backing")
    if mut_errors:
        return False, "; ".join(mut_errors), out, info
    if expected is None:
        g64, native = _prepare_expected(reference, cpu_inputs, attrs)
    else:
        g64, native = expected
    cand_cpu = [q_out.detach().to("cpu"), k_out.detach().to("cpu")]
    rq, rk = _compare_outputs(cand_cpu, g64, native, dtype_name)
    if not (rq["passed"] and rk["passed"]):
        parts = []
        if not rq["passed"]:
            parts.append("query_out: " + (rq.get("error_msg") or "mismatch"))
        if not rk["passed"]:
            parts.append("key_out: " + (rk.get("error_msg") or "mismatch"))
        return False, "; ".join(parts), out, {"compare": [_compare_summary(rq), _compare_summary(rk)]}
    return True, None, out, {"compare": [_compare_summary(rq), _compare_summary(rk)]}


# ---------------------------------------------------------------------------
# Correctness evaluation of one case
# ---------------------------------------------------------------------------
def _runtime_check_candidate(case, reference, suite, cand_func, hold_reference=False):
    """Run one case's correctness + contract checks against golden fp64 + native_cpu."""
    t0 = time.time()
    row = {
        "case_id": case.get("case_id"),
        "suite": suite,
        "dtype": None,
        "input_shapes": None,
        "numel": None,
        "seed": None,
        "attrs": None,
        "layout": None,
        "input_stats": None,
        "candidate_call_ok": False,
        "outputs_pass": False,
        "outputs": [],
        "identity": None,
        "structure_error": None,
        "mutation_errors": [],
        "error": None,
        "elapsed_s": 0.0,
    }
    try:
        prep = prepare_case(case, suite, reference)
    except Exception as exc:  # noqa: BLE001 - harness-side input failure
        row["error"] = f"input preparation failed: {type(exc).__name__}: {exc}"
        row["traceback"] = traceback.format_exc(limit=6)
        row["elapsed_s"] = round(time.time() - t0, 4)
        return row, None

    cpu_inputs = prep["cpu_inputs"]
    dev_inputs = prep["dev_inputs"]
    dev_backings = prep["dev_backings"]
    attrs = prep["attrs"]
    geom = prep["geom"]
    row["dtype"] = geom["input_dtype"]
    row["input_shapes"] = geom["input_shapes"]
    row["numel"] = geom["output_numel"]
    row["seed"] = prep["seed"]
    row["attrs"] = attrs
    row["layout"] = {
        "B": geom["B"], "S": geom["S"], "N": geom["N"], "D": geom["D"],
        "layout": geom["layout"], "rotaryMode": geom["rotaryMode"],
        "q_shape": geom["q_shape"], "cos_shape": geom["cos_shape"],
        "cos_rank": geom["cos_rank"],
    }
    row["input_stats"] = prep["input_stats"]

    try:
        g64, native = _prepare_expected(reference, cpu_inputs, attrs)
    except Exception as exc:  # noqa: BLE001 - reference failure is an evaluator error
        row["error"] = f"golden/reference execution failed: {type(exc).__name__}: {exc}"
        row["traceback"] = traceback.format_exc(limit=6)
        row["elapsed_s"] = round(time.time() - t0, 4)
        return row, None

    # Snapshot device inputs and backings before the candidate runs.
    pristine_dev = [t.clone() for t in dev_inputs]
    pristine_backings = []
    for i, b in enumerate(dev_backings):
        if b is dev_inputs[i]:
            pristine_backings.append(pristine_dev[i])
        else:
            pristine_backings.append(b.clone())

    try:
        with torch.no_grad():
            cand_out = call_candidate(cand_func, dev_inputs, attrs)
        torch.cuda.synchronize()
        row["candidate_call_ok"] = True
    except Exception as exc:  # noqa: BLE001 - report failure site
        row["error"] = f"candidate execution failed: {type(exc).__name__}: {exc}"
        row["traceback"] = traceback.format_exc(limit=6)
        row["elapsed_s"] = round(time.time() - t0, 4)
        return row, None

    q_out, k_out, info, structure_error = validate_candidate_output(
        cand_out, dev_inputs, dev_backings
    )
    row["identity"] = info
    if structure_error is not None:
        row["structure_error"] = structure_error
        row["error"] = structure_error
        row["elapsed_s"] = round(time.time() - t0, 4)
        return row, None

    mutation_errors = []
    for i, name in enumerate(INPUT_NAMES):
        if not _tensor_equal(dev_inputs[i], pristine_dev[i]):
            mutation_errors.append(f"candidate mutated input {name}")
        if dev_backings[i] is not dev_inputs[i] and not _tensor_equal(
            dev_backings[i], pristine_backings[i]
        ):
            mutation_errors.append(
                f"candidate wrote outside input {name} view/backing"
            )
    row["mutation_errors"] = mutation_errors

    cand_cpu = [q_out.detach().to("cpu"), k_out.detach().to("cpu")]
    rq, rk = _compare_outputs(cand_cpu, g64, native, geom["input_dtype"])
    row["outputs"] = [_compare_summary(rq), _compare_summary(rk)]
    outputs_pass = bool(rq["passed"] and rk["passed"] and not mutation_errors)
    row["outputs_pass"] = outputs_pass
    if not outputs_pass:
        parts = []
        if not rq["passed"]:
            parts.append("query_out: " + (rq.get("error_msg") or "mismatch"))
        if not rk["passed"]:
            parts.append("key_out: " + (rk.get("error_msg") or "mismatch"))
        parts.extend(mutation_errors)
        row["error"] = "; ".join(parts)

    refbundle = None
    if hold_reference:
        refbundle = {
            "cpu_inputs": cpu_inputs,
            "g64": g64,
            "native": native,
            "attrs": attrs,
            "geom": geom,
        }
    else:
        del g64, native
    del pristine_dev, pristine_backings, cand_cpu
    row["elapsed_s"] = round(time.time() - t0, 4)
    return row, refbundle


# ---------------------------------------------------------------------------
# Contract checks (fresh values / version-keyed cache / fresh output / stream)
# ---------------------------------------------------------------------------
def _make_contract_cpu_inputs(
    dtype_name, seed, shape=CONTRACT_SHAPE, layout=0, mode="half", cos_rank=2
):
    dtype = DTYPE_MAP[dtype_name]
    B, S, N, D = shape
    q_shape = (B, S, N, D) if layout == 0 else (B, N, S, D)
    cos_shape = (S, D // 2) if cos_rank == 2 else (B, S, D // 2)
    gen = torch.Generator().manual_seed(int(seed))
    q = _gen_float(q_shape, dtype, -1.0, 1.0, gen)
    k = _gen_float(q_shape, dtype, -1.0, 1.0, gen)
    theta = (torch.rand(cos_shape, generator=gen, dtype=torch.float64) * 2 - 1) * math.pi
    cos = torch.cos(theta).to(dtype)
    sin = torch.sin(theta).to(dtype)
    return [q, k, cos, sin], {"layout": layout, "rotaryMode": mode}


def _make_contract_dev_inputs(dtype_name, seed, shape=CONTRACT_SHAPE, layout=0, mode="half"):
    cpu_inputs, attrs = _make_contract_cpu_inputs(
        dtype_name, seed, shape=shape, layout=layout, mode=mode
    )
    dev = [t.to(DEVICE) for t in cpu_inputs]
    return cpu_inputs, dev, attrs


def _make_alt_cpu_inputs(geom, seed):
    """Fresh finite RoPE inputs with the same geometry/dtype as a case.

    Used after timing to replace the timing input values in place (same storage)
    and verify the candidate actually recomputes at the official shape.
    """
    dtype = DTYPE_MAP[geom["input_dtype"]]
    B, S, N, D = geom["B"], geom["S"], geom["N"], geom["D"]
    q_shape = (B, S, N, D) if geom["layout"] == 0 else (B, N, S, D)
    cos_shape = (S, D // 2) if geom["cos_rank"] == 2 else (B, S, D // 2)
    gen = torch.Generator().manual_seed(int(seed) % (2 ** 31))
    q = _gen_float(q_shape, dtype, -1.0, 1.0, gen)
    k = _gen_float(q_shape, dtype, -1.0, 1.0, gen)
    theta = (torch.rand(cos_shape, generator=gen, dtype=torch.float64) * 2 - 1) * math.pi
    cos = torch.cos(theta).to(dtype)
    sin = torch.sin(theta).to(dtype)
    return [q, k, cos, sin]


def _fresh_values_official_shape(reference, cand_func, timing_dev, geom, attrs, seed):
    """Replace timing-input values in place and verify the candidate recomputes.

    The timing input storage is overwritten with fresh deterministic values and
    fresh TensorImpl objects (``.data``, version 0) sharing that storage are
    passed to the candidate.  This catches pointer-keyed and version-keyed
    result caches / stale outputs at the exact official shape (the timing speedup
    would otherwise be inflated while the single correctness call still passed).
    """
    try:
        alt_cpu = _make_alt_cpu_inputs(geom, seed)
        alt_g64, alt_native = _prepare_expected(reference, alt_cpu, attrs)
        alt_ref = [t.to(DEVICE) for t in alt_cpu]
        for i in range(4):
            timing_dev[i].copy_(alt_ref[i])
        alt_inputs = [t.data for t in timing_dev]
        with torch.no_grad():
            alt_out = call_candidate(cand_func, alt_inputs, attrs)
        torch.cuda.synchronize()
        alt_q, alt_k, alt_info, alt_serr = validate_candidate_output(
            alt_out, alt_inputs, alt_inputs
        )
        if alt_serr is not None:
            return False, f"fresh-values check: {alt_serr}", None
        alt_mutated = [
            name
            for i, name in enumerate(INPUT_NAMES)
            if not _tensor_equal(timing_dev[i], alt_ref[i])
        ]
        if alt_mutated:
            return (
                False,
                "candidate mutated inputs during fresh-values check: "
                + ",".join(alt_mutated),
                None,
            )
        alt_cpu_out = [alt_q.detach().to("cpu"), alt_k.detach().to("cpu")]
        arq, ark = _compare_outputs(alt_cpu_out, alt_g64, alt_native, geom["input_dtype"])
        detail = {
            "outputs": [_compare_summary(arq), _compare_summary(ark)],
            "same_storage": True,
            "fresh_object_versions": [int(t._version) for t in alt_inputs],
        }
        if not (arq["passed"] and ark["passed"]):
            parts = []
            if not arq["passed"]:
                parts.append("query_out: " + (arq.get("error_msg") or "mismatch"))
            if not ark["passed"]:
                parts.append("key_out: " + (ark.get("error_msg") or "mismatch"))
            return (
                False,
                "fresh-values check at official shape failed: " + "; ".join(parts),
                detail,
            )
        return True, None, detail
    except Exception as exc:  # noqa: BLE001 - any failure is a failed check
        return (
            False,
            f"fresh-values check at official shape failed: {type(exc).__name__}: {exc}",
            None,
        )


def run_contract_checks(reference, cand_func):
    rows = []

    def add(name, fn):
        row = {"case": name, "passed": False, "error": None}
        try:
            detail = fn()
            row["passed"] = True
            if isinstance(detail, dict):
                row.update(detail)
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

    def _fresh_values(dtype_name, shape, seed_a, seed_b):
        cpu_a, dev, attrs = _make_contract_dev_inputs(dtype_name, seed_a, shape=shape)
        ok, err, _, _ = _call_validate_compare(
            cand_func, reference, dev, dev, cpu_a, attrs, dtype_name
        )
        if not ok:
            raise AssertionError("first call: " + err)
        # Replace the values in the SAME storage; same tensor objects are passed.
        cpu_b, _ = _make_contract_cpu_inputs(dtype_name, seed_b, shape=shape)
        for i in range(4):
            dev[i].copy_(cpu_b[i].to(DEVICE))
        ok, err, _, _ = _call_validate_compare(
            cand_func, reference, dev, dev, cpu_b, attrs, dtype_name
        )
        if not ok:
            raise AssertionError("after in-place input update: " + err)
        return {"shape": list(shape), "same_storage": True}

    def _fresh_realloc(dtype_name, shape, seed_a, seed_b):
        cpu_a, dev, attrs = _make_contract_dev_inputs(dtype_name, seed_a, shape=shape)
        ok, err, _, _ = _call_validate_compare(
            cand_func, reference, dev, dev, cpu_a, attrs, dtype_name
        )
        if not ok:
            raise AssertionError("first call: " + err)
        cpu_b, _ = _make_contract_cpu_inputs(dtype_name, seed_b, shape=shape)
        for i in range(4):
            dev[i].copy_(cpu_b[i].to(DEVICE))
        # Fresh TensorImpl objects over the same storage with version 0.
        fresh = [t.data for t in dev]
        same_storage = all(f.data_ptr() == d.data_ptr() for f, d in zip(fresh, dev))
        if not same_storage:
            raise AssertionError("internal: .data did not share storage")
        ok, err, _, _ = _call_validate_compare(
            cand_func, reference, fresh, fresh, cpu_b, attrs, dtype_name
        )
        if not ok:
            raise AssertionError("fresh TensorImpl after in-place update: " + err)
        return {
            "shape": list(shape),
            "same_storage": True,
            "fresh_object_versions": [int(f._version) for f in fresh],
        }

    def _fresh_output(dtype_name, shape, seed):
        cpu_a, dev, attrs = _make_contract_dev_inputs(dtype_name, seed, shape=shape)
        expected = _prepare_expected(reference, cpu_a, attrs)
        ok_a, err_a, out_a, _ = _call_validate_compare(
            cand_func, reference, dev, dev, cpu_a, attrs, dtype_name, expected=expected
        )
        if not ok_a:
            raise AssertionError("first call: " + err_a)
        ok_b, err_b, out_b, _ = _call_validate_compare(
            cand_func, reference, dev, dev, cpu_a, attrs, dtype_name, expected=expected
        )
        if not ok_b:
            raise AssertionError("second call: " + err_b)
        if out_a[0].untyped_storage().data_ptr() == out_b[0].untyped_storage().data_ptr():
            raise AssertionError(
                "two calls returned the same query_out storage (cached output buffer)"
            )
        if out_a[1].untyped_storage().data_ptr() == out_b[1].untyped_storage().data_ptr():
            raise AssertionError(
                "two calls returned the same key_out storage (cached output buffer)"
            )
        return {
            "shape": list(shape),
            "q_storage_ptrs": [
                out_a[0].untyped_storage().data_ptr(),
                out_b[0].untyped_storage().data_ptr(),
            ],
            "k_storage_ptrs": [
                out_a[1].untyped_storage().data_ptr(),
                out_b[1].untyped_storage().data_ptr(),
            ],
        }

    def _non_default_stream(seed_a, seed_b):
        dtype_name = "float16"
        cpu_a, dev, attrs = _make_contract_dev_inputs(
            dtype_name, seed_a, shape=CONTRACT_STREAM_SHAPE
        )
        cpu_b, _ = _make_contract_cpu_inputs(
            dtype_name, seed_b, shape=CONTRACT_STREAM_SHAPE
        )
        expected = _prepare_expected(reference, cpu_b, attrs)
        stream = torch.cuda.Stream(device=DEVICE_INDEX)
        with torch.cuda.stream(stream):
            for i in range(4):
                dev[i].copy_(cpu_b[i].to(DEVICE))
            with torch.no_grad():
                out = call_candidate(cand_func, dev, attrs)
            q_out, k_out, info, err = validate_candidate_output(out, dev, dev)
            if err is not None:
                raise AssertionError(err)
            out_cpu = [q_out.detach().to("cpu"), k_out.detach().to("cpu")]
            stream.synchronize()
        torch.cuda.synchronize()
        rq, rk = _compare_outputs(out_cpu, expected[0], expected[1], dtype_name)
        if not (rq["passed"] and rk["passed"]):
            parts = []
            if not rq["passed"]:
                parts.append("query_out: " + (rq.get("error_msg") or "mismatch"))
            if not rk["passed"]:
                parts.append("key_out: " + (rk.get("error_msg") or "mismatch"))
            raise AssertionError("non-default stream output mismatch: " + "; ".join(parts))
        mutated = [
            name
            for name, t in zip(INPUT_NAMES, dev)
            if not _tensor_equal(t, cpu_b[INPUT_NAMES.index(name)].to(DEVICE))
        ]
        if mutated:
            raise AssertionError("candidate mutated inputs on non-default stream: " + ",".join(mutated))
        return {"shape": list(CONTRACT_STREAM_SHAPE), "stream": "non-default"}

    for dtype_name in FLOAT_DTYPE_NAMES:
        add(
            f"fresh_values_{dtype_name}",
            lambda d=dtype_name: _fresh_values(d, CONTRACT_SHAPE, 77001, 77002),
        )
    add(
        "fresh_values_large_float16",
        lambda: _fresh_values("float16", CONTRACT_SHAPE_LARGE, 77301, 77302),
    )
    for dtype_name in FLOAT_DTYPE_NAMES:
        add(
            f"fresh_realloc_{dtype_name}",
            lambda d=dtype_name: _fresh_realloc(d, CONTRACT_SHAPE, 77101, 77102),
        )
    for dtype_name in FLOAT_DTYPE_NAMES:
        add(
            f"fresh_output_{dtype_name}",
            lambda d=dtype_name: _fresh_output(d, CONTRACT_SHAPE, 77201),
        )
    add("non_default_stream", lambda: _non_default_stream(77401, 77402))
    return rows


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
def _single_call_ms(fn):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end))


def _batch_ms(fn, iters):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end)) / max(int(iters), 1)


def _warmup(fn, min_calls, max_calls, target_ms):
    calls = 0
    start = time.perf_counter()
    while calls < max_calls:
        fn()
        calls += 1
        if calls >= min_calls and (time.perf_counter() - start) * 1000.0 >= target_ms:
            break
    torch.cuda.synchronize()
    return calls


def _pilot_ms(fn):
    one = max(_single_call_ms(fn), 1e-6)
    iters = int(round(PILOT_TARGET_MS / one))
    iters = max(1, min(PILOT_MAX_ITERS, iters))
    if iters <= 1:
        return one
    torch.cuda.synchronize()
    return _batch_ms(fn, iters)


def _plan_timing(base_pilot_ms, cand_pilot_ms):
    base_pilot_ms = max(float(base_pilot_ms), 1e-6)
    cand_pilot_ms = max(float(cand_pilot_ms), 1e-6)
    iters_base = int(round(TIMING_TARGET_BATCH_MS / base_pilot_ms))
    iters_base = max(1, min(TIMING_MAX_ITERS_BASE, iters_base))
    iters_cand = int(round(TIMING_TARGET_BATCH_MS / cand_pilot_ms))
    iters_cand = max(1, min(TIMING_MAX_ITERS_CAND, iters_cand))
    warmup_base = int(math.ceil(TIMING_WARMUP_TARGET_MS / base_pilot_ms))
    warmup_base = max(TIMING_WARMUP_BASE_MIN, min(TIMING_WARMUP_BASE_MAX, warmup_base))
    warmup_cand = int(math.ceil(TIMING_WARMUP_TARGET_MS / cand_pilot_ms))
    warmup_cand = max(TIMING_WARMUP_CAND_MIN, min(TIMING_WARMUP_CAND_MAX, warmup_cand))
    return {
        "iters_base": iters_base,
        "iters_cand": iters_cand,
        "warmup_base": warmup_base,
        "warmup_cand": warmup_cand,
        "base_pilot_ms": base_pilot_ms,
        "cand_pilot_ms": cand_pilot_ms,
    }


def _plan_baseline_timing(base_pilot_ms):
    """Adaptive plan for the SOTA baseline side (same ~50ms batch target)."""
    base_pilot_ms = max(float(base_pilot_ms), 1e-6)
    iters_base = int(round(TIMING_TARGET_BATCH_MS / base_pilot_ms))
    iters_base = max(1, min(TIMING_MAX_ITERS_BASE, iters_base))
    warmup_base = int(math.ceil(TIMING_WARMUP_TARGET_MS / base_pilot_ms))
    warmup_base = max(TIMING_WARMUP_BASE_MIN, min(TIMING_WARMUP_BASE_MAX, warmup_base))
    return {
        "iters_base": iters_base,
        "warmup_base": warmup_base,
        "base_pilot_ms": base_pilot_ms,
    }


def _bench_interleaved(base_fn, cand_fn, plan, trials=TIMING_TRIALS):
    """Interleave baseline (SOTA) and candidate with alternating order.

    ``plan`` has keys ``iters_base``, ``iters_cand``, ``warmup_base``,
    ``warmup_cand`` for the baseline and candidate sides.  Returns
    (median_baseline_ms, median_cand_ms, raw_samples).
    """
    for _ in range(plan["warmup_base"]):
        base_fn()
    for _ in range(plan["warmup_cand"]):
        cand_fn()
    torch.cuda.synchronize()
    base_samples, cand_samples = [], []
    for t in range(trials):
        if t % 2 == 0:
            base_samples.append(_batch_ms(base_fn, plan["iters_base"]))
            cand_samples.append(_batch_ms(cand_fn, plan["iters_cand"]))
        else:
            cand_samples.append(_batch_ms(cand_fn, plan["iters_cand"]))
            base_samples.append(_batch_ms(base_fn, plan["iters_base"]))
    return (
        statistics.median(base_samples),
        statistics.median(cand_samples),
        {"baseline_ms": base_samples, "cand_ms": cand_samples},
    )


def _bench_single_interleaved(fn, iters, warmup_calls, trials=TIMING_TRIALS):
    """Measure an auxiliary side (golden diagnostic) with the same protocol.

    Runs warmup then ``trials`` batches of ``iters`` calls and returns
    (median_ms, raw_samples).
    """
    for _ in range(warmup_calls):
        fn()
    torch.cuda.synchronize()
    samples = [_batch_ms(fn, iters) for _ in range(trials)]
    return statistics.median(samples), samples


def _timing_mutation_errors(dev_inputs, pristine_dev, dev_backings, pristine_backings):
    errors = []
    for i, name in enumerate(INPUT_NAMES):
        if not _tensor_equal(dev_inputs[i], pristine_dev[i]):
            errors.append(f"candidate mutated input {name} during timing")
        if dev_backings[i] is not dev_inputs[i] and not _tensor_equal(
            dev_backings[i], pristine_backings[i]
        ):
            errors.append(f"candidate wrote outside input {name} view/backing during timing")
    return errors


# ---------------------------------------------------------------------------
# Preflight / evaluate
# ---------------------------------------------------------------------------
def _integrity_failure(mode, digest, errors):
    n_official = 20
    message = "integrity check failed: " + "; ".join(errors)
    if mode == "preflight":
        payload = {
            "mode": "preflight",
            "status": "failed",
            "passed": 0,
            "total": n_official + CONTRACT_CHECKS,
            "official": {"passed": 0, "total": n_official},
            "supplementary": {"passed": 0, "total": 0, "failed_cases": []},
            "contract_checks": {
                "passed": 0, "total": CONTRACT_CHECKS, "rows": [], "failed_cases": [],
            },
            "failed_cases": [{"case_id": None, "suite": "integrity", "error": message}],
            "source_sha256": digest,
            "error": message,
            "reference_sha256_pinned": REFERENCE_SHA256,
            "baseline_sha256_pinned": BASELINE_SHA256,
            "cases_sha256_pinned": CASES_SHA256,
        }
        return payload, "preflight.json"
    payload = {
        "mode": "evaluate",
        "status": "failed",
        "full_passed": False,
        "score": 0.0,
        "raw_score": 0.0,
        "cases": [],
        "supplementary_cases": [],
        "failed_cases": [{"case_id": None, "suite": "integrity", "error": message}],
        "official": {"passed": 0, "total": n_official},
        "supplementary": {"passed": 0, "total": 0, "failed_cases": []},
        "contract_checks": {
            "passed": 0, "total": CONTRACT_CHECKS, "rows": [], "failed_cases": [],
        },
        "timed_cases": 0,
        "source_sha256": digest,
        "error": message,
        "reason": message,
        "reference_sha256_pinned": REFERENCE_SHA256,
        "baseline_sha256_pinned": BASELINE_SHA256,
        "cases_sha256_pinned": CASES_SHA256,
    }
    return payload, "result.json"


def _load_failure(mode, digest, message, n_official, n_supp):
    if mode == "preflight":
        payload = {
            "mode": "preflight",
            "status": "failed",
            "passed": 0,
            "total": n_official + n_supp + CONTRACT_CHECKS,
            "official": {"passed": 0, "total": n_official},
            "supplementary": {"passed": 0, "total": n_supp, "failed_cases": []},
            "contract_checks": {
                "passed": 0, "total": CONTRACT_CHECKS, "rows": [], "failed_cases": [],
            },
            "failed_cases": [{"case_id": None, "suite": "load", "error": message}],
            "source_sha256": digest,
            "error": message,
        }
        return payload, "preflight.json"
    payload = {
        "mode": "evaluate",
        "status": "failed",
        "full_passed": False,
        "score": 0.0,
        "raw_score": 0.0,
        "cases": [],
        "supplementary_cases": [],
        "failed_cases": [{"case_id": None, "suite": "load", "error": message}],
        "official": {"passed": 0, "total": n_official},
        "supplementary": {"passed": 0, "total": n_supp, "failed_cases": []},
        "contract_checks": {
            "passed": 0, "total": CONTRACT_CHECKS, "rows": [], "failed_cases": [],
        },
        "timed_cases": 0,
        "source_sha256": digest,
        "error": message,
        "reason": "candidate failed to load; no timing performed",
    }
    return payload, "result.json"


def _compact_fail(row, suite, cid):
    entry = {
        "case_id": cid,
        "suite": suite,
        "error": row.get("error") or row.get("structure_error") or "output mismatch",
    }
    if row.get("structure_error"):
        entry["structure_error"] = row["structure_error"]
    if row.get("mutation_errors"):
        entry["mutation_errors"] = row["mutation_errors"]
    if row.get("identity"):
        entry["identity"] = row["identity"]
    failed_outputs = [o for o in row.get("outputs", []) if not o.get("passed")]
    if failed_outputs:
        entry["outputs"] = failed_outputs
    if row.get("traceback"):
        entry["traceback"] = row["traceback"]
    return entry


def run_preflight(args):
    source_path = Path(args.source).resolve()
    output = Path(args.output)
    digest = sha256_file(source_path) if source_path.is_file() else ""
    started = time.time()

    integrity_errors = verify_integrity()
    if integrity_errors:
        payload, name = _integrity_failure("preflight", digest, integrity_errors)
        write_json(output / name, payload)
        print("[preflight] SUMMARY status=failed integrity: " + payload["error"])
        return 1

    doc = load_cases()
    n_official = len(doc["cases"])
    n_supp = len(doc["supplementary"])
    reference = load_reference()
    result = {
        "mode": "preflight",
        "status": "failed",
        "passed": 0,
        "total": n_official + n_supp + CONTRACT_CHECKS,
        "official": {"passed": 0, "total": n_official},
        "supplementary": {"passed": 0, "total": n_supp, "failed_cases": []},
        "contract_checks": {
            "passed": 0, "total": CONTRACT_CHECKS, "rows": [], "failed_cases": [],
        },
        "failed_cases": [],
        "cases": [],
        "source_sha256": digest,
        "eval_seed": EVAL_SEED,
        "device": device_info(),
        "checker": checker_metadata(),
    }
    try:
        cand_func = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        message = f"candidate load failed: {type(exc).__name__}: {exc}"
        result["error"] = message
        result["traceback"] = traceback.format_exc(limit=6)
        result["failed_cases"].append({"case_id": None, "suite": "load", "error": message})
        result["elapsed_s"] = round(time.time() - started, 3)
        write_json(output / "preflight.json", result)
        print("[preflight] SUMMARY status=failed candidate load failed: " + message)
        return 1

    for suite, cases in (("official", doc["cases"]), ("supplementary", doc["supplementary"])):
        for case in cases:
            cid = case["case_id"]
            row, _ = _runtime_check_candidate(case, reference, suite, cand_func)
            ok = bool(row.get("outputs_pass"))
            case_row = {
                "case_id": cid,
                "suite": suite,
                "passed": ok,
                "dtype": row.get("dtype"),
                "input_shapes": row.get("input_shapes"),
                "seed": row.get("seed"),
                "error": None if ok else (row.get("error") or "output mismatch"),
                "outputs": row.get("outputs", []),
                "input_stats": row.get("input_stats"),
                "elapsed_s": row.get("elapsed_s"),
            }
            result["cases"].append(case_row)
            if ok:
                result[suite]["passed"] += 1
                print(
                    f"[preflight] {suite:13s} {str(cid):>34s}: PASS "
                    f"({row.get('elapsed_s', 0.0):.2f}s)"
                )
            else:
                fail_entry = _compact_fail(row, suite, cid)
                result["failed_cases"].append(fail_entry)
                if suite == "supplementary":
                    result["supplementary"]["failed_cases"].append(fail_entry)
                print(
                    f"[preflight] {suite:13s} {str(cid):>34s}: FAIL "
                    f"{fail_entry['error']}"
                )

    contract_rows = run_contract_checks(reference, cand_func)
    result["contract_checks"]["rows"] = contract_rows
    result["contract_checks"]["total"] = len(contract_rows)
    result["contract_checks"]["passed"] = sum(1 for r in contract_rows if r["passed"])
    for row in contract_rows:
        if row["passed"]:
            print(f"[preflight] contract      {row['case']:>34s}: PASS")
        else:
            entry = {"case_id": row["case"], "suite": "contract", "error": row["error"]}
            result["failed_cases"].append(entry)
            result["contract_checks"]["failed_cases"].append(entry)
            print(f"[preflight] contract      {row['case']:>34s}: FAIL {row['error']}")

    official_ok = result["official"]["passed"] == n_official
    supplementary_ok = result["supplementary"]["passed"] == n_supp
    contract_ok = result["contract_checks"]["passed"] == result["contract_checks"]["total"]
    result["passed"] = (
        result["official"]["passed"]
        + result["supplementary"]["passed"]
        + result["contract_checks"]["passed"]
    )
    result["status"] = "passed" if (official_ok and supplementary_ok and contract_ok) else "failed"
    result["elapsed_s"] = round(time.time() - started, 3)
    write_json(output / "preflight.json", result)
    print(
        "[preflight] SUMMARY "
        f"status={result['status']} passed={result['passed']}/{result['total']} "
        f"official={result['official']['passed']}/{result['official']['total']} "
        f"supplementary={result['supplementary']['passed']}/{result['supplementary']['total']} "
        f"contract={result['contract_checks']['passed']}/{result['contract_checks']['total']} "
        f"failed_cases={len(result['failed_cases'])} elapsed_s={result['elapsed_s']} "
        f"source_sha256={digest[:16]}"
    )
    return 0 if result["status"] == "passed" else 1


def _case_row_base(case):
    return {
        "case_id": case["case_id"],
        "suite": "official",
        "note": case.get("note", ""),
        "case": f"case {case['case_id']}",
        "dtype": None,
        "shape": None,
        "input_shape": case.get("input_shape"),
        "input_dtype": None,
        "B": None,
        "S": None,
        "N": None,
        "D": None,
        "layout": None,
        "rotaryMode": None,
        "cos_shape": None,
        "cos_rank": None,
        "numel": None,
        "elements": None,
        "input_numel": None,
        "output_numel": None,
        "seed": None,
        "golden_ms": None,
        "baseline_ms": None,
        "cand_ms": None,
        "reference_us": None,
        "candidate_us": None,
        "speedup": None,
        "golden_speedup": None,
        "baseline_speedup": None,
        "baseline_path": None,
        "timing_iters": None,
        "timing_iters_cand": None,
        "timing_plan": None,
        "timing_raw_ms": None,
        "mutation_detected": False,
        "post_timing_verify": None,
        "fresh_values_official_shape": None,
        "timed": False,
        "outputs_pass": False,
        "correctness": "failed",
        "outputs": [],
        "input_stats": None,
        "error": None,
    }


def _fill_case_row(row, check):
    row["outputs_pass"] = bool(check.get("outputs_pass"))
    row["correctness"] = "passed" if row["outputs_pass"] else "failed"
    row["dtype"] = check.get("dtype")
    row["input_dtype"] = check.get("dtype")
    layout = check.get("layout") or {}
    row["shape"] = layout.get("q_shape")
    row["B"] = layout.get("B")
    row["S"] = layout.get("S")
    row["N"] = layout.get("N")
    row["D"] = layout.get("D")
    row["layout"] = layout.get("layout")
    row["rotaryMode"] = layout.get("rotaryMode")
    row["cos_shape"] = layout.get("cos_shape")
    row["cos_rank"] = layout.get("cos_rank")
    row["numel"] = check.get("numel")
    row["output_numel"] = check.get("numel")
    row["elements"] = check.get("numel")
    row["seed"] = check.get("seed")
    row["outputs"] = check.get("outputs", [])
    row["input_stats"] = check.get("input_stats")
    if check.get("error"):
        row["error"] = check["error"]
    if check.get("traceback"):
        row["traceback"] = check["traceback"]
    if check.get("mutation_errors"):
        row["mutation_errors"] = check["mutation_errors"]
    if check.get("identity"):
        row["identity"] = check["identity"]
    if check.get("structure_error"):
        row["structure_error"] = check["structure_error"]


def run_evaluate(args):
    source_path = Path(args.source).resolve()
    output = Path(args.output)
    digest = sha256_file(source_path) if source_path.is_file() else ""
    started = time.time()

    integrity_errors = verify_integrity()
    if integrity_errors:
        payload, name = _integrity_failure("evaluate", digest, integrity_errors)
        write_json(output / name, payload)
        print("[evaluate] SUMMARY status=failed integrity: " + payload["error"])
        return 1

    doc = load_cases()
    n_official = len(doc["cases"])
    n_supp = len(doc["supplementary"])
    reference = load_reference()
    result = {
        "mode": "evaluate",
        "status": "failed",
        "full_passed": False,
        "score": 0.0,
        "raw_score": 0.0,
        "score_definition": (
            "geometric mean of baseline_ms / cand_ms over the 20 official cases, "
            "where baseline_ms is the pinned community SOTA adapter "
            "baseline.apply_rotary_pos_emb (flash_attn 2.8.3 Triton apply_rotary, "
            "flag_gems 5.4.0 fallback for D>256/3D-cos); reported as score only "
            "when full_passed (all 20 official + all supplementary cases pass, "
            "all 11 contract checks pass, and all 20 official cases are timed "
            "with no mutation, post-timing verify and "
            "fresh-values-at-official-shape check); score is 0.0 otherwise. "
            "golden_ms / golden_speedup / golden_score (reference.py PyTorch, "
            "same protocol) are diagnostics only, not the score."
        ),
        "cases": [],
        "supplementary_cases": [],
        "failed_cases": [],
        "official": {"passed": 0, "total": n_official},
        "supplementary": {"passed": 0, "total": n_supp, "failed_cases": []},
        "contract_checks": {
            "passed": 0, "total": CONTRACT_CHECKS, "rows": [], "failed_cases": [],
        },
        "timed_cases": 0,
        "golden_score": 0.0,
        "baseline": {
            "label": BASELINE_LABEL,
            "reference_kind": REFERENCE_KIND,
            "path": "baseline.py",
            "sha256": BASELINE_SHA256,
            "source": BASELINE_SOURCE,
            "mode": "sota_full_call",
        },
        "reference_kind": REFERENCE_KIND,
        "source_sha256": digest,
        "eval_seed": EVAL_SEED,
        "device": device_info(),
        "checker": checker_metadata(),
        "timing": {
            "trials": TIMING_TRIALS,
            "target_batch_ms": TIMING_TARGET_BATCH_MS,
            "max_iters_base": TIMING_MAX_ITERS_BASE,
            "max_iters_cand": TIMING_MAX_ITERS_CAND,
            "warmup_target_ms": TIMING_WARMUP_TARGET_MS,
            "warmup_base_min": TIMING_WARMUP_BASE_MIN,
            "warmup_base_max": TIMING_WARMUP_BASE_MAX,
            "warmup_cand_min": TIMING_WARMUP_CAND_MIN,
            "warmup_cand_max": TIMING_WARMUP_CAND_MAX,
            "pilot_target_ms": PILOT_TARGET_MS,
            "pilot_max_iters": PILOT_MAX_ITERS,
            "iters_base_formula": "clamp(round(50 / base_pilot_ms), 1, 2000)",
            "iters_cand_formula": "clamp(round(50 / cand_pilot_ms), 1, 6000)",
            "metric": (
                "full-call CUDA-event latency (ms): one Python call includes "
                "dispatch, output allocation, kernel launches and any internal sync; "
                "per-trial per-call ms = event window over iters consecutive calls / "
                "iters; SOTA baseline and candidate interleaved per trial with "
                "alternating order; reported value = median of 7 trials; adaptive "
                "independent iters per side target ~50 ms batches"
            ),
            "baseline": (
                "pinned community SOTA baseline.apply_rotary_pos_emb called on the "
                "same cuda:0 inputs in original dtype: flash_attn 2.8.3 "
                "ops/triton/rotary.py apply_rotary (sha256 "
                "fae316921d8385b8596116363de31667cc779436ee629d258ec8076183f73589), "
                "flag_gems 5.4.0 apply_rotary_pos_emb (sha256 "
                "3921b115b70d211a70b4495ec33b16dd3cf23f3147b0e9ad6b552539bae918c7) for "
                "D>256 or batch-varying 3D cos/sin; full call includes layout "
                "mapping, output allocation and .contiguous() copies where needed"
            ),
            "baseline_kind": REFERENCE_KIND,
            "baseline_sha256": BASELINE_SHA256,
            "golden_diagnostic": (
                "reference.apply_rotary_pos_emb (CANNBench v2.1.1 golden PyTorch) "
                "is timed with the same CUDA-event protocol into golden_ms and "
                "golden_speedup for diagnostics only; it is the correctness oracle, "
                "not the speedup denominator (golden_kind=" + GOLDEN_REFERENCE_KIND + ")"
            ),
            "inputs": (
                "fresh deterministic inputs per official case: correctness inputs and "
                "timing inputs are independently regenerated from the same seed and "
                "verified equal before timing; inputs must be unmutated during timing"
            ),
            "post_timing_verify": (
                "after timing, one more candidate call on the timing inputs is "
                "structure-validated and compared to the golden fp64/native_cpu "
                "reference; a mismatch fails the case"
            ),
            "fresh_values_official_shape": (
                "after timing, the timing input storage is overwritten in place "
                "with fresh deterministic values and fresh TensorImpl objects "
                "(.data, version 0) sharing that storage are passed to the "
                "candidate; its outputs are compared to the golden fp64/native_cpu "
                "reference for those new values. This catches pointer-keyed and "
                "version-keyed result caches at the exact official shape"
            ),
            "device": "Hygon BW1000 (gfx936), 80 CUs, warp 64, torch 2.9.0 / HIP 6.3.26045",
        },
        "reason": "",
    }
    try:
        cand_func = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        message = f"candidate load failed: {type(exc).__name__}: {exc}"
        result["error"] = message
        result["traceback"] = traceback.format_exc(limit=6)
        result["failed_cases"].append({"case_id": None, "suite": "load", "error": message})
        result["reason"] = "candidate failed to load; no timing performed"
        result["elapsed_s"] = round(time.time() - started, 3)
        write_json(output / "result.json", result)
        print("[evaluate] SUMMARY status=failed candidate load failed: " + message)
        return 1

    try:
        _baseline_module, baseline_func = load_baseline()
    except Exception as exc:  # noqa: BLE001
        message = f"baseline load failed: {type(exc).__name__}: {exc}"
        result["error"] = message
        result["traceback"] = traceback.format_exc(limit=6)
        result["failed_cases"].append({"case_id": None, "suite": "load", "error": message})
        result["reason"] = "SOTA baseline failed to load; no timing performed"
        result["elapsed_s"] = round(time.time() - started, 3)
        write_json(output / "result.json", result)
        print("[evaluate] SUMMARY status=failed baseline load failed: " + message)
        return 1

    speedups = []
    golden_speedups = []
    official_passed = 0
    supplementary_passed = 0

    # ---- Official cases: correctness + timing -----------------------------
    for case in doc["cases"]:
        cid = case["case_id"]
        row = _case_row_base(case)
        check, refbundle = _runtime_check_candidate(
            case, reference, "official", cand_func, hold_reference=True
        )
        _fill_case_row(row, check)

        if check.get("candidate_call_ok") and not check.get("structure_error"):
            try:
                timing = prepare_case(case, "official", reference)
                timing_cpu = timing["cpu_inputs"]
                for i, name in enumerate(INPUT_NAMES):
                    if not _tensor_equal(timing_cpu[i], refbundle["cpu_inputs"][i]):
                        raise RuntimeError(
                            f"deterministic regeneration mismatch for input {name}"
                        )
                timing_dev = timing["dev_inputs"]
                timing_backings = timing["dev_backings"]
                attrs = timing["attrs"]
                pristine_dev = [t.clone() for t in timing_dev]
                pristine_backings = []
                for i, b in enumerate(timing_backings):
                    if b is timing_dev[i]:
                        pristine_backings.append(pristine_dev[i])
                    else:
                        pristine_backings.append(b.clone())

                baseline_fn = lambda: call_baseline(baseline_func, timing_dev, attrs)  # noqa: E731
                golden_fn = lambda: call_reference(reference, timing_dev, attrs)  # noqa: E731
                cand_fn = lambda: call_candidate(cand_func, timing_dev, attrs)  # noqa: E731

                with torch.no_grad():
                    # --- Performance baseline (SOTA) vs candidate, interleaved
                    _warmup(
                        baseline_fn, TIMING_WARMUP_BASE_MIN, TIMING_WARMUP_BASE_MAX,
                        TIMING_WARMUP_TARGET_MS,
                    )
                    _warmup(
                        cand_fn, TIMING_WARMUP_CAND_MIN, TIMING_WARMUP_CAND_MAX,
                        TIMING_WARMUP_TARGET_MS,
                    )
                    base_pilot = _pilot_ms(baseline_fn)
                    cand_pilot = _pilot_ms(cand_fn)
                    plan = _plan_timing(base_pilot, cand_pilot)
                    base_ms, cand_ms, raw = _bench_interleaved(
                        baseline_fn, cand_fn, plan
                    )
                    # --- Golden-faithful PyTorch diagnostic (same protocol)
                    golden_diag_ok = True
                    golden_diag_error = None
                    golden_ms = None
                    golden_raw = None
                    try:
                        _warmup(
                            golden_fn, TIMING_WARMUP_BASE_MIN, TIMING_WARMUP_BASE_MAX,
                            TIMING_WARMUP_TARGET_MS,
                        )
                        golden_pilot = _pilot_ms(golden_fn)
                        golden_plan = _plan_baseline_timing(golden_pilot)
                        golden_ms, golden_raw = _bench_single_interleaved(
                            golden_fn,
                            golden_plan["iters_base"],
                            golden_plan["warmup_base"],
                        )
                    except Exception as exc:  # noqa: BLE001
                        golden_diag_ok = False
                        golden_diag_error = f"{type(exc).__name__}: {exc}"

                # Post-timing: one more candidate call + mutation checks.
                post_ok = True
                post_error = None
                try:
                    with torch.no_grad():
                        post_out = call_candidate(cand_func, timing_dev, attrs)
                    torch.cuda.synchronize()
                    q_out, k_out, info, serr = validate_candidate_output(
                        post_out, timing_dev, timing_backings
                    )
                    if serr is not None:
                        post_ok, post_error = False, serr
                    else:
                        post_cpu = [
                            q_out.detach().to("cpu"),
                            k_out.detach().to("cpu"),
                        ]
                        rq, rk = _compare_outputs(
                            post_cpu,
                            refbundle["g64"],
                            refbundle["native"],
                            row["dtype"],
                        )
                        if not (rq["passed"] and rk["passed"]):
                            post_ok = False
                            parts = []
                            if not rq["passed"]:
                                parts.append("query_out: " + (rq.get("error_msg") or "mismatch"))
                            if not rk["passed"]:
                                parts.append("key_out: " + (rk.get("error_msg") or "mismatch"))
                            post_error = "post-timing output mismatch: " + "; ".join(parts)
                except Exception as exc:  # noqa: BLE001
                    post_ok = False
                    post_error = (
                        f"post-timing candidate call failed: {type(exc).__name__}: {exc}"
                    )

                # Original-input reference is no longer needed; free before the
                # fresh-values check (saves ~1.5 GB on the largest case).
                refbundle.pop("g64", None)
                refbundle.pop("native", None)

                timing_errors = _timing_mutation_errors(
                    timing_dev, pristine_dev, timing_backings, pristine_backings
                )
                mutated = bool(timing_errors)
                row["mutation_detected"] = mutated
                row["post_timing_verify"] = bool(post_ok)
                if mutated:
                    row["mutation_errors"] = timing_errors

                # Fresh-values check at the exact official shape (same storage).
                alt_ok, alt_error, alt_detail = _fresh_values_official_shape(
                    reference,
                    cand_func,
                    timing_dev,
                    {
                        "input_dtype": row["dtype"],
                        "B": row["B"],
                        "S": row["S"],
                        "N": row["N"],
                        "D": row["D"],
                        "layout": row["layout"],
                        "cos_rank": row["cos_rank"],
                    },
                    attrs,
                    official_seed(case) + 0x5EED,
                )
                row["fresh_values_official_shape"] = bool(alt_ok)
                if alt_detail is not None:
                    row["fresh_values_official_shape_detail"] = alt_detail
                if not alt_ok:
                    row["fresh_values_official_shape_error"] = alt_error

                if cand_ms <= 0 or not math.isfinite(cand_ms):
                    raise RuntimeError(f"non-positive/non-finite candidate latency {cand_ms!r}")
                if base_ms <= 0 or not math.isfinite(base_ms):
                    raise RuntimeError(f"non-positive/non-finite baseline latency {base_ms!r}")
                speedup = base_ms / cand_ms
                if not math.isfinite(speedup):
                    raise RuntimeError(f"non-finite speedup {speedup!r}")
                golden_speedup = None
                if golden_ms is not None and golden_ms > 0 and math.isfinite(golden_ms):
                    golden_speedup = golden_ms / cand_ms

                row["golden_ms"] = round(golden_ms, 6) if golden_ms is not None else None
                row["baseline_ms"] = round(base_ms, 6)
                row["cand_ms"] = round(cand_ms, 6)
                row["reference_us"] = (
                    round(golden_ms * 1000.0, 3) if golden_ms is not None else None
                )
                row["candidate_us"] = round(cand_ms * 1000.0, 3)
                row["speedup"] = round(speedup, 6)
                row["golden_speedup"] = (
                    round(golden_speedup, 6) if golden_speedup is not None else None
                )
                row["baseline_speedup"] = round(speedup, 6)
                row["baseline_path"] = "baseline.py"
                row["golden_diagnostic_ok"] = bool(golden_diag_ok)
                if golden_diag_error is not None:
                    row["golden_diagnostic_error"] = golden_diag_error
                row["timing_iters"] = plan["iters_base"]
                row["timing_iters_cand"] = plan["iters_cand"]
                row["timing_plan"] = {
                    "iters_base": plan["iters_base"],
                    "iters_cand": plan["iters_cand"],
                    "warmup_base": plan["warmup_base"],
                    "warmup_cand": plan["warmup_cand"],
                    "base_pilot_ms": round(plan["base_pilot_ms"], 6),
                    "cand_pilot_ms": round(plan["cand_pilot_ms"], 6),
                }
                row["timing_raw_ms"] = {
                    "baseline": [round(x, 6) for x in raw["baseline_ms"]],
                    "cand": [round(x, 6) for x in raw["cand_ms"]],
                }
                if golden_raw is not None:
                    row["timing_raw_ms"]["golden"] = [round(x, 6) for x in golden_raw]
                row["timed"] = True

                if mutated or not post_ok or not alt_ok:
                    row["outputs_pass"] = False
                    row["correctness"] = "failed"
                    problems = list(timing_errors)
                    if not post_ok:
                        problems.append(post_error or "post-timing verification failed")
                    if not alt_ok:
                        problems.append(alt_error or "fresh-values check failed")
                    row["error"] = "; ".join(problems)
                elif row["outputs_pass"]:
                    speedups.append(speedup)
                    if golden_speedup is not None:
                        golden_speedups.append(golden_speedup)
                golden_str = f"{golden_ms:9.4f}" if golden_ms is not None else "      n/a"
                print(
                    f"[evaluate] case {cid:>2d} {row['dtype']:>8s} "
                    f"q={row['shape']} base={base_ms:9.4f}ms gold={golden_str}ms "
                    f"cand={cand_ms:9.4f}ms speedup={speedup:7.3f}x "
                    f"vs_gold={(golden_speedup or 0.0):7.3f}x "
                    f"iters={plan['iters_base']}/{plan['iters_cand']} "
                    f"pass={row['outputs_pass']} post_ok={post_ok} fresh_ok={alt_ok} "
                    f"mutated={mutated}"
                )
                del timing_dev, timing_backings, pristine_dev, pristine_backings, timing
            except Exception as exc:  # noqa: BLE001 - timing failure
                row["outputs_pass"] = False
                row["correctness"] = "failed"
                row["error"] = f"timing failed: {type(exc).__name__}: {exc}"
                row["traceback"] = traceback.format_exc(limit=6)
                print(f"[evaluate] case {cid:>2d}: TIMING FAILED {row['error']}")

        if row["outputs_pass"]:
            official_passed += 1
        else:
            result["failed_cases"].append(_compact_fail(row, "official", cid))
            print(f"[evaluate] case {cid:>2d}: FAILED {row['error']}")
        result["cases"].append(row)
        result["official"] = {"passed": official_passed, "total": n_official}
        result["elapsed_s"] = round(time.time() - started, 3)
        del refbundle, check

    # ---- Supplementary cases: correctness + contract only -----------------
    for case in doc["supplementary"]:
        cid = case["case_id"]
        check, _ = _runtime_check_candidate(
            case, reference, "supplementary", cand_func
        )
        ok = bool(check.get("outputs_pass"))
        supp_row = {
            "case_id": cid,
            "suite": "supplementary",
            "purpose": case.get("purpose", ""),
            "note": case.get("note", ""),
            "seed": case.get("seed"),
            "dtype": check.get("dtype"),
            "attrs": check.get("attrs"),
            "input_shapes": check.get("input_shapes"),
            "passed": ok,
            "error": None if ok else (check.get("error") or "output mismatch"),
            "outputs": check.get("outputs", []),
            "input_stats": check.get("input_stats"),
            "elapsed_s": check.get("elapsed_s"),
        }
        for key in ("identity", "mutation_errors", "structure_error", "traceback"):
            if check.get(key):
                supp_row[key] = check[key]
        result["supplementary_cases"].append(supp_row)
        if ok:
            supplementary_passed += 1
            print(
                f"[evaluate] supplementary {str(cid):>44s}: PASS "
                f"({check.get('elapsed_s', 0.0):.2f}s)"
            )
        else:
            fail_entry = _compact_fail(check, "supplementary", cid)
            result["failed_cases"].append(fail_entry)
            result["supplementary"]["failed_cases"].append(fail_entry)
            print(
                f"[evaluate] supplementary {str(cid):>44s}: FAIL {fail_entry['error']}"
            )
        result["supplementary"]["passed"] = supplementary_passed
        result["elapsed_s"] = round(time.time() - started, 3)

    # ---- Contract checks ---------------------------------------------------
    contract_rows = run_contract_checks(reference, cand_func)
    result["contract_checks"]["rows"] = contract_rows
    result["contract_checks"]["total"] = len(contract_rows)
    result["contract_checks"]["passed"] = sum(1 for r in contract_rows if r["passed"])
    for row in contract_rows:
        if row["passed"]:
            print(f"[evaluate] contract {row['case']:>34s}: PASS")
        else:
            entry = {"case_id": row["case"], "suite": "contract", "error": row["error"]}
            result["failed_cases"].append(entry)
            result["contract_checks"]["failed_cases"].append(entry)
            print(f"[evaluate] contract {row['case']:>34s}: FAIL {row['error']}")

    # ---- Score -------------------------------------------------------------
    # Score = geometric mean of baseline_ms / cand_ms (pinned SOTA baseline).
    if speedups:
        raw_score = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    else:
        raw_score = 0.0
    result["raw_score"] = float(raw_score) if math.isfinite(raw_score) else 0.0
    if golden_speedups:
        raw_golden_score = math.exp(
            sum(math.log(s) for s in golden_speedups) / len(golden_speedups)
        )
        result["raw_golden_score"] = (
            float(raw_golden_score) if math.isfinite(raw_golden_score) else 0.0
        )
    else:
        result["raw_golden_score"] = 0.0

    official_ok = official_passed == n_official
    supplementary_ok = supplementary_passed == n_supp
    contract_ok = result["contract_checks"]["passed"] == result["contract_checks"]["total"]
    timed_ok = len(speedups) == n_official
    full_passed = bool(official_ok and supplementary_ok and contract_ok and timed_ok)
    result["full_passed"] = full_passed
    result["status"] = "passed" if full_passed else "failed"
    result["score"] = result["raw_score"] if full_passed else 0.0
    result["golden_score"] = result["raw_golden_score"] if full_passed else 0.0
    result["timed_cases"] = len(speedups)
    result["baseline"] = {
        "label": BASELINE_LABEL,
        "reference_kind": REFERENCE_KIND,
        "path": "baseline.py",
        "sha256": BASELINE_SHA256,
        "source": BASELINE_SOURCE,
        "mode": "sota_full_call",
    }
    result["reference_kind"] = REFERENCE_KIND
    result["checker"] = checker_metadata()
    result["checks"] = {
        "task_evaluate": {
            "status": "passed" if full_passed else "failed",
            "official": f"{official_passed}/{n_official}",
            "supplementary": f"{supplementary_passed}/{n_supp}",
            "contract": (
                f"{result['contract_checks']['passed']}/"
                f"{result['contract_checks']['total']}"
            ),
            "timed_cases": f"{len(speedups)}/{n_official}",
        }
    }
    if full_passed:
        result["reason"] = (
            f"20 official cases + {n_supp} supplementary cases + "
            f"{result['contract_checks']['total']} contract checks passed; score is the "
            "geometric mean of per-case speedups vs the pinned community SOTA baseline "
            "(baseline.apply_rotary_pos_emb: flash_attn 2.8.3 Triton apply_rotary, "
            "flag_gems 5.4.0 fallback for D>256/3D-cos; full-call on cuda:0, original "
            "dtype). golden_ms/golden_score are diagnostics only."
        )
    else:
        result["reason"] = (
            f"FAILED: official {official_passed}/{n_official}, supplementary "
            f"{supplementary_passed}/{n_supp}, contract "
            f"{result['contract_checks']['passed']}/{result['contract_checks']['total']}, "
            f"timed {len(speedups)}/{n_official}; raw_score over the timed+passing "
            "official cases is diagnostic only; score is 0.0 unless full_passed"
        )
    result["elapsed_s"] = round(time.time() - started, 3)
    write_json(output / "result.json", result)
    print(
        "[evaluate] SUMMARY "
        f"status={result['status']} full_passed={result['full_passed']} "
        f"score={result['score']:.6f} raw_score={result['raw_score']:.6f} "
        f"golden_score={result.get('golden_score', 0.0):.6f} "
        f"official={result['official']['passed']}/{result['official']['total']} "
        f"supplementary={result['supplementary']['passed']}/{result['supplementary']['total']} "
        f"contract={result['contract_checks']['passed']}/{result['contract_checks']['total']} "
        f"timed_cases={result['timed_cases']} elapsed_s={result['elapsed_s']} "
        f"source_sha256={digest[:16]}"
    )
    return 0 if full_passed else 1


def main():
    parser = argparse.ArgumentParser(
        description="ApplyRotaryPosEmb CANNBench-faithful task evaluator"
    )
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True, help="path to candidate python file")
    parser.add_argument("--output", required=True, help="output directory")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA (HIP) device is required for ApplyRotaryPosEmb task evaluation"
        )
    torch.cuda.set_device(DEVICE_INDEX)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(CPU_THREADS)
    try:
        if args.mode == "preflight":
            return run_preflight(args)
        return run_evaluate(args)
    finally:
        torch.set_num_threads(old_threads)


if __name__ == "__main__":
    sys.exit(main())
