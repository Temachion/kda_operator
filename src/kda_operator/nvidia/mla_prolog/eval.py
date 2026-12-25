#!/usr/bin/env python3
"""Trusted task-mode evaluator for the MlaProlog optimization task.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>   # writes <dir>/preflight.json
  python eval.py evaluate  --source <candidate.py> --output <dir>   # writes <dir>/result.json

Semantics follow CANNBench official-tasks v2.1.1 `level4/mla_prolog`:

  * Input generation mirrors `kernel_eval.data.data_generator.DataGenerator`
    for the frozen `cases.json` (which is a lossless conversion of the frozen
    v2.1.1 `cases.yaml`) and then calls `reference.get_input(**params)`.
  * Inputs are deterministic per case: for official case `case_id` (eval_seed=0)
        seed = int.from_bytes(sha256(f"level4/mla_prolog_{case_id}")[:8], "big") % 2**31
    Supplementary cases carry their own deterministic `seed` derived from
    sha256("supp_<index>").
  * Correctness mirrors CANNBench with golden_precision=fp64_cpu and
    checker=relative_error for dtype bfloat16:
        golden   = reference.mla_prolog on CPU fp64 inputs (exact fp64 math)
        native   = reference.mla_prolog on the same bf16 inputs moved to
                   cuda:0 (fp32 intermediates; same-device, same-precision
                   reference -- see "Deviation" below)
        candidate runs on cuda:0 with bf16 inputs and must return four
        contiguous bf16 CUDA tensors.
    Per-output acceptance is a faithful port of `kernel_eval.utils.compare`
    (`_compare_single_tensor` for float tensors, threshold = 2**-7 for
    bfloat16).

    Deviation from CANNBench official: CANNBench computes the same-precision
    `native` reference on CPU (golden runs on CPU there, candidate on NPU).
    On this CUDA task the candidate's fp32 accumulation noise differs from
    CPU torch fp32 by ~10-100x on the large-cancellation MlaProlog GEMMs, so
    even the golden reference executed on CUDA fails the small/cancel-region
    error-count comparison against the CPU native (cases 10 and 18).  We
    therefore compute `native_bf16` on cuda:0 -- the same device and precision
    class as the candidate -- while keeping `golden_fp64` on CPU as the exact
    truth.  This is a same-device, same-precision reference and still rejects
    bf16/fp16-rounded intermediates (verified: bf16 c_q fails cases 9, 13, 16,
    18).  See PROVENANCE.md for the full deviation record.
  * Timing is full-call CUDA-event latency on the same cuda:0 bf16 inputs:
    baseline = community-best MlaProlog full call from `baseline.py` (pinned
    prior optimized Triton candidate 8aa762e6; see PROVENANCE.md §5 and
    baseline.py), candidate = loaded `mla_prolog`.  Correctness oracle is
    unchanged (CANNBench v2.1.1 golden).  Warmup + interleaved batched trials,
    median reported.  Score = geometric mean of baseline_ms/cand_ms over the
    20 official cases.

Exit code is 0 only when the run is fully correct (all 20 official outputs
pass under the strict CANNBench criterion and all supplementary outputs pass).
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

INPUT_NAMES = [
    "token_x",
    "w_dq",
    "w_uq_qr",
    "w_uk",
    "w_dkv_kr",
    "rmsnorm_gamma_cq",
    "rmsnorm_gamma_ckv",
    "rope_sin",
    "rope_cos",
]
OUTPUT_NAMES = ["query", "query_rope", "c_kv", "k_rope"]

# CANNBench `relative_error` checker constants for dtype bfloat16
# (kernel_eval/utils/thresholds.py).
BF16_THRESHOLD = 2.0 ** -7          # PRECISION_THRESHOLDS['bfloat16']
BF16_SMALL_VALUE_THRESHOLD = 2.0 ** -8
BF16_SMALL_VALUE_ERROR = 2.0 ** -16
BF16_CANCEL_BOUNDARY = 2.0 ** -3
BF16_CANCEL_ZERO_THRESHOLD = 2.0 ** -3
_RELATIVE_ERROR_EPSILON = 1e-7
_MARE_THRESHOLD_MULTIPLIER = 10
_NORMAL_MARE_RATIO_LIMIT = 5.0
_NORMAL_MERE_RATIO_LIMIT = 1.5
_NORMAL_RATIO_REL_TOL = 1e-12
_MASKED_CHUNK = 1 << 22

# Fixed timing settings (documented in PROVENANCE.md).
TIMING_WARMUP = 10
TIMING_TRIALS = 7
TIMING_ITERS_BY_M = [  # (max_M, iters) applied in order
    (4, 50),
    (16, 40),
    (64, 30),
    (128, 20),
    (1 << 30, 15),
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


def _normal_inf_reference_failure(candidate_error, golden, native_output, mask, ratio_floor):
    """Per-block check for normal-region positions where the native reference is +/-Inf."""
    errors = candidate_error.reshape(-1)
    selected = mask.reshape(-1)
    maximum = float(torch.finfo(torch.bfloat16).max)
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
            gather(golden, indices).to(device="cpu", dtype=torch.bfloat16).double()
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


def compare_single_bf16(output, golden, threshold=BF16_THRESHOLD, native_output=None, name=""):
    """Faithful port of CANNBench ``_compare_single_tensor`` for bfloat16 outputs.

    Args:
        output: candidate tensor (bfloat16, any device); contiguity is checked
            before any device->host copy, like CANNBench.
        golden: golden reference, float64 on CPU (untruncated fp64 oracle).
        threshold: precision threshold, default 2**-7 for bfloat16.
        native_output: same-precision reference, bfloat16 on CPU (or None).
        name: output name for messages.

    Returns dict with ``passed``, ``mere``/``mare`` (CANNBench display values),
    overall/normal/small/cancel diagnostics and ``error_msg``.
    """
    res = {
        "name": name,
        "passed": False,
        "dtype": "bfloat16",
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

    target_dtype = output.dtype  # bfloat16 (enforced by caller)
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

    # Stage 2: fallback per-value-region criteria against native bf16 reference.
    mismatch_mask = relative_error > mare_threshold
    mismatch_mask[~valid_mask] = False
    mismatch_count = int(mismatch_mask.sum())
    del mismatch_mask

    small_value_threshold = BF16_SMALL_VALUE_THRESHOLD
    small_value_error = BF16_SMALL_VALUE_ERROR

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
    cancel_boundary = BF16_CANCEL_BOUNDARY
    cancel_zero_threshold = BF16_CANCEL_ZERO_THRESHOLD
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
    default_threshold = BF16_THRESHOLD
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
                relative_error, golden, native_output, native_inf_mask, ratio_floor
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
    doc = json.loads((HERE / "cases.json").read_text())
    return doc


def load_reference():
    spec = importlib.util.spec_from_file_location("mla_prolog_reference", str(HERE / "reference.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "mla_prolog", None)):
        raise RuntimeError("reference.py must define mla_prolog")
    if not callable(getattr(module, "get_input", None)):
        raise RuntimeError("reference.py must define get_input")
    return module


def load_baseline():
    """Load the community-best performance baseline adapter (timed denominator).

    The correctness oracle stays `reference.py` (CANNBench v2.1.1 golden); this
    module is the timed performance baseline (see PROVENANCE.md and baseline.py).
    Imported lazily by `run_evaluate` only, so `preflight` (correctness only)
    does not depend on the baseline.
    """
    base_path = HERE / "baseline.py"
    if not base_path.exists():
        raise RuntimeError(f"baseline.py missing at {base_path}")
    spec = importlib.util.spec_from_file_location("mla_prolog_baseline", str(base_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import baseline from {base_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "mla_prolog", None)
    if not callable(fn):
        raise RuntimeError("baseline.py must define mla_prolog")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("mla_prolog_candidate", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    func = getattr(module, "mla_prolog", None)
    if not callable(func):
        raise RuntimeError("candidate must define callable mla_prolog(...)")
    return func


def official_case_id_str(case):
    return f"level4/mla_prolog_{case['case_id']}"


def case_seed(case, suite):
    if suite == "supplementary":
        seed = case.get("seed")
        if seed is None:
            raise RuntimeError(f"supplementary case {case['case_id']} missing frozen seed")
        return int(seed)
    digest = hashlib.sha256(official_case_id_str(case).encode("utf-8")).digest()
    deterministic_hash = int.from_bytes(digest[:8], byteorder="big") % (2 ** 31)
    return (EVAL_SEED + deterministic_hash) % (2 ** 31)


def generate_case_inputs(case, reference, suite):
    """Mirror CANNBench input generation + get_input preprocessing.

    Returns (cpu_bf16_tensors[9], attrs).
    """
    seed = case_seed(case, suite)
    gen = torch.Generator()
    gen.manual_seed(seed)
    tensors = []
    for shape, dtype_str, value_range in zip(
        case["input_shape"], case["dtype"], case["value_range"]
    ):
        if dtype_str != "bfloat16":
            raise RuntimeError(f"unsupported frozen input dtype {dtype_str!r}")
        lo, hi = float(value_range[0]), float(value_range[1])
        t = (torch.rand(tuple(shape), dtype=torch.float64, generator=gen) * (hi - lo) + lo).to(
            torch.bfloat16
        )
        tensors.append(t)
    attrs = dict(case["attrs"])
    params = dict(zip(INPUT_NAMES, tensors))
    params.update(attrs)
    transformed = reference.get_input(**params)
    if isinstance(transformed, tuple):
        transformed = list(transformed)
    if not isinstance(transformed, (list, tuple)) or len(transformed) != len(INPUT_NAMES):
        raise RuntimeError("reference.get_input must return 9 tensors in golden signature order")
    return list(transformed), attrs


def case_geometry(case):
    shapes = [tuple(s) for s in case["input_shape"]]
    B, S, He = shapes[0]
    Hcq = shapes[1][1]
    N = int(case["attrs"]["n_heads"])
    D = shapes[3][1]
    Hckv = shapes[3][2]
    Dr = shapes[7][2]
    expected_shapes = [
        (B, S, N, Hckv),
        (B, S, N, Dr),
        (B, S, Hckv),
        (B, S, Dr),
    ]
    return {
        "B": int(B),
        "S": int(S),
        "He": int(He),
        "Hcq": int(Hcq),
        "N": int(N),
        "D": int(D),
        "Dr": int(Dr),
        "Hckv": int(Hckv),
        "M": int(B * S),
        "expected_shapes": expected_shapes,
    }


# ---------------------------------------------------------------------------
# Candidate invocation + correctness
# ---------------------------------------------------------------------------
def call_candidate(func, inputs, attrs):
    return func(
        inputs[0],
        inputs[1],
        inputs[2],
        inputs[3],
        inputs[4],
        inputs[5],
        inputs[6],
        inputs[7],
        inputs[8],
        n_heads=attrs["n_heads"],
        rmsnorm_epsilon_cq=attrs["rmsnorm_epsilon_cq"],
        rmsnorm_epsilon_ckv=attrs["rmsnorm_epsilon_ckv"],
    )


def validate_output_structure(cand_out, expected_shapes):
    """Return (tensors_or_None, error_or_None).

    Contract mirrors CANNBench: four bf16 outputs, correct shapes, contiguous,
    on cuda:0 (this is a CUDA kernel optimization task).
    """
    if isinstance(cand_out, torch.Tensor):
        outs = [cand_out]
    elif isinstance(cand_out, (tuple, list)):
        outs = list(cand_out)
    else:
        return None, (
            f"candidate returned {type(cand_out).__name__}, expected tuple/list of "
            f"{len(expected_shapes)} tensors"
        )
    if len(outs) != len(expected_shapes):
        return None, (
            f"输出数量不匹配: output={len(outs)}, golden={len(expected_shapes)}"
        )
    errors = []
    target_device = torch.device(DEVICE)
    for i, tensor in enumerate(outs):
        if not isinstance(tensor, torch.Tensor):
            errors.append(f"output[{i}] ({OUTPUT_NAMES[i]}) is {type(tensor).__name__}, not Tensor")
            continue
        if tensor.dtype != torch.bfloat16:
            errors.append(
                f"输出 dtype 不匹配: {OUTPUT_NAMES[i]} 期望 bfloat16，实际 "
                f"{str(tensor.dtype).replace('torch.', '')}"
            )
            continue
        if tuple(tensor.shape) != tuple(expected_shapes[i]):
            errors.append(
                f"output[{i}] ({OUTPUT_NAMES[i]}) shape {tuple(tensor.shape)} != "
                f"{tuple(expected_shapes[i])}"
            )
            continue
        if tensor.device != target_device:
            errors.append(
                f"output[{i}] ({OUTPUT_NAMES[i]}) device {tensor.device} != {target_device}"
            )
            continue
        if not tensor.is_contiguous():
            errors.append(
                f"输出内存布局非连续 (non-contiguous): {OUTPUT_NAMES[i]} shape="
                f"{tuple(tensor.shape)}, stride={tuple(tensor.stride())}"
            )
            continue
    if errors:
        return None, " | ".join(errors)
    return outs, None


def check_case(case, reference, suite, cancel_load=None):
    """Run one case's correctness check.

    Returns dict with: ok (all 4 outputs pass), structure_error, outputs
    (per-output compare summaries), candidate_call_ok, error, attrs, geometry,
    and if candidate_call_ok the raw CPU/GPU artifacts needed for timing are
    NOT kept here (evaluate re-runs golden timing itself).
    """
    t0 = time.time()
    geom = case_geometry(case)
    cpu_inputs, attrs = generate_case_inputs(case, reference, suite)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    # Golden fp64 (exact fp64 math on CPU).
    golden_fp64 = reference.mla_prolog(
        *[t.double() for t in cpu_inputs],
        n_heads=attrs["n_heads"],
        rmsnorm_epsilon_cq=attrs["rmsnorm_epsilon_cq"],
        rmsnorm_epsilon_ckv=attrs["rmsnorm_epsilon_ckv"],
    )
    # Same-precision reference computed on cuda:0 (the candidate's device).
    # Deviation from CANNBench official (which runs native on CPU); see the
    # module docstring and PROVENANCE.md.  Computed before the candidate call
    # so a mutating candidate cannot influence the reference tensors.
    dev_inputs = [t.to(DEVICE) for t in cpu_inputs]
    with torch.no_grad():
        native_bf16_dev = reference.mla_prolog(
            *dev_inputs,
            n_heads=attrs["n_heads"],
            rmsnorm_epsilon_cq=attrs["rmsnorm_epsilon_cq"],
            rmsnorm_epsilon_ckv=attrs["rmsnorm_epsilon_ckv"],
        )
    native_bf16 = [t.cpu() for t in native_bf16_dev]
    golden_fp64 = list(golden_fp64)
    native_bf16 = list(native_bf16)
    for g, n, exp in zip(golden_fp64, native_bf16, geom["expected_shapes"]):
        if tuple(g.shape) != tuple(exp):
            raise RuntimeError(f"reference output shape {tuple(g.shape)} != {tuple(exp)}")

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

    cand_out = None
    try:
        with torch.no_grad():
            cand_out = call_candidate(cancel_load, dev_inputs, attrs)
        torch.cuda.synchronize()
        out["candidate_call_ok"] = True
    except Exception as exc:  # noqa: BLE001 - report failure site
        out["error"] = f"candidate 执行失败: {type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc(limit=4)
        out["elapsed_s"] = time.time() - t0
        return out

    tensors, structure_error = validate_output_structure(cand_out, geom["expected_shapes"])
    if structure_error is not None:
        out["structure_error"] = structure_error
        out["error"] = structure_error
        out["elapsed_s"] = time.time() - t0
        return out

    all_passed = True
    for i, name in enumerate(OUTPUT_NAMES):
        r = compare_single_bf16(
            tensors[i], golden_fp64[i], threshold=BF16_THRESHOLD,
            native_output=native_bf16[i], name=name,
        )
        summary = {
            "name": name,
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
            all_passed = False
        out["outputs"].append(summary)

    out["outputs_pass"] = bool(all_passed)
    out["elapsed_s"] = time.time() - t0
    return out


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
def timing_iters_for_m(M):
    for max_m, iters in TIMING_ITERS_BY_M:
        if M <= max_m:
            return iters
    return TIMING_ITERS_BY_M[-1][1]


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
    return {
        "device": torch.cuda.get_device_name(DEVICE_INDEX),
        "device_index": DEVICE_INDEX,
        "compute_capability": ".".join(str(x) for x in torch.cuda.get_device_capability(DEVICE_INDEX)),
        "torch": torch.__version__,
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
        "golden_reference_device": "cpu_fp64",
        "native_reference_device": DEVICE,
        "checker": CHECKER,
        "threshold": BF16_THRESHOLD,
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
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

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
    baseline = load_baseline()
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
        "baseline_provenance": baseline.provenance(),
        "score_definition": (
            "geometric mean of baseline_ms / candidate_ms over the 20 official "
            "cases; baseline = community-best MlaProlog full call (baseline.py); "
            "correctness oracle remains CANNBench v2.1.1 golden (reference.py)"
        ),
        "device": torch.cuda.get_device_name(DEVICE_INDEX),
        "golden_precision": GOLDEN_PRECISION,
        "golden_reference_device": "cpu_fp64",
        "native_reference_device": DEVICE,
        "checker": CHECKER,
        "threshold": BF16_THRESHOLD,
        "eval_seed": EVAL_SEED,
        "timing": {
            "warmup": TIMING_WARMUP,
            "trials": TIMING_TRIALS,
            "iters_by_M": TIMING_ITERS_BY_M,
            "metric": "median full-call CUDA-event latency (ms), baseline (community-best) and candidate interleaved per case; correctness oracle = CANNBench golden",
            "torch_allow_tf32": False,
        },
        "reason": "",
        **device_info(),
    }

    used_seconds = 0.0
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

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t_start = time.time()
    speedups = []
    official_passed = 0
    supplementary_passed = 0

    # ---- Official cases: correctness + timing ----------------------------
    for case in doc["cases"]:
        cid = case["case_id"]
        geom = case_geometry(case)
        row = {
            "case_id": cid,
            "B": geom["B"],
            "S": geom["S"],
            "M": geom["M"],
            "N": geom["N"],
            "He": geom["He"],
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
        else:
            official_passed += 1

        # ---- Timing (only when the candidate call itself succeeded) ------
        if check.get("candidate_call_ok"):
            try:
                cpu_inputs, attrs = generate_case_inputs(case, reference, "official")
                timing_inputs = [t.to(DEVICE) for t in cpu_inputs]
                baseline_inputs = [t.to(DEVICE) for t in cpu_inputs]
                gold_fn = lambda: baseline.mla_prolog(  # noqa: E731
                    *timing_inputs,
                    n_heads=attrs["n_heads"],
                    rmsnorm_epsilon_cq=attrs["rmsnorm_epsilon_cq"],
                    rmsnorm_epsilon_ckv=attrs["rmsnorm_epsilon_ckv"],
                )
                cand_fn = lambda: call_candidate(cand_func, timing_inputs, attrs)  # noqa: E731
                iters = timing_iters_for_m(geom["M"])
                with torch.no_grad():
                    gold_ms, cand_ms, raw = bench_interleaved(gold_fn, cand_fn, iters)
                mutated = any(
                    not torch.equal(a, b) for a, b in zip(timing_inputs, baseline_inputs)
                )
                if mutated:
                    row["outputs_pass"] = False
                    row["correctness"] = "failed"
                    row["error"] = "candidate mutated input tensors during execution"
                    if row["outputs_pass"] is False and not any(
                        f.get("case_id") == cid and f.get("suite") == "official"
                        for f in result["failed_cases"]
                    ):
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
                if math.isfinite(speedup) and cand_ms > 0:
                    speedups.append(speedup)
                print(
                    f"[evaluate] case {cid:>2d} B={geom['B']:>3d} S={geom['S']:>2d} "
                    f"M={geom['M']:>3d} N={geom['N']:>3d} He={geom['He']} "
                    f"gold={gold_ms:8.4f}ms cand={cand_ms:8.4f}ms speedup={speedup:7.3f}x "
                    f"pass={row['outputs_pass']}"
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
                f"[evaluate] case {cid:>2d} B={geom['B']:>3d} S={geom['S']:>2d} "
                f"M={geom['M']:>3d} N={geom['N']:>3d} He={geom['He']} "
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
    result["full_passed"] = bool(official_ok and supplementary_ok)
    result["status"] = "passed" if result["full_passed"] else "failed"
    if result["full_passed"]:
        result["reason"] = (
            "20 official cases, geometric mean speedup vs community-best MlaProlog "
            "baseline (baseline.py, prior optimized Triton 8aa762e6); correctness "
            "oracle = CANNBench v2.1.1 golden PyTorch"
        )
    else:
        result["reason"] = (
            f"FAILED: official {official_passed}/{len(doc['cases'])}, supplementary "
            f"{supplementary_passed}/{len(doc['supplementary'])}; score over "
            f"{len(speedups)} timed official cases vs CANNBench v2.1.1 golden PyTorch "
            f"reference (fp32 intermediates); full_passed requires all 20 official + all "
            f"supplementary outputs to pass the strict CANNBench bfloat16 relative_error criterion"
        )
    used_seconds = time.time() - t_start
    result["elapsed_s"] = round(used_seconds, 3)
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
    parser = argparse.ArgumentParser(description="MlaProlog CANNBench-faithful task evaluator")
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True, help="path to candidate python file")
    parser.add_argument("--output", required=True, help="output directory")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device is required for MlaProlog task evaluation")
    if args.mode == "preflight":
        return run_preflight(args)
    return run_evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
