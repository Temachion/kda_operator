#!/usr/bin/env python3
"""Trusted task-mode evaluator for the Conv3DBackpropFilter optimization task.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>   # writes <dir>/preflight.json
  python eval.py evaluate  --source <candidate.py> --output <dir>   # writes <dir>/result.json

Semantics follow CANNBench official-tasks v2.1.1
`level3/conv_3d_backprop_filter` plus the HG-KDA local NVIDIA RTX 5090
adaptation documented in PROVENANCE.md.  This task is the local NVIDIA port
of the trusted Hygon BW1000 harness; only device / baseline / reason metadata
strings differ (evaluation logic is identical).

Operator contract (CANNBench v2.1.1 level3/conv_3d_backprop_filter):

    conv_3d_backprop_filter(x, grad, strides, pads, dilations,
                            groups=1, filter_size=None) -> Tensor y

  * x        : [N, C_in, D, H, W], float16 or bfloat16
  * grad     : [N, C_out, D_out, H_out, W_out], same dtype as x
  * strides  : 3 ints [stride_d, stride_h, stride_w]
  * pads     : 6 ints [D_front, D_back, H_top, H_bottom, W_left, W_right]
  * dilations: 3 ints [dilation_d, dilation_h, dilation_w]
  * groups   : int >= 1
  * filter_size : 5 ints [C_out, C_in/groups, K_d, K_h, K_w] (required)
  * y        : contiguous tensor of shape filter_size and dtype == x.dtype,
               on cuda:0, freshly allocated (must not alias an input).

The imported golden computes:
    x_padded = F.pad(x, (W_left, W_right, H_top, H_bottom, D_front, D_back))
    y = F.grad.conv3d_weight(x_padded, filter_size, grad,
                             stride=strides, padding=0, dilation=dilations,
                             groups=groups)
i.e. six-way asymmetric padding is applied before the zero-padded weight
gradient, and the reduction runs over N, D_out, H_out, W_out.

Official cases and input generation
-----------------------------------
`cases.json` is a byte-identical copy of the imported v2.1.1 `cases.json`
(sha256 pinned below).  The official input generator is bit-faithful to
`kernel_eval.data.data_generator.DataGenerator` with eval_seed=0:

    case_id_str = "level3/conv_3d_backprop_filter_<case_id>"
    seed = (0 + int.from_bytes(sha256(case_id_str)[:8], "big") % 2**31) % 2**31
    gen = torch.Generator().manual_seed(seed)

One generator is shared across x then grad, in proto order.  For each input
(float16/bfloat16 uniform `_gen_float`; value_range endpoints may be numeric
strings and are coerced to float like DataGenerator._coerce_endpoint):
    finfo = torch.finfo(dtype)
    lo = max(lo, finfo.min); hi = min(hi, finfo.max)
    if lo == hi: return torch.full(shape, lo, dtype)
    t = torch.rand(shape, dtype=torch.float64, generator=gen) * (hi - lo) + lo
    t = torch.clamp(t, finfo.min, finfo.max).to(dtype)

No `get_input` / `get_output` hook exists for this operator, so the raw draw is
passed unchanged (the golden signature accepts only x, grad and the 5 attrs).

Supplementary cases (correctness only) are frozen explicit specs in
`supplementary_cases.json`: float inputs x, grad are drawn from their frozen
per-input `value_range` with one `Generator(seed)` per case; layouts may request
non-contiguous views with last-dim stride 1 (row_pad, strided_pad) or dense
views with storage_offset > 0 (dense_offset) built from a sentinel-filled
backing tensor.  See PROVENANCE.md.

References and correctness semantics (CANNBench golden_precision=fp64_cpu,
native_precision=native_cpu, checker=relative_error)
------------------------------------------------------
  * golden_fp64: `reference.conv_3d_backprop_filter` on CPU copies of x, grad
    upcast to float64 (`tensor_to_fp64_cpu`); the golden has no oracle hook.
  * native_cpu : `reference.conv_3d_backprop_filter` on CPU copies in the
    original dtype (CANNBench's same-precision reference fallback; no
    `<op>_bench` hook exists, so native is the golden in case dtype).  All 20
    official cases run natively on CPU on the local torch 2.14.1; for
    cases 10, 11 and 20 the fp16 native output saturates to +/-inf exactly like
    the golden fp64 -> fp16 truncation, which the checker handles.
  * candidate  : loaded `conv_3d_backprop_filter` called by keyword on cuda:0
    with original-dtype inputs (including non-contiguous layouts / storage
    offsets for supplementary cases) under torch.no_grad().

The single output y is compared against golden_fp64 with the faithful port of
CANNBench `kernel_eval.utils.compare._compare_single_tensor` (relative_error
checker).  Per-dtype constants:
  float16:  threshold 2^-10, small_value 2^-11, small_error 2^-16,
            cancel_boundary 2^-5; bfloat16: 2^-7, 2^-8, 2^-16, 2^-3.
The full MERE/MARE + small-value / cancellation / normal three-way fallback
(with native_cpu), NaN/Inf handling and display logic are preserved.

Structural / mutation contract enforced in addition to the CANNBench value
checker:
  * candidate returns a single torch.Tensor on cuda:0 (not a tuple/list);
  * y.shape == tuple(filter_size), y.dtype == x.dtype (proto same_as x);
  * y.is_contiguous() (rejects view/transpose/expand wrappers);
  * y does not share storage with x or grad (fresh allocation);
  * x and grad (including the padded backing storage of non-contiguous
    supplementary views) are bit-unchanged by the call.
The candidate is called even before the CPU references are computed, so
structural or input-mutation failures are reported without paying for fp64
golden/native CPU work (the case fails on the contract; value diagnostics are
only produced for candidates that pass the contract).

Target
------
Local NVIDIA GeForce RTX 5090 (sm_120, 170 SMs), torch 2.14.1+cu130 /
CUDA 13.0, Triton 3.8.0.  All device code runs on the CUDA runtime under the
torch.cuda API; GPU runs are serialized externally with `flock` (see
task.json).

Timing
------
Full-call CUDA-event latency on cuda:0:
  * baseline : golden-faithful PyTorch device path
               `reference.conv_3d_backprop_filter(**inputs, **attrs)` on cuda:0
               with the same device inputs (includes the F.pad copy).  This is
               the only baseline available: the imported bundle has no
               evaluator and no `baseline_perf_us`; the CANNBench
               `tasks/metadata/910b2.json` per-case numbers are Ascend-910B2
               measurements, not comparable to the local NVIDIA RTX 5090.
  * candidate: the loaded `conv_3d_backprop_filter` on the same inputs.
Adaptive plan from pilots: iters_base = clamp(round(100/base_ms),1,32);
iters_cand = clamp(round(100/cand_ms),1,256); warmup bounds 3/10; 7
interleaved trials with alternating order; per-call ms = mean of per-call event
windows inside a trial; reported value = median of the 7 trials.  Candidate
compilation is excluded from timing by an untimed call before the pilot and
by the warmup calls.  Nonpositive/nonfinite event or pilot values are handled
defensively (retry, then wall-clock pilot, then fixed fallback) and a trial
whose per-call event windows are not all finite and nonnegative is retried;
a benchmark whose medians are not positive finite fails the case.
The golden-faithful baseline and a contract-conforming candidate are both pure
(they do not mutate x/grad), so no between-call restore copy is required;
input integrity is re-checked against pristine clones after the timed loops
(`timing_inputs_unchanged`).  Score = geometric mean of baseline_ms /
candidate_ms over the 20 official cases, reported only when full_passed is
true (20/20 official correctness+contract, all supplementary cases, all 20
timed).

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

HERE = Path(__file__).resolve().parent
DEVICE = "cuda:0"
DEVICE_INDEX = 0
EVAL_SEED = 0
GOLDEN_PRECISION = "fp64_cpu"
NATIVE_PRECISION = "native_cpu"
CHECKER = "relative_error"
OP_NAME = "Conv3DBackpropFilter"
FUNCTION_NAME = "conv_3d_backprop_filter"
OFFICIAL_CASE_PREFIX = "level3/conv_3d_backprop_filter"
CPU_THREADS = 128

# Integrity pins for imported, immutable reference artifacts in this directory.
CASES_SHA256 = "49afb977becf1102506611a260f707eb59fc35a94d71648932734f167790cdf5"
REFERENCE_SHA256 = "e0198ca577a8b86b0c896b65990329fe0d20c1c92f982460d73f1e7f6d0b1673"
SUPPLEMENTARY_SHA256 = "21f9523cf0d3ce4c886112963f865043fa05f58744aa04bf451511de02fda2ca"

# Proto input order (CANNBench conv_3d_backprop_filter signature).
INPUT_NAMES = ("x", "grad")
# Effective golden attributes (golden/proto defaults overlaid with case attrs).
ATTR_DEFAULTS = {
    "strides": [1, 1, 1],
    "pads": [0, 0, 0, 0, 0, 0],
    "dilations": [1, 1, 1],
    "groups": 1,
}
ATTR_NAMES = ("strides", "pads", "dilations", "groups", "filter_size")

FLOAT_DTYPE_NAMES = ("float16", "bfloat16")
DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

# CANNBench kernel_eval/utils/thresholds.py values, verbatim.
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
}

# Fixed timing settings (documented in PROVENANCE.md).
TIMING_TRIALS = 7
TIMING_TARGET_BATCH_MS = 100.0
TIMING_MAX_ITERS_BASE = 32
TIMING_MAX_ITERS_CAND = 256
TIMING_WARMUP_TARGET_MS = 100.0
TIMING_WARMUP_BASE_MAX = 3
TIMING_WARMUP_CAND_MAX = 10
TIMING_FALLBACK_PILOT_MS = 0.5

# Padding sentinel filling the unused region of strided supplementary layouts
# (exact in fp16/bf16).  A candidate that ignores strides reads 3.5 instead of
# the logical value and fails correctness; a candidate that writes into the
# padding region is caught by the backing checks.
_PAD_SENTINEL = 3.5

# Supplementary layout kinds (all keep the last-dim stride at 1).
_LAYOUT_KINDS = ("contiguous", "row_pad", "strided_pad", "dense_offset")


# CANNBench compare.py constants (dtype-independent).
_RELATIVE_ERROR_EPSILON = 1e-7
_MARE_THRESHOLD_MULTIPLIER = 10
_NORMAL_MARE_RATIO_LIMIT = 5.0
_NORMAL_MERE_RATIO_LIMIT = 1.5
_NORMAL_RATIO_REL_TOL = 1e-12
_MASKED_CHUNK = 1 << 22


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
        # Defaults mirror CANNBench CompareResult so early structural/NaN/Inf
        # failures carry the same fields and values as the real checker.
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
# Helper utilities
# ---------------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tensor_equal(a, b):
    """Value equality with NaNs treated as equal (shape/dtype/device must match)."""
    if a is None or b is None:
        return a is None and b is None
    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
        return a == b
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    if torch.equal(a, b):
        return True
    if a.is_floating_point():
        return bool(torch.all((a == b) | (torch.isnan(a) & torch.isnan(b))).item())
    return False


# ---------------------------------------------------------------------------
# Layout construction (non-contiguous views for supplementary cases)
# ---------------------------------------------------------------------------
def _normalize_layout_spec(raw_spec, name, shape):
    """Validate/normalize one supplementary layout spec."""
    if raw_spec is None:
        return {"kind": "contiguous"}
    if not isinstance(raw_spec, dict):
        raise RuntimeError(f"{name} layout spec must be an object, got {type(raw_spec).__name__}")
    kind = raw_spec.get("kind", "contiguous")
    if kind not in _LAYOUT_KINDS:
        raise RuntimeError(f"{name} unsupported layout kind {kind!r}; allowed {_LAYOUT_KINDS}")
    if kind == "contiguous":
        return {"kind": "contiguous"}
    if kind == "row_pad":
        pl = raw_spec.get("pad_left", 0)
        pr = raw_spec.get("pad_right", 0)
        if isinstance(pl, bool) or isinstance(pr, bool) or not isinstance(pl, int) or not isinstance(pr, int):
            raise RuntimeError(f"{name} row_pad pad_left/pad_right must be ints")
        if pl < 0 or pr < 0:
            raise RuntimeError(f"{name} row_pad pads must be >= 0")
        return {"kind": "row_pad", "pad_left": int(pl), "pad_right": int(pr)}
    if kind == "strided_pad":
        d = raw_spec.get("dim")
        pl = raw_spec.get("pad_left", 0)
        pr = raw_spec.get("pad_right", 0)
        if isinstance(d, bool) or not isinstance(d, int):
            raise RuntimeError(f"{name} strided_pad dim must be an int")
        if isinstance(pl, bool) or isinstance(pr, bool) or not isinstance(pl, int) or not isinstance(pr, int):
            raise RuntimeError(f"{name} strided_pad pad_left/pad_right must be ints")
        if not (0 <= d < len(shape) - 1):
            raise RuntimeError(
                f"{name} strided_pad dim={d} must be in [0, {len(shape) - 1}) "
                "(last dim uses row_pad so the last-dim stride stays 1)"
            )
        if pl < 0 or pr < 0:
            raise RuntimeError(f"{name} strided_pad pads must be >= 0")
        return {"kind": "strided_pad", "dim": int(d), "pad_left": int(pl), "pad_right": int(pr)}
    if kind == "dense_offset":
        off = raw_spec.get("offset")
        if isinstance(off, bool) or not isinstance(off, int) or off < 1:
            raise RuntimeError(f"{name} dense_offset offset must be a positive int")
        return {"kind": "dense_offset", "offset": int(off)}
    raise RuntimeError(f"{name} unsupported layout kind {kind!r}")


def _layout_backing_shape(shape, spec):
    kind = spec["kind"]
    if kind == "contiguous":
        return tuple(shape)
    if kind == "row_pad":
        return tuple(shape[:-1]) + (int(shape[-1]) + spec["pad_left"] + spec["pad_right"],)
    if kind == "strided_pad":
        sh = list(shape)
        sh[spec["dim"]] += spec["pad_left"] + spec["pad_right"]
        return tuple(sh)
    if kind == "dense_offset":
        return (int(shape[0]) + spec["offset"],) + tuple(shape[1:])
    raise RuntimeError(f"unsupported layout kind {kind!r}")


def _layout_slice(backing, spec, shape):
    kind = spec["kind"]
    if kind == "contiguous":
        return backing
    if kind == "row_pad":
        pl = spec["pad_left"]
        return backing[..., pl:pl + int(shape[-1])]
    if kind == "strided_pad":
        idx = [slice(None)] * len(shape)
        d = spec["dim"]
        idx[d] = slice(spec["pad_left"], spec["pad_left"] + int(shape[d]))
        return backing[tuple(idx)]
    if kind == "dense_offset":
        off = spec["offset"]
        return backing[off:off + int(shape[0])]
    raise RuntimeError(f"unsupported layout kind {kind!r}")


def _layout_pair(base, spec, device=None):
    """Build (view, backing, info) for a frozen layout spec.

    `backing` is the full allocation (sentinel-filled outside the logical view);
    `view` is the logical tensor.  With device=None both are CPU tensors; with
    device=DEVICE the backing is moved to the device and the view is re-sliced
    there, preserving strides/storage_offset.
    """
    spec = spec or {"kind": "contiguous"}
    shape = tuple(int(s) for s in base.shape)
    kind = spec["kind"]
    if kind == "contiguous":
        cpu_view = base.contiguous()
        cpu_backing = cpu_view
    else:
        cpu_backing = torch.full(
            _layout_backing_shape(shape, spec), _PAD_SENTINEL, dtype=base.dtype
        )
        cpu_view = _layout_slice(cpu_backing, spec, shape)
        cpu_view.copy_(base)
    info = {
        "kind": kind,
        "shape": list(shape),
        "stride": [int(s) for s in cpu_view.stride()],
        "storage_offset": int(cpu_view.storage_offset()),
        "is_contiguous": bool(cpu_view.is_contiguous()),
    }
    if kind != "contiguous":
        info["backing_shape"] = list(cpu_backing.shape)
    if device is None:
        return cpu_view, cpu_backing, info
    dev_backing = cpu_backing.to(device)
    dev_view = _layout_slice(dev_backing, spec, shape) if kind != "contiguous" else dev_backing
    return dev_view, dev_backing, info


# ---------------------------------------------------------------------------
# Case loading / validation
# ---------------------------------------------------------------------------
def _effective_attrs(case):
    raw = case.get("attrs") or {}
    if not isinstance(raw, dict):
        raise RuntimeError("case attrs must be an object")
    unknown = sorted(set(raw) - set(ATTR_NAMES))
    if unknown:
        raise RuntimeError(f"case has unsupported attrs {unknown}; allowed {ATTR_NAMES}")
    attrs = {}
    for key in ("strides", "pads", "dilations"):
        val = raw.get(key, ATTR_DEFAULTS[key])
        if not isinstance(val, list):
            raise RuntimeError(f"attr {key} must be a list, got {val!r}")
        attrs[key] = [int(v) if not isinstance(v, bool) else v for v in val]
    groups = raw.get("groups", ATTR_DEFAULTS["groups"])
    if isinstance(groups, bool) or not isinstance(groups, int):
        raise RuntimeError(f"attr groups must be an int, got {groups!r}")
    attrs["groups"] = int(groups)
    filter_size = raw.get("filter_size")
    if filter_size is None:
        raise RuntimeError("attr filter_size is required")
    if not isinstance(filter_size, list):
        raise RuntimeError(f"attr filter_size must be a list, got {filter_size!r}")
    attrs["filter_size"] = [int(v) if not isinstance(v, bool) else v for v in filter_size]
    return attrs


def _validate_attrs(attrs):
    for key, length in (("strides", 3), ("dilations", 3)):
        vals = attrs[key]
        if len(vals) != length or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in vals):
            raise RuntimeError(f"attr {key} must be {length} positive ints, got {vals!r}")
    pads = attrs["pads"]
    if len(pads) != 6 or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in pads):
        raise RuntimeError(f"attr pads must be 6 non-negative ints, got {pads!r}")
    groups = attrs["groups"]
    if isinstance(groups, bool) or not isinstance(groups, int) or groups < 1:
        raise RuntimeError(f"attr groups must be a positive int, got {groups!r}")
    fs = attrs["filter_size"]
    if len(fs) != 5 or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in fs):
        raise RuntimeError(f"attr filter_size must be 5 positive ints, got {fs!r}")


def _expected_grad_spatial(x_shape, attrs):
    _, _, d, h, w = x_shape
    _, _, kd, kh, kw = attrs["filter_size"]
    sd, sh, sw = attrs["strides"]
    dd, dh, dw = attrs["dilations"]
    pf, pb, ht, hb, wl, wr = attrs["pads"]
    dp = d + pf + pb
    hp = h + ht + hb
    wp = w + wl + wr
    ed = dd * (kd - 1) + 1
    eh = dh * (kh - 1) + 1
    ew = dw * (kw - 1) + 1
    if dp < ed or hp < eh or wp < ew:
        raise RuntimeError(
            f"padded input {(dp, hp, wp)} smaller than effective kernel {(ed, eh, ew)}"
        )
    do = (dp - ed) // sd + 1
    ho = (hp - eh) // sh + 1
    wo = (wp - ew) // sw + 1
    return do, ho, wo


def _validate_case_structure(case, suite):
    """Validate one raw case spec; returns normalized static geometry."""
    cid = case.get("case_id")
    if case.get("operator") != OP_NAME:
        raise RuntimeError(f"{suite} case {cid} operator mismatch: {case.get('operator')!r}")
    if suite == "official":
        if not isinstance(cid, int) or isinstance(cid, bool):
            raise RuntimeError(f"official case_id must be an int, got {cid!r}")
    else:
        if not isinstance(cid, str) or not cid:
            raise RuntimeError(f"supplementary case_id must be a non-empty string: {cid!r}")
    attrs = _effective_attrs(case)
    _validate_attrs(attrs)

    shapes = case.get("input_shape")
    dtypes = case.get("dtype")
    ranges = case.get("value_range")
    if not (isinstance(shapes, list) and isinstance(dtypes, list) and isinstance(ranges, list)):
        raise RuntimeError(f"{suite} case {cid} must define input_shape/dtype/value_range lists")
    if not (len(shapes) == len(dtypes) == len(ranges) == len(INPUT_NAMES)):
        raise RuntimeError(
            f"{suite} case {cid} must define exactly {len(INPUT_NAMES)} inputs (x, grad)"
        )
    raw_shapes = []
    raw_ranges = []
    for name, shape, dt, vr in zip(INPUT_NAMES, shapes, dtypes, ranges):
        if not (isinstance(shape, list) and len(shape) == 5
                and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in shape)):
            raise RuntimeError(f"{suite} case {cid} {name} shape must be 5 positive ints, got {shape!r}")
        if not isinstance(dt, str) or dt not in FLOAT_DTYPE_NAMES:
            raise RuntimeError(f"{suite} case {cid} {name} dtype must be one of {FLOAT_DTYPE_NAMES}, got {dt!r}")
        if not (isinstance(vr, list) and len(vr) == 2):
            raise RuntimeError(f"{suite} case {cid} {name} value_range must be [lo, hi]")
        lo, hi = vr
        if isinstance(lo, bool) or isinstance(hi, bool):
            raise RuntimeError(f"{suite} case {cid} {name} value_range endpoints must be numbers")
        try:
            lo_f, hi_f = float(lo), float(hi)
        except (TypeError, ValueError):
            raise RuntimeError(f"{suite} case {cid} {name} value_range endpoints must be numeric")
        if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
            raise RuntimeError(f"{suite} case {cid} {name} value_range must be finite")
        if not (lo_f <= hi_f):
            raise RuntimeError(f"{suite} case {cid} {name} value_range must satisfy lo <= hi")
        raw_shapes.append(tuple(int(x) for x in shape))
        raw_ranges.append([lo_f, hi_f])
    if dtypes[0] != dtypes[1]:
        raise RuntimeError(
            f"{suite} case {cid} x/grad must share one dtype (golden/conv3d_weight requires it): {dtypes}"
        )
    dtype_str = dtypes[0]

    x_shape, grad_shape = raw_shapes
    n, c_in, d, h, w = x_shape
    n_g, c_out, do, ho, wo = grad_shape
    if n != n_g:
        raise RuntimeError(f"{suite} case {cid} batch mismatch: x N={n}, grad N={n_g}")
    fs = attrs["filter_size"]
    if fs[0] != c_out:
        raise RuntimeError(
            f"{suite} case {cid} filter_size[0]={fs[0]} != grad C_out={c_out}"
        )
    if fs[1] * attrs["groups"] != c_in:
        raise RuntimeError(
            f"{suite} case {cid} filter_size[1]={fs[1]} * groups={attrs['groups']} != x C_in={c_in}"
        )
    if c_out % attrs["groups"] != 0:
        raise RuntimeError(
            f"{suite} case {cid} groups={attrs['groups']} must divide grad C_out={c_out}"
        )
    exp_d, exp_h, exp_w = _expected_grad_spatial(x_shape, attrs)
    if (do, ho, wo) != (exp_d, exp_h, exp_w):
        raise RuntimeError(
            f"{suite} case {cid} grad spatial {(do, ho, wo)} != expected {(exp_d, exp_h, exp_w)} "
            "from x shape + strides/pads/dilations/filter_size"
        )

    # Supplementary frozen seed/purpose.
    if suite == "supplementary":
        seed = case.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise RuntimeError(f"supplementary case {cid} must define an integer seed")
        if not case.get("purpose"):
            raise RuntimeError(f"supplementary case {cid} must define a purpose string")

    # Layouts (supplementary only): may only name x/grad.
    layouts = case.get("layout") or {}
    if not isinstance(layouts, dict):
        raise RuntimeError(f"{suite} case {cid} layout must be an object")
    if suite == "official" and layouts:
        raise RuntimeError(f"official case {cid} must not define layout")
    unknown = sorted(set(layouts) - set(INPUT_NAMES))
    if unknown:
        raise RuntimeError(f"{suite} case {cid} layout has unsupported tensor names {unknown}")
    layout_norm = {}
    raw_by_name = {"x": x_shape, "grad": grad_shape}
    for name, raw_spec in layouts.items():
        layout_norm[name] = _normalize_layout_spec(raw_spec, name, raw_by_name[name])

    return {
        "case_id": cid,
        "suite": suite,
        "x_shape": x_shape,
        "grad_shape": grad_shape,
        "y_shape": tuple(fs),
        "y_dtype": dtype_str,
        "dtype_str": dtype_str,
        "raw_shapes": list(raw_shapes),
        "raw_dtypes": [dtypes[0], dtypes[1]],
        "raw_ranges": raw_ranges,
        "attrs": attrs,
        "layout_norm": layout_norm,
    }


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
    for case in official:
        _validate_case_structure(case, "official")

    supplementary_path = HERE / "supplementary_cases.json"
    supp_actual = sha256_file(supplementary_path)
    if supp_actual != SUPPLEMENTARY_SHA256:
        raise RuntimeError(
            f"supplementary_cases.json sha256 mismatch: expected {SUPPLEMENTARY_SHA256}, "
            f"got {supp_actual}"
        )
    supplementary = json.loads(supplementary_path.read_text())
    if not isinstance(supplementary, list) or not (15 <= len(supplementary) <= 20):
        raise RuntimeError(
            "supplementary_cases.json must be a list of 15..20 supplementary cases"
        )
    seen = set()
    for case in supplementary:
        cid = case.get("case_id")
        if cid in seen:
            raise RuntimeError(f"duplicate supplementary case_id {cid!r}")
        seen.add(cid)
        _validate_case_structure(case, "supplementary")
    return {"cases": official, "supplementary": supplementary}


def load_reference():
    ref_path = HERE / "reference.py"
    actual = sha256_file(ref_path)
    if actual != REFERENCE_SHA256:
        raise RuntimeError(
            f"reference.py sha256 mismatch: expected {REFERENCE_SHA256}, got {actual}; "
            "reference.py must be the byte-identical imported v2.1.1 golden.py"
        )
    spec = importlib.util.spec_from_file_location("conv3d_backprop_filter_reference", str(ref_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, FUNCTION_NAME, None)):
        raise RuntimeError(f"reference.py must define {FUNCTION_NAME}")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("conv3d_backprop_filter_candidate", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    func = getattr(module, FUNCTION_NAME, None)
    if not callable(func):
        raise RuntimeError(f"candidate must define callable {FUNCTION_NAME}(...)")
    return func


# ---------------------------------------------------------------------------
# Input generation
# ---------------------------------------------------------------------------
def official_case_id_str(case):
    return f"{OFFICIAL_CASE_PREFIX}_{case['case_id']}"


def case_seed(case, suite):
    if suite == "supplementary":
        seed = case.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise RuntimeError(f"supplementary case {case['case_id']} missing frozen seed")
        return int(seed)
    digest = hashlib.sha256(official_case_id_str(case).encode("utf-8")).digest()
    deterministic_hash = int.from_bytes(digest[:8], byteorder="big") % (2 ** 31)
    return (EVAL_SEED + deterministic_hash) % (2 ** 31)


def _gen_float_tensor(shape, dtype_str, lo, hi, gen):
    """CANNBench DataGenerator._gen_float (uniform path), bit-faithful."""
    if dtype_str not in FLOAT_DTYPE_NAMES:
        raise RuntimeError(f"unsupported float dtype {dtype_str!r}")
    dt = DTYPE_MAP[dtype_str]
    finfo = torch.finfo(dt)
    lo_f = max(float(lo), finfo.min)
    hi_f = min(float(hi), finfo.max)
    tshape = tuple(int(s) for s in shape)
    if lo_f == hi_f:
        return torch.full(tshape, lo_f, dtype=dt)
    span = hi_f - lo_f
    rand_f64 = torch.rand(tshape, dtype=torch.float64, generator=gen)
    if math.isfinite(span):
        t = rand_f64 * span + lo_f
    else:
        t = (1.0 - rand_f64) * lo_f + rand_f64 * hi_f
    t = torch.clamp(t, finfo.min, finfo.max)
    return t.to(dt)


def _generate_raw_inputs(case, suite):
    """Draw the two raw tensors (x, grad) from one torch.Generator(seed)."""
    static = _validate_case_structure(case, suite)
    seed = case_seed(case, suite)
    gen = torch.Generator()
    gen.manual_seed(seed)
    tensors = []
    for name, shape, dt, vr in zip(
        INPUT_NAMES, static["raw_shapes"], static["raw_dtypes"], static["raw_ranges"]
    ):
        if dt in FLOAT_DTYPE_NAMES:
            tensors.append(_gen_float_tensor(shape, dt, vr[0], vr[1], gen))
        else:
            raise RuntimeError(f"{suite} case {case['case_id']} unsupported dtype {dt!r}")
    return tensors, seed, static


def _validate_generated_inputs(cpu_inputs, attrs, static, case, suite):
    x, grad = cpu_inputs
    for name, t, exp_shape, exp_dtype in (
        ("x", x, static["x_shape"], static["y_dtype"]),
        ("grad", grad, static["grad_shape"], static["y_dtype"]),
    ):
        if tuple(t.shape) != tuple(exp_shape):
            raise RuntimeError(
                f"{suite} case {case['case_id']} {name} generated shape {tuple(t.shape)} != {exp_shape}"
            )
        if t.dtype != DTYPE_MAP[exp_dtype]:
            raise RuntimeError(
                f"{suite} case {case['case_id']} {name} generated dtype {t.dtype} != {DTYPE_MAP[exp_dtype]}"
            )
        if not bool(torch.isfinite(t.float()).all().item()):
            raise RuntimeError(f"{suite} case {case['case_id']} {name} has non-finite values")
    return {
        "x_shape": list(static["x_shape"]),
        "grad_shape": list(static["grad_shape"]),
        "y_shape": list(static["y_shape"]),
        "y_dtype": static["y_dtype"],
        "input_dtype": static["y_dtype"],
        "strides": list(attrs["strides"]),
        "pads": list(attrs["pads"]),
        "dilations": list(attrs["dilations"]),
        "groups": int(attrs["groups"]),
        "filter_size": list(attrs["filter_size"]),
    }


def generate_cpu_inputs(case, suite, reference=None):
    """Deterministic logical CPU inputs for one case (no GPU needed).

    Official cases reproduce the real DataGenerator path bit-for-bit;
    supplementary cases use their frozen specs.  Returns
    (cpu_inputs, seed, attrs, layout_info, geom).
    """
    tensors, seed, static = _generate_raw_inputs(case, suite)
    attrs = static["attrs"]
    layout_norm = static["layout_norm"]
    cpu_inputs, layout_info = [], {}
    for name, base in zip(INPUT_NAMES, tensors):
        spec = layout_norm.get(name)
        view, _backing, info = _layout_pair(base, spec, None)
        cpu_inputs.append(view)
        layout_info[name] = info
    geom = _validate_generated_inputs(cpu_inputs, attrs, static, case, suite)
    return cpu_inputs, seed, attrs, layout_info, geom


def prepare_case(case, suite, reference=None):
    """Generate CPU logical views + device views/backings and validate the case."""
    tensors, seed, static = _generate_raw_inputs(case, suite)
    attrs = static["attrs"]
    layout_norm = static["layout_norm"]
    cpu_inputs, cpu_backings, layout_info = [], [], {}
    dev_inputs, dev_backings = [], []
    for name, base in zip(INPUT_NAMES, tensors):
        spec = layout_norm.get(name)
        cpu_v, cpu_b, info = _layout_pair(base, spec, None)
        cpu_inputs.append(cpu_v)
        cpu_backings.append(cpu_b)
        layout_info[name] = info
        dev_v, dev_b, _ = _layout_pair(base, spec, DEVICE)
        dev_inputs.append(dev_v)
        dev_backings.append(dev_b)
    geom = _validate_generated_inputs(cpu_inputs, attrs, static, case, suite)
    return {
        "cpu_inputs": cpu_inputs,
        "cpu_backings": cpu_backings,
        "dev_inputs": dev_inputs,
        "dev_backings": dev_backings,
        "layout_info": layout_info,
        "attrs": attrs,
        "seed": seed,
        "geom": geom,
        "case": case,
        "suite": suite,
    }


# ---------------------------------------------------------------------------
# Candidate call / structural contract / mutation checks
# ---------------------------------------------------------------------------
def _attr_kwargs(attrs):
    """Fresh per-call copies of the list attrs.

    The candidate receives its own copies so an in-place list mutation inside a
    candidate (e.g. ``pads[0] += 1``) cannot corrupt the harness attrs used by
    the golden/native references or by the timing baseline.  The golden baseline
    gets copies too so both sides of the timing comparison build equally cheap
    kwargs.
    """
    return {k: (list(v) if isinstance(v, list) else v) for k, v in attrs.items()}


def call_candidate(func, dev_inputs, attrs):
    """Keyword call mirroring CANNBench op_runner `func(**updated_params)`."""
    kwargs = {name: t for name, t in zip(INPUT_NAMES, dev_inputs)}
    kwargs.update(_attr_kwargs(attrs))
    return func(**kwargs)


def call_reference(reference, inputs, attrs):
    """Keyword call of the imported golden, mirroring ParamBuilder."""
    kwargs = {name: t for name, t in zip(INPUT_NAMES, inputs)}
    kwargs.update(_attr_kwargs(attrs))
    return reference.conv_3d_backprop_filter(**kwargs)


def baseline_conv3d_backprop_filter(reference, inputs, attrs):
    """Golden-faithful PyTorch device baseline (timed).

    Executes the imported golden's exact compute path on cuda:0:
    `reference.conv_3d_backprop_filter(**inputs, **attrs)` (includes F.pad).
    The imported bundle provides no bench hook and no RTX 5090 baseline_perf_us,
    so this is the only meaningful baseline.
    """
    return call_reference(reference, inputs, attrs)


def _storage_range(t):
    try:
        storage = t.untyped_storage()
        base = int(storage.data_ptr())
        nbytes = int(storage.nbytes())
    except Exception:  # pragma: no cover - fallback for exotic storage
        base = int(t.data_ptr())
        nbytes = int(t.numel() * t.element_size())
    return base, base + nbytes


def _aliasing_input(out, inputs):
    """Return the name of an input whose storage overlaps ``out``, else None."""
    if out is None or not isinstance(out, torch.Tensor):
        return None
    out_range = _storage_range(out)
    if out_range[1] <= out_range[0]:
        return None
    for name, t in zip(INPUT_NAMES, inputs):
        if t is None:
            continue
        in_range = _storage_range(t)
        if in_range[1] <= in_range[0]:
            continue
        if out_range[0] < in_range[1] and in_range[0] < out_range[1]:
            return name
    return None


def validate_candidate_output(cand_out, geom, dev_inputs, attrs):
    """Validate the single-tensor output contract; returns (y, info, error_or_None)."""
    info = {
        "output_type": type(cand_out).__name__,
        "output_is_tensor": bool(isinstance(cand_out, torch.Tensor)),
        "y_is_contiguous": None,
        "y_aliasing": None,
    }
    if not isinstance(cand_out, torch.Tensor):
        return None, info, (
            f"candidate must return a single torch.Tensor, got {type(cand_out).__name__}"
        )
    y = cand_out
    target_dtype = dev_inputs[0].dtype
    target_device = torch.device(DEVICE)
    info["y_is_contiguous"] = bool(y.is_contiguous())
    errors = []
    if y.dtype != target_dtype:
        errors.append(f"y dtype mismatch: expected {target_dtype}, got {y.dtype}")
    if tuple(y.shape) != tuple(geom["y_shape"]):
        errors.append(
            f"y shape mismatch: output={tuple(y.shape)}, "
            f"expected={tuple(geom['y_shape'])} (filter_size)"
        )
    if y.device != target_device:
        errors.append(f"y device {y.device} != {target_device}")
    if not info["y_is_contiguous"]:
        errors.append(
            f"输出内存布局非连续 (non-contiguous): shape={tuple(y.shape)}, "
            f"stride={tuple(y.stride())}, 算子须返回 contiguous 张量, "
            f"不能用 view / transpose / expand 等元数据操作包装输入返回"
        )
    alias = _aliasing_input(y, dev_inputs)
    info["y_aliasing"] = alias
    if alias is not None:
        errors.append(
            f"输出与输入 {alias} 共享存储 (aliasing): 输出必须是新分配张量，"
            "不能复用/包装输入存储"
        )
    if errors:
        return y, info, " | ".join(errors)
    return y, info, None


def _input_mutation_errors(inputs, backings, pristine_inputs, pristine_backings, layout_info=None):
    """Compare current inputs/backings against pristine clones."""
    errors = []
    for i, name in enumerate(INPUT_NAMES):
        if not _tensor_equal(inputs[i], pristine_inputs[i]):
            errors.append(f"candidate mutated input {name}")
        if backings[i] is not inputs[i]:
            if not _tensor_equal(backings[i], pristine_backings[i]):
                errors.append(
                    f"candidate mutated {name} backing storage (including padding region)"
                )
    return errors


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


def _runtime_check_candidate(case, reference, suite, cand_func):
    """Run one case's contract + mutation + value check against golden fp64/native."""
    t0 = time.time()
    prep = prepare_case(case, suite, reference)
    cpu_inputs = prep["cpu_inputs"]
    dev_inputs = prep["dev_inputs"]
    dev_backings = prep["dev_backings"]
    layout_info = prep["layout_info"]
    attrs = prep["attrs"]
    geom = prep["geom"]
    seed = prep["seed"]
    out = {
        "case_id": case["case_id"],
        "suite": suite,
        "geometry": geom,
        "seed": seed,
        "attrs": attrs,
        "layout": layout_info,
        "outputs_pass": False,
        "outputs": [],
        "structure_error": None,
        "aliasing": None,
        "identity": None,
        "mutation_errors": [],
        "candidate_call_ok": False,
        "golden_fp64_s": 0.0,
        "native_s": 0.0,
        "error": None,
        "elapsed_s": 0.0,
    }

    pristine_dev = [t.clone() for t in dev_inputs]
    pristine_backings = [b.clone() for b in dev_backings]

    # --- Run the candidate on fresh device inputs first (so structural /
    # mutation failures are reported without paying for CPU golden work) ----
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

    y, identity, structure_error = validate_candidate_output(cand_out, geom, dev_inputs, attrs)
    out["identity"] = identity
    out["aliasing"] = identity.get("y_aliasing") if identity else None

    # --- Mutation checks (logical views + padded backing storage) ----------
    mutation_errors = _input_mutation_errors(
        dev_inputs, dev_backings, pristine_dev, pristine_backings, layout_info
    )
    out["mutation_errors"] = mutation_errors

    if structure_error is not None or mutation_errors:
        out["structure_error"] = structure_error
        out["error"] = " | ".join(
            [e for e in ([structure_error] if structure_error else []) + mutation_errors if e]
        )
        out["elapsed_s"] = time.time() - t0
        return out

    # --- Golden fp64 reference (CPU, inputs upcast to float64) -------------
    x64 = cpu_inputs[0].double()
    g64 = cpu_inputs[1].double()
    t_g = time.time()
    with torch.no_grad():
        g64_y = call_reference(reference, [x64, g64], attrs)
    out["golden_fp64_s"] = round(time.time() - t_g, 4)
    if not isinstance(g64_y, torch.Tensor):
        raise RuntimeError(f"golden fp64 returned {type(g64_y).__name__}, expected Tensor")
    if tuple(g64_y.shape) != tuple(geom["y_shape"]):
        raise RuntimeError(
            f"golden fp64 y shape {tuple(g64_y.shape)} != filter_size {tuple(geom['y_shape'])} "
            f"(case {case['case_id']})"
        )
    if g64_y.dtype != torch.float64:
        raise RuntimeError(f"golden fp64 y dtype {g64_y.dtype} != torch.float64")

    # --- Native CPU reference: golden in the original dtype ----------------
    xn = cpu_inputs[0].clone()
    gn = cpu_inputs[1].clone()
    t_n = time.time()
    with torch.no_grad():
        gn_y = call_reference(reference, [xn, gn], attrs)
    out["native_s"] = round(time.time() - t_n, 4)
    if not isinstance(gn_y, torch.Tensor):
        raise RuntimeError(f"native reference returned {type(gn_y).__name__}, expected Tensor")
    if tuple(gn_y.shape) != tuple(geom["y_shape"]):
        raise RuntimeError(
            f"native reference y shape {tuple(gn_y.shape)} != filter_size {tuple(geom['y_shape'])}"
        )
    if gn_y.dtype != DTYPE_MAP[geom["y_dtype"]]:
        raise RuntimeError(
            f"native reference y dtype {gn_y.dtype} != {DTYPE_MAP[geom['y_dtype']]}"
        )

    # --- Value check: candidate device tensor vs golden fp64, native_cpu ---
    r = compare_single_tensor(
        y,
        g64_y,
        native_output=gn_y,
        dtype_name=geom["y_dtype"],
        threshold=DTYPE_CHECKER[geom["y_dtype"]]["threshold"],
        name="y",
    )
    out["outputs"] = [_compare_summary(r)]
    out["outputs_pass"] = bool(
        r["passed"] and structure_error is None and not mutation_errors
    )
    if not out["outputs_pass"] and out["error"] is None:
        parts = []
        if not r["passed"]:
            parts.append("y: " + (r.get("error_msg") or "mismatch"))
        parts.extend(mutation_errors)
        out["error"] = "; ".join(parts)
    out["elapsed_s"] = time.time() - t0
    return out


# ---------------------------------------------------------------------------
# Timing (golden-faithful PyTorch device baseline + candidate)
# ---------------------------------------------------------------------------
def _new_event():
    return torch.cuda.Event(enable_timing=True)


def _prime_events():
    """Prime the CUDA event timer with a real device pulse before any pilot."""
    try:
        pulse = torch.zeros(1, device=DEVICE)
        for _ in range(5):
            s, e = _new_event(), _new_event()
            s.record()
            pulse.add_(1.0)
            e.record()
            e.synchronize()
            v = float(s.elapsed_time(e))
            if math.isfinite(v) and v > 0:
                return True
    except Exception:  # noqa: BLE001 - defensive only
        pass
    return False


def _single_event_ms(fn):
    s, e = _new_event(), _new_event()
    s.record()
    fn()
    e.record()
    e.synchronize()
    return float(s.elapsed_time(e))


def _pilot_ms(fn, fallback_ms=TIMING_FALLBACK_PILOT_MS):
    """One-call pilot latency (ms) from event timing.

    An untimed call settles/compiles first.  Nonpositive/nonfinite event pilots
    are discarded and retried; if no positive event pilot is obtained, a
    wall-clock (perf_counter) pilot is used, and finally a fixed fallback.
    Returns (pilot_ms, source).
    """
    fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(3):
        v = _single_event_ms(fn)
        if math.isfinite(v) and v > 0:
            values.append(v)
    if values:
        return float(statistics.median(values)), "event"
    wc = []
    for _ in range(3):
        fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        if math.isfinite(dt) and dt > 0:
            wc.append(dt)
    if wc:
        return float(statistics.median(wc)), "wallclock"
    return float(fallback_ms), "fallback"


def _plan_side(pilot_ms, max_iters, warmup_max):
    p = float(pilot_ms)
    if not math.isfinite(p) or p <= 0:
        p = TIMING_FALLBACK_PILOT_MS
    iters = int(round(TIMING_TARGET_BATCH_MS / p))
    iters = max(1, min(max_iters, iters))
    warmup = int(math.ceil(TIMING_WARMUP_TARGET_MS / p))
    warmup = max(1, min(warmup_max, warmup))
    return iters, warmup, p


def plan_timing(base_pilot_ms, cand_pilot_ms):
    """Adaptive iteration/warmup plan from one-call pilot latencies."""
    iters_base, warmup_base, base_p = _plan_side(
        base_pilot_ms, TIMING_MAX_ITERS_BASE, TIMING_WARMUP_BASE_MAX
    )
    iters_cand, warmup_cand, cand_p = _plan_side(
        cand_pilot_ms, TIMING_MAX_ITERS_CAND, TIMING_WARMUP_CAND_MAX
    )
    return {
        "iters_base": iters_base,
        "iters_cand": iters_cand,
        "warmup_base": warmup_base,
        "warmup_cand": warmup_cand,
        "base_pilot_ms": base_p,
        "cand_pilot_ms": cand_p,
    }


def _timed_calls_ms(fn, iters):
    """Mean per-call event latency (ms) over ``iters`` calls on the current stream."""
    last_reason = None
    for _attempt in range(3):
        starts = [_new_event() for _ in range(iters)]
        ends = [_new_event() for _ in range(iters)]
        for s, e in zip(starts, ends):
            s.record()
            fn()
            e.record()
        torch.cuda.synchronize()
        vals = [float(s.elapsed_time(e)) for s, e in zip(starts, ends)]
        mean = sum(vals) / len(vals) if vals else float("nan")
        finite_nonneg = all(math.isfinite(v) and v >= 0 for v in vals)
        if finite_nonneg and math.isfinite(mean) and mean > 0:
            return mean, vals
        last_reason = (
            f"attempt {_attempt + 1}: mean={mean!r}, min={min(vals)!r}, max={max(vals)!r}"
        )
    raise RuntimeError(f"timing measurement invalid ({last_reason})")


def bench_interleaved(
    base_fn, cand_fn, iters_base, iters_cand, warmup_base, warmup_cand,
    trials=TIMING_TRIALS,
):
    """Interleaved per-call event latency; returns (median base_ms, median cand_ms, raw)."""
    for _ in range(warmup_base):
        base_fn()
    torch.cuda.synchronize()
    for _ in range(warmup_cand):
        cand_fn()
    torch.cuda.synchronize()
    base_samples, cand_samples = [], []
    for t in range(trials):
        if t % 2 == 0:
            b, _ = _timed_calls_ms(base_fn, iters_base)
            base_samples.append(b)
            c, _ = _timed_calls_ms(cand_fn, iters_cand)
            cand_samples.append(c)
        else:
            c, _ = _timed_calls_ms(cand_fn, iters_cand)
            cand_samples.append(c)
            b, _ = _timed_calls_ms(base_fn, iters_base)
            base_samples.append(b)
    return (
        statistics.median(base_samples),
        statistics.median(cand_samples),
        {"baseline_ms": base_samples, "cand_ms": cand_samples},
    )


def time_one_case(case, reference, cand_func):
    """Time baseline + candidate for one official case on fresh inputs.

    No between-call restore copy is needed: the golden-faithful baseline and
    the candidate contract both forbid input mutation.  Input integrity is
    verified against pristine clones after the timed loops instead.
    """
    prep = prepare_case(case, "official", reference)
    timing_inputs = prep["dev_inputs"]
    timing_backings = prep["dev_backings"]
    layout_info = prep["layout_info"]
    attrs = prep["attrs"]
    geom = prep["geom"]
    pristine_inputs = [t.clone() for t in timing_inputs]
    pristine_backings = [b.clone() for b in timing_backings]

    base_fn = lambda: baseline_conv3d_backprop_filter(reference, timing_inputs, attrs)  # noqa: E731
    cand_fn = lambda: call_candidate(cand_func, timing_inputs, attrs)  # noqa: E731

    with torch.no_grad():
        base_pilot, base_pilot_src = _pilot_ms(base_fn)
        cand_pilot, cand_pilot_src = _pilot_ms(cand_fn)
        plan = plan_timing(base_pilot, cand_pilot)
        base_ms, cand_ms, raw = bench_interleaved(
            base_fn,
            cand_fn,
            plan["iters_base"],
            plan["iters_cand"],
            plan["warmup_base"],
            plan["warmup_cand"],
        )

    timing_mutation_errors = _input_mutation_errors(
        timing_inputs, timing_backings, pristine_inputs, pristine_backings, layout_info
    )
    timing_inputs_unchanged = not timing_mutation_errors

    raw_base = raw["baseline_ms"]
    raw_cand = raw["cand_ms"]
    valid = (
        math.isfinite(base_ms) and base_ms > 0
        and math.isfinite(cand_ms) and cand_ms > 0
        and all(math.isfinite(v) and v > 0 for v in raw_base)
        and all(math.isfinite(v) and v > 0 for v in raw_cand)
    )
    if not valid:
        raise RuntimeError(
            f"timing measurement invalid: base_ms={base_ms!r}, cand_ms={cand_ms!r}, raw={raw!r}"
        )
    speedup = base_ms / cand_ms
    if not math.isfinite(speedup) or speedup <= 0:
        raise RuntimeError(f"timing measurement invalid: non-finite speedup={speedup!r}")

    return {
        "baseline_ms": round(base_ms, 6),
        "cand_ms": round(cand_ms, 6),
        "reference_us": round(base_ms * 1000.0, 3),
        "candidate_us": round(cand_ms * 1000.0, 3),
        "speedup": round(speedup, 6),
        "timing_iters": plan["iters_base"],
        "timing_iters_cand": plan["iters_cand"],
        "timing_plan": {
            "iters_base": plan["iters_base"],
            "iters_cand": plan["iters_cand"],
            "warmup_base": plan["warmup_base"],
            "warmup_cand": plan["warmup_cand"],
            "base_pilot_ms": round(plan["base_pilot_ms"], 6),
            "cand_pilot_ms": round(plan["cand_pilot_ms"], 6),
            "base_pilot_source": base_pilot_src,
            "cand_pilot_source": cand_pilot_src,
            "base_pilot_event_ms": round(base_pilot, 6),
            "cand_pilot_event_ms": round(cand_pilot, 6),
        },
        "timing_raw_ms": {
            "baseline": [round(x, 6) for x in raw_base],
            "cand": [round(x, 6) for x in raw_cand],
        },
        "timing_restore_required": False,
        "timing_restore_ok": bool(timing_inputs_unchanged),
        "timing_inputs_unchanged": bool(timing_inputs_unchanged),
        "mutation_detected": bool(timing_mutation_errors),
        "timing_mutation_errors": timing_mutation_errors,
        "geometry": geom,
    }


# ---------------------------------------------------------------------------
# Preflight / evaluate
# ---------------------------------------------------------------------------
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
        multiprocessor_count = int(getattr(props, "multi_processor_count", 0))
    except Exception:  # noqa: BLE001
        gcn_arch = None
        total_memory = None
        multiprocessor_count = None
    return {
        "device": torch.cuda.get_device_name(DEVICE_INDEX),
        "device_index": DEVICE_INDEX,
        "gcn_arch": gcn_arch,
        "total_memory_bytes": total_memory,
        "multi_processor_count": multiprocessor_count,
        "compute_capability": ".".join(
            str(x) for x in torch.cuda.get_device_capability(DEVICE_INDEX)
        ),
        "hip": getattr(torch.version, "hip", None),
        "cuda": getattr(torch.version, "cuda", None),
        "torch": torch.__version__,
        "triton": triton_version,
        "cpu_threads": CPU_THREADS,
    }


def checker_metadata():
    return {
        "operator": OP_NAME,
        "function": FUNCTION_NAME,
        "golden_precision": GOLDEN_PRECISION,
        "native_precision": NATIVE_PRECISION,
        "golden_reference_device": "cpu_fp64",
        "native_reference_device": "cpu",
        "checker": CHECKER,
        "cases_sha256": CASES_SHA256,
        "reference_sha256": REFERENCE_SHA256,
        "supplementary_sha256": SUPPLEMENTARY_SHA256,
        "thresholds": {
            name: {k: float(v) for k, v in consts.items()}
            for name, consts in DTYPE_CHECKER.items()
        },
        "eval_seed": EVAL_SEED,
        "official_case_id_prefix": OFFICIAL_CASE_PREFIX,
        "candidate_call": (
            "conv_3d_backprop_filter(**params) keyword call, 2 tensor inputs "
            "(x, grad) + 5 attrs (strides, pads, dilations, groups, filter_size)"
        ),
        "golden_call": (
            "reference.conv_3d_backprop_filter(**params) on CPU copies; fp64 upcast "
            "for golden, original dtype for native"
        ),
    }


def _compact_fail(row, suite, cid):
    fail_entry = {
        "case_id": cid,
        "suite": suite,
        "error": row.get("error") or row.get("structure_error") or "output mismatch",
    }
    if row.get("structure_error"):
        fail_entry["structure_error"] = row["structure_error"]
    if row.get("mutation_errors"):
        fail_entry["mutation_errors"] = row["mutation_errors"]
    if row.get("identity"):
        fail_entry["identity"] = row["identity"]
    if row.get("aliasing"):
        fail_entry["aliasing"] = row["aliasing"]
    failed_outputs = [o for o in row.get("outputs", []) if not o.get("passed")]
    if failed_outputs:
        fail_entry["outputs"] = failed_outputs
    if row.get("traceback"):
        fail_entry["traceback"] = row["traceback"]
    return fail_entry


def _run_cases(cases, suite, reference, cand_func):
    for case in cases:
        cid = case["case_id"]
        try:
            row = _runtime_check_candidate(case, reference, suite, cand_func)
        except Exception as exc:  # noqa: BLE001 - harness-side failure on a case
            row = {
                "case_id": cid,
                "suite": suite,
                "outputs_pass": False,
                "error": f"evaluator error: {type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=6),
                "outputs": [],
                "geometry": {},
            }
        yield case, row


def _case_row_base(case, geom):
    geom = geom or {}
    attrs = _effective_attrs(case)
    return {
        "case_id": case["case_id"],
        "suite": case.get("suite", "official"),
        "operator": OP_NAME,
        "dtype": geom.get("y_dtype"),
        "x_shape": geom.get("x_shape"),
        "grad_shape": geom.get("grad_shape"),
        "filter_size": geom.get("y_shape"),
        "attrs": attrs,
    }


def _write_preflight_case_row(case, suite, row):
    cid = case["case_id"]
    geom = row.get("geometry") or {}
    ok = bool(row.get("outputs_pass"))
    row_out = {
        "case_id": cid,
        "suite": suite,
        "passed": ok,
        "seed": row.get("seed"),
        "error": None if ok else (row.get("error") or row.get("structure_error") or "output mismatch"),
        "elapsed_s": round(row.get("elapsed_s", 0.0), 4) if row.get("elapsed_s") is not None else None,
        "golden_fp64_s": row.get("golden_fp64_s"),
        "native_s": row.get("native_s"),
        "x_shape": geom.get("x_shape"),
        "grad_shape": geom.get("grad_shape"),
        "filter_size": geom.get("y_shape"),
        "dtype": geom.get("y_dtype"),
        "outputs": row.get("outputs", []),
    }
    for key in ("attrs", "layout", "identity", "mutation_errors", "structure_error", "traceback"):
        if row.get(key):
            row_out[key] = row[key]
    return row_out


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
        result["traceback"] = traceback.format_exc(limit=6)
        result["failed_cases"].append(
            {"case_id": None, "suite": "load", "error": result["error"]}
        )
        _write_output(args.output, "preflight.json", result)
        _print_preflight_summary(result)
        return 1

    t0 = time.time()
    for suite, cases in (("official", doc["cases"]), ("supplementary", doc["supplementary"])):
        for case, row in _run_cases(cases, suite, reference, cand_func):
            cid = case["case_id"]
            ok = bool(row.get("outputs_pass"))
            result["cases"].append(_write_preflight_case_row(case, suite, row))
            if ok:
                result[suite]["passed"] += 1
                result["passed"] += 1
                print(
                    f"[preflight] {suite:13s} case {str(cid):>4s}: PASS "
                    f"(golden={row.get('golden_fp64_s', 0.0)}s "
                    f"native={row.get('native_s', 0.0)}s total={row.get('elapsed_s', 0.0):.2f}s)",
                    flush=True,
                )
            else:
                fail_entry = _compact_fail(row, suite, cid)
                fail_entry["case_id"] = cid
                result["failed_cases"].append(fail_entry)
                print(
                    f"[preflight] {suite:13s} case {str(cid):>4s}: FAIL "
                    f"{fail_entry['error']}",
                    flush=True,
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
        f"elapsed_s={result.get('elapsed_s')} source_sha256={result['source_sha256'][:16]}",
        flush=True,
    )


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
            "reported only when full_passed (all 20 official + all supplementary "
            "cases pass and all 20 official cases were timed)"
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
        "timed_passed_cases": 0,
        "source_sha256": sha256_file(source_path),
        "device": device_info(),
        **checker_metadata(),
        "timing": {
            "trials": TIMING_TRIALS,
            "target_batch_ms": TIMING_TARGET_BATCH_MS,
            "max_iters_base": TIMING_MAX_ITERS_BASE,
            "max_iters_cand": TIMING_MAX_ITERS_CAND,
            "warmup_target_ms": TIMING_WARMUP_TARGET_MS,
            "warmup_base_max": TIMING_WARMUP_BASE_MAX,
            "warmup_cand_max": TIMING_WARMUP_CAND_MAX,
            "iters_base_formula": "clamp(round(100 / baseline_pilot_ms), 1, 32)",
            "iters_cand_formula": "clamp(round(100 / candidate_pilot_ms), 1, 256)",
            "warmup_formula": (
                "baseline: clamp(ceil(100 / baseline_pilot_ms), 1, 3); "
                "candidate: clamp(ceil(100 / candidate_pilot_ms), 1, 10)"
            ),
            "metric": (
                "per-call CUDA-event latency (ms); baseline and candidate "
                "interleaved per trial with alternating order; per-call ms = mean of "
                "per-call event windows within a trial; reported value = median of 7 "
                "trials; both sides target ~100 ms per trial with independent iters; "
                "candidate JIT compile is excluded by untimed pilot/warmup calls"
            ),
            "restore_targets": "none (baseline and contract-conforming candidates are pure)",
            "restore_selfcheck": (
                "no between-call restore copy is performed because neither the golden "
                "baseline nor a contract-conforming candidate mutates x/grad; instead "
                "timing inputs and backing storages are compared against pristine clones "
                "after the timed loops (timing_inputs_unchanged), and any mutation fails "
                "the case (mutation_detected=true)"
            ),
            "pilot_robustness": (
                "events primed with a real device pulse before pilots; untimed call "
                "settles/compiles; up to 3 event pilots, nonpositive/nonfinite discarded; "
                "fallback to wall-clock pilot, then fixed 0.5 ms pilot; trials retried "
                "if per-call event windows are not all finite nonnegative with positive mean"
            ),
            "baseline": (
                "golden-faithful PyTorch device path on the local NVIDIA RTX 5090: "
                "reference.conv_3d_backprop_filter(**inputs, **attrs) executed on cuda:0 "
                "inputs (includes F.pad; the imported bundle has no evaluator and no "
                "RTX 5090 baseline_perf_us; 910b2 metadata is not comparable)"
            ),
            "device": (
                "NVIDIA GeForce RTX 5090 (sm_120, 170 SMs), torch 2.14.1+cu130 / "
                "CUDA 13.0, Triton 3.8.0"
            ),
        },
        "reason": "",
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
    official_passed = 0
    supplementary_passed = 0
    timed_rows = 0

    # ---- Official cases: correctness + contract + timing ------------------
    for case, check in _run_cases(doc["cases"], "official", reference, cand_func):
        cid = case["case_id"]
        geom = check.get("geometry") or {}
        row = _case_row_base(case, geom)
        row["suite"] = "official"
        row["outputs_pass"] = bool(check.get("outputs_pass"))
        row["correctness"] = "passed" if row["outputs_pass"] else "failed"
        for key in (
            "seed", "layout", "outputs", "identity", "structure_error",
            "mutation_errors", "golden_fp64_s", "native_s", "traceback",
        ):
            if check.get(key) not in (None, [], ""):
                row[key] = check[key]
        if check.get("aliasing") is not None:
            row["aliasing"] = check["aliasing"]
        if check.get("error"):
            row["error"] = check["error"]

        can_time = (
            bool(check.get("candidate_call_ok"))
            and check.get("structure_error") is None
            and not check.get("mutation_errors")
        )
        timing_error = None
        if can_time:
            try:
                trow = time_one_case(case, reference, cand_func)
                timing_mutation = trow.pop("timing_mutation_errors", [])
                trow.pop("geometry", None)
                row.update(trow)
                timed_rows += 1
                if timing_mutation:
                    row["mutation_detected"] = True
                    row["mutation_errors"] = list(row.get("mutation_errors") or []) + timing_mutation
                    row["outputs_pass"] = False
                    row["correctness"] = "failed"
                    row["error"] = "; ".join(timing_mutation)
                if row["outputs_pass"] and row.get("timing_inputs_unchanged"):
                    speedups.append(row["speedup"])
            except Exception as exc:  # noqa: BLE001 - timing failure
                timing_error = f"timing failed: {type(exc).__name__}: {exc}"
                row["error"] = timing_error
                row["traceback"] = traceback.format_exc(limit=6)
                row["outputs_pass"] = False
                row["correctness"] = "failed"
                print(f"[evaluate] case {cid:>2d}: {timing_error}", flush=True)
        else:
            row["timing_skipped_reason"] = (
                "candidate call failed"
                if not check.get("candidate_call_ok")
                else "candidate contract/mutation failure"
            )
            row["timing_skipped"] = True

        if row["outputs_pass"]:
            official_passed += 1
            print(
                f"[evaluate] case {cid:>2d} {geom.get('y_dtype', '?'):>8s} "
                f"x={geom.get('x_shape')} -> {geom.get('y_shape')} "
                f"base={row.get('baseline_ms', float('nan')):8.4f}ms "
                f"cand={row.get('cand_ms', float('nan')):8.4f}ms "
                f"speedup={row.get('speedup', float('nan')):7.3f}x "
                f"iters={row.get('timing_iters', '-')}/{row.get('timing_iters_cand', '-')} "
                f"pass=True",
                flush=True,
            )
        else:
            fail_entry = _compact_fail(row, "official", cid)
            fail_entry["case_id"] = cid
            result["failed_cases"].append(fail_entry)
            print(
                f"[evaluate] case {cid:>2d} {geom.get('y_dtype', '?')}: FAIL "
                f"{fail_entry['error']}",
                flush=True,
            )
        result["cases"].append(row)
        result["elapsed_s"] = round(time.time() - t_start, 3)

    # ---- Supplementary cases: correctness + contract only -----------------
    for case, check in _run_cases(
        doc["supplementary"], "supplementary", reference, cand_func
    ):
        cid = case["case_id"]
        ok = bool(check.get("outputs_pass"))
        geom = check.get("geometry") or {}
        supp_row = {
            "case_id": cid,
            "suite": "supplementary",
            "note": case.get("note", ""),
            "purpose": case.get("purpose", ""),
            "seed": case.get("seed"),
            "passed": ok,
            "error": None if ok else (check.get("error") or "output mismatch"),
            "elapsed_s": round(check.get("elapsed_s", 0.0), 4),
            "golden_fp64_s": check.get("golden_fp64_s"),
            "native_s": check.get("native_s"),
            "x_shape": geom.get("x_shape"),
            "grad_shape": geom.get("grad_shape"),
            "filter_size": geom.get("y_shape"),
            "dtype": geom.get("y_dtype"),
            "outputs": check.get("outputs", []),
        }
        for key in ("layout", "identity", "mutation_errors", "structure_error", "traceback", "aliasing"):
            if check.get(key) not in (None, [], ""):
                supp_row[key] = check[key]
        result["supplementary_cases"].append(supp_row)
        if ok:
            supplementary_passed += 1
            print(
                f"[evaluate] supplementary case {cid}: PASS "
                f"(golden={check.get('golden_fp64_s', 0.0)}s "
                f"native={check.get('native_s', 0.0)}s total={check.get('elapsed_s', 0.0):.2f}s)",
                flush=True,
            )
        else:
            fail_entry = _compact_fail(check, "supplementary", cid)
            fail_entry["case_id"] = cid
            result["failed_cases"].append(fail_entry)
            result["supplementary"]["failed_cases"].append(fail_entry)
            print(
                f"[evaluate] supplementary case {cid}: FAIL {fail_entry['error']}",
                flush=True,
            )
        result["elapsed_s"] = round(time.time() - t_start, 3)

    result["supplementary"]["passed"] = supplementary_passed
    result["official"] = {"passed": official_passed, "total": n_official}
    result["timed_cases"] = timed_rows
    result["timed_passed_cases"] = len(speedups)

    if speedups:
        raw_score = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    else:
        raw_score = 0.0
    result["raw_score"] = float(raw_score) if math.isfinite(raw_score) else 0.0

    official_ok = official_passed == n_official
    supplementary_ok = supplementary_passed == n_supp
    timed_ok = timed_rows == n_official
    result["full_passed"] = bool(official_ok and supplementary_ok and timed_ok)
    result["status"] = "passed" if result["full_passed"] else "failed"
    result["score"] = result["raw_score"] if result["full_passed"] else 0.0
    result["checks"] = {
        "task_evaluate": {
            "status": "passed" if result["full_passed"] else "failed",
            "official": f"{official_passed}/{n_official}",
            "supplementary": f"{supplementary_passed}/{n_supp}",
            "timed_cases": f"{timed_rows}/{n_official}",
            "timed_passed_cases": f"{len(speedups)}/{n_official}",
        }
    }
    if result["full_passed"]:
        result["reason"] = (
            f"20 official cases + {n_supp} supplementary cases passed; score is the "
            "geometric mean of per-case speedups vs the golden-faithful PyTorch device "
            "baseline on local NVIDIA RTX 5090 (reference.conv_3d_backprop_filter on cuda:0)"
        )
    else:
        result["reason"] = (
            f"FAILED: official {official_passed}/{n_official}, supplementary "
            f"{supplementary_passed}/{n_supp}, timed {timed_rows}/{n_official}; "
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
        f"timed_cases={result.get('timed_cases', 0)} "
        f"timed_passed_cases={result.get('timed_passed_cases', 0)} "
        f"elapsed_s={result.get('elapsed_s')} "
        f"source_sha256={result['source_sha256'][:16]}",
        flush=True,
    )


def _write_output(output_dir, filename, payload):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / filename).write_text(json.dumps(payload, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Conv3DBackpropFilter CANNBench-faithful task evaluator"
    )
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True, help="path to candidate python file")
    parser.add_argument("--output", required=True, help="output directory")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device is required for Conv3DBackpropFilter task evaluation")
    torch.cuda.set_device(DEVICE_INDEX)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(CPU_THREADS)
    try:
        _prime_events()
        if args.mode == "preflight":
            return run_preflight(args)
        return run_evaluate(args)
    finally:
        torch.set_num_threads(old_threads)


if __name__ == "__main__":
    sys.exit(main())
