#!/usr/bin/env python3
"""Trusted task-mode evaluator for the FusedCausalConv1d optimization task.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>   # writes <dir>/preflight.json
  python eval.py evaluate  --source <candidate.py> --output <dir>   # writes <dir>/result.json

Semantics follow CANNBench official-tasks v2.1.1 `level4/fused_causal_conv1d`
plus the HG-KDA local NVIDIA RTX 5090 adaptation documented in PROVENANCE.md.
This task is the local NVIDIA port of the trusted Hygon BW1000 harness; only
device / baseline / reason metadata strings differ (evaluation logic is
identical).

Operator contract (CANNBench v2.1.1 level4/fused_causal_conv1d):

    fused_causal_conv1d(
        x, weight, conv_states,
        query_start_loc=None, cache_indices=None,
        num_accepted_tokens=None, num_computed_tokens=None,
        block_idx_first_scheduled_token=None,
        block_idx_last_scheduled_token=None, initial_state_idx=None,
        activation=None, pad_slot_id=-1, run_mode=0, max_query_len=-1,
        residual_connection=1, block_size=128, conv_mode=1, inplace=False,
    ) -> (y, conv_states)

  * x        : [cu_seq_len, dim] (2D) or [batch, seq_len, dim] (3D)
  * weight   : [K, dim], K in {3,4,5,6}
  * conv_states : [num_slots, C, dim], updated in place (returned object is
                  the same tensor object as the input `conv_states`)
  * y        : same shape and dtype as x; when inplace=True the returned y is
               the same tensor object as the input x (x is mutated in place);
               when inplace=False y is a fresh contiguous tensor and x is
               unmutated. `inplace` is an attribute (bool), not a tensor.
  * attrs (8): activation, pad_slot_id, run_mode, max_query_len,
               residual_connection, block_size, conv_mode, inplace.
               Effective attrs = golden signature defaults overlaid with the
               case's attrs (mirrors CANNBench param builder).

The candidate is called exactly like CANNBench's op_runner: one keyword call
`fused_causal_conv1d(**params)` with all 10 tensor inputs (None for absent
optional tensors) and all 8 effective attrs.

Official cases and input generation
-----------------------------------
`cases.json` is a byte-identical copy of the imported v2.1.1 `cases.json`
(sha256 pinned below).  The official input generator is bit-faithful to
`kernel_eval.data.data_generator.DataGenerator` with eval_seed=0:

    case_id_str = "level4/fused_causal_conv1d_<case_id>"
    seed = (eval_seed + int.from_bytes(sha256(case_id_str)[:8], "big") % 2**31) % 2**31
    gen = torch.Generator().manual_seed(seed)

One generator is shared across the ten proto inputs in order.  Per input:
  * shape None (or a list containing None) -> None, consumes no RNG;
  * float16/bfloat16 uniform `_gen_float`:
        finfo = torch.finfo(dtype)
        lo = max(lo, finfo.min); hi = min(hi, finfo.max)
        t = torch.rand(shape, dtype=torch.float64, generator=gen) * (hi - lo) + lo
        t = torch.clamp(t, finfo.min, finfo.max).to(dtype)
  * int32: torch.randint(lo, hi + 1, shape, dtype=torch.int32, generator=gen)

Then, exactly like the real CANNBench evaluator, the ten raw tensors plus the
case attrs and `skip2_exist=True` are passed by keyword to
`reference.get_input(...)`.  The real evaluator passes only the proto input
names and the case attrs (not `case_id`, not `device`), so `get_input`'s
defaults apply: `case_id=1` (which drives `set_seed(1)` in `prepare_inputs`
for the constraint/query_start_loc/cache_indices RNG) and `device="cpu"`.
This evaluator does the same and restores the caller's random/numpy/torch RNG
state around the call.  For official case 18 (2D, run_mode=1) `get_input`
therefore regenerates x as `(cu_seq_len, dim)` with
`torch.empty(...).uniform_(-5, 5)`; the evaluator uses the tensors returned by
`get_input`, so the actual case-18 x shape becomes (13, 8192).

Supplementary cases (correctness only) are frozen explicit specs in
`supplementary_cases.json`: float inputs are drawn from their frozen
`value_range` with `Generator(seed)` in proto order and every present int32
input is supplied verbatim via `overrides` (no RNG consumed); layouts may
request non-contiguous views with last-dim stride 1 (plus a transposed weight
view with non-unit last-dim stride).  See PROVENANCE.md.

References and correctness semantics (CANNBench golden_precision=fp64_cpu,
native_precision=native_cpu, checker=relative_error)
------------------------------------------------------
  * golden_fp64: `reference.fused_causal_conv1d` on CPU copies with all
    floating inputs upcast to float64 (int index tensors unchanged); the
    golden has no oracle hook.  It mutates its own conv_states and, when
    inplace=True, its own x; both returned outputs are captured as expected.
  * native_cpu : `reference.fused_causal_conv1d` on CPU copies in the original
    dtype (CANNBench's same-precision reference fallback; no `<op>_bench`
    hook exists for this operator, so native is the golden in case dtype).
  * candidate  : loaded `fused_causal_conv1d` called by keyword on cuda:0 with
    original-dtype inputs (including non-contiguous layouts / storage offsets
    for supplementary cases) under torch.no_grad().

Both outputs (y and conv_states) are compared against golden_fp64 with the
faithful port of CANNBench `kernel_eval.utils.compare._compare_single_tensor`
(relative_error checker).  Per-dtype constants:
  float16:  threshold 2^-10, small_value 2^-11, small_error 2^-16,
            cancel_boundary 2^-5; bfloat16: 2^-7, 2^-8, 2^-16, 2^-3.
The full MERE/MARE + small-value / cancellation / normal three-way fallback
(with native_cpu), NaN/Inf handling and display logic are preserved.

Structural / mutation contract enforced in addition to the CANNBench value
checker:
  * candidate returns a 2-tuple (y, conv_states); both are tensors on cuda:0;
  * returned conv_states `is` the input conv_states object (in-place update);
  * inplace=True: y `is` the input x object (x mutated); inplace=False: y is a
    fresh contiguous tensor not aliasing any input and x is unmutated;
  * weight, query_start_loc, cache_indices, num_accepted_tokens,
    num_computed_tokens, block_idx_first/last_scheduled_token,
    initial_state_idx and all padded backing regions are unmutated;
  * pad-slot / zero-length batches are skipped: for inplace=False y is exactly
    zero there and x is unmutated; for inplace=True x is unchanged there;
  * conv_states rows outside the rows/prefix slots that the golden writes are
    unmutated (the evaluator derives the touched slot/row mask from the golden
    algorithm and first self-checks it against the golden's own conv_states).
  Deviation note: CANNBench's compare checks `non_contiguous_reason` on every
  output tensor.  Here conv_states (always in-place of the input) and y when
  inplace=True (the input x object) are exempt from the contiguity check,
  because the contract requires returning the same possibly-strided input
  object; a fresh non-inplace y is still required to be contiguous.

Target
------
Local NVIDIA GeForce RTX 5090 (sm_120, 170 SMs), torch 2.14.1+cu130 /
CUDA 13.0, Triton 3.8.0.  All device code runs on the CUDA runtime under the
torch.cuda API; GPU runs are serialized externally with `flock` (see
task.json).

Timing
------
Full-call CUDA-event latency on cuda:0, measured per call with inputs
restored between calls *outside* the event window (a device-to-device restore
copy is enqueued on the same stream before the start event; the start event
therefore timestamps after the restore has completed and does not include the
restore cost):
  * restore targets: conv_states always; x additionally when inplace=True.
  * baseline : golden-faithful PyTorch device path
               `reference.fused_causal_conv1d(**inputs, **attrs)` on cuda:0
               with the same inputs (the golden is the only baseline available:
               the CANNBench bundle has no baseline_perf_us for this operator).
  * candidate: the loaded `fused_causal_conv1d` on the same inputs.
Adaptive plan from one-call pilots: iters_base = clamp(round(100/base_ms),1,32);
iters_cand = clamp(round(100/cand_ms),1,256); warmup bounds 3/10; TIMING_TRIALS=7
interleaved trials with alternating order; per-call ms = mean of per-call event
windows inside a trial; reported value = median of the 7 trials.  Input
mutation during timing is detected and fails the case.  Score = geometric mean
of baseline_ms / candidate_ms over the 20 official cases, reported only when
full_passed is true (20/20 official correctness+contract, all supplementary
cases, all 20 timed, no mutation).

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
import random
import statistics
import time
import traceback
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEVICE = "cuda:0"
DEVICE_INDEX = 0
EVAL_SEED = 0
GOLDEN_PRECISION = "fp64_cpu"
NATIVE_PRECISION = "native_cpu"
CHECKER = "relative_error"
OP_NAME = "FusedCausalConv1d"
FUNCTION_NAME = "fused_causal_conv1d"
OFFICIAL_CASE_PREFIX = "level4/fused_causal_conv1d"
CPU_THREADS = 4

# Integrity pins for imported, immutable reference artifacts in this directory.
CASES_SHA256 = "bff6409d2b7e8fb4783eed2ce4ffdb92071b1366cbc27dfe95f647fa867de11e"
REFERENCE_SHA256 = "10976cd0f19703c781ad3ca4a62e02e3c83109603468947c7010692e87ba8d51"
SUPPLEMENTARY_SHA256 = "87847a3cddef86f97bec3b843ef077b711a8f3dc65d52ec5448d7b06b24df395"

# Proto input order (CANNBench fused_causal_conv1d signature).
INPUT_NAMES = (
    "x",
    "weight",
    "conv_states",
    "query_start_loc",
    "cache_indices",
    "num_accepted_tokens",
    "num_computed_tokens",
    "block_idx_first_scheduled_token",
    "block_idx_last_scheduled_token",
    "initial_state_idx",
)
INT_INPUT_NAMES = INPUT_NAMES[3:]
# Effective golden attributes (golden/proto defaults; overlaid with case attrs).
ATTR_DEFAULTS = {
    "activation": None,
    "pad_slot_id": -1,
    "run_mode": 0,
    "max_query_len": -1,
    "residual_connection": 1,
    "block_size": 128,
    "conv_mode": 1,
    "inplace": False,
}
ATTR_NAMES = tuple(ATTR_DEFAULTS)

FLOAT_DTYPE_NAMES = ("float16", "bfloat16")
DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int32": torch.int32,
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

# CANNBench compare.py constants (dtype-independent).
_RELATIVE_ERROR_EPSILON = 1e-7
_MARE_THRESHOLD_MULTIPLIER = 10
_NORMAL_MARE_RATIO_LIMIT = 5.0
_NORMAL_MERE_RATIO_LIMIT = 1.5
_NORMAL_RATIO_REL_TOL = 1e-12
_MASKED_CHUNK = 1 << 22

# Fixed timing settings (documented in PROVENANCE.md).
TIMING_TRIALS = 7
TIMING_TARGET_BATCH_MS = 100.0
TIMING_MAX_ITERS_BASE = 32
TIMING_MAX_ITERS_CAND = 256
TIMING_WARMUP_TARGET_MS = 100.0
TIMING_WARMUP_BASE_MAX = 3
TIMING_WARMUP_CAND_MAX = 10

# Padding sentinel filling the unused region of strided supplementary layouts
# (exact in fp16/bf16).  A candidate that ignores strides reads 3.5 instead of
# the logical value and fails correctness; a candidate that writes into the
# padding region is caught by the backing checks.
_PAD_SENTINEL = 3.5

# Supplementary layout kinds (all keep x/conv_states last-dim stride 1; weight
# additionally allows last-dim stride > 1 via col_strided / transposed).
_LAYOUT_KINDS = ("contiguous", "strided_pad", "row_pad", "col_strided", "transposed")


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


def _masked_equal(a, b, mask):
    """True iff ``a[mask]`` equals ``b[mask]`` (NaNs equal)."""
    if mask is None:
        return _tensor_equal(a, b)
    if not bool(mask.any().item()):
        return True
    a_m = a[mask]
    b_m = b[mask]
    if torch.equal(a_m, b_m):
        return True
    if a_m.is_floating_point() and b_m.is_floating_point():
        return bool(torch.all((a_m == b_m) | (torch.isnan(a_m) & torch.isnan(b_m))).item())
    return False


def _rng_snapshot():
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )


def _rng_restore(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])


# ---------------------------------------------------------------------------
# Layout construction (non-contiguous views for supplementary cases)
# ---------------------------------------------------------------------------
def _normalize_layout_spec(spec, tensor_name, shape):
    """Return a validated, normalized layout spec dict for one input tensor."""
    if spec is None:
        return {"kind": "contiguous"}
    if isinstance(spec, str):
        spec = {"kind": spec}
    if not isinstance(spec, dict):
        raise RuntimeError(f"invalid layout spec for {tensor_name}: {spec!r}")
    kind = spec.get("kind", "contiguous")
    if kind not in _LAYOUT_KINDS:
        raise RuntimeError(f"unknown layout kind {kind!r} for {tensor_name}")
    ndim = len(shape)
    if kind == "contiguous":
        return {"kind": "contiguous"}
    if kind == "strided_pad":
        if "dim" not in spec or "pad" not in spec:
            raise RuntimeError(f"strided_pad layout for {tensor_name} needs dim and pad")
        dim = int(spec["dim"])
        pad = int(spec["pad"])
        offset = int(spec.get("offset", 0))
        if not (0 <= dim < ndim - 1):
            raise RuntimeError(
                f"strided_pad dim {dim} for {tensor_name} shape {tuple(shape)} must be "
                f"< {ndim - 1} so the last (dim) stride stays 1"
            )
        if pad < 0 or offset < 0:
            raise RuntimeError(f"strided_pad layout for {tensor_name} needs pad>=0, offset>=0")
        if pad == 0 and offset == 0:
            raise RuntimeError(f"strided_pad layout for {tensor_name} needs pad>0 or offset>0")
        return {"kind": kind, "dim": dim, "pad": pad, "offset": offset}
    if kind == "row_pad":
        pad = int(spec.get("pad", 0))
        offset = int(spec.get("offset", 0))
        if pad < 0 or offset < 0 or (pad == 0 and offset == 0):
            raise RuntimeError(
                f"row_pad layout for {tensor_name} needs pad>=0, offset>=0 and pad+offset>0"
            )
        return {"kind": kind, "pad": pad, "offset": offset}
    if kind == "col_strided":
        if ndim != 2:
            raise RuntimeError(f"col_strided layout for {tensor_name} requires a 2-D tensor")
        stride = int(spec.get("stride", 1))
        offset = int(spec.get("offset", 0))
        if stride < 1 or offset < 0:
            raise RuntimeError(f"col_strided layout for {tensor_name} needs stride>=1, offset>=0")
        if stride == 1 and offset == 0:
            raise RuntimeError(f"col_strided layout for {tensor_name} needs stride>1 or offset>0")
        return {"kind": kind, "stride": stride, "offset": offset}
    if kind == "transposed":
        if ndim != 2:
            raise RuntimeError(f"transposed layout for {tensor_name} requires a 2-D tensor")
        return {"kind": kind}
    raise RuntimeError(f"unknown layout kind {kind!r} for {tensor_name}")


def _layout_pair(base_cpu, spec, tensor_name, shape, device=DEVICE):
    """Build the logical CPU tensor and the (cuda:0) tensor with the given layout.

    Returns ``(cpu_view, dev_view, dev_backing, layout_info)``.  Device views
    are created by moving a contiguous backing tensor to the device and slicing
    there, so the candidate really receives a strided tensor (calling
    ``.to(device)`` on a strided CPU view would silently materialize it).
    ``device=None`` keeps everything on CPU (for CPU-only input-hash checks).
    """
    spec = _normalize_layout_spec(spec, tensor_name, shape)
    kind = spec["kind"]
    if kind == "contiguous":
        dev = base_cpu if device is None else base_cpu.to(device)
        info = {
            "kind": "contiguous",
            "is_contiguous": True,
            "stride": list(dev.stride()),
            "storage_offset": int(dev.storage_offset()),
        }
        return base_cpu, dev, dev, info
    if kind == "strided_pad":
        dim = int(spec["dim"])
        pad = int(spec["pad"])
        offset = int(spec.get("offset", 0))
        shape_list = list(base_cpu.shape)
        backing_shape = list(shape_list)
        backing_shape[dim] = shape_list[dim] + offset + pad
        backing = torch.full(backing_shape, _PAD_SENTINEL, dtype=base_cpu.dtype)
        sl = [slice(None)] * len(shape_list)
        sl[dim] = slice(offset, offset + shape_list[dim])
        backing[tuple(sl)] = base_cpu
        cpu = backing[tuple(sl)]
        dev_backing = backing if device is None else backing.to(device)
        dev = dev_backing[tuple(sl)]
        info = {
            "kind": kind,
            "dim": dim,
            "pad": pad,
            "offset": offset,
            "is_contiguous": bool(dev.is_contiguous()),
            "stride": list(dev.stride()),
            "storage_offset": int(dev.storage_offset()),
            "backing_shape": list(dev_backing.shape),
        }
        return cpu, dev, dev_backing, info
    if kind == "row_pad":
        pad = int(spec["pad"])
        offset = int(spec.get("offset", 0))
        shape_list = list(base_cpu.shape)
        backing_shape = list(shape_list)
        backing_shape[-1] = shape_list[-1] + offset + pad
        backing = torch.full(backing_shape, _PAD_SENTINEL, dtype=base_cpu.dtype)
        sl = [slice(None)] * len(shape_list)
        sl[-1] = slice(offset, offset + shape_list[-1])
        backing[tuple(sl)] = base_cpu
        cpu = backing[tuple(sl)]
        dev_backing = backing if device is None else backing.to(device)
        dev = dev_backing[tuple(sl)]
        info = {
            "kind": kind,
            "pad": pad,
            "offset": offset,
            "is_contiguous": bool(dev.is_contiguous()),
            "stride": list(dev.stride()),
            "storage_offset": int(dev.storage_offset()),
            "backing_shape": list(dev_backing.shape),
        }
        return cpu, dev, dev_backing, info
    if kind == "col_strided":
        stride = int(spec["stride"])
        offset = int(spec.get("offset", 0))
        rows, cols = int(base_cpu.shape[0]), int(base_cpu.shape[1])
        width = offset + stride * (cols - 1) + 1
        backing = torch.full((rows, width), _PAD_SENTINEL, dtype=base_cpu.dtype)
        sl = (slice(None), slice(offset, width, stride))
        backing[sl] = base_cpu
        cpu = backing[sl]
        dev_backing = backing if device is None else backing.to(device)
        dev = dev_backing[sl]
        info = {
            "kind": kind,
            "col_stride": stride,
            "offset": offset,
            "is_contiguous": bool(dev.is_contiguous()),
            "stride": list(dev.stride()),
            "storage_offset": int(dev.storage_offset()),
            "backing_shape": list(dev_backing.shape),
        }
        return cpu, dev, dev_backing, info
    if kind == "transposed":
        rows, cols = int(base_cpu.shape[0]), int(base_cpu.shape[1])
        backing = base_cpu.t().contiguous()
        cpu = backing.t()
        dev_backing = backing if device is None else backing.to(device)
        dev = dev_backing.t()
        info = {
            "kind": kind,
            "is_contiguous": bool(dev.is_contiguous()),
            "stride": list(dev.stride()),
            "storage_offset": int(dev.storage_offset()),
            "backing_shape": list(dev_backing.shape),
        }
        return cpu, dev, dev_backing, info
    raise RuntimeError(f"unknown layout kind {kind!r}")


def _logical_mask(layout_info, shape):
    """Boolean mask over the backing storage marking logical positions.

    Returns None when the backing has no padding region (contiguous/transposed).
    """
    kind = layout_info["kind"]
    if kind in ("contiguous", "transposed"):
        return None
    bshape = tuple(int(x) for x in layout_info["backing_shape"])
    mask = torch.zeros(bshape, dtype=torch.bool)
    if kind == "strided_pad":
        dim = int(layout_info["dim"])
        off = int(layout_info["offset"])
        n = int(shape[dim])
        sl = [slice(None)] * len(bshape)
        sl[dim] = slice(off, off + n)
        mask[tuple(sl)] = True
    elif kind == "row_pad":
        off = int(layout_info["offset"])
        n = int(shape[-1])
        mask[..., off:off + n] = True
    elif kind == "col_strided":
        off = int(layout_info["offset"])
        st = int(layout_info["col_stride"])
        n = int(shape[1])
        mask[:, off:off + st * (n - 1) + 1:st] = True
    else:
        raise RuntimeError(f"unknown layout kind {kind!r}")
    return mask


# ---------------------------------------------------------------------------
# Case loading / validation
# ---------------------------------------------------------------------------
def _effective_attrs(case):
    attrs = dict(ATTR_DEFAULTS)
    raw = case.get("attrs") or {}
    for key in ATTR_NAMES:
        if key in raw:
            attrs[key] = raw[key]
    return attrs


def _validate_attrs(attrs):
    act = attrs["activation"]
    if act is not None:
        if not isinstance(act, str) or act.lower() not in ("none", "silu", "swish", ""):
            raise RuntimeError(f"unsupported activation {act!r}")
    for key in ("pad_slot_id", "run_mode", "max_query_len", "residual_connection",
                "block_size", "conv_mode"):
        val = attrs[key]
        if isinstance(val, bool) or not isinstance(val, int):
            raise RuntimeError(f"attr {key} must be an int, got {val!r}")
    if attrs["residual_connection"] not in (0, 1):
        raise RuntimeError(f"residual_connection must be 0 or 1, got {attrs['residual_connection']}")
    if attrs["conv_mode"] not in (0, 1):
        raise RuntimeError(f"conv_mode must be 0 or 1, got {attrs['conv_mode']}")
    if attrs["block_size"] < 2:
        raise RuntimeError(f"block_size must be >= 2, got {attrs['block_size']}")
    if not isinstance(attrs["inplace"], bool):
        raise RuntimeError(f"inplace must be a bool, got {attrs['inplace']!r}")


def _validate_case_structure(case, suite):
    """Validate one raw case spec (shapes/dtypes/ranges/attrs/overrides/layout)."""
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
            f"{suite} case {cid} must define exactly {len(INPUT_NAMES)} inputs "
            "(x, weight, conv_states, query_start_loc, cache_indices, "
            "num_accepted_tokens, num_computed_tokens, block_idx_first_scheduled_token, "
            "block_idx_last_scheduled_token, initial_state_idx)"
        )
    for name, shape, dt, vr in zip(INPUT_NAMES, shapes, dtypes, ranges):
        if shape is None:
            if dt is not None or vr is not None:
                raise RuntimeError(f"{suite} case {cid} {name}: absent input must have dtype/range None")
            continue
        if not (isinstance(shape, list) and shape and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in shape)):
            raise RuntimeError(f"{suite} case {cid} {name} shape must be a list of positive ints")
        if not isinstance(dt, str):
            raise RuntimeError(f"{suite} case {cid} {name} dtype must be a string")
        if name in ("x", "weight", "conv_states"):
            if dt not in FLOAT_DTYPE_NAMES:
                raise RuntimeError(f"{suite} case {cid} {name} unsupported dtype {dt!r}")
        else:
            if dt != "int32":
                raise RuntimeError(f"{suite} case {cid} {name} must be int32, got {dt!r}")
        if not (isinstance(vr, list) and len(vr) == 2):
            raise RuntimeError(f"{suite} case {cid} {name} value_range must be [lo, hi]")
        lo, hi = vr
        if isinstance(lo, bool) or isinstance(hi, bool):
            raise RuntimeError(f"{suite} case {cid} {name} value_range endpoints must be numbers")
        try:
            lo_f, hi_f = float(lo), float(hi)
        except (TypeError, ValueError):
            raise RuntimeError(f"{suite} case {cid} {name} value_range endpoints must be numbers")
        if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
            raise RuntimeError(f"{suite} case {cid} {name} value_range must be finite")
        if not (lo_f < hi_f):
            raise RuntimeError(f"{suite} case {cid} {name} value_range must satisfy lo < hi")

    x_shape = tuple(int(x) for x in shapes[0])
    w_shape = tuple(int(x) for x in shapes[1])
    cs_shape = tuple(int(x) for x in shapes[2])
    if len(x_shape) not in (2, 3):
        raise RuntimeError(f"{suite} case {cid} x must be 2-D or 3-D, got {x_shape}")
    if len(w_shape) != 2:
        raise RuntimeError(f"{suite} case {cid} weight must be 2-D [K, dim], got {w_shape}")
    if len(cs_shape) != 3:
        raise RuntimeError(f"{suite} case {cid} conv_states must be 3-D [slots, C, dim], got {cs_shape}")
    dim = int(x_shape[-1])
    if dim < 64 or dim > 16384 or dim % 16 != 0:
        raise RuntimeError(f"{suite} case {cid} dim={dim} must be a multiple of 16 in [64, 16384]")
    K = int(w_shape[0])
    if K not in (3, 4, 5, 6):
        raise RuntimeError(f"{suite} case {cid} weight K={K} must be in {{3,4,5,6}}")
    if int(w_shape[1]) != dim:
        raise RuntimeError(f"{suite} case {cid} weight dim {w_shape[1]} != x dim {dim}")
    if int(cs_shape[-1]) != dim:
        raise RuntimeError(f"{suite} case {cid} conv_states dim {cs_shape[-1]} != x dim {dim}")
    C = int(cs_shape[1])
    if C < K - 1:
        raise RuntimeError(f"{suite} case {cid} conv_states state_len {C} < K-1 ({K - 1})")
    num_slots = int(cs_shape[0])
    dtype_str = dtypes[0]
    if not (dtypes[0] == dtypes[1] == dtypes[2]):
        raise RuntimeError(
            f"{suite} case {cid} x/weight/conv_states must share one dtype: {dtypes[:3]}"
        )

    # Optional-input coherence.
    qsl_shape = shapes[3]
    cache_shape = shapes[4]
    if x_shape and len(x_shape) == 2 and qsl_shape is None:
        raise RuntimeError(f"{suite} case {cid}: 2-D x requires query_start_loc")
    if qsl_shape is not None:
        if len(qsl_shape) != 1 or qsl_shape[0] < 2:
            raise RuntimeError(f"{suite} case {cid} query_start_loc must be 1-D [batch+1], got {qsl_shape}")
        batch = int(qsl_shape[0]) - 1
    else:
        batch = int(x_shape[0])
    if cache_shape is not None:
        if len(cache_shape) == 1:
            if int(cache_shape[0]) != batch:
                raise RuntimeError(f"{suite} case {cid} cache_indices length != batch")
        elif len(cache_shape) == 2:
            if int(cache_shape[0]) != batch or int(cache_shape[1]) < 1:
                raise RuntimeError(f"{suite} case {cid} 2-D cache_indices must be [batch, max_blocks]")
        else:
            raise RuntimeError(f"{suite} case {cid} cache_indices must be 1-D or 2-D")
    apc = cache_shape is not None and len(cache_shape) == 2
    if apc and shapes[6] is None:
        raise RuntimeError(
            f"{suite} case {cid}: APC (2-D cache_indices) requires num_computed_tokens "
            "(golden reads num_computed_tokens for the prefix-boundary computation)"
        )
    for idx, name in ((7, "block_idx_first_scheduled_token"),
                      (8, "block_idx_last_scheduled_token"),
                      (9, "initial_state_idx")):
        present = shapes[idx] is not None
        if apc and not present:
            raise RuntimeError(f"{suite} case {cid}: APC requires {name}")
        if not apc and present:
            raise RuntimeError(f"{suite} case {cid}: {name} provided without 2-D cache_indices")
        if present and (len(shapes[idx]) != 1 or int(shapes[idx][0]) != batch):
            raise RuntimeError(f"{suite} case {cid}: {name} must be 1-D [batch]")
    for idx, name in ((5, "num_accepted_tokens"), (6, "num_computed_tokens")):
        if shapes[idx] is not None:
            if len(shapes[idx]) != 1 or int(shapes[idx][0]) != batch:
                raise RuntimeError(f"{suite} case {cid}: {name} must be 1-D [batch]")
    if attrs["conv_mode"] == 1 and shapes[6] is None:
        raise RuntimeError(f"{suite} case {cid}: conv_mode=1 (Pangu v2) requires num_computed_tokens")

    pad_slot_id = attrs["pad_slot_id"]
    if 0 <= pad_slot_id < num_slots:
        raise RuntimeError(
            f"{suite} case {cid}: pad_slot_id={pad_slot_id} collides with a valid slot "
            f"(num_slots={num_slots}); use -1 or a value outside [0, num_slots)"
        )
    required_slots = batch * (int(cache_shape[1]) if apc else 1)
    if num_slots < required_slots:
        raise RuntimeError(
            f"{suite} case {cid} conv_states has {num_slots} slots but requires "
            f"{required_slots} globally distinct slots"
        )

    # Supplementary overrides: every present int input is explicit; float inputs
    # are generated from ranges (no overrides); absent inputs have no override.
    overrides = case.get("overrides") or {}
    if not isinstance(overrides, dict):
        raise RuntimeError(f"{suite} case {cid} overrides must be an object")
    if suite == "official" and overrides:
        raise RuntimeError(f"official case {cid} must not define overrides")
    unknown_ov = sorted(set(overrides) - set(INT_INPUT_NAMES))
    if unknown_ov:
        raise RuntimeError(f"{suite} case {cid} overrides has unsupported names {unknown_ov}")
    if suite == "supplementary":
        for name, shape in zip(INPUT_NAMES, shapes):
            if name in INT_INPUT_NAMES:
                if shape is None and name in overrides:
                    raise RuntimeError(f"{suite} case {cid}: override for absent input {name}")
                if shape is not None and name not in overrides:
                    raise RuntimeError(f"{suite} case {cid}: present int input {name} needs an explicit override")
        for name, values in overrides.items():
            shape = shapes[INPUT_NAMES.index(name)]
            if not isinstance(values, list) or not values:
                raise RuntimeError(f"{suite} case {cid} override {name} must be a non-empty list")
            if len(shape) == 1:
                if len(values) != shape[0] or any(isinstance(v, (list, bool)) or not isinstance(v, int) for v in values):
                    raise RuntimeError(f"{suite} case {cid} override {name} must be a flat int list of length {shape[0]}")
            else:
                if len(values) != shape[0] or any(not isinstance(row, list) or len(row) != shape[1] for row in values):
                    raise RuntimeError(f"{suite} case {cid} override {name} must be a {shape[0]}x{shape[1]} int matrix")
                if any(isinstance(v, bool) or not isinstance(v, int) for row in values for v in row):
                    raise RuntimeError(f"{suite} case {cid} override {name} values must be ints")

    # Layouts: only the three float tensors; last-dim stride 1 for x/conv_states.
    layouts = case.get("layout") or {}
    if not isinstance(layouts, dict):
        raise RuntimeError(f"{suite} case {cid} layout must be an object")
    unknown = sorted(set(layouts) - {"x", "weight", "conv_states"})
    if unknown:
        raise RuntimeError(f"{suite} case {cid} layout has unsupported tensor names {unknown}")
    layout_norm = {}
    shape_by_name = {"x": x_shape, "weight": w_shape, "conv_states": cs_shape}
    for name, raw_spec in layouts.items():
        shape = shape_by_name[name]
        spec = _normalize_layout_spec(raw_spec, name, shape)
        kind = spec["kind"]
        if name == "x":
            if len(shape) == 3:
                if kind == "contiguous":
                    pass
                elif kind == "strided_pad" and int(spec["dim"]) == 0:
                    pass  # dense slice of batch rows: still contiguous, golden .view works
                else:
                    raise RuntimeError(
                        f"{suite} case {cid}: 3-D x layout must stay contiguous so the "
                        f"golden x.view(-1, dim) is well-defined; got {spec}"
                    )
            else:
                if kind in ("col_strided", "transposed"):
                    raise RuntimeError(
                        f"{suite} case {cid}: x last-dim stride must be 1; got {spec}"
                    )
        elif name == "conv_states":
            if kind in ("col_strided", "transposed"):
                raise RuntimeError(
                    f"{suite} case {cid}: conv_states last-dim stride must be 1; got {spec}"
                )
        # weight allows any supported kind (including non-unit last-dim stride).
        layout_norm[name] = spec

    return {
        "x_ndim": len(x_shape),
        "x_shape": x_shape,
        "weight_shape": w_shape,
        "conv_states_shape": cs_shape,
        "K": K,
        "C": C,
        "dim": dim,
        "num_slots": num_slots,
        "dtype_str": dtype_str,
        "batch": int(batch),
        "apc": apc,
        "layout_norm": layout_norm,
        "raw_shapes": [tuple(int(x) for x in s) if s is not None else None for s in shapes],
        "raw_dtypes": list(dtypes),
        "raw_ranges": ranges,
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
    if not isinstance(supplementary, list) or len(supplementary) < 12:
        raise RuntimeError(
            "supplementary_cases.json must be a list of at least 12 supplementary cases"
        )
    seen = set()
    for case in supplementary:
        cid = case.get("case_id")
        if cid in seen:
            raise RuntimeError(f"duplicate supplementary case_id {cid!r}")
        seen.add(cid)
        if case.get("seed") is None:
            raise RuntimeError(f"supplementary case {cid} missing frozen seed")
        int(case["seed"])
        if not case.get("purpose"):
            raise RuntimeError(f"supplementary case {cid} missing purpose string")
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
    spec = importlib.util.spec_from_file_location("fused_causal_conv1d_reference", str(ref_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, FUNCTION_NAME, None)):
        raise RuntimeError(f"reference.py must define {FUNCTION_NAME}")
    if not callable(getattr(module, "get_input", None)):
        raise RuntimeError("reference.py must define get_input")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("fused_causal_conv1d_candidate", str(path))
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
        if seed is None:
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
    span = hi_f - lo_f
    rand_f64 = torch.rand(tshape, dtype=torch.float64, generator=gen)
    if math.isfinite(span):
        t = rand_f64 * span + lo_f
    else:
        t = (1.0 - rand_f64) * lo_f + rand_f64 * hi_f
    t = torch.clamp(t, finfo.min, finfo.max)
    return t.to(dt)


def _gen_int_tensor(shape, lo, hi, gen):
    """CANNBench DataGenerator int path (torch.randint, shared generator)."""
    lo_i, hi_i = int(lo), int(hi)
    tshape = tuple(int(s) for s in shape)
    if lo_i == hi_i:
        return torch.full(tshape, lo_i, dtype=torch.int32)
    return torch.randint(lo_i, hi_i + 1, tshape, generator=gen, dtype=torch.int32)


def _generate_raw_inputs(case, suite):
    """Draw the ten raw tensors in proto order from one torch.Generator(seed)."""
    static = _validate_case_structure(case, suite)
    seed = case_seed(case, suite)
    gen = torch.Generator()
    gen.manual_seed(seed)
    overrides = case.get("overrides") or {}
    tensors = []
    for name, shape, dt, vr in zip(
        INPUT_NAMES, static["raw_shapes"], static["raw_dtypes"], static["raw_ranges"]
    ):
        if shape is None:
            tensors.append(None)
            continue
        if suite == "supplementary" and name in overrides:
            tensors.append(torch.tensor(overrides[name], dtype=DTYPE_MAP[dt]))
        elif dt in FLOAT_DTYPE_NAMES:
            tensors.append(_gen_float_tensor(shape, dt, vr[0], vr[1], gen))
        elif dt == "int32":
            tensors.append(_gen_int_tensor(shape, vr[0], vr[1], gen))
        else:
            raise RuntimeError(f"{suite} case {case['case_id']} unsupported dtype {dt!r}")
    return tensors, seed, static


def generate_official_inputs(reference, case):
    """Official inputs: DataGenerator raw draw + CANNBench get_input (defaults)."""
    raw, seed, static = _generate_raw_inputs(case, "official")
    attrs = _effective_attrs(case)
    # Mirror the real evaluator: proto input names + case attrs + skip2_exist.
    # case_id and device are NOT passed, so get_input defaults apply (case_id=1,
    # device="cpu").  Effective attrs equal get_input's own defaults when absent.
    kwargs = {name: t for name, t in zip(INPUT_NAMES, raw)}
    kwargs.update(attrs)
    kwargs["skip2_exist"] = True
    state = _rng_snapshot()
    try:
        prepared = reference.get_input(**kwargs)
    finally:
        _rng_restore(state)
    if not isinstance(prepared, (tuple, list)) or len(prepared) != len(INPUT_NAMES):
        raise RuntimeError(
            f"reference.get_input must return {len(INPUT_NAMES)} tensors, got {type(prepared).__name__}"
        )
    return list(prepared), seed, static


def generate_supplementary_inputs(case):
    """Supplementary inputs: frozen explicit specs (no get_input)."""
    tensors, seed, static = _generate_raw_inputs(case, "supplementary")
    return tensors, seed, static


def _starts_and_total(cpu_inputs, geom=None):
    x = cpu_inputs[0]
    qsl = cpu_inputs[3]
    dim = int(x.shape[-1])
    total = int(x.numel() // dim)
    if qsl is not None:
        starts = [int(v) for v in qsl.tolist()]
    else:
        if x.ndim != 3:
            raise RuntimeError("2-D x requires query_start_loc")
        seq = int(x.shape[1])
        starts = [i * seq for i in range(int(x.shape[0]) + 1)]
    if len(starts) < 2 or starts[0] != 0 or starts[-1] != total:
        raise RuntimeError(
            f"query_start_loc must start at 0 and end at total tokens {total}, got {starts[:4]}...{starts[-2:]}"
        )
    if any(b < a for a, b in zip(starts, starts[1:])):
        raise RuntimeError("query_start_loc must be non-decreasing")
    return starts, total


def _apc_boundaries(L, nct, idx_first, idx_last, block_size):
    """Prefix-write boundary indices, exactly mirroring golden `causal_conv1d_golden`."""
    seq_completed_offset_token = nct % block_size
    seq_completed_offset = block_size - seq_completed_offset_token
    seq_end_offset = (L - seq_completed_offset) % block_size
    last_full_block_token_index = L - seq_end_offset
    if seq_end_offset == 0:
        last_full_block_token_index -= block_size
    n_block_to_fill = idx_last - idx_first
    boundaries = []
    for chunk in range(n_block_to_fill):
        boundary = last_full_block_token_index - (n_block_to_fill - chunk - 1) * block_size
        boundaries.append(boundary)
    return boundaries


def _validate_generated_inputs(cpu_inputs, attrs, suite, case):
    """Validate the actual generated tensors and return the actual geometry."""
    cid = case.get("case_id")
    x, weight, cs, qsl, cache, at, nct, fi, la, ini = cpu_inputs
    if x is None or weight is None or cs is None:
        raise RuntimeError(f"{suite} case {cid}: x/weight/conv_states must be present")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise RuntimeError(f"{suite} case {cid}: x dtype must be fp16/bf16, got {x.dtype}")
    if weight.dtype != x.dtype or cs.dtype != x.dtype:
        raise RuntimeError(
            f"{suite} case {cid}: x/weight/conv_states dtype mismatch "
            f"({x.dtype}, {weight.dtype}, {cs.dtype})"
        )
    dtype_str = str(x.dtype).replace("torch.", "")
    if x.ndim not in (2, 3):
        raise RuntimeError(f"{suite} case {cid}: x must be 2-D or 3-D, got {tuple(x.shape)}")
    dim = int(x.shape[-1])
    if dim < 64 or dim > 16384 or dim % 16 != 0:
        raise RuntimeError(f"{suite} case {cid}: dim={dim} must be multiple of 16 in [64, 16384]")
    if weight.ndim != 2 or int(weight.shape[1]) != dim:
        raise RuntimeError(f"{suite} case {cid}: weight shape {tuple(weight.shape)} incompatible with dim {dim}")
    K = int(weight.shape[0])
    if K not in (3, 4, 5, 6):
        raise RuntimeError(f"{suite} case {cid}: weight K={K} not in {{3,4,5,6}}")
    if cs.ndim != 3 or int(cs.shape[-1]) != dim:
        raise RuntimeError(f"{suite} case {cid}: conv_states shape {tuple(cs.shape)} incompatible with dim {dim}")
    C = int(cs.shape[1])
    num_slots = int(cs.shape[0])
    if C < K - 1:
        raise RuntimeError(f"{suite} case {cid}: conv_states state_len {C} < K-1 ({K - 1})")
    if qsl is not None:
        if qsl.dtype != torch.int32 or qsl.ndim != 1:
            raise RuntimeError(f"{suite} case {cid}: query_start_loc must be 1-D int32")
    starts, total_tokens = _starts_and_total(cpu_inputs)
    batch = len(starts) - 1
    if x.ndim == 2 and qsl is None:
        raise RuntimeError(f"{suite} case {cid}: 2-D x requires query_start_loc")
    if qsl is not None and batch < 1:
        raise RuntimeError(f"{suite} case {cid}: query_start_loc implies batch < 1")

    def _check_idx(name, t):
        if t is None:
            return
        if t.dtype != torch.int32 or t.ndim != 1 or int(t.shape[0]) != batch:
            raise RuntimeError(f"{suite} case {cid}: {name} must be 1-D int32 [batch={batch}]")

    _check_idx("num_accepted_tokens", at)
    _check_idx("num_computed_tokens", nct)
    _check_idx("block_idx_first_scheduled_token", fi)
    _check_idx("block_idx_last_scheduled_token", la)
    _check_idx("initial_state_idx", ini)

    pad_slot_id = int(attrs["pad_slot_id"])
    if 0 <= pad_slot_id < num_slots:
        raise RuntimeError(
            f"{suite} case {cid}: pad_slot_id={pad_slot_id} collides with slot range [0,{num_slots})"
        )
    if cache is not None:
        if cache.dtype != torch.int32:
            raise RuntimeError(f"{suite} case {cid}: cache_indices must be int32")
        if cache.ndim == 1:
            if int(cache.shape[0]) != batch:
                raise RuntimeError(f"{suite} case {cid}: cache_indices length != batch")
            if num_slots < batch:
                raise RuntimeError(f"{suite} case {cid}: conv_states slots {num_slots} < batch {batch}")
        elif cache.ndim == 2:
            if int(cache.shape[0]) != batch or int(cache.shape[1]) < 1:
                raise RuntimeError(f"{suite} case {cid}: 2-D cache_indices must be [batch, max_blocks]")
            if num_slots < batch * int(cache.shape[1]):
                raise RuntimeError(
                    f"{suite} case {cid}: conv_states slots {num_slots} < batch*max_blocks "
                    f"{batch * int(cache.shape[1])}"
                )
        else:
            raise RuntimeError(f"{suite} case {cid}: cache_indices must be 1-D or 2-D")
        cache_2d = cache.ndim == 2
        if cache_2d:
            if fi is None or la is None or ini is None:
                raise RuntimeError(f"{suite} case {cid}: APC requires block_idx_first/last and initial_state_idx")
        else:
            if fi is not None or la is not None or ini is not None:
                raise RuntimeError(f"{suite} case {cid}: APC indices require 2-D cache_indices")
        values = cache.reshape(-1).tolist()
        nonpad = [int(v) for v in values if int(v) != pad_slot_id]
        if len(nonpad) != len(set(nonpad)):
            raise RuntimeError(f"{suite} case {cid}: non-pad cache_indices must be globally distinct")
        bad = [v for v in nonpad if not (0 <= v < num_slots)]
        if bad:
            raise RuntimeError(f"{suite} case {cid}: cache_indices out of range: {bad[:5]}")
        if cache_2d:
            for b in range(batch):
                row = cache[b].tolist()
                is_pad = [int(v) == pad_slot_id for v in row]
                if any(is_pad) and not all(is_pad):
                    raise RuntimeError(
                        f"{suite} case {cid}: APC cache_indices row {b} must be entirely pad or entirely valid"
                    )
    else:
        cache_2d = False
        if fi is not None or la is not None or ini is not None:
            raise RuntimeError(f"{suite} case {cid}: APC indices provided without cache_indices")
        if num_slots < batch:
            raise RuntimeError(f"{suite} case {cid}: conv_states slots {num_slots} < batch {batch}")

    if at is not None:
        at_list = [int(v) for v in at.tolist()]
    else:
        at_list = None
    if nct is not None:
        nct_list = [int(v) for v in nct.tolist()]
        if any(v < 0 for v in nct_list):
            raise RuntimeError(f"{suite} case {cid}: num_computed_tokens must be >= 0")
    else:
        nct_list = None
    if attrs["conv_mode"] == 1 and nct_list is None:
        raise RuntimeError(f"{suite} case {cid}: conv_mode=1 requires num_computed_tokens")
    if cache_2d and nct_list is None:
        raise RuntimeError(
            f"{suite} case {cid}: APC (2-D cache_indices) requires num_computed_tokens"
        )

    # Per-batch semantic constraint validation (mirrors golden assertions).
    seq_lens = [b - a for a, b in zip(starts, starts[1:])]
    for b in range(batch):
        L = seq_lens[b]
        if at_list is not None:
            if L > 0:
                if not (1 <= at_list[b] <= L):
                    raise RuntimeError(
                        f"{suite} case {cid}: num_accepted_tokens[{b}]={at_list[b]} outside [1, seq_len={L}]"
                    )
            elif at_list[b] < 1:
                raise RuntimeError(f"{suite} case {cid}: num_accepted_tokens[{b}] must be >= 1")
        if cache is None:
            read = write = b
            row_apc = False
        elif cache_2d:
            row = cache[b].tolist()
            if all(int(v) == pad_slot_id for v in row):
                continue  # pad row: golden skips before any assertion
            read = int(cache[b, int(ini[b])])
            write = int(cache[b, int(la[b])])
            row_apc = True
        else:
            read = write = int(cache[b])
            row_apc = False
        if L == 0:
            continue
        if read == pad_slot_id:
            continue
        if L <= 0:
            continue
        if not (0 <= read < num_slots) or not (0 <= write < num_slots):
            raise RuntimeError(f"{suite} case {cid}: batch {b} read/write slot out of range ({read},{write})")
        if nct_list is not None and nct_list[b] == 0:
            offset = 0
        elif at_list is not None:
            offset = at_list[b] - 1
        else:
            offset = C - (K - 1)
        if offset < 0 or offset + (K - 1) > C:
            raise RuntimeError(
                f"{suite} case {cid}: batch {b} offset={offset} incompatible with C={C}, K={K}"
            )
        if row_apc:
            idx_first = int(fi[b])
            idx_last = int(la[b])
            init = int(ini[b])
            max_blocks = int(cache.shape[1])
            if not (0 <= idx_first <= idx_last < max_blocks):
                raise RuntimeError(
                    f"{suite} case {cid}: batch {b} block_idx range invalid "
                    f"(first={idx_first}, last={idx_last}, max_blocks={max_blocks})"
                )
            if not (0 <= init < max_blocks):
                raise RuntimeError(f"{suite} case {cid}: batch {b} initial_state_idx={init} out of range")
            if init > min(idx_first + 1, idx_last):
                raise RuntimeError(
                    f"{suite} case {cid}: batch {b} initial_state_idx={init} must be <= "
                    f"min(first+1={idx_first + 1}, last={idx_last})"
                )
            boundaries = _apc_boundaries(L, nct_list[b], idx_first, idx_last, int(attrs["block_size"]))
            for chunk, boundary in enumerate(boundaries):
                target = int(cache[b, idx_first + chunk])
                if not (0 <= target < num_slots):
                    raise RuntimeError(
                        f"{suite} case {cid}: batch {b} prefix target slot {target} out of range"
                    )
                if boundary <= 0 or boundary > L:
                    raise RuntimeError(
                        f"{suite} case {cid}: batch {b} chunk {chunk} boundary={boundary} "
                        f"invalid for seq_len={L}"
                    )

    # Actual geometry.
    input_shapes = [list(t.shape) if t is not None else None for t in cpu_inputs]
    input_numel = sum(int(t.numel()) for t in cpu_inputs if t is not None)
    output_numel = int(x.numel())
    itemsize = int(x.element_size())
    seq_summary = {
        "n": batch,
        "min": int(min(seq_lens)) if seq_lens else 0,
        "max": int(max(seq_lens)) if seq_lens else 0,
        "zero": int(sum(1 for v in seq_lens if v == 0)),
        "sum": int(sum(seq_lens)),
    }
    geom = {
        "x_ndim": int(x.ndim),
        "x_shape": [int(v) for v in x.shape],
        "y_shape": [int(v) for v in x.shape],
        "conv_states_shape": [int(v) for v in cs.shape],
        "weight_shape": [int(v) for v in weight.shape],
        "input_shape": input_shapes,
        "B": int(batch),
        "L": int(total_tokens),
        "D": int(dim),
        "K": int(K),
        "C": int(C),
        "num_slots": int(num_slots),
        "total_tokens": int(total_tokens),
        "seq_lens": seq_lens if batch <= 32 else None,
        "seq_lens_summary": seq_summary,
        "input_dtype": dtype_str,
        "conv_dtype": dtype_str,
        "y_dtype": dtype_str,
        "cs_dtype": dtype_str,
        "input_numel": int(input_numel),
        "output_numel": int(output_numel),
        "input_bytes": int(input_numel * itemsize),
        "output_bytes": int(output_numel * itemsize),
        "expected_output_shape": [int(v) for v in x.shape],
        "expected_conv_states_shape": [int(v) for v in cs.shape],
        "elements": int(output_numel),
        "apc": bool(cache_2d),
        "inplace": bool(attrs["inplace"]),
        "conv_mode": int(attrs["conv_mode"]),
        "residual_connection": int(attrs["residual_connection"]),
        "activation": attrs["activation"],
        "block_size": int(attrs["block_size"]),
        "pad_slot_id": int(pad_slot_id),
        "max_query_len": int(attrs["max_query_len"]),
    }
    return geom


def generate_cpu_inputs(case, suite, reference):
    """Deterministic logical CPU inputs for one case (no GPU needed).

    Official cases run the real DataGenerator + get_input path; supplementary
    cases use their frozen specs.  Returns (cpu_inputs, seed, attrs, layout_info, geom).
    """
    static = _validate_case_structure(case, suite)
    if suite == "official":
        raw, seed, _ = generate_official_inputs(reference, case)
    else:
        raw, seed, _ = generate_supplementary_inputs(case)
    layout_norm = static["layout_norm"]
    cpu_inputs, layout_info = [], {}
    for name, base in zip(INPUT_NAMES, raw):
        if base is None:
            cpu_inputs.append(None)
            continue
        spec = layout_norm.get(name)
        cpu_v, _, _, info = _layout_pair(base, spec, name, tuple(base.shape), device=None)
        cpu_inputs.append(cpu_v)
        layout_info[name] = info
    attrs = _effective_attrs(case)
    geom = _validate_generated_inputs(cpu_inputs, attrs, suite, case)
    return cpu_inputs, seed, attrs, layout_info, geom


def prepare_case(case, suite, reference):
    """Generate inputs, build logical CPU + device views and validate the case."""
    static = _validate_case_structure(case, suite)
    if suite == "official":
        raw, seed, _ = generate_official_inputs(reference, case)
    else:
        raw, seed, _ = generate_supplementary_inputs(case)
    layout_norm = static["layout_norm"]
    attrs = _effective_attrs(case)
    # Validate on CPU views first (catches malformed supplementary specs).
    cpu_inputs, layout_info = [], {}
    for name, base in zip(INPUT_NAMES, raw):
        if base is None:
            cpu_inputs.append(None)
            continue
        spec = layout_norm.get(name)
        cpu_v, _, _, info = _layout_pair(base, spec, name, tuple(base.shape), device=None)
        cpu_inputs.append(cpu_v)
        layout_info[name] = info
    geom = _validate_generated_inputs(cpu_inputs, attrs, suite, case)

    # Device views: move the backing tensor then slice on device.
    dev_inputs, dev_backings = [], []
    for name, base in zip(INPUT_NAMES, raw):
        if base is None:
            dev_inputs.append(None)
            dev_backings.append(None)
            continue
        spec = layout_norm.get(name)
        _, dev_v, dev_b, _ = _layout_pair(base, spec, name, tuple(base.shape), device=DEVICE)
        dev_inputs.append(dev_v)
        dev_backings.append(dev_b)
    return {
        "cpu_inputs": cpu_inputs,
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
# Expected mutated/untouched regions, candidate call, structural/mutation guards
# ---------------------------------------------------------------------------
def _expected_write_masks(cpu_inputs, attrs, geom):
    """Derive the conv_states rows/prefix slots the golden writes and the
    token rows of batches the golden skips (L==0 or pad-slot read).

    Mirrors golden `causal_conv1d_golden` exactly.  Returns
    ``(touched_cs: bool[num_slots, C], skipped_flat: bool[total_tokens])``.
    """
    x, weight, cs, qsl, cache, at, nct, fi, la, ini = cpu_inputs
    starts, total = _starts_and_total(cpu_inputs)
    batch = len(starts) - 1
    K = int(weight.shape[0])
    C = int(cs.shape[1])
    num_slots = int(cs.shape[0])
    block_size = int(attrs["block_size"])
    pad_slot_id = int(attrs["pad_slot_id"])
    apc = la is not None
    touched = torch.zeros((num_slots, C), dtype=torch.bool)
    skipped = torch.zeros(total, dtype=torch.bool)
    for b in range(batch):
        start, end = starts[b], starts[b + 1]
        L = end - start
        if L == 0:
            continue
        if apc:
            read = int(cache[b, int(ini[b])])
            write = int(cache[b, int(la[b])])
        elif cache is not None:
            read = write = int(cache[b])
        else:
            read = write = b
        if read == pad_slot_id:
            skipped[start:end] = True
            continue
        if nct is not None and int(nct[b]) == 0:
            offset = 0
        elif at is not None:
            offset = int(at[b]) - 1
        else:
            offset = C - (K - 1)
        P = offset + (K - 1) + L
        cache_len = min(C, P)
        touched[write, C - cache_len:C] = True
        if apc:
            idx_first = int(fi[b])
            idx_last = int(la[b])
            for chunk in range(idx_last - idx_first):
                target = int(cache[b, idx_first + chunk])
                touched[target, C - (K - 1):C] = True
    return touched, skipped


def _token_mask_to_x_mask(skipped_flat, x_shape, dim):
    """Expand a flat per-token mask to the logical x element shape."""
    if len(x_shape) == 2:
        T = int(x_shape[0])
        return skipped_flat.reshape(T, 1).expand(T, dim)
    bsz, seq = int(x_shape[0]), int(x_shape[1])
    return skipped_flat.reshape(bsz, seq, 1).expand(bsz, seq, dim)


def call_candidate(func, dev_inputs, attrs):
    """Keyword call mirroring CANNBench op_runner `func(**updated_params)`."""
    kwargs = {name: t for name, t in zip(INPUT_NAMES, dev_inputs)}
    kwargs.update(attrs)
    return func(**kwargs)


def inputs_unchanged(a, b):
    return _tensor_equal(a, b)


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
    """Validate output structure/identity; return (y, cs, info, error_or_None)."""
    inplace = bool(attrs["inplace"])
    info = {
        "inplace": inplace,
        "inplace_3d": bool(inplace and geom["x_ndim"] == 3),
        "y_is_input_x": False,
        "cs_is_input_cs": False,
        "y_aliasing": None,
        "y_is_contiguous": None,
    }
    if not isinstance(cand_out, (tuple, list)):
        return None, None, info, (
            f"candidate returned {type(cand_out).__name__}, expected tuple/list (y, conv_states)"
        )
    if len(cand_out) != 2:
        return None, None, info, (
            f"candidate returned {len(cand_out)} outputs, expected 2 (y, conv_states)"
        )
    y, cs = cand_out[0], cand_out[1]
    errors = []
    if not isinstance(y, torch.Tensor):
        errors.append(f"y must be a torch.Tensor, got {type(y).__name__}")
    if not isinstance(cs, torch.Tensor):
        errors.append(f"conv_states output must be a torch.Tensor, got {type(cs).__name__}")
    if errors:
        return (y if isinstance(y, torch.Tensor) else None,
                cs if isinstance(cs, torch.Tensor) else None, info, " | ".join(errors))

    input_x = dev_inputs[0]
    input_cs = dev_inputs[2]
    info["y_is_input_x"] = bool(y is input_x)
    info["cs_is_input_cs"] = bool(cs is input_cs)
    info["y_is_contiguous"] = bool(y.is_contiguous())
    target_device = torch.device(DEVICE)

    if y.dtype != input_x.dtype:
        errors.append(
            f"y dtype mismatch: expected {input_x.dtype}, got {y.dtype}"
        )
    if tuple(y.shape) != tuple(input_x.shape):
        errors.append(f"y shape mismatch: output={tuple(y.shape)}, expected={tuple(input_x.shape)}")
    if y.device != target_device:
        errors.append(f"y device {y.device} != {target_device}")
    if cs.dtype != input_cs.dtype:
        errors.append(
            f"conv_states dtype mismatch: expected {input_cs.dtype}, got {cs.dtype}"
        )
    if tuple(cs.shape) != tuple(input_cs.shape):
        errors.append(
            f"conv_states shape mismatch: output={tuple(cs.shape)}, expected={tuple(input_cs.shape)}"
        )
    if cs.device != target_device:
        errors.append(f"conv_states device {cs.device} != {target_device}")
    if not info["cs_is_input_cs"]:
        errors.append(
            "conv_states 输出必须与输入 conv_states 为同一对象（原地更新，returned is input）"
        )
    if inplace:
        if not info["y_is_input_x"]:
            errors.append(
                "inplace=True 时 y 必须与输入 x 为同一对象（原地写回 x，returned is input x）"
            )
    else:
        if info["y_is_input_x"]:
            errors.append(
                "inplace=False 时 y 不能是输入 x 本身（必须返回新张量）"
            )
        else:
            alias = _aliasing_input(y, dev_inputs)
            info["y_aliasing"] = alias
            if alias is not None:
                errors.append(
                    f"inplace=False 时 y 与输入 {alias} 共享存储 (aliasing): "
                    "输出必须是新分配张量"
                )
            if not info["y_is_contiguous"]:
                errors.append(
                    f"inplace=False 时输出 y 内存布局非连续 (non-contiguous): "
                    f"shape={tuple(y.shape)}, stride={tuple(y.stride())}"
                )
    if errors:
        return y, cs, info, " | ".join(errors)
    return y, cs, info, None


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
    """Run one case's correctness + contract check against golden fp64 + native_cpu."""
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
        "untouched_conv_states_ok": None,
        "skipped_batches_ok": None,
        "candidate_call_ok": False,
        "error": None,
        "elapsed_s": 0.0,
    }

    x, weight, cs, qsl, cache, at, nct, fi, la, ini = cpu_inputs
    touched_cs, skipped_flat = _expected_write_masks(cpu_inputs, attrs, geom)
    untouched_cs = ~touched_cs
    dim = int(geom["D"])
    x_shape = tuple(geom["x_shape"])
    inplace = bool(attrs["inplace"])

    # --- Golden fp64: floating inputs upcast to float64, ints unchanged ----
    g64_inputs = [
        None if t is None else (t.double() if t.is_floating_point() else t.clone())
        for t in cpu_inputs
    ]
    kwargs64 = {name: t for name, t in zip(INPUT_NAMES, g64_inputs)}
    kwargs64.update(attrs)
    g64_y, g64_cs = reference.fused_causal_conv1d(**kwargs64)
    if tuple(g64_y.shape) != tuple(x_shape):
        raise RuntimeError(
            f"golden fp64 y shape {tuple(g64_y.shape)} != x shape {x_shape} (case {case['case_id']})"
        )
    if tuple(g64_cs.shape) != tuple(cs.shape):
        raise RuntimeError(
            f"golden fp64 conv_states shape {tuple(g64_cs.shape)} != {tuple(cs.shape)}"
        )

    # --- Native CPU reference: golden in the original dtype ----------------
    gn_inputs = [None if t is None else t.clone() for t in cpu_inputs]
    kwargsn = {name: t for name, t in zip(INPUT_NAMES, gn_inputs)}
    kwargsn.update(attrs)
    gn_y, gn_cs = reference.fused_causal_conv1d(**kwargsn)
    if tuple(gn_y.shape) != tuple(x_shape) or tuple(gn_cs.shape) != tuple(cs.shape):
        raise RuntimeError("golden native output shape mismatch")

    # --- Evaluator self-checks: golden must not touch derived-untouched rows -
    untouched_exp = None
    if bool(untouched_cs.any().item()):
        untouched_exp = untouched_cs.unsqueeze(-1).expand(-1, -1, dim)
        if not _masked_equal(gn_cs, cs, untouched_exp):
            raise RuntimeError(
                f"evaluator bug: golden native conv_states changed rows derived as untouched "
                f"(case {case['case_id']})"
            )
    skipped_x_mask = None
    if bool(skipped_flat.any().item()):
        skipped_x_mask = _token_mask_to_x_mask(skipped_flat, x_shape, dim)
        if inplace:
            if not _masked_equal(gn_y, x, skipped_x_mask):
                raise RuntimeError(
                    f"evaluator bug: golden native inplace y changed x on skipped batches "
                    f"(case {case['case_id']})"
                )
        else:
            if not _masked_equal(gn_y, torch.zeros_like(gn_y), skipped_x_mask):
                raise RuntimeError(
                    f"evaluator bug: golden native y non-zero on skipped batches "
                    f"(case {case['case_id']})"
                )

    # --- Run the candidate on fresh device inputs --------------------------
    pristine_dev = [None if t is None else t.clone() for t in dev_inputs]
    pristine_backings = []
    for i, b in enumerate(dev_backings):
        if b is None:
            pristine_backings.append(None)
        elif layout_info[INPUT_NAMES[i]]["kind"] == "contiguous":
            pristine_backings.append(pristine_dev[i])
        else:
            pristine_backings.append(b.clone())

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

    y, cs_out, identity, structure_error = validate_candidate_output(
        cand_out, geom, dev_inputs, attrs
    )
    out["identity"] = identity
    if structure_error is not None:
        out["structure_error"] = structure_error
        out["error"] = structure_error
        out["aliasing"] = identity.get("y_aliasing") if identity else None
        out["elapsed_s"] = time.time() - t0
        return out

    # Candidate tensors on CPU (logical values; used by checker + masked checks).
    candidate_y_cpu = y.detach().cpu()
    candidate_cs_cpu = cs_out.detach().cpu()

    # --- Mutation checks ---------------------------------------------------
    mutation_errors = []
    # Non-mutating inputs: weight, qsl, cache, at, nct, block_idx_*, initial.
    for i in (1, 3, 4, 5, 6, 7, 8, 9):
        name = INPUT_NAMES[i]
        if dev_inputs[i] is None:
            continue
        if not inputs_unchanged(dev_inputs[i], pristine_dev[i]):
            mutation_errors.append(f"candidate mutated input {name}")
        if not inputs_unchanged(dev_backings[i], pristine_backings[i]):
            mutation_errors.append(f"candidate mutated {name} backing storage")
    # x.
    x_info = layout_info["x"]
    if inplace:
        pad_mask = _logical_mask(x_info, x_shape)
        if pad_mask is not None:
            pad_dev = (~pad_mask).to(dev_backings[0].device)
            if bool(pad_dev.any().item()) and not inputs_unchanged(
                dev_backings[0][pad_dev], pristine_backings[0][pad_dev]
            ):
                mutation_errors.append("candidate mutated x backing padding storage")
        if skipped_x_mask is not None:
            if not _masked_equal(candidate_y_cpu, x, skipped_x_mask):
                mutation_errors.append(
                    "candidate modified x on skipped/pad batches (inplace=True)"
                )
    else:
        if not inputs_unchanged(dev_inputs[0], pristine_dev[0]):
            mutation_errors.append("candidate mutated input x when inplace=False")
        if not inputs_unchanged(dev_backings[0], pristine_backings[0]):
            mutation_errors.append("candidate mutated x backing storage")
    # conv_states: padded backing region + rows outside written slots/windows.
    cs_info = layout_info["conv_states"]
    cs_pad_mask = _logical_mask(cs_info, tuple(geom["conv_states_shape"]))
    if cs_pad_mask is not None:
        pad_dev = (~cs_pad_mask).to(dev_backings[2].device)
        if bool(pad_dev.any().item()) and not inputs_unchanged(
            dev_backings[2][pad_dev], pristine_backings[2][pad_dev]
        ):
            mutation_errors.append("candidate mutated conv_states backing padding storage")
    untouched_ok = True
    if untouched_exp is not None:
        untouched_ok = _masked_equal(candidate_cs_cpu, cs, untouched_exp)
        if not untouched_ok:
            mutation_errors.append(
                "candidate modified conv_states rows outside written slots/windows"
            )
    # Skipped batches: non-inplace y must be exactly zero.
    skipped_ok = True
    if skipped_x_mask is not None and not inplace:
        skipped_ok = bool(
            torch.all(candidate_y_cpu[skipped_x_mask] == 0).item()
        ) if bool(skipped_x_mask.any().item()) else True
        if not skipped_ok:
            mutation_errors.append(
                "candidate wrote non-zero y on skipped/pad batches (inplace=False)"
            )

    out["mutation_errors"] = mutation_errors
    out["untouched_conv_states_ok"] = bool(untouched_ok)
    out["skipped_batches_ok"] = bool(skipped_ok)

    # --- Value checks: both outputs vs golden fp64 with native fallback -----
    # In-place outputs are exempt from the contiguity check (they are the input
    # objects); pass contiguous host copies so compare_single_tensor's layout
    # check sees the same values without rejecting a strided input view.
    y_for_check = candidate_y_cpu if candidate_y_cpu.is_contiguous() else candidate_y_cpu.contiguous()
    cs_for_check = candidate_cs_cpu if candidate_cs_cpu.is_contiguous() else candidate_cs_cpu.contiguous()
    r_y = compare_single_tensor(
        y_for_check,
        g64_y,
        native_output=gn_y,
        dtype_name=geom["y_dtype"],
        threshold=DTYPE_CHECKER[geom["y_dtype"]]["threshold"],
        name="y",
    )
    r_cs = compare_single_tensor(
        cs_for_check,
        g64_cs,
        native_output=gn_cs,
        dtype_name=geom["cs_dtype"],
        threshold=DTYPE_CHECKER[geom["cs_dtype"]]["threshold"],
        name="conv_states",
    )
    out["outputs"] = [_compare_summary(r_y), _compare_summary(r_cs)]
    out["outputs_pass"] = bool(
        r_y["passed"] and r_cs["passed"] and not mutation_errors
    )
    if not out["outputs_pass"] and out["error"] is None:
        parts = []
        if not r_y["passed"]:
            parts.append("y: " + (r_y.get("error_msg") or "mismatch"))
        if not r_cs["passed"]:
            parts.append("conv_states: " + (r_cs.get("error_msg") or "mismatch"))
        parts.extend(mutation_errors)
        out["error"] = "; ".join(parts)
    out["elapsed_s"] = time.time() - t0
    return out


# ---------------------------------------------------------------------------
# Timing (golden-faithful PyTorch device baseline + candidate, with restore)
# ---------------------------------------------------------------------------
def baseline_fused_causal_conv1d(reference, inputs, attrs):
    """Golden-faithful PyTorch device baseline (timed).

    Executes the imported golden's exact compute path on cuda:0:
    `reference.fused_causal_conv1d(**inputs, **attrs)`.  The golden has no
    separate bench/oracle hook for this operator, so this is the only baseline.
    """
    kwargs = {name: t for name, t in zip(INPUT_NAMES, inputs)}
    kwargs.update(attrs)
    return reference.fused_causal_conv1d(**kwargs)


def _single_call_ms(fn):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def _timed_calls_with_restore(fn, restore_fn, iters):
    """Mean per-call event latency over ``iters`` calls with restore outside window.

    Before each call a device-to-device restore copy is enqueued on the current
    stream; the start event is recorded after it, so stream order guarantees the
    restore has completed before the start timestamp and its cost is excluded.
    """
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(iters)
    ]
    for start, end in events:
        restore_fn()
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    return sum(s.elapsed_time(e) for s, e in events) / iters


def plan_timing(base_pilot_ms, cand_pilot_ms):
    """Adaptive iteration/warmup plan from one-call pilot latencies."""
    base_pilot_ms = max(float(base_pilot_ms), 1e-6)
    cand_pilot_ms = max(float(cand_pilot_ms), 1e-6)
    iters_base = int(round(TIMING_TARGET_BATCH_MS / base_pilot_ms))
    iters_base = max(1, min(TIMING_MAX_ITERS_BASE, iters_base))
    iters_cand = int(round(TIMING_TARGET_BATCH_MS / cand_pilot_ms))
    iters_cand = max(1, min(TIMING_MAX_ITERS_CAND, iters_cand))
    warmup_base = int(math.ceil(TIMING_WARMUP_TARGET_MS / base_pilot_ms))
    warmup_base = max(1, min(TIMING_WARMUP_BASE_MAX, warmup_base))
    warmup_cand = int(math.ceil(TIMING_WARMUP_TARGET_MS / cand_pilot_ms))
    warmup_cand = max(1, min(TIMING_WARMUP_CAND_MAX, warmup_cand))
    return {
        "iters_base": iters_base,
        "iters_cand": iters_cand,
        "warmup_base": warmup_base,
        "warmup_cand": warmup_cand,
        "base_pilot_ms": base_pilot_ms,
        "cand_pilot_ms": cand_pilot_ms,
    }


def bench_interleaved(
    base_fn, cand_fn, restore_fn, iters_base, iters_cand,
    warmup_base, warmup_cand, trials=TIMING_TRIALS,
):
    """Interleaved per-call latency; returns (median base_ms, median cand_ms, raw)."""
    for _ in range(warmup_base):
        restore_fn()
        base_fn()
    for _ in range(warmup_cand):
        restore_fn()
        cand_fn()
    torch.cuda.synchronize()
    base_samples, cand_samples = [], []
    for t in range(trials):
        if t % 2 == 0:
            base_samples.append(_timed_calls_with_restore(base_fn, restore_fn, iters_base))
            cand_samples.append(_timed_calls_with_restore(cand_fn, restore_fn, iters_cand))
        else:
            cand_samples.append(_timed_calls_with_restore(cand_fn, restore_fn, iters_cand))
            base_samples.append(_timed_calls_with_restore(base_fn, restore_fn, iters_base))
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
    try:
        props = torch.cuda.get_device_properties(DEVICE_INDEX)
        gcn_arch = getattr(props, "gcnArchName", None)
        total_memory = int(getattr(props, "total_memory", 0))
    except Exception:  # noqa: BLE001
        gcn_arch = None
        total_memory = None
    return {
        "device": torch.cuda.get_device_name(DEVICE_INDEX),
        "device_index": DEVICE_INDEX,
        "gcn_arch": gcn_arch,
        "total_memory_bytes": total_memory,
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
        "candidate_call": "fused_causal_conv1d(**params) keyword call, 10 tensor inputs + 8 effective attrs",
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
    if row.get("untouched_conv_states_ok") is False:
        fail_entry["untouched_conv_states_ok"] = False
    if row.get("skipped_batches_ok") is False:
        fail_entry["skipped_batches_ok"] = False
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
            geom = row.get("geometry") or {}
            result["cases"].append(
                {
                    "case_id": cid,
                    "suite": suite,
                    "passed": ok,
                    "seed": row.get("seed"),
                    "error": None if ok else (row.get("error") or "output mismatch"),
                    "elapsed_s": row.get("elapsed_s"),
                    "x_shape": geom.get("x_shape"),
                    "x_ndim": geom.get("x_ndim"),
                    "K": geom.get("K"),
                    "C": geom.get("C"),
                    "dtype": geom.get("input_dtype"),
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
    geom = geom or {}
    return {
        "case_id": case["case_id"],
        "suite": "official",
        "note": case.get("note", ""),
        # aliases consumed by hgkda dashboard / _normalize_formal_cases
        "case": f"case {case['case_id']}",
        "dtype": geom.get("input_dtype"),
        "shape": geom.get("x_shape"),
        "x_shape": geom.get("x_shape"),
        "x_ndim": geom.get("x_ndim"),
        "input_shape": geom.get("input_shape"),
        "input_dtype": geom.get("input_dtype"),
        "B": geom.get("B"),
        "L": geom.get("L"),
        "D": geom.get("D"),
        "K": geom.get("K"),
        "C": geom.get("C"),
        "num_slots": geom.get("num_slots"),
        "seq_lens": geom.get("seq_lens"),
        "seq_lens_summary": geom.get("seq_lens_summary"),
        "input_numel": geom.get("input_numel"),
        "output_numel": geom.get("output_numel"),
        "input_bytes": geom.get("input_bytes"),
        "output_bytes": geom.get("output_bytes"),
        "expected_output_shape": geom.get("expected_output_shape"),
        "expected_conv_states_shape": geom.get("expected_conv_states_shape"),
        "elements": geom.get("elements"),
        "baseline_ms": None,
        "cand_ms": None,
        "reference_us": None,
        "candidate_us": None,
        "speedup": None,
        "timing_iters": None,
        "timing_iters_cand": None,
        "timing_raw_ms": None,
        "timing_plan": None,
        "mutation_detected": False,
        "timing_restore_ok": None,
        "outputs_pass": False,
        "correctness": "failed",
    }


def _timing_mutation_detected(timing_inputs, pristine_inputs, inplace, layout_info, backings, pristine_backings):
    """Detect mutation outside the contractually-mutated targets during timing.

    Expected mutations: conv_states always; x when inplace=True.  Everything
    else (all other inputs, x when inplace=False, and all padded backings) must
    be unchanged.
    """
    errors = []
    for i in (1, 3, 4, 5, 6, 7, 8, 9):
        if timing_inputs[i] is None:
            continue
        if not inputs_unchanged(timing_inputs[i], pristine_inputs[i]):
            errors.append(f"timing mutated input {INPUT_NAMES[i]}")
    if not inplace:
        if not inputs_unchanged(timing_inputs[0], pristine_inputs[0]):
            errors.append("timing mutated input x when inplace=False")
    if not inputs_unchanged(timing_inputs[2], pristine_inputs[2]):
        # conv_states is always expected to be mutated by the timed call; the
        # restore target also proves the copy round-trip worked.
        pass
    # Padded backing regions of any non-contiguous layout must stay pristine.
    for i, name in enumerate(INPUT_NAMES):
        if timing_inputs[i] is None:
            continue
        info = layout_info.get(name)
        if info is None:
            continue
        mask = _logical_mask(info, tuple(timing_inputs[i].shape))
        if mask is None:
            continue
        pad_dev = (~mask).to(backings[i].device)
        if bool(pad_dev.any().item()) and not inputs_unchanged(
            backings[i][pad_dev], pristine_backings[i][pad_dev]
        ):
            errors.append(f"timing mutated {name} backing padding storage")
    return errors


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
                "per-call CUDA-event latency (ms); inputs restored from pristine "
                "device copies between calls OUTSIDE the event window (restore copy "
                "enqueued on the same stream before the start event); baseline and "
                "candidate interleaved per trial with alternating order; per-call ms = "
                "mean of per-call event windows within a trial; reported value = median "
                "of 7 trials; both sides target ~100 ms per trial with independent iters"
            ),
            "restore_targets": "conv_states always; x additionally when inplace=True",
            "restore_selfcheck": (
                "after the last timed call, restore_fn() is re-run and both restore "
                "targets are compared equal to the pristine copies cloned before "
                "timing; a mismatch fails the case (row.timing_restore_ok=false)"
            ),
            "baseline": (
                "golden-faithful PyTorch device path on the local NVIDIA RTX 5090: "
                "reference.fused_causal_conv1d(**inputs, **attrs) executed on cuda:0 "
                "inputs (no separate baseline_perf_us exists in the CANNBench v2.1.1 "
                "bundle; the golden has no bench hook)"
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

    # ---- Official cases: correctness + contract + timing ------------------
    for case, check in _run_cases(doc["cases"], "official", reference, cand_func):
        cid = case["case_id"]
        geom = check.get("geometry") or {}
        row = _case_row_base(case, geom)
        row["outputs_pass"] = bool(check.get("outputs_pass"))
        row["correctness"] = "passed" if row["outputs_pass"] else "failed"
        for key in ("seed", "attrs", "layout", "outputs", "identity"):
            if check.get(key) is not None:
                row[key] = check[key]
        if check.get("mutation_errors"):
            row["mutation_errors"] = check["mutation_errors"]
        if not row["outputs_pass"]:
            fail_entry = _compact_fail(check, "official", cid)
            result["failed_cases"].append(fail_entry)
        else:
            official_passed += 1

        # ---- Timing (only when the candidate call itself succeeded) ------
        if check.get("candidate_call_ok"):
            try:
                prep = prepare_case(case, "official", reference)
                timing_inputs = prep["dev_inputs"]
                timing_backings = prep["dev_backings"]
                layout_info = prep["layout_info"]
                attrs = prep["attrs"]
                inplace = bool(attrs["inplace"])
                pristine_inputs = [None if t is None else t.clone() for t in timing_inputs]
                pristine_backings = []
                for i, b in enumerate(timing_backings):
                    if b is None:
                        pristine_backings.append(None)
                    elif layout_info[INPUT_NAMES[i]]["kind"] == "contiguous":
                        pristine_backings.append(pristine_inputs[i])
                    else:
                        pristine_backings.append(b.clone())
                # Pristine device copies for the between-call restore.
                restore_cs = timing_inputs[2].clone()
                restore_x = timing_inputs[0].clone() if inplace else None

                def restore_fn():
                    timing_inputs[2].copy_(restore_cs)
                    if inplace:
                        timing_inputs[0].copy_(restore_x)

                base_fn = lambda: baseline_fused_causal_conv1d(reference, timing_inputs, attrs)  # noqa: E731
                cand_fn = lambda: call_candidate(cand_func, timing_inputs, attrs)  # noqa: E731

                with torch.no_grad():
                    restore_fn()
                    torch.cuda.synchronize()
                    base_fn()
                    torch.cuda.synchronize()
                    restore_fn()
                    base_pilot = _single_call_ms(base_fn)
                    restore_fn()
                    cand_pilot = _single_call_ms(cand_fn)
                    plan = plan_timing(base_pilot, cand_pilot)
                    base_ms, cand_ms, raw = bench_interleaved(
                        base_fn,
                        cand_fn,
                        restore_fn,
                        plan["iters_base"],
                        plan["iters_cand"],
                        plan["warmup_base"],
                        plan["warmup_cand"],
                    )
                # Self-check the restore path: after the last timed call the
                # restore must recover pristine conv_states (and x if inplace).
                restore_fn()
                torch.cuda.synchronize()
                restore_ok = _tensor_equal(timing_inputs[2], pristine_inputs[2])
                if inplace:
                    restore_ok = restore_ok and _tensor_equal(
                        timing_inputs[0], pristine_inputs[0]
                    )
                row["timing_restore_ok"] = bool(restore_ok)
                base_timing_errors = _timing_mutation_detected(
                    timing_inputs, pristine_inputs, inplace, layout_info,
                    timing_backings, pristine_backings,
                )
                if not restore_ok:
                    base_timing_errors.append(
                        "timing restore self-check failed: restore_fn did not "
                        "recover pristine inputs"
                    )
                mutated = bool(base_timing_errors)
                row["mutation_detected"] = mutated
                if mutated:
                    if row["outputs_pass"]:
                        official_passed -= 1
                    row["outputs_pass"] = False
                    row["correctness"] = "failed"
                    row["error"] = "; ".join(base_timing_errors)
                    row["mutation_errors"] = base_timing_errors
                    if not any(
                        f.get("case_id") == cid and f.get("suite") == "official"
                        for f in result["failed_cases"]
                    ):
                        result["failed_cases"].append(
                            {
                                "case_id": cid,
                                "suite": "official",
                                "error": row["error"],
                                "mutation_errors": base_timing_errors,
                            }
                        )
                row["baseline_ms"] = round(base_ms, 6)
                row["cand_ms"] = round(cand_ms, 6)
                row["reference_us"] = round(base_ms * 1000.0, 3)
                row["candidate_us"] = round(cand_ms * 1000.0, 3)
                speedup = base_ms / cand_ms if cand_ms > 0 else float("inf")
                row["speedup"] = round(speedup, 6)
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
                if (
                    row["outputs_pass"]
                    and math.isfinite(speedup)
                    and cand_ms > 0
                    and not mutated
                ):
                    speedups.append(speedup)
                print(
                    f"[evaluate] case {cid:>2d} {geom.get('input_dtype', '?'):>8s} "
                    f"x={geom.get('x_shape')} K={geom.get('K')} C={geom.get('C')} "
                    f"D={geom.get('D')} base={base_ms:8.4f}ms cand={cand_ms:8.4f}ms "
                    f"speedup={speedup:7.3f}x iters={plan['iters_base']}/{plan['iters_cand']} "
                    f"pass={row['outputs_pass']}"
                )
            except Exception as exc:  # noqa: BLE001 - timing failure
                row["error"] = f"timing failed: {type(exc).__name__}: {exc}"
                row["traceback"] = traceback.format_exc(limit=6)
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
                f"[evaluate] case {cid:>2d} {geom.get('input_dtype', '?')}: "
                f"CANDIDATE FAILED: {check.get('error')}"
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
            "elapsed_s": check.get("elapsed_s"),
            "x_shape": geom.get("x_shape"),
            "K": geom.get("K"),
            "C": geom.get("C"),
            "D": geom.get("D"),
            "dtype": geom.get("input_dtype"),
            "outputs": check.get("outputs", []),
        }
        for key in ("layout", "identity", "mutation_errors"):
            if check.get(key):
                supp_row[key] = check[key]
        if not ok and check.get("traceback"):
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
    result["checks"] = {
        "task_evaluate": {
            "status": "passed" if result["full_passed"] else "failed",
            "official": f"{official_passed}/{n_official}",
            "supplementary": f"{supplementary_passed}/{n_supp}",
            "timed_cases": f"{len(speedups)}/{n_official}",
        }
    }
    if result["full_passed"]:
        result["reason"] = (
            f"20 official cases + {n_supp} supplementary cases passed; score is the "
            "geometric mean of per-case speedups vs the golden-faithful PyTorch device "
            "baseline on local NVIDIA RTX 5090 (reference.fused_causal_conv1d on cuda:0)"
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
        description="FusedCausalConv1d CANNBench-faithful task evaluator"
    )
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True, help="path to candidate python file")
    parser.add_argument("--output", required=True, help="output directory")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device is required for FusedCausalConv1d task evaluation")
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
