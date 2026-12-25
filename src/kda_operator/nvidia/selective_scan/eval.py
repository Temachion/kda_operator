#!/usr/bin/env python3
"""Trusted task-mode evaluator for the SelectiveScan optimization task.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>   # writes <dir>/preflight.json
  python eval.py evaluate  --source <candidate.py> --output <dir>   # writes <dir>/result.json

Semantics follow CANNBench official-tasks v2.1.1 `level4/selective_scan`:

  * Operator: `selective_scan(u, delta, A, B_mat, C_mat, D_skip, z) -> y`, where
        u, delta, z : [B, L, D]   float16 / bfloat16 / float32 (same dtype)
        A           : [D, N]      same dtype, strictly negative
        B_mat, C_mat: [B, L, N]   same dtype
        D_skip      : [D]         same dtype
        y           : [B, L, D]   dtype == u.dtype
        dA[b,l,d,n]  = exp(delta[b,l,d] * A[d,n])
        dBu[b,l,d,n] = delta[b,l,d] * B_mat[b,l,n] * u[b,l,d]
        h_t = dA_t * h_{t-1} + dBu_t          (h_0 = 0, recursion over L)
        y[b,l,d] = sum_n C_mat[b,l,n] * h_t[b,d,n] + D_skip[d] * u[b,l,d]
        y = y * SiLU(z),  SiLU(z) = z * sigmoid(z)
    The golden computes internally in fp32 for all three input dtypes and casts
    the result back to the input dtype; `selective_scan_oracle` follows the
    input precision (true fp64 oracle when fed fp64 inputs).
  * Official cases: `cases.json` is a byte-identical copy of the imported
    v2.1.1 `cases.json` (sha256 pinned below), itself a lossless conversion of
    the frozen v2.1.1 `cases.yaml`.  `reference.py` is a byte-identical copy of
    the imported v2.1.1 `golden.py` (sha256 pinned below).
  * Official input generation mirrors `kernel_eval.data.data_generator.DataGenerator`
    for official cases (eval_seed = 0):
        case_id_str = "level4/selective_scan_<case_id>"
        seed = (eval_seed + int.from_bytes(sha256(case_id_str)[:8], "big") % 2**31) % 2**31
    one `torch.Generator().manual_seed(seed)` shared across all seven inputs in
    proto order (u, delta, A, B_mat, C_mat, D_skip, z), exactly as `_gen_float`:
        finfo = torch.finfo(dtype)
        lo = max(lo, finfo.min); hi = min(hi, finfo.max)
        t = torch.rand(shape, dtype=torch.float64, generator=gen) * (hi - lo) + lo
        t = torch.clamp(t, finfo.min, finfo.max).to(dtype)
    All official value ranges are finite and non-degenerate so the affine branch
    of `_gen_float` is taken (bit-identical for finite spans; the convex-
    combination overflow branch is never reached).  Supplementary cases
    (correctness only) carry frozen explicit `seed` values and optional layout
    specs; see `supplementary_cases.json` and PROVENANCE.md.
  * Correctness mirrors CANNBench with golden_precision=fp64_cpu and
    checker=relative_error:
        golden_fp64 = reference.selective_scan_oracle called on CPU with all
                      inputs upcast to float64 (true fp64 result);
        native_cpu  = reference.selective_scan called on the original-dtype CPU
                      inputs (CANNBench's same-precision reference: no
                      `<op>_bench` hook exists, so `native` is the golden
                      executed in the case dtype on CPU; for fp16/bf16 input the
                      golden itself computes in fp32 and rounds the result back);
        candidate   = loaded `selective_scan`, called positionally on cuda:0
                      with the original-dtype inputs (including any
                      non-contiguous layout / storage offset of a supplementary
                      case) under torch.no_grad(), and required to return one
                      contiguous torch.Tensor on cuda:0 with dtype == u.dtype and
                      shape (B, L, D), not aliasing any input; inputs must be
                      unmutated (values and strided padding backing storage).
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
  * Timing (protocol v2; `eval.py` v2, used from run selective-scan-r2 onward;
    performance baseline retargeted to community SOTA in the r4 campaign):
        full-call CUDA-event latency on cuda:0.
        baseline = community SOTA mamba-ssm 2.3.2.post1 selective_scan_fn
            (`baseline.py` full-call adapter: layout transposes, kernel-required
            float32 A/D casts, output transpose to contiguous [B,L,D]; the
            correctness oracle stays `reference.py` / CANNBench golden).
        Previous campaigns (r1-r3) timed the golden-faithful PyTorch CUDA path;
        those scores are golden-PyTorch-relative and are NOT comparable with
        this community-baseline series (distinct `reference_kind`).
        candidate = the loaded `selective_scan` on the same freshly generated
            device inputs.
        Warmup and iterations are adaptive (see TIMING_* constants and
        `plan_timing`): a one-call pilot per side selects
            iters       = clamp(round(100 ms / baseline_pilot_ms), 1, 8)
            warmup_base = clamp(ceil(100 ms / baseline_pilot_ms), 1, 5)
            warmup_cand = clamp(ceil(100 ms / cand_pilot_ms), 1, 10)
        so every baseline batch targets ~100 ms (>= 80 ms except the largest
        L=4096 cases where one baseline call is already ~300 ms), and warmup is
        bounded to roughly 100 ms per side.  7 trials of batched iterations are
        run with baseline/candidate interleaved and alternating order;
        per-call ms = CUDA elapsed / iters; reported value = median of 7 trials.
        v2 protocol change (timing only; correctness/checker/cases unchanged):
        before EVERY timed candidate batch (even trials: right after the
        baseline batch; odd trials: at trial start) run TIMING_PRETRIAL_CAND = 2
        untimed candidate calls on the same timing inputs and
        torch.cuda.synchronize().  Rationale: the baseline's per-step PyTorch
        allocator activity fragments the caching allocator; in v1 the first
        candidate call after a baseline batch paid ~1.3 ms host
        cudaMalloc/fragmentation (case20 even trials ~2.4 ms vs steady ~1.0 ms;
        case1 ~171 us vs ~95 us; case10 ~288 us vs ~170 us), so the median of 7
        picked slow even samples and masked kernel improvements.  The per-trial
        candidate pre-warmup measures steady full-call candidate latency while
        leaving the baseline protocol unchanged (baseline raw samples are
        stable).  Run selective-scan-r1 used v1 (seed score 183.68) and is
        superseded by v2 for run r2 onward; the v1 evaluator source is kept as
        provenance/eval_v1.py.
        Input mutation (all 7 inputs, and strided padding backing storage) during
        timing is detected and fails the case.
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

HERE = Path(__file__).resolve().parent
DEVICE = "cuda:0"
DEVICE_INDEX = 0
EVAL_SEED = 0
GOLDEN_PRECISION = "fp64_cpu"
NATIVE_PRECISION = "native_cpu"
CHECKER = "relative_error"
OP_NAME = "SelectiveScan"
FUNCTION_NAME = "selective_scan"
ORACLE_NAME = "selective_scan_oracle"
OFFICIAL_CASE_PREFIX = "level4/selective_scan"
CPU_THREADS = 4

# Integrity pins for imported, immutable reference artifacts in this directory.
CASES_SHA256 = "1eea50c265a7c30e0ab8e5db20ede85586eff0d266e83120f93514399d5fc326"
REFERENCE_SHA256 = "8a87bd09219115088f43bb23f639d1eb685a47c4889dfd57a55f78c853f3057d"
SUPPLEMENTARY_SHA256 = "f3cb5714dd0c77dced21485c897a5c80c1e524d50c09a205e80694ce3e73a3c1"

DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}
FLOAT_DTYPE_NAMES = ("float16", "bfloat16", "float32")
INPUT_NAMES = ("u", "delta", "A", "B_mat", "C_mat", "D_skip", "z")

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
TIMING_TRIALS = 7
TIMING_TARGET_BATCH_MS = 100.0
TIMING_MAX_ITERS = 8
TIMING_WARMUP_TARGET_MS = 100.0
TIMING_WARMUP_BASE_MAX = 5
TIMING_WARMUP_CAND_MAX = 10
# v2: untimed candidate calls on the same inputs immediately before EVERY timed
# candidate batch (see bench_interleaved / PROVENANCE §6/§10.6).
TIMING_PRETRIAL_CAND = 2

# Padding sentinel used to fill the unused region of strided/interleaved
# supplementary layouts (exact in fp16/bf16/fp32).  A candidate that ignores
# strides reads 3.5 instead of the logical value and fails correctness; a
# candidate that writes into the padding region is caught by the backing check.
_PAD_SENTINEL = 3.5

# Supplementary layout kinds supported by `_layout_pair`.
_LAYOUT_KINDS = ("contiguous", "strided_pad", "interleaved")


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
# Case loading, layout construction, input generation, reference loading
# ---------------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_layout_spec(spec, tensor_name, shape):
    """Return a validated, normalized layout spec dict for one input tensor."""
    if spec is None:
        spec = {"kind": "contiguous"}
    elif isinstance(spec, str):
        spec = {"kind": spec}
    elif not isinstance(spec, dict):
        raise RuntimeError(f"invalid layout spec for {tensor_name}: {spec!r}")
    kind = spec.get("kind", "contiguous")
    if kind not in _LAYOUT_KINDS:
        raise RuntimeError(f"unknown layout kind {kind!r} for {tensor_name}")
    if kind == "contiguous":
        return {"kind": "contiguous"}
    if kind == "strided_pad":
        if "dim" not in spec or "pad" not in spec:
            raise RuntimeError(f"strided_pad layout for {tensor_name} needs dim and pad")
        dim = int(spec["dim"])
        pad = int(spec["pad"])
        offset = int(spec.get("offset", 0))
        if not (0 <= dim < len(shape)):
            raise RuntimeError(
                f"strided_pad dim {dim} out of range for {tensor_name} shape {tuple(shape)}"
            )
        if pad <= 0:
            raise RuntimeError(f"strided_pad layout for {tensor_name} needs pad > 0")
        if offset < 0:
            raise RuntimeError(f"strided_pad layout for {tensor_name} needs offset >= 0")
        return {"kind": kind, "dim": dim, "pad": pad, "offset": offset}
    if kind == "interleaved":
        if len(shape) != 1:
            raise RuntimeError(
                f"interleaved layout for {tensor_name} is only valid for a 1-D tensor"
            )
        offset = int(spec.get("offset", 0))
        if offset < 0:
            raise RuntimeError(f"interleaved layout for {tensor_name} needs offset >= 0")
        return {"kind": kind, "offset": offset}
    raise RuntimeError(f"unknown layout kind {kind!r} for {tensor_name}")


def _layout_pair(base_cpu, spec, tensor_name, shape):
    """Build the logical CPU tensor and the cuda:0 tensor with the given layout.

    Returns ``(cpu_view, dev_view, dev_backing, layout_info)``.  ``dev_backing``
    is the full storage tensor that the view is sliced from (identical to
    ``dev_view`` for contiguous layouts); it is kept so the evaluator can detect
    writes into the padding region of a strided layout and report storage
    offsets.

    Device views are created by moving a contiguous backing tensor to cuda:0 and
    slicing there, so the candidate really receives a non-contiguous tensor
    (``tensor.to("cuda")`` would silently materialize a contiguous copy).
    """
    spec = _normalize_layout_spec(spec, tensor_name, shape)
    kind = spec["kind"]
    if kind == "contiguous":
        dev = base_cpu.to(DEVICE)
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
        dev_backing = backing.to(DEVICE)
        dev = dev_backing[tuple(sl)]
        info = {
            "kind": "strided_pad",
            "dim": dim,
            "pad": pad,
            "offset": offset,
            "is_contiguous": bool(dev.is_contiguous()),
            "stride": list(dev.stride()),
            "storage_offset": int(dev.storage_offset()),
            "backing_shape": list(dev_backing.shape),
        }
        return cpu, dev, dev_backing, info
    if kind == "interleaved":
        offset = int(spec.get("offset", 0))
        n = int(base_cpu.shape[0])
        backing = torch.full((offset + 2 * n,), _PAD_SENTINEL, dtype=base_cpu.dtype)
        backing[offset::2] = base_cpu
        cpu = backing[offset::2]
        dev_backing = backing.to(DEVICE)
        dev = dev_backing[offset::2]
        info = {
            "kind": "interleaved",
            "offset": offset,
            "is_contiguous": bool(dev.is_contiguous()),
            "stride": list(dev.stride()),
            "storage_offset": int(dev.storage_offset()),
            "backing_shape": list(dev_backing.shape),
        }
        return cpu, dev, dev_backing, info
    raise RuntimeError(f"unknown layout kind {kind!r}")


def _validate_case_structure(case, suite):
    """Validate one case's shapes/dtypes/ranges/attrs/layout and return geometry."""
    cid = case.get("case_id")
    if case.get("operator") != OP_NAME:
        raise RuntimeError(f"{suite} case {cid} operator mismatch: {case.get('operator')!r}")
    attrs = case.get("attrs")
    if attrs not in (None, {}):
        raise RuntimeError(f"{suite} case {cid} must have empty attrs, got {attrs!r}")
    shapes = case.get("input_shape")
    dtypes = case.get("dtype")
    ranges = case.get("value_range")
    if not (isinstance(shapes, list) and isinstance(dtypes, list) and isinstance(ranges, list)):
        raise RuntimeError(f"{suite} case {cid} must define input_shape/dtype/value_range lists")
    if not (len(shapes) == len(dtypes) == len(ranges) == len(INPUT_NAMES)):
        raise RuntimeError(
            f"{suite} case {cid} must define exactly {len(INPUT_NAMES)} inputs "
            f"(u, delta, A, B_mat, C_mat, D_skip, z)"
        )
    for name, s in zip(INPUT_NAMES, shapes):
        if not (isinstance(s, list) and s and all(isinstance(x, int) and x > 0 for x in s)):
            raise RuntimeError(f"{suite} case {cid} {name} shape must be a list of positive ints")
    if len(set(dtypes)) != 1:
        raise RuntimeError(f"{suite} case {cid} all seven inputs must share one dtype: {dtypes}")
    dtype_str = dtypes[0]
    if dtype_str not in FLOAT_DTYPE_NAMES:
        raise RuntimeError(f"{suite} case {cid} unsupported dtype {dtype_str!r}")
    u_shape, delta_shape, a_shape, b_shape, c_shape, d_shape, z_shape = [
        tuple(int(x) for x in s) for s in shapes
    ]
    if len(u_shape) != 3:
        raise RuntimeError(f"{suite} case {cid} u must be 3-D [B,L,D], got {u_shape}")
    b, l, d = u_shape
    if delta_shape != u_shape or z_shape != u_shape:
        raise RuntimeError(
            f"{suite} case {cid} u/delta/z shapes must match: {u_shape}, {delta_shape}, {z_shape}"
        )
    if len(a_shape) != 2 or a_shape[0] != d:
        raise RuntimeError(f"{suite} case {cid} A must be [D,N] with D={d}, got {a_shape}")
    n = a_shape[1]
    if b_shape != (b, l, n) or c_shape != (b, l, n):
        raise RuntimeError(
            f"{suite} case {cid} B_mat/C_mat must be [B,L,N]=({b},{l},{n}), got {b_shape}, {c_shape}"
        )
    if d_shape != (d,):
        raise RuntimeError(f"{suite} case {cid} D_skip must be [D]=({d},), got {d_shape}")
    for name, vr in zip(INPUT_NAMES, ranges):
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
            raise RuntimeError(
                f"{suite} case {cid} {name} value_range must satisfy lo < hi "
                "(degenerate constant ranges are not used by this task)"
            )
    layouts = case.get("layout") or {}
    if not isinstance(layouts, dict):
        raise RuntimeError(f"{suite} case {cid} layout must be an object")
    unknown = sorted(set(layouts) - set(INPUT_NAMES))
    if unknown:
        raise RuntimeError(f"{suite} case {cid} layout has unknown input names {unknown}")
    layout_norm = {}
    for name, shape in zip(INPUT_NAMES, shapes):
        if name in layouts:
            layout_norm[name] = _normalize_layout_spec(layouts[name], name, tuple(shape))
    return {
        "B": int(b),
        "L": int(l),
        "D": int(d),
        "N": int(n),
        "input_dtype": dtype_str,
        "input_shape": [tuple(int(x) for x in s) for s in shapes],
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
    if not isinstance(supplementary, list) or len(supplementary) != 16:
        raise RuntimeError("supplementary_cases.json must be the list of 16 supplementary cases")
    seen = set()
    for case in supplementary:
        cid = case.get("case_id")
        if not isinstance(cid, str) or not cid:
            raise RuntimeError(f"supplementary case_id must be a non-empty string: {cid!r}")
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
    spec = importlib.util.spec_from_file_location("selective_scan_reference", str(ref_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, FUNCTION_NAME, None)):
        raise RuntimeError(f"reference.py must define {FUNCTION_NAME}")
    if not callable(getattr(module, ORACLE_NAME, None)):
        raise RuntimeError(f"reference.py must define {ORACLE_NAME}")
    return module


def load_baseline():
    """Load the community-SOTA performance baseline adapter (timed denominator).

    The correctness oracle stays `reference.py`; this module is the timed
    performance baseline (see PROVENANCE.md §5 and baseline.py).  Loaded lazily
    by `run_evaluate` only, so `preflight` (correctness only) does not depend on
    the community baseline being installed.
    """
    base_path = HERE / "baseline.py"
    if not base_path.exists():
        raise RuntimeError(f"baseline.py missing at {base_path}")
    spec = importlib.util.spec_from_file_location("selective_scan_baseline", str(base_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, FUNCTION_NAME, None)):
        raise RuntimeError(f"baseline.py must define {FUNCTION_NAME}")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("selective_scan_candidate", str(path))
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


def build_case_tensors(case, suite):
    """Generate the deterministic CPU and cuda:0 inputs for one case.

    Returns ``(cpu_inputs, dev_inputs, dev_backings, seed, layout_info)`` where
    each input list is ``[u, delta, A, B_mat, C_mat, D_skip, z]`` in proto order.
    """
    seed = case_seed(case, suite)
    gen = torch.Generator()
    gen.manual_seed(seed)
    geom = _validate_case_structure(case, suite)
    shapes = geom["input_shape"]
    dtypes = case["dtype"]
    ranges = case["value_range"]
    layout_norm = geom["layout_norm"]

    cpu_inputs, dev_inputs, dev_backings = [], [], []
    layout_info = {}
    for name, shape, dtype_str, vr in zip(INPUT_NAMES, shapes, dtypes, ranges):
        base = _gen_float_tensor(shape, dtype_str, vr[0], vr[1], gen)
        cpu_v, dev_v, dev_b, info = _layout_pair(
            base, layout_norm.get(name), name, shape
        )
        cpu_inputs.append(cpu_v)
        dev_inputs.append(dev_v)
        dev_backings.append(dev_b)
        layout_info[name] = info
    return cpu_inputs, dev_inputs, dev_backings, seed, layout_info


def expected_output_shape(case):
    u_shape = tuple(int(s) for s in case["input_shape"][0])
    return (u_shape[0], u_shape[1], u_shape[2])


def case_geometry(case):
    geom = _validate_case_structure(case, "official" if case.get("seed") is None else "supplementary")
    shapes = geom["input_shape"]
    dtype_str = geom["input_dtype"]
    itemsize = torch.empty((), dtype=DTYPE_MAP[dtype_str]).element_size()
    input_numel = 0
    for shape in shapes:
        numel = 1
        for x in shape:
            numel *= int(x)
        input_numel += numel
    output_numel = geom["B"] * geom["L"] * geom["D"]
    return {
        "B": geom["B"],
        "L": geom["L"],
        "D": geom["D"],
        "N": geom["N"],
        "input_dtype": dtype_str,
        "input_shape": geom["input_shape"],
        "expected_output_shape": (geom["B"], geom["L"], geom["D"]),
        "input_numel": int(input_numel),
        "output_numel": int(output_numel),
        "input_bytes": int(input_numel * itemsize),
        "output_bytes": int(output_numel * itemsize),
    }


# ---------------------------------------------------------------------------
# Candidate invocation + correctness
# ---------------------------------------------------------------------------
def call_candidate(func, inputs):
    return func(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], inputs[6])


def inputs_unchanged(a, b):
    """Value equality (matching NaNs treated as equal) for the mutation guard."""
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    if torch.equal(a, b):
        return True
    if a.is_floating_point():
        return bool(torch.all((a == b) | (torch.isnan(a) & torch.isnan(b))).item())
    return False


def _storage_range(t):
    """Byte range of a tensor's underlying storage (for aliasing detection)."""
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
    out_range = _storage_range(out)
    if out_range[1] <= out_range[0]:
        return None
    for name, t in zip(INPUT_NAMES, inputs):
        in_range = _storage_range(t)
        if in_range[1] <= in_range[0]:
            continue
        if out_range[0] < in_range[1] and in_range[0] < out_range[1]:
            return name
    return None


def validate_output_structure(cand_out, geom, dev_inputs):
    """Return (tensor_or_None, error_or_None).

    Contract: one Tensor, dtype == input dtype, shape (B, L, D), contiguous,
    on cuda:0, not aliasing any input.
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
    if not errors:
        alias = _aliasing_input(cand_out, dev_inputs)
        if alias is not None:
            errors.append(
                f"输出与输入 {alias} 共享存储 (aliasing): output storage must be a new "
                "allocation, not a view of an input tensor"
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
    cpu_inputs, dev_inputs, dev_backings, seed, layout_info = build_case_tensors(case, suite)

    # Golden fp64: all inputs upcast to float64; oracle follows input precision
    # so it computes in fp64 (true fp64 oracle under golden_precision=fp64_cpu).
    golden_fp64 = reference.selective_scan_oracle(*[t.double() for t in cpu_inputs])
    expected = tuple(geom["expected_output_shape"])
    if tuple(golden_fp64.shape) != expected:
        raise RuntimeError(
            f"golden shape {tuple(golden_fp64.shape)} != expected {expected} "
            f"(case {case['case_id']})"
        )

    # Same-precision reference: the golden executed on the original-dtype CPU
    # inputs (CANNBench native_cpu semantics; no <op>_bench hook exists).
    native_cpu = reference.selective_scan(*cpu_inputs)
    if tuple(native_cpu.shape) != expected:
        raise RuntimeError(
            f"native_cpu shape {tuple(native_cpu.shape)} != expected {expected} "
            f"(case {case['case_id']})"
        )

    pristine_dev = [t.clone() for t in dev_inputs]
    pristine_backings = [b.clone() for b in dev_backings]
    out = {
        "case_id": case["case_id"],
        "suite": suite,
        "geometry": geom,
        "seed": seed,
        "layout": layout_info,
        "outputs_pass": False,
        "outputs": [],
        "structure_error": None,
        "aliasing": None,
        "error": None,
        "candidate_call_ok": False,
        "elapsed_s": 0.0,
    }

    cand_out = None
    try:
        with torch.no_grad():
            cand_out = call_candidate(cand_func, dev_inputs)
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

    tensor, structure_error = validate_output_structure(cand_out, geom, dev_inputs)
    if structure_error is not None:
        out["structure_error"] = structure_error
        out["error"] = structure_error
        if "共享存储" in structure_error:
            out["aliasing"] = _aliasing_input(cand_out, dev_inputs)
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
# Timing baseline (community SOTA: mamba-ssm selective_scan_fn)
# ---------------------------------------------------------------------------
def baseline_selective_scan(baseline, inputs):
    """Community-SOTA performance baseline (timed).

    `baseline.py` wraps `mamba_ssm.ops.selective_scan_interface.selective_scan_fn`
    with the full-call [B, L, D] contract adapter (layout transposes, the
    kernel-required float32 A/D casts, output transpose to contiguous [B, L, D]).
    The correctness oracle remains `reference.py`; this is only the speedup
    denominator, per HG-KDA `references/performance-baseline.md`.
    """
    return baseline.selective_scan(
        inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], inputs[6]
    )


def _batch_ms(fn, iters):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def _single_call_ms(fn):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def plan_timing(base_pilot_ms, cand_pilot_ms):
    """Adaptive iteration/warmup plan from one-call pilot latencies.

    iters targets a ~100 ms baseline batch (>= 80 ms unless one call already
    exceeds it), capped at TIMING_MAX_ITERS.  Warmup counts are bounded so each
    side spends roughly TIMING_WARMUP_TARGET_MS warming up (with the documented
    maxima 5 baseline / 10 candidate for fast cases).  `pretrial_cand` is the
    v2 per-trial candidate pre-warmup count applied before every timed
    candidate batch.
    """
    base_pilot_ms = max(float(base_pilot_ms), 1e-6)
    cand_pilot_ms = max(float(cand_pilot_ms), 1e-6)
    iters = int(round(TIMING_TARGET_BATCH_MS / base_pilot_ms))
    iters = max(1, min(TIMING_MAX_ITERS, iters))
    warmup_base = int(math.ceil(TIMING_WARMUP_TARGET_MS / base_pilot_ms))
    warmup_base = max(1, min(TIMING_WARMUP_BASE_MAX, warmup_base))
    warmup_cand = int(math.ceil(TIMING_WARMUP_TARGET_MS / cand_pilot_ms))
    warmup_cand = max(1, min(TIMING_WARMUP_CAND_MAX, warmup_cand))
    return {
        "iters": iters,
        "warmup_base": warmup_base,
        "warmup_cand": warmup_cand,
        "pretrial_cand": TIMING_PRETRIAL_CAND,
        "base_pilot_ms": base_pilot_ms,
        "cand_pilot_ms": cand_pilot_ms,
    }


def _pretrial_candidate(cand_fn, count):
    """Run `count` untimed candidate calls and synchronize (v2 pre-warmup).

    This flushes the allocator/host-side state left by the baseline batch so the
    timed candidate batch measures steady full-call latency rather than the
    first-call-after-baseline cudaMalloc/fragmentation penalty (~1.3 ms on the
    largest case).  It does not touch the baseline batches or the timed region.
    """
    for _ in range(count):
        cand_fn()
    torch.cuda.synchronize()


def bench_interleaved(
    base_fn,
    cand_fn,
    iters,
    warmup_base,
    warmup_cand,
    trials=TIMING_TRIALS,
    pretrial_cand=TIMING_PRETRIAL_CAND,
):
    """Interleaved full-call latency (v2); returns (median base_ms, median cand_ms, raw).

    Trials alternate order (even: base batch then cand batch; odd: cand batch
    then base batch).  Before EVERY timed candidate batch (both even and odd
    trials) `pretrial_cand` untimed candidate calls + cuda.synchronize() run on
    the same inputs so the timed candidate batch is steady-state.  Baseline
    protocol is unchanged.
    """
    for _ in range(warmup_base):
        base_fn()
    for _ in range(warmup_cand):
        cand_fn()
    torch.cuda.synchronize()
    base_samples, cand_samples = [], []
    for t in range(trials):
        if t % 2 == 0:
            base_samples.append(_batch_ms(base_fn, iters))
            _pretrial_candidate(cand_fn, pretrial_cand)
            cand_samples.append(_batch_ms(cand_fn, iters))
        else:
            _pretrial_candidate(cand_fn, pretrial_cand)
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
        "cpu_threads": CPU_THREADS,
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
        "supplementary_sha256": SUPPLEMENTARY_SHA256,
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
    if row.get("aliasing"):
        fail_entry["aliasing"] = row["aliasing"]
    failed_outputs = [o for o in row.get("outputs", []) if not o.get("passed")]
    if failed_outputs:
        fail_entry["outputs"] = failed_outputs
    if row.get("traceback"):
        fail_entry["traceback"] = row["traceback"]
    return fail_entry


def _run_cases(cases, suite, reference, cand_func):
    """Yield (case, row) correctness results, isolating evaluator failures."""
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
        result["traceback"] = traceback.format_exc(limit=4)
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
            result["cases"].append(
                {
                    "case_id": cid,
                    "suite": suite,
                    "passed": ok,
                    "seed": row.get("seed"),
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
        # aliases consumed by hgkda dashboard / _normalize_formal_cases
        "case": f"case {case['case_id']}",
        "dtype": geom["input_dtype"],
        "shape": [geom["B"], geom["L"], geom["D"]],
        "input_shape": [list(s) for s in geom["input_shape"]],
        "input_dtype": geom["input_dtype"],
        "B": geom["B"],
        "L": geom["L"],
        "D": geom["D"],
        "N": geom["N"],
        "input_numel": geom["input_numel"],
        "output_numel": geom["output_numel"],
        "input_bytes": geom["input_bytes"],
        "expected_output_shape": list(geom["expected_output_shape"]),
        "baseline_ms": None,
        "cand_ms": None,
        "speedup": None,
        "timing_iters": None,
        "timing_raw_ms": None,
        "timing_plan": None,
        "mutation_detected": False,
        "outputs_pass": False,
        "correctness": "failed",
    }


def run_evaluate(args):
    doc = load_cases()
    reference = load_reference()
    baseline = load_baseline()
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
            "reported only when full_passed (all 20 official + all 16 supplementary "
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
        "baseline_provenance": baseline.provenance(),
        "device": device_info(),
        **checker_metadata(),
        "timing": {
            "protocol": "v2_pretrial_cand",
            "trials": TIMING_TRIALS,
            "target_batch_ms": TIMING_TARGET_BATCH_MS,
            "max_iters": TIMING_MAX_ITERS,
            "warmup_target_ms": TIMING_WARMUP_TARGET_MS,
            "warmup_base_max": TIMING_WARMUP_BASE_MAX,
            "warmup_cand_max": TIMING_WARMUP_CAND_MAX,
            "pretrial_cand": TIMING_PRETRIAL_CAND,
            "iters_formula": "clamp(round(100 / baseline_pilot_ms), 1, 8)",
            "warmup_formula": (
                "baseline: clamp(ceil(100 / baseline_pilot_ms), 1, 5); "
                "candidate: clamp(ceil(100 / cand_pilot_ms), 1, 10)"
            ),
            "pretrial_cand_formula": (
                "fixed 2 untimed candidate calls + cuda.synchronize() immediately "
                "before every timed candidate batch (even and odd trials)"
            ),
            "metric": (
                "v2: median full-call CUDA-event latency (ms); baseline and candidate "
                "interleaved per trial (order alternates); before every timed "
                "candidate batch 2 untimed candidate calls + synchronize; per-call "
                "ms = elapsed/iters"
            ),
            "v2_rationale": (
                "v1 alternating protocol left the first candidate call after a "
                "baseline batch paying ~1.3 ms host allocator/fragmentation cost "
                "(case20 even ~2.4 ms vs steady ~1.0 ms; case1 ~171 us vs ~95 us; "
                "case10 ~288 us vs ~170 us), so the median picked slow even samples. "
                "v2 pre-warms the candidate immediately before each timed candidate "
                "batch; baseline protocol unchanged. Run selective-scan-r1 used v1 "
                "(seed score 183.68) and is superseded by v2 from r2 onward; v1 "
                "source kept as provenance/eval_v1.py."
            ),
            "baseline": (
                "community SOTA mamba-ssm 2.3.2.post1 "
                "selective_scan_interface.selective_scan_fn (selective_scan_cuda "
                "CUDA kernel locally built for RTX 5090/sm_120) through baseline.py's "
                "full-call [B,L,D] adapter (layout transposes + kernel-required "
                "float32 A/D casts + output transpose to contiguous [B,L,D]); the "
                "correctness oracle stays reference.py (CANNBench v2.1.1 golden)"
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
    for case, check in _run_cases(doc["cases"], "official", reference, cand_func):
        cid = case["case_id"]
        geom = case_geometry(case)
        row = _case_row_base(case, geom)
        row["outputs_pass"] = bool(check.get("outputs_pass"))
        row["correctness"] = "passed" if row["outputs_pass"] else "failed"
        if check.get("seed") is not None:
            row["seed"] = check["seed"]
        if check.get("layout"):
            row["layout"] = check["layout"]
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
                _, timing_inputs, timing_backings, _, _ = build_case_tensors(
                    case, "official"
                )
                pristine_inputs = [t.clone() for t in timing_inputs]
                pristine_backings = [b.clone() for b in timing_backings]
                base_fn = lambda: baseline_selective_scan(baseline, timing_inputs)  # noqa: E731
                cand_fn = lambda: call_candidate(cand_func, timing_inputs)  # noqa: E731
                with torch.no_grad():
                    # One warm baseline call, then one-call pilots per side.
                    base_fn()
                    torch.cuda.synchronize()
                    base_pilot = _single_call_ms(base_fn)
                    cand_pilot = _single_call_ms(cand_fn)
                    plan = plan_timing(base_pilot, cand_pilot)
                    base_ms, cand_ms, raw = bench_interleaved(
                        base_fn,
                        cand_fn,
                        plan["iters"],
                        plan["warmup_base"],
                        plan["warmup_cand"],
                        pretrial_cand=plan["pretrial_cand"],
                    )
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
                row["timing_iters"] = plan["iters"]
                row["timing_plan"] = {
                    "iters": plan["iters"],
                    "warmup_base": plan["warmup_base"],
                    "warmup_cand": plan["warmup_cand"],
                    "pretrial_cand": plan["pretrial_cand"],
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
                    f"[evaluate] case {cid:>2d} {geom['input_dtype']:>8s} "
                    f"B={geom['B']} L={geom['L']} D={geom['D']} N={geom['N']} "
                    f"base={base_ms:8.4f}ms cand={cand_ms:8.4f}ms "
                    f"speedup={speedup:7.3f}x iters={plan['iters']} "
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
                f"[evaluate] case {cid:>2d} {geom['input_dtype']}: "
                f"CANDIDATE FAILED: {check.get('error')}"
            )
        result["cases"].append(row)
        result["elapsed_s"] = round(time.time() - t_start, 3)

    # ---- Supplementary cases: correctness only ---------------------------
    for case, check in _run_cases(
        doc["supplementary"], "supplementary", reference, cand_func
    ):
        cid = case["case_id"]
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
        if check.get("layout"):
            supp_row["layout"] = check["layout"]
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
            "geometric mean of per-case speedups vs the community SOTA mamba-ssm "
            "2.3.2.post1 selective_scan_fn CUDA baseline (full-call [B,L,D] "
            "adapter in baseline.py; correctness oracle remains reference.py)"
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
        description="SelectiveScan CANNBench-faithful task evaluator"
    )
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True, help="path to candidate python file")
    parser.add_argument("--output", required=True, help="output directory")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device is required for SelectiveScan task evaluation")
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
