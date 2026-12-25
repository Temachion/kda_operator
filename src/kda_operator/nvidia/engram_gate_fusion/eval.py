#!/usr/bin/env python3
"""Trusted task-mode evaluator for the EngramGateFusion optimization task.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>   # writes <dir>/preflight.json
  python eval.py evaluate  --source <candidate.py> --output <dir>   # writes <dir>/result.json

Semantics follow CANNBench official-tasks v2.1.1 `level3/engram_gate_fusion`:

  * Operator: `engram_gate_fusion(keys, hidden_states, value, norm1_weight,
    norm2_weight, conv_norm_weight, conv_weight, conv_state=None, hc_mult=4,
    hidden_size=1024, kernel_size=4, dilation=3, norm_eps=1e-5)
    -> (output, conv_state_out)`
        keys, hidden_states : [B, L, HC, D]              bfloat16
        value               : [B, L, D]                  bfloat16
        norm1_weight        : [HC, D]                    float32
        norm2_weight        : [HC, D]                    float32
        conv_norm_weight    : [HC, D]                    float32
        conv_weight         : [HC*D, 1, K]               float32
        conv_state          : [B, HC*D, (K-1)*dil] or None  bfloat16
        output              : [B, L, HC, D]              bfloat16, fresh contiguous
        conv_state_out      : [B, HC*D, (K-1)*dil]       bfloat16, fresh contiguous
    With state_len = (K-1)*dilation:
        rms_k = sqrt(mean_d(keys^2) + eps);  nk = keys / rms_k * norm1_w
        rms_q = sqrt(mean_d(hidden^2) + eps); nq = hidden / rms_q * norm2_w
        raw_gate = sum_d(nk * nq) / sqrt(D)
        gate = sigmoid(sqrt(clamp_min(|raw_gate|, 1e-6)) * sign(raw_gate))
        value_gated = gate * value                          # [B,L,HC,D]
        x = RMSNorm(value_gated, conv_norm_w, eps)          # [B,L,HC,D]
        x_ch[c = hc*D+d, l] = x[b,l,hc,d]                   # [B,HC*D,L]
        x_cat = cat([conv_state, x_ch], dim=-1) if conv_state else pad_left(x_ch, state_len)
        conv_state_out = x_cat[:, :, -state_len:].to(bf16)  # empty when state_len == 0
        y = silu(conv1d(x_cat, conv_w, dilation=dil, groups=HC*D))
        output = (value_gated + y_permuted).to(bf16)
    All internal math is fp32; the golden casts both outputs back to the input
    dtype (bf16).  `conv_state` is in the post-RMSNorm x domain, chronological
    (oldest first): x_cat columns are [state_0..state_{s-1}, x_0..x_{L-1}], so
    conv_state_out[t] is column L+t of x_cat (from x when L+t >= state_len,
    otherwise from conv_state).
  * Official cases: `cases.json` is a byte-identical copy of the imported
    v2.1.1 `cases.json` (sha256 pinned below), itself a lossless conversion of
    the frozen v2.1.1 `cases.yaml`.  `reference.py` is a byte-identical copy of
    the imported v2.1.1 `golden.py` (sha256 pinned below).
  * Official input generation mirrors `kernel_eval.data.data_generator.DataGenerator`
    for official cases (eval_seed = 0):
        case_id_str = "level3/engram_gate_fusion_<case_id>"
        seed = (eval_seed + int.from_bytes(sha256(case_id_str)[:8], "big") % 2**31) % 2**31
    one `torch.Generator().manual_seed(seed)` shared across the eight inputs in
    proto order (keys, hidden_states, value, norm1_weight, norm2_weight,
    conv_norm_weight, conv_weight, conv_state), exactly as `_gen_float`:
        finfo = torch.finfo(dtype)
        lo = max(lo, finfo.min); hi = min(hi, finfo.max)
        t = torch.rand(shape, dtype=torch.float64, generator=gen) * (hi - lo) + lo
        t = torch.clamp(t, finfo.min, finfo.max).to(dtype)
    A `None` shape entry (absent conv_state) is emitted as `None` and consumes
    no RNG.  All official value ranges are finite and non-degenerate; the
    affine branch is bit-identical to `_gen_float` (the convex-combination
    overflow branch is never reached).  Supplementary cases carry frozen
    explicit `seed` values; degenerate `[v, v]` ranges are generated with
    `torch.full` exactly like `DataGenerator.generate_input_tensor` (no RNG
    consumed).  See `supplementary_cases.json` and PROVENANCE.md.
  * Correctness mirrors CANNBench with golden_precision=fp64_cpu and
    checker=relative_error:
        golden_fp64 = reference.engram_gate_fusion(**params) on CPU with all
                      inputs upcast to float64 (the golden hardcodes fp32
                      internal compute and casts outputs to the input dtype,
                      so this yields fp64 outputs computed from fp32 math);
        native_cpu  = reference.engram_gate_fusion(**params) on the
                      original-dtype CPU inputs (CANNBench's same-precision
                      reference: no `engram_gate_fusion_bench` hook exists, so
                      `native` is the golden executed in the case dtype on CPU;
                      bf16 in -> fp32 internal -> bf16 out);
        candidate   = loaded `engram_gate_fusion`, called on cuda:0 with the
                      original-dtype device inputs via the same keyword params
                      dict as CANNBench (`func(**params)`), i.e. the golden/proto
                      parameter names keys, hidden_states, value, norm1_weight,
                      norm2_weight, conv_norm_weight, conv_weight,
                      conv_state (=None when absent), hc_mult, hidden_size,
                      kernel_size, dilation, norm_eps, under torch.no_grad();
                      the candidate is required to return a
                      2-tuple/list of fresh contiguous torch.Tensors on cuda:0
                      in the order (output, conv_state_out), both bfloat16,
                      with shapes (B, L, HC, D) and (B, HC*D, (K-1)*dil),
                      neither aliasing any input; all present inputs must be
                      unmutated.
    Per-output acceptance is a faithful port of `kernel_eval.utils.compare`
    (`_compare_single_tensor`, float path), parameterized by the output dtype
    with the CANNBench thresholds:
        float16:  precision 2^-10, small_value 2^-11, small_error 2^-16,
                  cancel_boundary/zero 2^-5
        bfloat16: precision 2^-7,  small_value 2^-8,  small_error 2^-16,
                  cancel_boundary/zero 2^-3
        float32:  precision 2^-13, small_value 2^-14, small_error 2^-30,
                  cancel_boundary/zero 2^-8
    Both outputs are bf16, so both are judged at the bf16 threshold (2^-7).
    The full fallback logic (small-value count ratio <= 2, cancellation count
    ratio <= 2, normal-region native ratio MARE <= 5 / MERE <= 1.5, native
    NaN/Inf handling, display rules) is preserved verbatim.
  * Target: local NVIDIA GeForce RTX 5090 (sm_120, 170 SMs), torch 2.14.1+cu130 /
    CUDA 13.0, Triton 3.8.0 (python
    `/home/songpl/profiling-survey-experiments/NVIDIA-SOFTMAX-NSYS-NCU-20261106/.venv/bin/python`).
    All device code below runs on the CUDA runtime under the torch.cuda API;
    this task is the local NVIDIA port of the trusted Hygon BW1000 harness
    (only device / baseline / reason metadata strings differ).
  * Timing: full-call CUDA-event latency on cuda:0.
        baseline = golden-faithful PyTorch path on cuda:0:
            reference.engram_gate_fusion(**params)
            (the golden's exact fp32-internal compute + cast back to input
            dtype; the golden has no input validation, so nothing is omitted).
        candidate = the loaded `engram_gate_fusion` on the same freshly
            generated device inputs (same device tensors for both sides).
        Warmup and iterations are adaptive (see TIMING_* constants and
        `plan_timing`): a warmup floor (>=3 baseline calls, >=5 candidate
        calls) is followed by a jitter-robust pilot (median of 3 batches of 8
        calls per side, so a single host deschedule or first-launch hiccup
        cannot inflate the pilot), which selects
            iters_base  = clamp(round(100 ms / base_pilot_ms), 16, 1000)
            iters_cand  = clamp(round(100 ms / cand_pilot_ms), 64, 5000)
            warmup_base = clamp(ceil(100 ms / base_pilot_ms), 3, 16)
            warmup_cand = clamp(ceil(100 ms / cand_pilot_ms), 5, 16)
        with minimum iteration floors (16 baseline / 64 candidate) so even a
        badly inflated pilot still produces a multi-millisecond batch.  Each
        side's per-trial batch targets ~100 ms and event-resolution noise
        stays small.  `TIMING_TRIALS = 7` trials of batched iterations are run
        with baseline/candidate interleaved and alternating order; per-call
        ms = elapsed/iters; reported value = median of the 7 trials (so one
        descheduled trial is rejected).
        Input mutation (all present inputs) during timing is detected and fails
        the case.  Score = geometric mean of baseline_ms / candidate_ms over
        the 20 official cases, reported only when `full_passed` is true.

Exit code is 0 only when every official and supplementary case passes (and,
for evaluate, all 20 official cases were timed).  `full_passed` requires the
same.
"""

import sys

sys.dont_write_bytecode = True  # keep the task directory free of __pycache__

import argparse
import hashlib
import importlib.util
import inspect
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
OP_NAME = "EngramGateFusion"
FUNCTION_NAME = "engram_gate_fusion"
OFFICIAL_CASE_PREFIX = "level3/engram_gate_fusion"
CPU_THREADS = 4

# Integrity pins for imported, immutable reference artifacts in this directory.
CASES_SHA256 = "f9e6e9cc849c229c6768c799c7ced0695aeaea939b3d42f1ea466b4c27543700"
REFERENCE_SHA256 = "f9052793360d02f999d8ef63334cc3e6ff327ba6f54a3210abc313d82122d5f5"
SUPPLEMENTARY_SHA256 = "a8b114b8a4e83d31705736a30e26e676c97e928b1e02e557c410d8f9a736c0e5"

DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}
FLOAT_DTYPE_NAMES = ("float16", "bfloat16", "float32")
INPUT_NAMES = (
    "keys",
    "hidden_states",
    "value",
    "norm1_weight",
    "norm2_weight",
    "conv_norm_weight",
    "conv_weight",
    "conv_state",
)
WEIGHT_NAMES = ("norm1_weight", "norm2_weight", "conv_norm_weight", "conv_weight")
ATTR_NAMES = ("hc_mult", "hidden_size", "kernel_size", "dilation", "norm_eps")
OUTPUT_NAMES = ("output", "conv_state_out")
# proto.yaml dtype contract: activations bf16, weights fp32, conv_state optional bf16.
INPUT_DTYPE_CONTRACT = {
    "keys": "bfloat16",
    "hidden_states": "bfloat16",
    "value": "bfloat16",
    "norm1_weight": "float32",
    "norm2_weight": "float32",
    "conv_norm_weight": "float32",
    "conv_weight": "float32",
    "conv_state": "bfloat16",
}
# Both outputs are bf16 (golden casts to keys.dtype).
OUTPUT_DTYPE = "bfloat16"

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

# Fixed timing settings (documented in PROVENANCE.md).  The golden baseline is
# a short PyTorch eager graph (~0.1-2 ms/call), so the base-side iteration and
# warmup maxima are high enough for the smallest official case to reach the
# ~100 ms per-trial target.
TIMING_TRIALS = 7
TIMING_TARGET_BATCH_MS = 100.0
TIMING_MAX_ITERS_BASE = 1000
TIMING_MAX_ITERS_CAND = 5000
TIMING_WARMUP_TARGET_MS = 100.0
TIMING_WARMUP_BASE_MAX = 16
TIMING_WARMUP_CAND_MAX = 16
# Jitter-robustness floors (verifier finding: a single-call pilot could be
# inflated by host contention, collapsing iters_cand to 1-7 and biasing the
# score; a batch pilot + iteration/warmup floors prevents that).
TIMING_MIN_ITERS_BASE = 16
TIMING_MIN_ITERS_CAND = 64
TIMING_WARMUP_FLOOR_BASE = 3
TIMING_WARMUP_FLOOR_CAND = 5
TIMING_PILOT_BATCH = 8
TIMING_PILOT_REPEATS = 3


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
# Case loading, input generation, reference loading
# ---------------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_case_structure(case, suite):
    """Validate one case's shapes/dtypes/ranges/attrs and return geometry."""
    cid = case.get("case_id")
    if case.get("operator") != OP_NAME:
        raise RuntimeError(f"{suite} case {cid} operator mismatch: {case.get('operator')!r}")
    shapes = case.get("input_shape")
    dtypes = case.get("dtype")
    ranges = case.get("value_range")
    if not (isinstance(shapes, list) and isinstance(dtypes, list) and isinstance(ranges, list)):
        raise RuntimeError(f"{suite} case {cid} must define input_shape/dtype/value_range lists")
    if not (len(shapes) == len(dtypes) == len(ranges) == len(INPUT_NAMES)):
        raise RuntimeError(
            f"{suite} case {cid} must define exactly {len(INPUT_NAMES)} inputs "
            "(keys, hidden_states, value, norm1_weight, norm2_weight, "
            "conv_norm_weight, conv_weight, conv_state)"
        )
    attrs = case.get("attrs")
    if not isinstance(attrs, dict):
        raise RuntimeError(f"{suite} case {cid} attrs must be an object, got {attrs!r}")
    unknown_attrs = sorted(set(attrs) - set(ATTR_NAMES))
    if unknown_attrs:
        raise RuntimeError(f"{suite} case {cid} has unknown attrs {unknown_attrs}")
    missing_attrs = sorted(set(ATTR_NAMES) - set(attrs))
    if missing_attrs:
        raise RuntimeError(
            f"{suite} case {cid} must carry explicit attrs {list(ATTR_NAMES)}; "
            f"missing {missing_attrs}"
        )
    for name in ("hc_mult", "hidden_size", "kernel_size", "dilation"):
        if not _is_int(attrs[name]) or attrs[name] <= 0:
            raise RuntimeError(
                f"{suite} case {cid} attr {name} must be a positive int, got {attrs[name]!r}"
            )
    if not _is_number(attrs["norm_eps"]) or not math.isfinite(float(attrs["norm_eps"])):
        raise RuntimeError(f"{suite} case {cid} attr norm_eps must be finite, got {attrs['norm_eps']!r}")
    if float(attrs["norm_eps"]) <= 0.0:
        raise RuntimeError(f"{suite} case {cid} attr norm_eps must be > 0")
    norm_attrs = {
        "hc_mult": int(attrs["hc_mult"]),
        "hidden_size": int(attrs["hidden_size"]),
        "kernel_size": int(attrs["kernel_size"]),
        "dilation": int(attrs["dilation"]),
        "norm_eps": float(attrs["norm_eps"]),
    }

    for name, shape, dtype, vr in zip(INPUT_NAMES, shapes, dtypes, ranges):
        if shape is None:
            if name != "conv_state":
                raise RuntimeError(f"{suite} case {cid} {name} shape must not be None")
            if dtype is not None or vr is not None:
                raise RuntimeError(
                    f"{suite} case {cid} absent conv_state must have null dtype/value_range"
                )
            continue
        if not (
            isinstance(shape, list)
            and shape
            and all(_is_int(x) and x >= 0 for x in shape)
        ):
            raise RuntimeError(
                f"{suite} case {cid} {name} shape must be a list of non-negative ints"
            )
        if name != "conv_state" and any(int(x) <= 0 for x in shape):
            raise RuntimeError(f"{suite} case {cid} {name} shape must be positive")
        expected_dtype = INPUT_DTYPE_CONTRACT[name]
        if dtype != expected_dtype:
            raise RuntimeError(
                f"{suite} case {cid} {name} dtype must be {expected_dtype} per proto.yaml, "
                f"got {dtype!r}"
            )
        if not (isinstance(vr, list) and len(vr) == 2):
            raise RuntimeError(f"{suite} case {cid} {name} value_range must be [lo, hi]")
        lo, hi = vr
        if not (_is_number(lo) and _is_number(hi)):
            raise RuntimeError(f"{suite} case {cid} {name} value_range endpoints must be numbers")
        lo_f, hi_f = float(lo), float(hi)
        if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
            raise RuntimeError(f"{suite} case {cid} {name} value_range must be finite")
        if lo_f > hi_f:
            raise RuntimeError(
                f"{suite} case {cid} {name} value_range must satisfy lo <= hi "
                "(lo == hi is the degenerate zero/constant branch of DataGenerator)"
            )

    key_shape = tuple(int(x) for x in shapes[0])
    if len(key_shape) != 4:
        raise RuntimeError(f"{suite} case {cid} keys must be 4-D [B,L,HC,D], got {key_shape}")
    b, l, hc, d = key_shape
    if tuple(int(x) for x in shapes[1]) != key_shape:
        raise RuntimeError(
            f"{suite} case {cid} hidden_states shape {shapes[1]} != keys shape {list(key_shape)}"
        )
    if tuple(int(x) for x in shapes[2]) != (b, l, d):
        raise RuntimeError(
            f"{suite} case {cid} value shape must be [B,L,D]=({b},{l},{d}), got {shapes[2]}"
        )
    for idx, name in ((3, "norm1_weight"), (4, "norm2_weight"), (5, "conv_norm_weight")):
        if tuple(int(x) for x in shapes[idx]) != (hc, d):
            raise RuntimeError(
                f"{suite} case {cid} {name} shape must be [HC,D]=({hc},{d}), got {shapes[idx]}"
            )
    k = norm_attrs["kernel_size"]
    dil = norm_attrs["dilation"]
    state_len = (k - 1) * dil
    if tuple(int(x) for x in shapes[6]) != (hc * d, 1, k):
        raise RuntimeError(
            f"{suite} case {cid} conv_weight shape must be [HC*D,1,K]=({hc * d},1,{k}), "
            f"got {shapes[6]}"
        )
    if norm_attrs["hc_mult"] != hc:
        raise RuntimeError(
            f"{suite} case {cid} hc_mult={norm_attrs['hc_mult']} != keys.shape[2]={hc}"
        )
    if norm_attrs["hidden_size"] != d:
        raise RuntimeError(
            f"{suite} case {cid} hidden_size={norm_attrs['hidden_size']} != keys.shape[3]={d}"
        )
    state_present = shapes[7] is not None
    if state_present:
        st = tuple(int(x) for x in shapes[7])
        if st != (b, hc * d, state_len):
            raise RuntimeError(
                f"{suite} case {cid} conv_state shape must be [B,HC*D,(K-1)*dil]="
                f"({b},{hc * d},{state_len}), got {st}"
            )

    input_shape = [None if s is None else tuple(int(x) for x in s) for s in shapes]
    output_shape = (b, l, hc, d)
    state_out_shape = (b, hc * d, state_len)
    output_specs = (
        ("output", output_shape, OUTPUT_DTYPE),
        ("conv_state_out", state_out_shape, OUTPUT_DTYPE),
    )
    return {
        "B": int(b),
        "L": int(l),
        "HC": int(hc),
        "D": int(d),
        "K": int(k),
        "dilation": int(dil),
        "norm_eps": float(norm_attrs["norm_eps"]),
        "state_len": int(state_len),
        "state_present": bool(state_present),
        "attrs": norm_attrs,
        "input_dtype": "bfloat16",
        "input_shape": input_shape,
        "output_specs": output_specs,
        "expected_output_shape": output_shape,
        "conv_state_out_shape": state_out_shape,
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
    if not isinstance(supplementary, list) or len(supplementary) < 16:
        raise RuntimeError(
            "supplementary_cases.json must be a list of at least 16 supplementary cases"
        )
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
    spec = importlib.util.spec_from_file_location("engram_gate_fusion_reference", str(ref_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, FUNCTION_NAME, None)):
        raise RuntimeError(f"reference.py must define {FUNCTION_NAME}")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("engram_gate_fusion_candidate", str(path))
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
    """CANNBench DataGenerator.generate_input_tensor, bit-faithful.

    * degenerate ``lo == hi`` -> ``torch.full`` without consuming RNG
      (DataGenerator checks ``min_val == max_val`` before ``_gen_float``);
    * otherwise the uniform affine fp64 path with the finfo clamp, mirroring
      ``_gen_float`` (finite spans: the convex-combination overflow branch is
      never reached for bf16/fp32 ranges).
    """
    if dtype_str not in DTYPE_MAP:
        raise RuntimeError(f"unsupported dtype {dtype_str!r}")
    dt = DTYPE_MAP[dtype_str]
    lo_f = float(lo)
    hi_f = float(hi)
    shape_t = tuple(int(s) for s in shape)
    if lo_f == hi_f:
        return torch.full(shape_t, lo_f, dtype=dt)
    finfo = torch.finfo(dt)
    lo_f = max(lo_f, finfo.min)
    hi_f = min(hi_f, finfo.max)
    span = hi_f - lo_f
    if not math.isfinite(span):
        raise RuntimeError(
            f"value_range [{lo}, {hi}] has non-finite span; convex-combination "
            "branch of DataGenerator._gen_float is not used by this task"
        )
    t = torch.rand(shape_t, dtype=torch.float64, generator=gen) * span + lo_f
    t = torch.clamp(t, finfo.min, finfo.max)
    return t.to(dt)


def generate_cpu_inputs(case, suite):
    """Generate the deterministic logical CPU inputs for one case (no GPU).

    Uses the same seed, single ``torch.Generator`` order and per-input
    generation as ``build_case_tensors`` but never touches cuda:0, so input
    identity can be verified on a CPU-only host.  Returns ``(cpu_inputs, seed)``
    where ``cpu_inputs`` is ``[keys, hidden_states, value, norm1_weight,
    norm2_weight, conv_norm_weight, conv_weight, conv_state_or_None]``.
    """
    seed = case_seed(case, suite)
    gen = torch.Generator()
    gen.manual_seed(seed)
    geom = _validate_case_structure(case, suite)
    shapes = geom["input_shape"]
    dtypes = case["dtype"]
    ranges = case["value_range"]

    cpu_inputs = []
    for shape, dtype_str, vr in zip(shapes, dtypes, ranges):
        if shape is None:
            cpu_inputs.append(None)
            continue
        cpu_inputs.append(_gen_float_tensor(shape, dtype_str, vr[0], vr[1], gen))
    return cpu_inputs, seed


def build_case_tensors(case, suite):
    """Generate the deterministic CPU and cuda:0 inputs for one case.

    Returns ``(cpu_inputs, dev_inputs, dev_backings, seed)`` where each input
    list is in proto order with ``None`` for an absent conv_state.
    """
    cpu_inputs, seed = generate_cpu_inputs(case, suite)
    dev_inputs = [None if t is None else t.to(DEVICE) for t in cpu_inputs]
    dev_backings = list(dev_inputs)
    return cpu_inputs, dev_inputs, dev_backings, seed


def case_geometry(case):
    geom = _validate_case_structure(
        case, "official" if case.get("seed") is None else "supplementary"
    )
    itemsize = torch.empty((), dtype=DTYPE_MAP["bfloat16"]).element_size()
    input_numel = 0
    input_bytes = 0
    for name, shape, dtype in zip(INPUT_NAMES, geom["input_shape"], case["dtype"]):
        if shape is None:
            continue
        numel = 1
        for x in shape:
            numel *= int(x)
        input_numel += numel
        input_bytes += numel * torch.empty((), dtype=DTYPE_MAP[dtype]).element_size()
    output_numel = geom["B"] * geom["L"] * geom["HC"] * geom["D"]
    state_numel = geom["B"] * geom["HC"] * geom["D"] * geom["state_len"]
    return {
        "B": geom["B"],
        "L": geom["L"],
        "HC": geom["HC"],
        "D": geom["D"],
        "K": geom["K"],
        "dilation": geom["dilation"],
        "norm_eps": geom["norm_eps"],
        "state_len": geom["state_len"],
        "state_present": geom["state_present"],
        "attrs": geom["attrs"],
        "input_dtype": geom["input_dtype"],
        "input_shape": geom["input_shape"],
        "output_specs": geom["output_specs"],
        "expected_output_shape": geom["expected_output_shape"],
        "conv_state_out_shape": geom["conv_state_out_shape"],
        "input_numel": int(input_numel),
        "output_numel": int(output_numel),
        "state_numel": int(state_numel),
        "input_bytes": int(input_bytes),
        "output_bytes": int((output_numel + state_numel) * itemsize),
    }


# ---------------------------------------------------------------------------
# Candidate invocation + correctness
# ---------------------------------------------------------------------------
def build_call_params(golden_func, tensors, attrs):
    """Build the CANNBench-style keyword params dict for one invocation.

    CANNBench `ParamBuilder.build_call_params` maps the input tensors to the
    golden's tensor parameters in signature order and the case attrs to the
    remaining parameters, then invokes `func(**params)` (including
    `conv_state=None` when the optional state is absent, and all five attrs).
    This harness builds the same dict from the imported golden's signature and
    calls golden, native_cpu and the candidate with `**params`, so a candidate
    whose parameter names differ from the proto/golden signature fails.
    """
    sig = inspect.signature(golden_func)
    names = list(sig.parameters)
    expected = set(INPUT_NAMES) | set(ATTR_NAMES)
    if set(names) != expected or len(names) != len(expected):
        raise RuntimeError(
            f"golden signature parameters {names} do not match the expected "
            f"proto names {list(INPUT_NAMES) + list(ATTR_NAMES)}"
        )
    params = {}
    for name in names:
        if name in ATTR_NAMES:
            params[name] = attrs[name]
        else:
            params[name] = tensors[INPUT_NAMES.index(name)]
    return params


def call_candidate(func, params):
    return func(**params)


def inputs_unchanged(a, b):
    """Value equality (matching NaNs treated as equal) for the mutation guard."""
    if a is None or b is None:
        return a is None and b is None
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
        if t is None:
            continue
        in_range = _storage_range(t)
        if in_range[1] <= in_range[0]:
            continue
        if out_range[0] < in_range[1] and in_range[0] < out_range[1]:
            return name
    return None


def validate_output_structure(cand_out, geom, dev_inputs):
    """Return (tensors_or_None, error_or_None).

    Contract: a 2-tuple/list of Tensors in the order (output, conv_state_out),
    each on cuda:0, contiguous, fresh (no input-storage aliasing), with the
    per-output dtype/shape contract (both bf16).
    """
    if isinstance(cand_out, torch.Tensor):
        return None, (
            "candidate returned a single torch.Tensor; expected a 2-tuple "
            "(output, conv_state_out)"
        )
    if not isinstance(cand_out, (tuple, list)):
        return None, (
            f"candidate returned {type(cand_out).__name__}, expected a 2-tuple "
            "(output, conv_state_out)"
        )
    tensors = list(cand_out)
    if len(tensors) != len(geom["output_specs"]):
        return None, (
            f"candidate returned {len(tensors)} outputs, expected "
            f"{len(geom['output_specs'])} (output, conv_state_out)"
        )
    errors = []
    target_device = torch.device(DEVICE)
    for (oname, oshape, odtype), t in zip(geom["output_specs"], tensors):
        if not isinstance(t, torch.Tensor):
            errors.append(
                f"{oname}: 返回值类型为 {type(t).__name__}，期望 torch.Tensor"
            )
            continue
        if t.dtype != DTYPE_MAP[odtype]:
            errors.append(
                f"{oname}: 输出 dtype 不匹配: 期望 {odtype}，实际 "
                f"{str(t.dtype).replace('torch.', '')}"
            )
        if tuple(t.shape) != tuple(oshape):
            errors.append(
                f"{oname}: 输出 shape 不匹配: output={tuple(t.shape)}, "
                f"expected={tuple(oshape)}"
            )
        if t.device != target_device:
            errors.append(f"{oname}: 输出 device {t.device} != {target_device}")
        if not t.is_contiguous():
            errors.append(
                f"{oname}: 输出内存布局非连续 (non-contiguous): "
                f"shape={tuple(t.shape)}, stride={tuple(t.stride())}"
            )
        alias = _aliasing_input(t, dev_inputs)
        if alias is not None:
            errors.append(
                f"{oname}: 输出与输入 {alias} 共享存储 (aliasing): output storage "
                "must be a new allocation, not a view of an input tensor"
            )
    if errors:
        return None, " | ".join(errors)
    return tensors, None


def _check_mutation(dev_inputs, pristine_dev, dev_backings, pristine_backings):
    """True if any present input view or its backing storage changed."""
    if not all(inputs_unchanged(a, b) for a, b in zip(dev_inputs, pristine_dev)):
        return True
    if not all(inputs_unchanged(a, b) for a, b in zip(dev_backings, pristine_backings)):
        return True
    return False


_OUTPUT_DETAIL_KEYS = (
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
)


def _output_summary(r, name, index, tensor, native):
    summary = {
        "name": name,
        "index": index,
        "dtype": r["dtype"],
        "shape": list(tensor.shape),
        "passed": bool(r["passed"]),
        "threshold": r["threshold"],
        "mere": r["mere"],
        "mare": r["mare"],
        "native_has_nan": bool(torch.isnan(native).any().item()) if native.numel() else False,
        "native_has_inf": bool(torch.isinf(native).any().item()) if native.numel() else False,
    }
    for key in _OUTPUT_DETAIL_KEYS:
        if key in r and r[key] is not None:
            summary[key] = r[key]
    if r.get("error_msg"):
        summary["error"] = r["error_msg"]
    return summary


def check_case(case, reference, suite, cand_func):
    """Run one case's correctness check against golden fp64 + native_cpu."""
    t0 = time.time()
    geom = case_geometry(case)
    cpu_inputs, dev_inputs, dev_backings, seed = build_case_tensors(case, suite)
    attrs = geom["attrs"]

    # Golden fp64: all present inputs upcast to float64; the golden hardcodes
    # fp32 internal compute and casts outputs to the input dtype (fp64), so the
    # returned outputs are fp64 tensors computed from fp32 math.
    golden_params = build_call_params(
        reference.engram_gate_fusion,
        [None if t is None else t.double() for t in cpu_inputs],
        attrs,
    )
    golden_fp64 = reference.engram_gate_fusion(**golden_params)
    # Same-precision reference: the golden executed on the original-dtype CPU
    # inputs (CANNBench native_cpu semantics; no engram_gate_fusion_bench hook
    # exists).  bf16 in -> fp32 internal -> bf16 out.
    native_params = build_call_params(
        reference.engram_gate_fusion, cpu_inputs, attrs
    )
    native_cpu = reference.engram_gate_fusion(**native_params)
    # Candidate params: same keyword names/attrs, original-dtype device tensors.
    cand_params = build_call_params(
        reference.engram_gate_fusion, dev_inputs, attrs
    )

    outputs = []
    for golden_list, label in ((golden_fp64, "golden"), (native_cpu, "native_cpu")):
        if not isinstance(golden_list, (tuple, list)) or len(golden_list) != len(
            geom["output_specs"]
        ):
            raise RuntimeError(
                f"{label} must return {len(geom['output_specs'])} outputs for case "
                f"{case['case_id']}"
            )
        outputs.append(golden_list)
    golden_fp64, native_cpu = outputs

    for i, (oname, oshape, odtype) in enumerate(geom["output_specs"]):
        g = golden_fp64[i]
        n_out = native_cpu[i]
        if not isinstance(g, torch.Tensor) or not isinstance(n_out, torch.Tensor):
            raise RuntimeError(f"case {case['case_id']} {oname}: reference output is not a Tensor")
        if tuple(g.shape) != tuple(oshape):
            raise RuntimeError(
                f"golden {oname} shape {tuple(g.shape)} != expected {tuple(oshape)} "
                f"(case {case['case_id']})"
            )
        if tuple(n_out.shape) != tuple(oshape):
            raise RuntimeError(
                f"native_cpu {oname} shape {tuple(n_out.shape)} != expected "
                f"{tuple(oshape)} (case {case['case_id']})"
            )
        if g.dtype != torch.float64:
            raise RuntimeError(
                f"golden {oname} dtype {g.dtype} != float64 (case {case['case_id']})"
            )
        if n_out.dtype != DTYPE_MAP[odtype]:
            raise RuntimeError(
                f"native_cpu {oname} dtype {n_out.dtype} != {odtype} "
                f"(case {case['case_id']})"
            )

    pristine_dev = [None if t is None else t.clone() for t in dev_inputs]
    pristine_backings = [None if b is None else b.clone() for b in dev_backings]
    out = {
        "case_id": case["case_id"],
        "suite": suite,
        "geometry": geom,
        "seed": seed,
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
            cand_out = call_candidate(cand_func, cand_params)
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

    tensors, structure_error = validate_output_structure(cand_out, geom, dev_inputs)
    if structure_error is not None:
        out["structure_error"] = structure_error
        out["error"] = structure_error
        # Best-effort aliasing attribution for the failure report.
        if isinstance(cand_out, (tuple, list)):
            for t in cand_out:
                if isinstance(t, torch.Tensor):
                    alias = _aliasing_input(t, dev_inputs)
                    if alias is not None:
                        out["aliasing"] = alias
                        break
        elif isinstance(cand_out, torch.Tensor):
            out["aliasing"] = _aliasing_input(cand_out, dev_inputs)
        out["elapsed_s"] = time.time() - t0
        return out

    all_passed = True
    for i, ((oname, oshape, odtype), tensor) in enumerate(
        zip(geom["output_specs"], tensors)
    ):
        r = compare_single_tensor(
            tensor,
            golden_fp64[i],
            native_output=native_cpu[i],
            dtype_name=odtype,
            threshold=DTYPE_CHECKER[odtype]["threshold"],
            name=oname,
        )
        out["outputs"].append(_output_summary(r, oname, i, tensor, native_cpu[i]))
        all_passed = all_passed and bool(r["passed"])
    out["outputs_pass"] = all_passed
    if not all_passed:
        failed = [o for o in out["outputs"] if not o["passed"]]
        out["error"] = "output mismatch: " + "; ".join(
            f"{o['name']}: {o.get('error', 'failed')}" for o in failed
        )
    out["elapsed_s"] = time.time() - t0
    return out


# ---------------------------------------------------------------------------
# Timing baseline (golden-faithful PyTorch CUDA path)
# ---------------------------------------------------------------------------
def baseline_engram_gate_fusion(reference, params):
    """Golden-faithful PyTorch CUDA baseline (timed).

    This is the imported golden's exact compute path executed on cuda:0:
    `reference.engram_gate_fusion(**params)` (fp32 internal compute,
    output/conv_state_out cast back to keys.dtype).  The golden has no input
    validation or extra branches, so nothing is omitted.
    """
    return reference.engram_gate_fusion(**params)


def _batch_ms(fn, iters):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def _pilot_ms(fn):
    """Jitter-robust per-call pilot latency (ms).

    Runs TIMING_PILOT_REPEATS batches of TIMING_PILOT_BATCH calls and takes
    the median of the per-call batch latencies.  A batch amortizes event
    overhead; the median rejects a single descheduled batch (host contention
    or first-launch hiccup) that would otherwise inflate a one-call pilot and
    collapse iters_cand.
    """
    samples = [
        _batch_ms(fn, TIMING_PILOT_BATCH) for _ in range(TIMING_PILOT_REPEATS)
    ]
    return statistics.median(samples)


def plan_timing(base_pilot_ms, cand_pilot_ms):
    """Adaptive iteration/warmup plan from jitter-robust pilot latencies.

    The two sides are batched independently so each trial batch targets
    TIMING_TARGET_BATCH_MS; iteration floors (16 baseline / 64 candidate) and
    warmup floors (3 / 5) keep each trial a multi-millisecond batch even when
    the pilot is inflated by host jitter.  Warmup counts are bounded so each
    side spends roughly TIMING_WARMUP_TARGET_MS warming up.
    """
    base_pilot_ms = max(float(base_pilot_ms), 1e-6)
    cand_pilot_ms = max(float(cand_pilot_ms), 1e-6)
    iters_base = int(round(TIMING_TARGET_BATCH_MS / base_pilot_ms))
    iters_base = max(TIMING_MIN_ITERS_BASE, min(TIMING_MAX_ITERS_BASE, iters_base))
    iters_cand = int(round(TIMING_TARGET_BATCH_MS / cand_pilot_ms))
    iters_cand = max(TIMING_MIN_ITERS_CAND, min(TIMING_MAX_ITERS_CAND, iters_cand))
    warmup_base = int(math.ceil(TIMING_WARMUP_TARGET_MS / base_pilot_ms))
    warmup_base = max(TIMING_WARMUP_FLOOR_BASE, min(TIMING_WARMUP_BASE_MAX, warmup_base))
    warmup_cand = int(math.ceil(TIMING_WARMUP_TARGET_MS / cand_pilot_ms))
    warmup_cand = max(TIMING_WARMUP_FLOOR_CAND, min(TIMING_WARMUP_CAND_MAX, warmup_cand))
    return {
        "iters_base": iters_base,
        "iters_cand": iters_cand,
        "warmup_base": warmup_base,
        "warmup_cand": warmup_cand,
        "base_pilot_ms": base_pilot_ms,
        "cand_pilot_ms": cand_pilot_ms,
    }


def bench_interleaved(
    base_fn, cand_fn, iters_base, iters_cand, warmup_base, warmup_cand,
    trials=TIMING_TRIALS,
):
    """Interleaved full-call latency; returns (median base_ms, median cand_ms, raw)."""
    for _ in range(warmup_base):
        base_fn()
    for _ in range(warmup_cand):
        cand_fn()
    torch.cuda.synchronize()
    base_samples, cand_samples = [], []
    for t in range(trials):
        if t % 2 == 0:
            base_samples.append(_batch_ms(base_fn, iters_base))
            cand_samples.append(_batch_ms(cand_fn, iters_cand))
        else:
            cand_samples.append(_batch_ms(cand_fn, iters_cand))
            base_samples.append(_batch_ms(base_fn, iters_base))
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
    except Exception:  # noqa: BLE001
        gcn_arch = None
    return {
        "device": torch.cuda.get_device_name(DEVICE_INDEX),
        "device_index": DEVICE_INDEX,
        "gcn_arch": gcn_arch,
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
        "output_names": list(OUTPUT_NAMES),
        "output_dtypes": [OUTPUT_DTYPE, OUTPUT_DTYPE],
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
        "shape": [geom["B"], geom["L"], geom["HC"], geom["D"]],
        "input_shape": [
            None if s is None else list(s) for s in geom["input_shape"]
        ],
        "input_dtype": geom["input_dtype"],
        "B": geom["B"],
        "L": geom["L"],
        "HC": geom["HC"],
        "D": geom["D"],
        "K": geom["K"],
        "dilation": geom["dilation"],
        "norm_eps": geom["norm_eps"],
        "state_len": geom["state_len"],
        "state_present": geom["state_present"],
        "input_numel": geom["input_numel"],
        "output_numel": geom["output_numel"],
        "state_numel": geom["state_numel"],
        "input_bytes": geom["input_bytes"],
        "output_bytes": geom["output_bytes"],
        "expected_output_shape": list(geom["expected_output_shape"]),
        "conv_state_out_shape": list(geom["conv_state_out_shape"]),
        "elements": geom["output_numel"],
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
            "min_iters_base": TIMING_MIN_ITERS_BASE,
            "min_iters_cand": TIMING_MIN_ITERS_CAND,
            "warmup_floor_base": TIMING_WARMUP_FLOOR_BASE,
            "warmup_floor_cand": TIMING_WARMUP_FLOOR_CAND,
            "pilot_batch": TIMING_PILOT_BATCH,
            "pilot_repeats": TIMING_PILOT_REPEATS,
            "iters_base_formula": "clamp(round(100 / baseline_pilot_ms), 16, 1000)",
            "iters_cand_formula": "clamp(round(100 / cand_pilot_ms), 64, 5000)",
            "pilot_method": (
                "warmup floor (3 baseline / 5 candidate calls), then median of "
                "3 event-timed batches of 8 calls per side; a single-call pilot "
                "is NOT used (host jitter could inflate it and collapse iters)"
            ),
            "warmup_formula": (
                "baseline: clamp(ceil(100 / baseline_pilot_ms), 3, 16); "
                "candidate: clamp(ceil(100 / cand_pilot_ms), 5, 16)"
            ),
            "metric": (
                "median full-call CUDA-event latency (ms); baseline and candidate "
                "interleaved per trial (order alternates); per-call ms = elapsed/iters; "
                "the two sides are batched independently to ~100 ms per trial"
            ),
            "baseline": (
                "golden-faithful PyTorch device path on the local NVIDIA RTX 5090: "
                "reference.engram_gate_fusion(**params) executed on cuda:0 "
                "inputs (fp32 internal compute, output/conv_state_out cast to "
                "keys.dtype; the golden has no input validation to omit)"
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
                _, timing_inputs, timing_backings, _ = build_case_tensors(
                    case, "official"
                )
                attrs = geom["attrs"]
                pristine_inputs = [None if t is None else t.clone() for t in timing_inputs]
                pristine_backings = [None if b is None else b.clone() for b in timing_backings]
                base_params = build_call_params(
                    reference.engram_gate_fusion, timing_inputs, attrs
                )
                cand_params = build_call_params(
                    reference.engram_gate_fusion, timing_inputs, attrs
                )
                base_fn = lambda: baseline_engram_gate_fusion(reference, base_params)  # noqa: E731
                cand_fn = lambda: call_candidate(cand_func, cand_params)  # noqa: E731
                with torch.no_grad():
                    # Warmup floor, then jitter-robust batched pilots per side.
                    for _ in range(TIMING_WARMUP_FLOOR_BASE):
                        base_fn()
                    for _ in range(TIMING_WARMUP_FLOOR_CAND):
                        cand_fn()
                    torch.cuda.synchronize()
                    base_pilot = _pilot_ms(base_fn)
                    cand_pilot = _pilot_ms(cand_fn)
                    plan = plan_timing(base_pilot, cand_pilot)
                    base_ms, cand_ms, raw = bench_interleaved(
                        base_fn,
                        cand_fn,
                        plan["iters_base"],
                        plan["iters_cand"],
                        plan["warmup_base"],
                        plan["warmup_cand"],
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
                    "pilot_batch": TIMING_PILOT_BATCH,
                    "pilot_repeats": TIMING_PILOT_REPEATS,
                    "min_iters_base": TIMING_MIN_ITERS_BASE,
                    "min_iters_cand": TIMING_MIN_ITERS_CAND,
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
                    f"B={geom['B']} L={geom['L']} HC={geom['HC']} D={geom['D']} "
                    f"K={geom['K']} dil={geom['dilation']} state={'Y' if geom['state_present'] else 'N'} "
                    f"base={base_ms:8.4f}ms cand={cand_ms:8.4f}ms "
                    f"speedup={speedup:7.3f}x iters={plan['iters_base']}/{plan['iters_cand']} "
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
            "geometric mean of per-case speedups vs the golden-faithful PyTorch device "
            "baseline on local NVIDIA RTX 5090 (reference.engram_gate_fusion, "
            "fp32-internal compute)"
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
        description="EngramGateFusion CANNBench-faithful task evaluator"
    )
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True, help="path to candidate python file")
    parser.add_argument("--output", required=True, help="output directory")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device is required for EngramGateFusion task evaluation")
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
