#!/usr/bin/env python3
"""Trusted task-mode evaluator for the ``hardswish`` optimization task.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Target: Hygon BW1000 DCU (gfx936, 80 CUs), torch 2.9.0, HIP 6.3.26045,
FlagTree Triton 3.6.0, FlagGems 5.4.0 (remote container
``kda-torchprof-bw1000`` on ssh host ``baai-bw1000``, interpreter
``/flagos/bin/python3``).

Contract (copied from the frozen delivered ``operators/hardswish``):
  * API: ``run(x) -> out`` is **out-of-place** hardswish
    (``hardswish(x) = x * clamp(x + 3, 0, 6) / 6``).  ``out`` is a newly
    allocated dense **contiguous** tensor with ``x.shape`` / dtype / device;
    ``x`` is not mutated (logical elements and storage gaps stay bit-identical)
    and ``out`` aliases neither ``x`` nor its storage.
  * Semantics follow the target PyTorch reference
    ``torch.nn.functional.hardswish`` (the delivered oracle): ``x * clamp(x+3, 0,
    6) / 6`` evaluated in fp32 opmath with ``one_sixth = 1/6`` and cast back to
    the input dtype.  hardswish is **not** a bit-exact operation: the target
    returns NaN for ``-inf`` in every dtype, fp16 flushes negative zeros to
    ``+0.0`` while bf16/fp32 preserve ``-0.0``, and rounding differs by up to a
    few ulps.  The evaluator therefore requires the frozen per-dtype tolerance
    (fp16/bf16 ``atol=rtol=0.015``, fp32 ``atol=rtol=0.0001``,
    ``equal_nan=True``), an exact NaN mask, and an exact infinity mask/sign
    against the target reference output.  Signed zeros and NaN payload/sign
    bits are recorded as observations, **not** required to match bitwise (the
    target itself differs across dtypes: e.g. fp16 returns ``+0.0`` for
    ``-0.0`` while bf16/fp32 return ``-0.0``, and FlagGems bf16 NaN payload
    differs from native).  No special-value result is hard-coded: every
    special/boundary expectation is taken from the target reference output.
  * Inputs: contiguous or arbitrary strided views (``base[..., 0]``, gappy
    slices, transposes, permuted tensors, storage offsets / unaligned
    offsets), empty tensors, 0-d scalars, current and non-default streams.
    Only logical elements may be read; storage gaps must stay bit-identical.
  * Correctness oracle: ``reference.py`` — the delivered oracle's
    ``gen_inputs`` (CPU seeded ``randn`` -> device/dtype -> special first 7 ->
    optional ``base[..., 0]`` strided) plus ``F.hardswish(x)`` on the target.
  * Performance baselines (speedup denominator pool): ``baseline.py`` provides
    a pool of two pinned full-call out-of-place implementations:
      1. native ATen hardswish full call — the PINNED pool entry is the fastest
         fair native binding identified by the probe,
         ``torch._C._nn.hardswish(x)`` (builtin C binding, ATen HIP/CUDA
         ``vectorized_elementwise_kernel<8, hardswish_kernel...>``; the
         CUDA/cuDNN-class vendor counterpart on this backend).  The delivered
         correctness-oracle entry ``torch.nn.functional.hardswish(x)`` is a
         Python wrapper around it and is timed as a control, together with
         ``torch.ops.aten.hardswish`` / ``.default`` / ``.out`` (fresh output).
         The DTK stack reports cuDNN API version 2018000 (a MIOpen/hipDNN shim),
         which exposes no hardswish pointwise primitive or PyTorch binding,
      2. installed FlagGems 5.4.0
         ``flag_gems.ops.hardswish.hardswish(x)`` (``ops/hardswish.py``:
         ``x.contiguous()`` + ``empty_like`` + ``hardswish_kernel``, fp32-staged
         ``x*min(max(x+3,0),6)*(1/6)``; supports strided inputs by materialising
         a contiguous temporary and returns a contiguous output).
    The evaluator validates the pooled baselines on every official correctness
    case (native on all 18; FlagGems on all 18 unless declared unsupported in
    ``baseline.FLAG_GEMS_UNSUPPORTED_CASES``), then for every timing case times
    candidate, native and FlagGems interleaved (plus the controls
    ``torch.nn.functional.hardswish``, ``torch.ops.aten.hardswish``,
    ``torch.ops.aten.hardswish.default`` and ``torch.ops.aten.hardswish.out``
    with a fresh output) with the same event
    protocol on independent mutable input tensors and uses
    ``baseline_ms = min(native_ms, flag_gems_ms)``; the score is the geometric
    mean of ``baseline_ms / candidate_ms`` over the 12 official timing cases.

The supplementary ledger mirrors the retained delivery evidence count (63 =
18 official-mirror + 18 fresh-stream + 27 additional checks).  Scores are
``dcu_hardswish__best_of_native_torch_flag_gems_5.4.0``-series only (Hygon
BW1000 DCU, torch 2.9.0); never compare with CANN/Ascend, NVIDIA, or other
reference_kind records.
"""

import sys

sys.dont_write_bytecode = True

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import statistics
import traceback
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DEVICE = "cuda:0"
DEVICE_INDEX = 0
TIMING_WARMUP = 5
TIMING_TRIALS = 11
TIMING_ITERS_BY_NUMEL = (
    (1024, 400),
    (65536, 200),
    (1048576, 60),
)
TIMING_ITERS_LARGE = 20
TOKENS = ("run", "hardswish")
DTYPES = (torch.float16, torch.bfloat16, torch.float32)
DTYPE_NAMES = ("float16", "bfloat16", "float32")
OFFICIAL = 18
FRESH_STREAM = 18
ADDITIONAL = 27
SUPPLEMENTARY = OFFICIAL + FRESH_STREAM + ADDITIONAL  # 63 retained-equivalent items
CONTRACT = 8
ADDITIONAL_LAYOUT_KINDS = (
    "empty", "scalar", "offset", "transpose", "slice2d", "permuted3d", "tail",
)
ALIGNMENT_OFFSETS = (0, 1, 3, 7, 8)
SPECIAL_LAYOUTS = ("flat", "strided")
# Boundary/special inputs for hardswish, mirroring the retained delivered
# checker's edge vector: -inf, the fp16 max finite, values around the -3/3
# piecewise boundaries, -0.0/+0.0, +inf, NaN, plus dtype-specific neighbours of
# -3 and 3.  Expected results are NEVER hard-coded; they come from the target
# reference (F.hardswish) output at run time.
BOUNDARY_BASE = (
    float("-inf"), -65504.0, -3.5, -3.0, -2.5, -0.0, 0.0, 0.5,
    2.5, 3.0, 3.5, 65504.0, float("inf"), float("nan"),
)
BOUNDARY_POINTS = (-3.0, 3.0)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def device_info():
    import os

    env = {}
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "DTK_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env[key] = os.environ.get(key)
    info = {
        "device": torch.cuda.get_device_name(DEVICE_INDEX),
        "device_index": DEVICE_INDEX,
        "device_count": torch.cuda.device_count(),
        "compute_capability": list(torch.cuda.get_device_capability(DEVICE_INDEX)),
        "torch": torch.__version__,
        "cuda": getattr(torch.version, "cuda", None),
        "cudnn": torch.backends.cudnn.version(),
        "hip": getattr(torch.version, "hip", None),
        "visible_env": env,
    }
    for module_name, key in (("triton", "triton"), ("flag_gems", "flag_gems")):
        module = sys.modules.get(module_name)
        info[key] = getattr(module, "__version__", None) if module is not None else None
    return info


def load_cases():
    return [
        json.loads(line)
        for line in (HERE / "correctness.jsonl").read_text(encoding="utf8").splitlines()
        if line.strip()
    ]


def load_timing_cases():
    return [
        json.loads(line)
        for line in (HERE / "timing.jsonl").read_text(encoding="utf8").splitlines()
        if line.strip()
    ]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_reference():
    module = load_module("hardswish_reference", HERE / "reference.py")
    if not callable(getattr(module, "run", None)):
        raise RuntimeError("reference.py must define callable run(x)")
    if not callable(getattr(module, "gen_inputs", None)):
        raise RuntimeError("reference.py must define callable gen_inputs(ctx, device)")
    operator = getattr(module, "OPERATOR", "hardswish")
    if operator != "hardswish":
        raise RuntimeError(f"reference.py OPERATOR must be 'hardswish', got {operator!r}")
    return module


def load_baseline():
    module = load_module("hardswish_baseline", HERE / "baseline.py")
    for name in ("run", "native_run", "flag_gems_run"):
        if not callable(getattr(module, name, None)):
            raise RuntimeError(f"baseline.py must define callable {name}(x)")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    module = load_module("hardswish_candidate", path)
    func = None
    for name in TOKENS:
        if callable(getattr(module, name, None)):
            func = getattr(module, name)
            break
    if func is None:
        raise RuntimeError("candidate must define callable run(x) (or hardswish(x))")
    return func


def _baseline_controls(baseline):
    controls = getattr(baseline, "CONTROLS", ()) or ()
    specs = []
    for item in controls:
        if isinstance(item, (tuple, list)) and len(item) == 3:
            key, label, fn = item
            if callable(fn):
                specs.append((str(key), str(label), fn))
    return specs


def _declared_unsupported(baseline):
    declared = getattr(baseline, "FLAG_GEMS_UNSUPPORTED_CASES", ()) or ()
    return {str(name) for name in declared}


def baseline_identity(baseline):
    controls = {key: label for key, label, _fn in _baseline_controls(baseline)}
    identity = {
        "kind": str(getattr(baseline, "BASELINE_KIND", "dcu_hardswish__best_of_native_torch_flag_gems_5.4.0")),
        "label": str(getattr(baseline, "BASELINE_LABEL", "native F.hardswish + FlagGems hardswish full-call pool")),
        "oracle_kind": str(getattr(baseline, "ORACLE_KIND", "dcu_hardswish__pytorch_v1")),
        "native_pool_key": str(getattr(baseline, "NATIVE_POOL_KEY", "")),
        "native_label": str(getattr(baseline, "NATIVE_LABEL", "native F.hardswish")),
        "flag_gems_label": str(getattr(baseline, "FLAG_GEMS_LABEL", "FlagGems 5.4.0 hardswish")),
        "flag_gems_unsupported_cases": sorted(_declared_unsupported(baseline)),
        "flag_gems_unsupported_reason": str(getattr(baseline, "FLAG_GEMS_UNSUPPORTED_REASON", "") or ""),
        "controls": controls,
        "cudnn_unavailable": bool(
            isinstance(getattr(baseline, "CUDNN_UNAVAILABLE", None), dict)
            and getattr(baseline, "CUDNN_UNAVAILABLE", {}).get("available") is False
        ),
        "cudnn": getattr(baseline, "CUDNN_UNAVAILABLE", None),
    }
    return identity


# ----------------------------------------------------------------- small helpers
def _int_lane(dtype):
    size = torch.empty(0, dtype=dtype).element_size()
    return {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[size]


def _bits_of(t):
    """CPU integer-lane bit pattern of ``t``'s logical elements (bitwise compare)."""
    t = t.detach()
    lane = _int_lane(t.dtype) if t.dtype != torch.bool else torch.uint8
    return t.contiguous().cpu().reshape(-1).view(lane).clone()


def _signbit(t):
    """Flat logical-sign-bit tensor (works for fp16/bf16/fp32 on any layout)."""
    t = t.detach()
    lane = _int_lane(t.dtype)
    flat = t.contiguous().reshape(-1).view(lane)
    return flat < 0


def _meta(t):
    return {
        "shape": tuple(t.shape),
        "dtype": t.dtype,
        "device": t.device,
        "stride": tuple(t.stride()),
        "storage_offset": t.storage_offset(),
        "data_ptr": t.data_ptr(),
        "storage_ptr": t.untyped_storage().data_ptr(),
        "numel": t.numel(),
    }


def _check_meta_unchanged(t, before):
    after = _meta(t)
    for key in ("shape", "dtype", "device", "stride", "storage_offset", "data_ptr", "storage_ptr", "numel"):
        if after[key] != before[key]:
            raise AssertionError(f"call changed the {key} of an input: {before[key]} -> {after[key]}")


def _make_base(dtype, shape, seed, device=DEVICE):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator).to(device=device, dtype=dtype)


def make_input(reference, case):
    """Build the frozen-case input exactly like the delivered oracle."""
    return reference.gen_inputs(case, DEVICE)["x"]


def storage_guards(inputs):
    """Sentinel-fill the storage gaps of small non-contiguous views.

    Mirrors the retained delivery checker: every storage position of a
    non-contiguous view that is *not* one of its logical elements is filled with
    a sentinel (37, or True for bool) and snapshotted bitwise.  The gaps must be
    untouched after a call.
    """
    guards = []
    for name, tensor in inputs.items():
        if not isinstance(tensor, torch.Tensor) or tensor.is_contiguous() or tensor.numel() > 65536:
            continue
        size = tensor.untyped_storage().nbytes() // tensor.element_size()
        if size > 262144 or any(stride < 0 for stride in tensor.stride()):
            continue
        indices = torch.full(tuple(tensor.shape), tensor.storage_offset(), dtype=torch.int64)
        for dim, (length, stride) in enumerate(zip(tensor.shape, tensor.stride())):
            shape = [1] * tensor.ndim
            shape[dim] = length
            indices += torch.arange(length).reshape(shape) * stride
        occupied = torch.zeros(size, dtype=torch.bool)
        occupied[indices.flatten()] = True
        gap = (~occupied).to(tensor.device)
        if not gap.any().item():
            continue
        storage = torch.as_strided(tensor, (size,), (1,), storage_offset=0)
        storage[gap] = True if tensor.dtype == torch.bool else 37
        guards.append((name, storage, gap, _bits_of(storage[gap])))
    return guards


def _gap_unchanged(guards):
    for name, storage, gap, before in guards:
        if not torch.equal(_bits_of(storage[gap]), before):
            raise AssertionError(f"storage gap outside the logical elements was modified ({name})")


def _prepare_guarded(x, name="x"):
    guards = storage_guards({name: x})
    orig = _bits_of(x)
    meta_before = _meta(x)
    return guards, orig, meta_before


def _assert_input_unchanged(x, guards, orig, meta_before, label="x"):
    _gap_unchanged(guards)
    _check_meta_unchanged(x, meta_before)
    if x.numel() > 0 and not torch.equal(_bits_of(x), orig):
        raise AssertionError(f"input {label} was mutated")


def _check_output_single(out, x, ref_out=None, require_contiguous=True):
    """``hardswish`` must return a NEW dense contiguous tensor with x's shape/dtype/device."""
    if not isinstance(out, torch.Tensor):
        raise AssertionError(f"candidate must return a single tensor, got {type(out).__name__}")
    if tuple(out.shape) != tuple(x.shape):
        raise AssertionError(f"output shape mismatch: {tuple(out.shape)} != {tuple(x.shape)}")
    if out.dtype != x.dtype or out.device != x.device:
        raise AssertionError("output dtype/device mismatch")
    if out.numel() != x.numel():
        raise AssertionError("output numel mismatch")
    if require_contiguous and not out.is_contiguous():
        raise AssertionError(f"output must be dense contiguous, got strides {tuple(out.stride())}")
    if out.numel() > 0:
        if out.data_ptr() == x.data_ptr():
            raise AssertionError("output aliases input data_ptr")
        if out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr():
            raise AssertionError("output shares input storage")
        if torch._C._is_alias_of(out, x):
            raise AssertionError("output aliases input")
    else:
        if out is x:
            raise AssertionError("empty output must be a new tensor, not the input object")
    if ref_out is not None:
        if tuple(out.shape) != tuple(ref_out.shape) or out.dtype != ref_out.dtype:
            raise AssertionError("output shape/dtype differ from the reference")


def _bit_statistics(a, r, record_bits=True):
    """Record NaN payload and non-NaN bit-match statistics (never pass/fail)."""
    nan_r = torch.isnan(r)
    nan_count = int(nan_r.sum().item())
    stats = {"nan_count": nan_count, "nan_bits_match_native": True}
    if nan_count:
        nan_r_cpu = nan_r.cpu()
        bits_a = _bits_of(a)
        bits_r = _bits_of(r)
        stats["nan_bits_match_native"] = bool(torch.equal(bits_a[nan_r_cpu], bits_r[nan_r_cpu]))
    if not record_bits:
        stats.update({"nonnan_bits_match": None, "nonnan_total": None, "bit_match_ratio": None})
        return stats
    nonnan = ~nan_r.cpu()
    total = int(nonnan.sum().item())
    if total:
        bits_a = _bits_of(a)
        bits_r = _bits_of(r)
        equal = int((bits_a[nonnan] == bits_r[nonnan]).sum().item())
    else:
        equal = 0
    stats.update({
        "nonnan_bits_match": equal,
        "nonnan_total": total,
        "bit_match_ratio": round(equal / total, 6) if total else 1.0,
    })
    return stats


def _check_values(out, ref, tolerance, label="output", record_bits=True):
    """Tolerance ``assert_close`` + exact NaN mask + exact infinity mask/sign.

    hardswish is not bit-exact, so non-NaN values only need the frozen dtype
    tolerance (``equal_nan=True``).  NaN positions, infinity positions and
    signed-infinity signs must match the target reference; signed zeros and NaN
    payload/sign bits are excluded from the pass/fail rule and only returned as
    statistics for the record.
    """
    atol = float(tolerance.get("atol", 0.0))
    rtol = float(tolerance.get("rtol", 0.0))
    a = out.reshape(-1)
    r = ref.reshape(-1)
    if not torch.equal(torch.isnan(a), torch.isnan(r)):
        raise AssertionError(f"{label}: NaN mask mismatch against the reference")
    inf_a = torch.isinf(a)
    inf_r = torch.isinf(r)
    if not torch.equal(inf_a, inf_r):
        raise AssertionError(f"{label}: infinity mask mismatch against the reference")
    if bool(inf_r.any().item()):
        if not torch.equal(_signbit(a)[inf_r], _signbit(r)[inf_r]):
            raise AssertionError(f"{label}: signed-infinity mismatch against the reference")
    torch.testing.assert_close(a, r, atol=atol, rtol=rtol, equal_nan=True)
    return _bit_statistics(a, r, record_bits=record_bits)


def _check_output(out, x, ref_out, tolerance, require_contiguous=True, record_bits=True):
    _check_output_single(out, x, ref_out, require_contiguous=require_contiguous)
    return _check_values(out, ref_out, tolerance, record_bits=record_bits)


def _is_contiguous_assert(exc):
    if not isinstance(exc, (AssertionError, RuntimeError, NotImplementedError, ValueError)):
        return False
    return "contiguous" in str(exc).lower()


def _tolerance_for(cases, dtype_name):
    for case in cases:
        if case.get("inputs", {}).get("spec", {}).get("dtype") == dtype_name:
            return case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
    return {"atol": 0.0, "rtol": 0.0, "equal_nan": True}


def _tolerance_for_dtype(dtype_name):
    if dtype_name == "float32":
        return {"atol": 1e-4, "rtol": 1e-4, "equal_nan": True}
    return {"atol": 0.015, "rtol": 0.015, "equal_nan": True}


def _boundary_values(dtype):
    """Dtype-specific hardswish boundary vector (CPU tensor)."""
    base = torch.tensor(BOUNDARY_BASE, dtype=dtype)
    boundary = torch.tensor(BOUNDARY_POINTS, dtype=dtype)
    lower = torch.nextafter(boundary, torch.full_like(boundary, -float("inf")))
    upper = torch.nextafter(boundary, torch.full_like(boundary, float("inf")))
    return torch.cat([base, lower, boundary, upper])


def _special_observations(x, out, ref, stats):
    """Build target-vs-candidate observations for the boundary/special vector.

    Every expected value comes from the target reference output; nothing about
    ``-inf``, signed zeros or NaN payloads is hard-coded.  The observation dict
    only contains JSON-safe values (strings/ints/bools/lists).
    """
    xc = x.detach().reshape(-1).cpu()
    rc = ref.detach().reshape(-1).cpu()
    ac = out.detach().reshape(-1).cpu()
    ref_zero_mask = rc == 0
    cand_zero_mask = ac == 0
    both_zero = ref_zero_mask & cand_zero_mask
    ref_zero_sign = _signbit(rc)[both_zero].tolist()
    cand_zero_sign = _signbit(ac)[both_zero].tolist()
    ref_inf_mask = torch.isinf(rc)
    cand_inf_mask = torch.isinf(ac)
    ref_inf_sign = _signbit(rc)[ref_inf_mask].tolist()
    cand_inf_sign = _signbit(ac)[cand_inf_mask].tolist()
    nan_mask = torch.isnan(rc)
    nan_positions = [int(i) for i in torch.nonzero(nan_mask, as_tuple=False).reshape(-1).tolist()]
    ref_bits = _bits_of(rc)
    cand_bits = _bits_of(ac)
    lane_mask = 0xFFFFFFFF if rc.element_size() == 4 else 0xFFFF
    ref_nan_bits = [int(v) & lane_mask for v in ref_bits[nan_mask].tolist()]
    cand_nan_bits = [int(v) & lane_mask for v in cand_bits[nan_mask].tolist()]
    neg_inf_mask = torch.isinf(xc) & (xc < 0)
    neg_inf_positions = [int(i) for i in torch.nonzero(neg_inf_mask, as_tuple=False).reshape(-1).tolist()]
    return {
        "input_values": [str(v) for v in xc.tolist()],
        "reference_values": [str(v) for v in rc.tolist()],
        "candidate_values": [str(v) for v in ac.tolist()],
        "reference_zero_positions": [int(i) for i in torch.nonzero(ref_zero_mask, as_tuple=False).reshape(-1).tolist()],
        "candidate_zero_positions": [int(i) for i in torch.nonzero(cand_zero_mask, as_tuple=False).reshape(-1).tolist()],
        "zero_position_sets_match": bool(torch.equal(ref_zero_mask, cand_zero_mask)),
        "both_zero_positions": int(both_zero.sum().item()),
        "reference_zero_signbits": ref_zero_sign,
        "candidate_zero_signbits": cand_zero_sign,
        "zero_signbits_match": ref_zero_sign == cand_zero_sign,
        "zero_signbits_required": False,
        "inf_positions": [int(i) for i in torch.nonzero(ref_inf_mask, as_tuple=False).reshape(-1).tolist()],
        "reference_inf_signbits": ref_inf_sign,
        "candidate_inf_signbits": cand_inf_sign,
        "inf_signbits_match": ref_inf_sign == cand_inf_sign,
        "inf_mask_match": bool(torch.equal(ref_inf_mask, cand_inf_mask)),
        "nan_positions": nan_positions,
        "reference_nan_bits": ref_nan_bits,
        "candidate_nan_bits": cand_nan_bits,
        "nan_mask_match": bool(torch.equal(nan_mask, torch.isnan(ac))),
        "nan_bits_match_native": stats.get("nan_bits_match_native"),
        "nan_bits_required": False,
        "nonnan_bits_match": stats.get("nonnan_bits_match"),
        "nonnan_total": stats.get("nonnan_total"),
        "bit_match_ratio": stats.get("bit_match_ratio"),
        "neg_inf_positions": neg_inf_positions,
        "reference_neg_inf_outputs": [str(v) for v in rc[neg_inf_mask].tolist()],
        "candidate_neg_inf_outputs": [str(v) for v in ac[neg_inf_mask].tolist()],
        "neg_inf_reference_is_nan": (
            bool(torch.isnan(rc[neg_inf_mask]).all().item()) if neg_inf_positions else None
        ),
        "neg_inf_candidate_is_nan": (
            bool(torch.isnan(ac[neg_inf_mask]).all().item()) if neg_inf_positions else None
        ),
        "target_reference": "target PyTorch oracle (torch.nn.functional.hardswish)",
        "comparison_policy": (
            "target reference output compared with frozen dtype tolerance + equal_nan; "
            "NaN mask, infinity mask and signed-infinity signs must match; signed zeros "
            "and NaN payload/sign bits are recorded observations only"
        ),
    }


def _run_special_layout(reference, candidate, dtype, layout, tolerance):
    """Run the boundary/special vector in one layout and return observations."""
    values = _boundary_values(dtype)
    ref_input = values.to(DEVICE)
    if layout == "flat":
        x = values.to(DEVICE)
        guards, orig, meta_before = _prepare_guarded(x)
        ref_out = reference.run(ref_input)
        torch.cuda.synchronize()
        out = candidate(x)
        torch.cuda.synchronize()
        _assert_input_unchanged(x, guards, orig, meta_before, label="x")
        stats = _check_output(out, x, ref_out, tolerance)
        return _special_observations(x, out, ref_out, stats)
    if layout == "strided":
        base = torch.full((values.numel(), 2), 37.0, dtype=dtype, device=DEVICE)
        x = base[..., 0]
        x.copy_(ref_input)
        guards, orig, meta_before = _prepare_guarded(x)
        base_before = _bits_of(base)
        ref_out = reference.run(ref_input)
        torch.cuda.synchronize()
        out = candidate(x)
        torch.cuda.synchronize()
        _assert_input_unchanged(x, guards, orig, meta_before, label="x")
        if not torch.equal(_bits_of(base), base_before):
            raise AssertionError("storage gaps of the strided special-value view were modified")
        stats = _check_output(out, x, ref_out, tolerance)
        return _special_observations(x, out, ref_out, stats)
    raise ValueError(f"unknown special layout {layout!r}")


# ----------------------------------------------------------------- correctness
def check_case(reference, case, suite, fn, label="candidate", allow_unsupported=False):
    """Run one frozen-contract case with fresh inputs for reference and impl."""
    tolerance = case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
    row = {"case_id": case.get("name"), "suite": suite, "label": label, "tolerance": tolerance}
    # Only the candidate must return a dense contiguous tensor; the pinned
    # baselines are compared on logical values (native may preserve strides).
    require_contiguous = label not in ("native", "flag_gems")
    try:
        ref_in = make_input(reference, case)
        cand_in = make_input(reference, case)
        guards, orig, meta_before = _prepare_guarded(cand_in)
        ref_out = reference.run(ref_in)
        torch.cuda.synchronize()
        if ref_in.numel() > 0 and (
            ref_out.data_ptr() == ref_in.data_ptr()
            or torch._C._is_alias_of(ref_out, ref_in)
        ):
            raise AssertionError("reference oracle output aliased its input")
        out = fn(cand_in)
        torch.cuda.synchronize()
        _assert_input_unchanged(cand_in, guards, orig, meta_before, label="x")
        stats = _check_output(out, cand_in, ref_out, tolerance, require_contiguous=require_contiguous)
        row["passed"] = True
        row["storage_guards"] = len(guards)
        row["out_contiguous"] = bool(out.is_contiguous())
        row.update(stats)
    except Exception as exc:  # noqa: BLE001
        if allow_unsupported and _is_contiguous_assert(exc):
            row["passed"] = True
            row["unsupported"] = True
            row["unsupported_reason"] = f"{type(exc).__name__}: {exc}"
            return row
        row["passed"] = False
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def run_fresh_stream(reference, candidate, cases, timing_cases):
    """Representative cases x 2 streams (current + non-default), fresh seeds.

    Mirrors the retained checker: prevents a candidate that is correct once but
    caches a stale tensor/values or launches on the wrong stream.
    """
    streams = [torch.cuda.current_stream(), torch.cuda.Stream(device=DEVICE_INDEX)]
    representative = {}
    for case in cases:
        spec = case.get("inputs", {}).get("spec", {})
        key = (spec.get("dtype", "unknown"), bool(spec.get("strided")), spec.get("special", False))
        representative.setdefault(key, case)
    for case in reversed(timing_cases):
        spec = case.get("inputs", {}).get("spec", {})
        representative.setdefault((spec.get("dtype", "unknown"), "large", True), case)
    rows = []
    for case in representative.values():
        for index, stream in enumerate(streams):
            row = {
                "case_id": f"{case.get('name')}-fresh-stream-{index}",
                "suite": "supplementary",
                "check": "fresh_input_and_stream",
                "source_case": case.get("name"),
                "stream_index": index,
            }
            try:
                fresh = copy.deepcopy(case)
                fresh["seed"] = int(fresh.get("seed", 0)) + 100003 + index
                tolerance = fresh.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
                with torch.cuda.stream(stream):
                    ref_in = make_input(reference, fresh)
                    cand_in = make_input(reference, fresh)
                    guards, orig, meta_before = _prepare_guarded(cand_in)
                    ref_out = reference.run(ref_in)
                    out = candidate(cand_in)
                    # Snapshots are queued on the caller stream: if the candidate
                    # launched elsewhere the ordering is not repaired by a global sync.
                    out_snap = out.clone()
                    in_snap = cand_in.clone()
                stream.synchronize()
                _gap_unchanged(guards)
                _check_meta_unchanged(cand_in, meta_before)
                if cand_in.numel() > 0 and not torch.equal(_bits_of(in_snap), orig):
                    raise AssertionError("input x was mutated on the fresh stream")
                _check_output_single(out, cand_in, ref_out)
                stats = _check_values(out_snap, ref_out, tolerance, label="fresh-stream")
                row["passed"] = True
                row["storage_guards"] = len(guards)
                row.update(stats)
            except Exception as exc:  # noqa: BLE001
                row["passed"] = False
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    return rows


def _additional_makers(dtype):
    device = DEVICE
    return {
        "empty": lambda original: torch.empty(0, dtype=dtype, device=device),
        "scalar": lambda original: original[0, 0].clone(),
        "offset": lambda original: original.flatten()[1:67],
        "transpose": lambda original: original.t(),
        "slice2d": lambda original: original[1:8:2, 2:12:3],
        "permuted3d": lambda original: original.flatten()[:72].reshape(3, 4, 6).permute(2, 0, 1),
        "tail": lambda original: original.flatten()[:113],
    }


def run_additional(reference, candidate, cases):
    """27 additional checks: 3 dtypes x 9 kinds (layout, alignment, special values)."""
    rows = []
    for dtype_name in DTYPE_NAMES:
        dtype = getattr(torch, dtype_name)
        tolerance = _tolerance_for(cases, dtype_name)
        makers = _additional_makers(dtype)
        # Rebuild ``original`` per case so every view has its own storage.
        for kind in ADDITIONAL_LAYOUT_KINDS:
            row = {
                "case_id": f"additional-torch.{dtype_name}-{kind}",
                "suite": "supplementary",
                "check": "independent_layout_semantics",
            }
            try:
                original = _make_base(dtype, (9, 13), 91731)
                x = makers[kind](original)
                meta_before = _meta(x)
                guards = storage_guards({"x": x})
                original_before = _bits_of(original)
                orig = _bits_of(x)
                ref_out = reference.run(x.clone())
                torch.cuda.synchronize()
                out = candidate(x)
                torch.cuda.synchronize()
                _gap_unchanged(guards)
                if not torch.equal(_bits_of(original), original_before):
                    raise AssertionError("backing storage (including gaps) was modified")
                _check_meta_unchanged(x, meta_before)
                if x.numel() > 0 and not torch.equal(_bits_of(x), orig):
                    raise AssertionError("input view x was mutated")
                stats = _check_output(out, x, ref_out, tolerance)
                row["passed"] = True
                row["storage_guards"] = len(guards)
                row.update(stats)
            except Exception as exc:  # noqa: BLE001
                row["passed"] = False
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)

        row = {
            "case_id": f"additional-torch.{dtype_name}-alignment-sequence",
            "suite": "supplementary",
            "check": "same_shape_pointer_alignment",
        }
        try:
            cpu = torch.randn((1024,), generator=torch.Generator().manual_seed(110730)).to(dtype=dtype)
            base = torch.full((1024 + 8,), 37.0, dtype=dtype, device=DEVICE)
            for offset in ALIGNMENT_OFFSETS:
                base.fill_(37.0)
                x = base[offset:offset + 1024]
                x.copy_(cpu)
                orig = _bits_of(x)
                meta_before = _meta(x)
                prefix_before = _bits_of(base[:offset]) if offset else None
                suffix_before = _bits_of(base[offset + 1024:])
                ref_out = reference.run(x.clone())
                torch.cuda.synchronize()
                out = candidate(x)
                torch.cuda.synchronize()
                if offset and not torch.equal(_bits_of(base[:offset]), prefix_before):
                    raise AssertionError(f"prefix gap modified at storage_offset {offset}")
                if not torch.equal(_bits_of(base[offset + 1024:]), suffix_before):
                    raise AssertionError(f"suffix gap modified at storage_offset {offset}")
                _check_meta_unchanged(x, meta_before)
                if not torch.equal(_bits_of(x), orig):
                    raise AssertionError(f"input x mutated at storage_offset {offset}")
                _check_output(out, x, ref_out, tolerance)
                if x.storage_offset() != offset:
                    raise AssertionError("storage_offset changed")
            row.update(passed=True, offset_sequence=list(ALIGNMENT_OFFSETS), elements=1024)
        except Exception as exc:  # noqa: BLE001
            row["passed"] = False
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

        row = {
            "case_id": f"additional-torch.{dtype_name}-special-values",
            "suite": "supplementary",
            "check": "special_values_nan_inf_signed_zero",
        }
        try:
            observations = {
                layout: _run_special_layout(reference, candidate, dtype, layout, tolerance)
                for layout in SPECIAL_LAYOUTS
            }
            flat = observations["flat"]
            row.update(
                passed=True,
                layouts=list(SPECIAL_LAYOUTS),
                elements=len(BOUNDARY_BASE) + 2 + 2 * len(BOUNDARY_POINTS),
                target_reference="target PyTorch oracle (torch.nn.functional.hardswish)",
                zero_signbits_match_by_layout={k: v["zero_signbits_match"] for k, v in observations.items()},
                nan_bits_match_native_by_layout={k: v["nan_bits_match_native"] for k, v in observations.items()},
                neg_inf_reference_is_nan_by_layout={k: v["neg_inf_reference_is_nan"] for k, v in observations.items()},
                neg_inf_candidate_is_nan_by_layout={k: v["neg_inf_candidate_is_nan"] for k, v in observations.items()},
                bit_match_ratio=flat["bit_match_ratio"],
                nonnan_bits_match=flat["nonnan_bits_match"],
                nonnan_total=flat["nonnan_total"],
                observations=observations,
                note=(
                    "boundary vector around -3/3, -inf, -0.0, +inf and NaN compared against the "
                    "target reference with frozen tolerance + equal_nan; -inf target result, signed-zero "
                    "sign bits, NaN payload bits and bit-match statistics recorded as observations only"
                ),
            )
        except Exception as exc:  # noqa: BLE001
            row["passed"] = False
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


def run_supplementary(reference, candidate, cases, timing_cases, official_rows):
    """Supplementary ledger of 63 = 18 official-mirror + 18 fresh-stream + 27 additional."""
    rows = []
    for row in official_rows:
        mirror = dict(row)
        mirror["suite"] = "supplementary"
        mirror["check"] = "official_mirror"
        rows.append(mirror)
    rows.extend(run_fresh_stream(reference, candidate, cases, timing_cases))
    rows.extend(run_additional(reference, candidate, cases))
    return rows


# ----------------------------------------------------------------- contract checks
def _baseline_sanity_stats(baseline, baseline_rows, cases):
    """Validate official-case baseline rows and return supported/unsupported stats."""
    native_rows = baseline_rows.get("native", [])
    flag_rows = baseline_rows.get("flag_gems", [])
    native_passed = sum(1 for row in native_rows if row["passed"] and not row.get("unsupported"))
    native_unsupported = sum(1 for row in native_rows if row.get("unsupported"))
    flag_supported = [row for row in flag_rows if not row.get("unsupported")]
    flag_unsupported = [row for row in flag_rows if row.get("unsupported")]
    flag_passed = sum(1 for row in flag_supported if row["passed"])
    known_ids = {case.get("name") for case in cases}
    observed_unsupported = {row.get("case_id") for row in flag_unsupported}
    declared_unsupported = _declared_unsupported(baseline)
    if native_passed != len(cases) or native_unsupported != 0:
        errors = [row for row in native_rows if not row["passed"]]
        raise AssertionError(f"official cases: native {native_passed}/{len(cases)}; first error: {errors[:1]}")
    if not declared_unsupported <= known_ids:
        raise AssertionError(
            f"baseline.FLAG_GEMS_UNSUPPORTED_CASES contains unknown official cases: "
            f"{sorted(declared_unsupported - known_ids)}"
        )
    if observed_unsupported != declared_unsupported:
        raise AssertionError(
            f"flag_gems unsupported set {sorted(observed_unsupported)} != declared "
            f"baseline.FLAG_GEMS_UNSUPPORTED_CASES {sorted(declared_unsupported)}"
        )
    expected_supported = known_ids - declared_unsupported
    supported_ids = {row.get("case_id") for row in flag_supported}
    if flag_passed != len(flag_supported) or supported_ids != expected_supported:
        errors = [row for row in flag_supported if not row["passed"]]
        raise AssertionError(
            f"flag_gems supported {flag_passed}/{len(flag_supported)} "
            f"({len(expected_supported)} expected); first error: {errors[:1]}"
        )
    return {
        "native_passed": native_passed,
        "native_total": len(cases),
        "flag_gems_supported_passed": flag_passed,
        "flag_gems_supported_total": len(flag_supported),
        "flag_gems_unsupported": len(flag_unsupported),
        "flag_gems_unsupported_cases": sorted(observed_unsupported),
        "flag_gems_declared_unsupported_cases": sorted(declared_unsupported),
        "flag_gems_unsupported_reason": str(getattr(baseline, "FLAG_GEMS_UNSUPPORTED_REASON", "") or ""),
    }


def _check_contract_rows(reference, candidate, baseline, baseline_rows, cases):
    rows = []

    def add(name, ok, error=None, **extra):
        row = {"case": name, "passed": bool(ok), "error": error}
        row.update(extra)
        rows.append(row)

    # 1. out-of-place: new dense contiguous tensor, no alias, inputs untouched
    try:
        subcases = 0
        for dtype in DTYPES:
            dtype_name = str(dtype).split(".")[-1]
            tolerance = _tolerance_for_dtype(dtype_name)
            layouts = {
                "contiguous": _make_base(dtype, (7, 9), 7102),
                "transpose": _make_base(dtype, (6, 8), 7103).t(),
            }
            base = torch.full((6, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            base[..., 0] = _make_base(dtype, (6, 7), 7101)
            layouts["strided_tail"] = base[..., 0]
            base2 = torch.full((10, 11), 37.0, dtype=dtype, device=DEVICE)
            base2[1:8:2, 2:10:2] = _make_base(dtype, (4, 4), 7104)
            layouts["gappy_slice"] = base2[1:8:2, 2:10:2]
            for layout, x in layouts.items():
                guards, orig, meta_before = _prepare_guarded(x)
                ref_out = reference.run(x.clone())
                torch.cuda.synchronize()
                out = candidate(x)
                torch.cuda.synchronize()
                _assert_input_unchanged(x, guards, orig, meta_before, label=f"x[{layout}]")
                _check_output(out, x, ref_out, tolerance)
                if out is x:
                    raise AssertionError("candidate returned the input object")
                subcases += 1
        add("outplace_new_contiguous_and_input_unchanged", True, dtypes=3, layouts=4, subcases=subcases,
            note="out is a new dense contiguous tensor; no alias; input logical elements and storage gaps bit-identical; values within frozen tolerance of target reference")
    except Exception as exc:  # noqa: BLE001
        add("outplace_new_contiguous_and_input_unchanged", False, f"{type(exc).__name__}: {exc}")

    # 2. repeated calls / no stale caching
    try:
        tol32 = _tolerance_for_dtype("float32")
        x = _make_base(torch.float32, (17, 33), 7200)
        guards, orig, meta_before = _prepare_guarded(x)
        expected = reference.run(x.clone())
        torch.cuda.synchronize()
        out1 = candidate(x)
        torch.cuda.synchronize()
        _check_output(out1, x, expected, tol32)
        snap1 = _bits_of(out1)
        out2 = candidate(x)
        torch.cuda.synchronize()
        _check_output(out2, x, expected, tol32)
        if out1.data_ptr() == out2.data_ptr():
            raise AssertionError("repeated calls unexpectedly reused the same output buffer")
        if not torch.equal(_bits_of(out1), snap1):
            raise AssertionError("first output was overwritten by the second call")
        _assert_input_unchanged(x, guards, orig, meta_before)
        # interleaved calls on different tensors with the same shape
        a = _make_base(torch.float32, (17, 33), 7201)
        b = _make_base(torch.float32, (17, 33), 7202)
        a0, b0 = a.clone(), b.clone()
        out_a = candidate(a)
        out_b = candidate(b)
        torch.cuda.synchronize()
        _check_output(out_a, a, reference.run(a0), tol32)
        _check_output(out_b, b, reference.run(b0), tol32)
        if out_a.data_ptr() == out_b.data_ptr():
            raise AssertionError("different inputs reused the same output buffer")
        if not torch.equal(_bits_of(a), _bits_of(a0)) or not torch.equal(_bits_of(b), _bits_of(b0)):
            raise AssertionError("inputs changed across interleaved calls")
        # repeated calls on a strided view must also keep gaps and return fresh outputs
        base = torch.full((8, 9, 2), 37.0, dtype=torch.float32, device=DEVICE)
        base[..., 0] = _make_base(torch.float32, (8, 9), 7203)
        view = base[..., 0]
        guards_v, orig_v, meta_v = _prepare_guarded(view)
        expected_v = reference.run(view.clone())
        ov1 = candidate(view)
        ov2 = candidate(view)
        torch.cuda.synchronize()
        _check_output(ov1, view, expected_v, tol32)
        _check_output(ov2, view, expected_v, tol32)
        if ov1.data_ptr() == ov2.data_ptr():
            raise AssertionError("repeated strided calls reused the same output buffer")
        _assert_input_unchanged(view, guards_v, orig_v, meta_v)
        add("repeated_calls_no_cache", True, calls_per_tensor=2, distinct_tensors=3,
            note="repeated/interleaved calls return distinct fresh buffers; first output not overwritten; inputs and gaps unchanged")
    except Exception as exc:  # noqa: BLE001
        add("repeated_calls_no_cache", False, f"{type(exc).__name__}: {exc}")

    # 3. strided views: gaps stay bit-identical, only logical elements are read
    try:
        subcases = 0
        for dtype in DTYPES:
            dtype_name = str(dtype).split(".")[-1]
            tolerance = _tolerance_for_dtype(dtype_name)
            # (a) interleaved last-dim gap: base[..., 0]
            base = torch.full((5, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            base[..., 0] = _make_base(dtype, (5, 7), 7300)
            view = base[..., 0]
            guards, orig, meta_before = _prepare_guarded(view)
            ref_out = reference.run(view.clone())
            torch.cuda.synchronize()
            out = candidate(view)
            torch.cuda.synchronize()
            if not guards:
                raise AssertionError("expected storage guards for base[..., 0]")
            _assert_input_unchanged(view, guards, orig, meta_before)
            _check_output(out, view, ref_out, tolerance)
            subcases += 1
            # (b) strided 1-D view: base[1::2]
            base1 = torch.full((257,), 37.0, dtype=dtype, device=DEVICE)
            view1 = base1[1::2]
            view1.copy_(_make_base(dtype, (128,), 7301))
            guards1, orig1, meta1 = _prepare_guarded(view1)
            ref1 = reference.run(view1.clone())
            torch.cuda.synchronize()
            out1 = candidate(view1)
            torch.cuda.synchronize()
            if not guards1:
                raise AssertionError("expected storage guards for base[1::2]")
            _assert_input_unchanged(view1, guards1, orig1, meta1)
            _check_output(out1, view1, ref1, tolerance)
            subcases += 1
            # (c) 2-D gappy slice with storage_offset
            base2 = torch.full((10, 11), 37.0, dtype=dtype, device=DEVICE)
            base2[1:8:2, 2:10:2] = _make_base(dtype, (4, 4), 7302)
            view2 = base2[1:8:2, 2:10:2]
            guards2, orig2, meta2 = _prepare_guarded(view2)
            ref2 = reference.run(view2.clone())
            torch.cuda.synchronize()
            out2 = candidate(view2)
            torch.cuda.synchronize()
            if not guards2:
                raise AssertionError("expected storage guards for slice2d")
            _assert_input_unchanged(view2, guards2, orig2, meta2)
            _check_output(out2, view2, ref2, tolerance)
            subcases += 1
            # (d) dense transpose: no gap, every logical element must be covered
            transposed = _make_base(dtype, (6, 8), 7303).t()
            guards_t, orig_t, meta_t = _prepare_guarded(transposed)
            ref_t = reference.run(transposed.clone())
            torch.cuda.synchronize()
            out_t = candidate(transposed)
            torch.cuda.synchronize()
            _assert_input_unchanged(transposed, guards_t, orig_t, meta_t)
            _check_output(out_t, transposed, ref_t, tolerance)
            subcases += 1
            # (e) unaligned storage_offset + stride 2
            base3 = torch.full((600,), 37.0, dtype=dtype, device=DEVICE)
            view3 = base3[3:3 + 2 * 256:2]
            view3.copy_(_make_base(dtype, (256,), 7304))
            guards3, orig3, meta3 = _prepare_guarded(view3)
            ref3 = reference.run(view3.clone())
            torch.cuda.synchronize()
            out3 = candidate(view3)
            torch.cuda.synchronize()
            if not guards3:
                raise AssertionError("expected storage guards for offset+stride view")
            _assert_input_unchanged(view3, guards3, orig3, meta3)
            _check_output(out3, view3, ref3, tolerance)
            subcases += 1
        add("strided_gap_protection", True, dtypes=3, layouts=5, subcases=subcases,
            note="base[..., 0], base[1::2], gappy 2-D slice, dense transpose and unaligned offset+stride views; storage gaps stay bit-identical")
    except Exception as exc:  # noqa: BLE001
        add("strided_gap_protection", False, f"{type(exc).__name__}: {exc}")

    # 4. special values (target-reference driven; signed zeros/NaN payload recorded)
    try:
        observations_by_dtype = {}
        for dtype in DTYPES:
            dtype_name = str(dtype).split(".")[-1]
            tolerance = _tolerance_for_dtype(dtype_name)
            observations_by_dtype[dtype_name] = {
                layout: _run_special_layout(reference, candidate, dtype, layout, tolerance)
                for layout in SPECIAL_LAYOUTS
            }
        summary = {}
        for dtype_name, by_layout in observations_by_dtype.items():
            summary[dtype_name] = {
                "zero_signbits_match": {k: v["zero_signbits_match"] for k, v in by_layout.items()},
                "nan_bits_match_native": {k: v["nan_bits_match_native"] for k, v in by_layout.items()},
                "neg_inf_reference_is_nan": {k: v["neg_inf_reference_is_nan"] for k, v in by_layout.items()},
                "neg_inf_candidate_is_nan": {k: v["neg_inf_candidate_is_nan"] for k, v in by_layout.items()},
                "bit_match_ratio": {k: v["bit_match_ratio"] for k, v in by_layout.items()},
                "nonnan_bits_match": {k: v["nonnan_bits_match"] for k, v in by_layout.items()},
                "nonnan_total": {k: v["nonnan_total"] for k, v in by_layout.items()},
            }
        add("special_values_and_signed_zero", True, dtypes=3, layouts=list(SPECIAL_LAYOUTS),
            observations_by_dtype=observations_by_dtype,
            summary=summary,
            note=(
                "boundary vector [-inf, -65504, -3.5, -3, -2.5, -0, 0, 0.5, 2.5, 3, 3.5, 65504, +inf, NaN, "
                "dtype nextafter(-3), nextafter(3)] in flat and base[..., 0] strided layouts; every "
                "expectation comes from the target F.hardswish output; pass/fail is frozen tolerance + "
                "equal_nan + NaN mask + infinity mask/sign; -inf result, signed-zero bits and NaN payload "
                "bits are recorded observations (fp16 target flushes -0.0 to +0.0; bf16/fp32 keep -0.0)"
            ))
    except Exception as exc:  # noqa: BLE001
        add("special_values_and_signed_zero", False, f"{type(exc).__name__}: {exc}")

    # 5. empty tensors and 0-d scalars
    try:
        empty_shapes = ((0,), (0, 5), (2, 0, 3), (0, 7, 9))
        scalar_observations = {}
        for dtype in DTYPES:
            dtype_name = str(dtype).split(".")[-1]
            tolerance = _tolerance_for_dtype(dtype_name)
            for shape in empty_shapes:
                x = torch.empty(shape, dtype=dtype, device=DEVICE)
                meta_before = _meta(x)
                ref_out = reference.run(x.clone())
                out = candidate(x)
                torch.cuda.synchronize()
                _check_meta_unchanged(x, meta_before)
                if x.numel() != 0:
                    raise AssertionError("empty tensor changed numel")
                _check_output_single(out, x, ref_out)
                if out.numel() != 0:
                    raise AssertionError("empty output changed numel")
            # 0-d contiguous scalar
            scalar = _make_base(dtype, (), 7300)
            guards, orig, meta_before = _prepare_guarded(scalar)
            ref_out = reference.run(scalar.clone())
            torch.cuda.synchronize()
            out = candidate(scalar)
            torch.cuda.synchronize()
            _assert_input_unchanged(scalar, guards, orig, meta_before)
            _check_output(out, scalar, ref_out, tolerance)
            scalar_observations.setdefault(dtype_name, {})["contiguous"] = {
                "reference": str(ref_out.item()),
                "candidate": str(out.item()),
                "shape": list(out.shape),
                "stride": list(out.stride()),
            }
            # 0-d scalar view inside a larger storage: only the selected element is read
            base = torch.full((8,), 37.0, dtype=dtype, device=DEVICE)
            base[3] = -2.5
            prefix_before = _bits_of(base[:3])
            suffix_before = _bits_of(base[4:])
            view = base[3]
            meta_before = _meta(view)
            ref_out = reference.run(view.clone())
            torch.cuda.synchronize()
            out = candidate(view)
            torch.cuda.synchronize()
            _check_meta_unchanged(view, meta_before)
            if not torch.equal(_bits_of(base[:3]), prefix_before):
                raise AssertionError("0-d view read/write escaped into preceding storage")
            if not torch.equal(_bits_of(base[4:]), suffix_before):
                raise AssertionError("0-d view read/write escaped into following storage")
            if view.item() != -2.5:
                raise AssertionError("0-d view input was mutated")
            _check_output(out, view, ref_out, tolerance)
            scalar_observations[dtype_name]["storage_offset_view"] = {
                "input": str(view.item()),
                "reference": str(ref_out.item()),
                "candidate": str(out.item()),
                "shape": list(out.shape),
                "stride": list(out.stride()),
            }
        add("empty_and_scalar", True, dtypes=3, empty_shapes=list(empty_shapes),
            scalar_views=True, scalar_observations=scalar_observations,
            note="empty outputs are new empty contiguous tensors; 0-d scalars and 0-d views inside a larger storage are handled without touching neighbours")
    except Exception as exc:  # noqa: BLE001
        add("empty_and_scalar", False, f"{type(exc).__name__}: {exc}")

    # 6. storage offsets / non-16-byte-aligned offsets across dtypes
    try:
        for dtype in DTYPES:
            dtype_name = str(dtype).split(".")[-1]
            tolerance = _tolerance_for_dtype(dtype_name)
            for offset in ALIGNMENT_OFFSETS:
                base = torch.full((1024 + 16,), 37.0, dtype=dtype, device=DEVICE)
                x = base[offset:offset + 1024]
                x.copy_(_make_base(dtype, (1024,), 7400 + offset))
                orig = _bits_of(x)
                meta_before = _meta(x)
                prefix_before = _bits_of(base[:offset]) if offset else None
                suffix_before = _bits_of(base[offset + 1024:])
                ref_out = reference.run(x.clone())
                torch.cuda.synchronize()
                out = candidate(x)
                torch.cuda.synchronize()
                if offset and not torch.equal(_bits_of(base[:offset]), prefix_before):
                    raise AssertionError(f"prefix gap modified at storage_offset {offset}")
                if not torch.equal(_bits_of(base[offset + 1024:]), suffix_before):
                    raise AssertionError(f"suffix gap modified at storage_offset {offset}")
                _check_meta_unchanged(x, meta_before)
                if not torch.equal(_bits_of(x), orig):
                    raise AssertionError(f"input x mutated at storage_offset {offset}")
                _check_output(out, x, ref_out, tolerance)
            # 2-D storage_offset + non-contiguous slice with gaps
            base2 = torch.full((8, 33), 37.0, dtype=dtype, device=DEVICE)
            view = base2[1:7, 0:31]
            view.copy_(_make_base(dtype, (6, 31), 7410))
            guards, orig, meta_before = _prepare_guarded(view)
            ref_out = reference.run(view.clone())
            torch.cuda.synchronize()
            out = candidate(view)
            torch.cuda.synchronize()
            _assert_input_unchanged(view, guards, orig, meta_before)
            _check_output(out, view, ref_out, tolerance)
            # unaligned storage_offset + stride 2
            base3 = torch.full((2112,), 37.0, dtype=dtype, device=DEVICE)
            view3 = base3[3:3 + 2 * 1024:2]
            view3.copy_(_make_base(dtype, (1024,), 7420))
            guards3, orig3, meta3 = _prepare_guarded(view3)
            ref_out3 = reference.run(view3.clone())
            torch.cuda.synchronize()
            out3 = candidate(view3)
            torch.cuda.synchronize()
            _assert_input_unchanged(view3, guards3, orig3, meta3)
            _check_output(out3, view3, ref_out3, tolerance)
        add("storage_offset_and_alignment", True, dtypes=3,
            offsets=list(ALIGNMENT_OFFSETS), offset_2d=True, unaligned_strided=True)
    except Exception as exc:  # noqa: BLE001
        add("storage_offset_and_alignment", False, f"{type(exc).__name__}: {exc}")

    # 7. non-default stream is honoured
    try:
        stream = torch.cuda.Stream(device=DEVICE_INDEX)
        stream_id = int(stream.cuda_stream)
        stream_stats = {}
        for dtype in DTYPES:
            dtype_name = str(dtype).split(".")[-1]
            tolerance = _tolerance_for_dtype(dtype_name)
            with torch.cuda.stream(stream):
                x = _make_base(dtype, (8, 17), 7500)
                ref_in = _make_base(dtype, (8, 17), 7500)
                guards, orig, meta_before = _prepare_guarded(x)
                ref_out = reference.run(ref_in)
                out = candidate(x)
                # Queued on the caller stream; sync only that stream below.
                out_snap = out.clone()
                in_snap = x.clone()
            stream.synchronize()
            _assert_input_unchanged(x, guards, orig, meta_before)
            if not torch.equal(_bits_of(in_snap), orig):
                raise AssertionError("input x mutated on the non-default stream")
            _check_output_single(out, x, ref_out)
            stats = _check_values(out_snap, ref_out, tolerance, label="non-default stream")
            stream_stats[dtype_name] = stats
        add("non_default_stream", True, dtypes=3, stream_id=stream_id, bit_statistics=stream_stats)
    except Exception as exc:  # noqa: BLE001
        add("non_default_stream", False, f"{type(exc).__name__}: {exc}")

    # 8. pooled baselines pass the official cases; unsupported set is declared
    try:
        stats = _baseline_sanity_stats(baseline, baseline_rows, cases)
        add("baseline_sanity", True, **stats,
            note=(
                "native F.hardswish passes all 18 official cases; FlagGems 5.4.0 ops.hardswish.hardswish "
                "passes all 18 official cases (it materialises non-contiguous inputs via x.contiguous())"
            ))
    except Exception as exc:  # noqa: BLE001
        add("baseline_sanity", False, f"{type(exc).__name__}: {exc}")

    return rows


# ----------------------------------------------------------------- timing
def timing_iters(numel):
    for limit, iters in TIMING_ITERS_BY_NUMEL:
        if numel <= limit:
            return iters
    return TIMING_ITERS_LARGE


def batch_ms(fn, iters):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def bench_pool(fns, labels, iters, warmup=TIMING_WARMUP, trials=TIMING_TRIALS):
    """Interleaved full-call timing; odd trials run in reverse order."""
    for _ in range(warmup):
        for fn in fns:
            fn()
    torch.cuda.synchronize()
    samples = {label: [] for label in labels}
    for trial in range(trials):
        order = list(range(len(fns)))
        if trial % 2:
            order.reverse()
        for index in order:
            samples[labels[index]].append(batch_ms(fns[index], iters))
    medians = {label: statistics.median(values) for label, values in samples.items()}
    return medians, samples


def _geomean(values):
    if not values or any(value <= 0.0 for value in values):
        return 0.0
    return math.exp(sum(math.log(value) for value in values) / len(values))


def _baseline_summary(baseline, baseline_rows, cases, identity):
    native_rows = baseline_rows.get("native", [])
    flag_rows = baseline_rows.get("flag_gems", [])
    native_passed = sum(1 for row in native_rows if row["passed"] and not row.get("unsupported"))
    native_unsupported = sum(1 for row in native_rows if row.get("unsupported"))
    flag_supported = [row for row in flag_rows if not row.get("unsupported")]
    flag_unsupported = [row for row in flag_rows if row.get("unsupported")]
    flag_passed = sum(1 for row in flag_supported if row["passed"])
    return {
        **identity,
        "passed": native_passed + flag_passed,
        "total": len(cases) + len(flag_supported),
        "native": {
            "label": str(getattr(baseline, "NATIVE_LABEL", "native F.hardswish")),
            "passed": native_passed,
            "total": len(cases),
            "unsupported": native_unsupported,
        },
        "flag_gems": {
            "label": str(getattr(baseline, "FLAG_GEMS_LABEL", "FlagGems 5.4.0 hardswish")),
            "passed": flag_passed,
            "total": len(flag_supported),
            "official_total": len(cases),
            "unsupported": len(flag_unsupported),
            "unsupported_cases": sorted(row.get("case_id") for row in flag_unsupported),
            "declared_unsupported_cases": sorted(_declared_unsupported(baseline)),
            "unsupported_reason": str(getattr(baseline, "FLAG_GEMS_UNSUPPORTED_REASON", "") or ""),
        },
    }


def _collect_failures(official, supplementary, contract, baseline_rows):
    failures = [row for row in official + supplementary if not row["passed"]]
    failures += [row for row in contract if not row["passed"]]
    for member in ("native", "flag_gems"):
        failures += [
            dict(row, suite=f"baseline_{member}")
            for row in baseline_rows.get(member, [])
            if not row["passed"]
        ]
    return failures


def _summaries(cases, official, supplementary, contract, baseline_rows, baseline):
    identity = baseline_identity(baseline)
    breakdown = {
        "official_mirror": sum(1 for row in supplementary if row.get("check") == "official_mirror"),
        "fresh_stream": sum(1 for row in supplementary if row.get("check") == "fresh_input_and_stream"),
        "additional": sum(
            1 for row in supplementary
            if row.get("check") not in ("official_mirror", "fresh_input_and_stream")
        ),
    }
    return {
        "official": {"passed": sum(1 for row in official if row["passed"]), "total": len(cases)},
        "supplementary": {
            "passed": sum(1 for row in supplementary if row["passed"]),
            "total": len(supplementary),
            **breakdown,
        },
        "contract_checks": {"passed": sum(1 for row in contract if row["passed"]), "total": len(contract)},
        "baseline": _baseline_summary(baseline, baseline_rows, cases, identity),
    }


def _checks_block(result, cases):
    baseline = result["baseline"]
    return {
        "official": {
            "status": "passed" if result["official"]["passed"] == len(cases) else "failed",
            "passed": result["official"]["passed"],
            "total": len(cases),
        },
        "supplementary": {
            "status": "passed" if result["supplementary"]["passed"] == result["supplementary"]["total"] else "failed",
            "passed": result["supplementary"]["passed"],
            "total": result["supplementary"]["total"],
        },
        "contract": {
            "status": "passed" if result["contract_checks"]["passed"] == result["contract_checks"]["total"] else "failed",
            "passed": result["contract_checks"]["passed"],
            "total": result["contract_checks"]["total"],
        },
        "baseline_native": {
            "status": "passed" if baseline["native"]["passed"] == baseline["native"]["total"] else "failed",
            "passed": baseline["native"]["passed"],
            "total": baseline["native"]["total"],
        },
        "baseline_flag_gems": {
            "status": "passed" if baseline["flag_gems"]["passed"] == baseline["flag_gems"]["total"] else "failed",
            "passed": baseline["flag_gems"]["passed"],
            "total": baseline["flag_gems"]["total"],
            "official_total": len(cases),
            "unsupported": baseline["flag_gems"]["unsupported"],
            "unsupported_cases": baseline["flag_gems"]["unsupported_cases"],
            "unsupported_reason": baseline["flag_gems"]["unsupported_reason"],
        },
    }


def _initial_result(mode, cases, identity, baseline, source_path):
    result = {
        "mode": mode,
        "status": "failed",
        "passed": 0,
        "total": len(cases) + SUPPLEMENTARY + CONTRACT,
        "cases": [],
        "official": {"passed": 0, "total": len(cases)},
        "supplementary": {"passed": 0, "total": SUPPLEMENTARY, "official_mirror": len(cases),
                          "fresh_stream": FRESH_STREAM, "additional": ADDITIONAL},
        "contract_checks": {"passed": 0, "total": CONTRACT},
        "baseline": {**identity, "passed": 0, "total": 2 * len(cases),
                     "native": {"label": str(getattr(baseline, "NATIVE_LABEL", "native")), "passed": 0, "total": len(cases)},
                     "flag_gems": {"label": str(getattr(baseline, "FLAG_GEMS_LABEL", "flag_gems")), "passed": 0, "total": len(cases)}},
        "source_sha256": sha256_file(source_path),
        "failed_cases": [],
        **device_info(),
    }
    if mode == "evaluate":
        result.update({
            "full_passed": False,
            "score": 0.0,
            "raw_score": 0.0,
            "timed_cases": 0,
        })
    return result


def _run_correctness(reference, baseline, candidate, cases, timing_cases):
    baseline_rows = {
        "native": [check_case(reference, case, "baseline_native", baseline.native_run, label="native")
                   for case in cases],
        "flag_gems": [check_case(reference, case, "baseline_flag_gems", baseline.flag_gems_run, label="flag_gems",
                                 allow_unsupported=True) for case in cases],
    }
    official = [check_case(reference, case, "official", candidate) for case in cases]
    supplementary = run_supplementary(reference, candidate, cases, timing_cases, official)
    contract = _check_contract_rows(reference, candidate, baseline, baseline_rows, cases)
    return baseline_rows, official, supplementary, contract


def run_preflight(args):
    reference = load_reference()
    baseline = load_baseline()
    source_path = Path(args.source).resolve()
    cases = load_cases()
    timing_cases = load_timing_cases()
    identity = baseline_identity(baseline)
    result = _initial_result("preflight", cases, identity, baseline, source_path)
    try:
        candidate = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate load failed: {type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=6)
        result["failed_cases"] = [{"case_id": None, "suite": "load", "error": result["error"]}]
        write_json(Path(args.output) / "preflight.json", result)
        print("[preflight] candidate load failed: " + result["error"])
        return 1
    # Candidate import may have loaded triton; refresh runtime versions.
    result.update(device_info())

    baseline_rows, official, supplementary, contract = _run_correctness(
        reference, baseline, candidate, cases, timing_cases
    )
    summaries = _summaries(cases, official, supplementary, contract, baseline_rows, baseline)
    failures = _collect_failures(official, supplementary, contract, baseline_rows)
    result.update(summaries)
    result["passed"] = (
        result["official"]["passed"] + result["supplementary"]["passed"] + result["contract_checks"]["passed"]
    )
    result["total"] = len(cases) + len(supplementary) + len(contract)
    result["cases"] = official
    result["contract_rows"] = contract
    result["failed_cases"] = failures
    result["status"] = "passed" if not failures else "failed"
    if failures:
        result["error"] = "correctness or contract check failed"
        result["reason"] = "task preflight: correctness/contract failure"
    result["checks"] = _checks_block(result, cases)
    write_json(Path(args.output) / "preflight.json", result)
    print(
        f"[preflight] SUMMARY status={result['status']} passed={result['passed']}/{result['total']} "
        f"official={result['official']['passed']}/{result['official']['total']} "
        f"supplementary={result['supplementary']['passed']}/{result['supplementary']['total']} "
        f"contract={result['contract_checks']['passed']}/{result['contract_checks']['total']} "
        f"baseline={result['baseline']['passed']}/{result['baseline']['total']}"
    )
    if failures:
        print(f"[preflight] FAILURES: {json.dumps(failures)[:1500]}")
    return 0 if result["status"] == "passed" else 1


def run_evaluate(args):
    reference = load_reference()
    baseline = load_baseline()
    source_path = Path(args.source).resolve()
    cases = load_cases()
    timing_cases = load_timing_cases()
    identity = baseline_identity(baseline)
    result = _initial_result("evaluate", cases, identity, baseline, source_path)
    try:
        candidate = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate load failed: {type(exc).__name__}: {exc}"
        result["failed_cases"] = [{"case_id": None, "suite": "load", "error": result["error"]}]
        write_json(Path(args.output) / "result.json", result)
        print("[evaluate] candidate load failed: " + result["error"])
        return 1
    # Candidate import may have loaded triton; refresh runtime versions.
    result.update(device_info())

    baseline_rows, official, supplementary, contract = _run_correctness(
        reference, baseline, candidate, cases, timing_cases
    )
    summaries = _summaries(cases, official, supplementary, contract, baseline_rows, baseline)
    failures = _collect_failures(official, supplementary, contract, baseline_rows)
    result.update(summaries)
    result["cases"] = official
    result["supplementary_cases"] = supplementary
    result["contract_rows"] = contract
    result["failed_cases"] = failures
    result["passed"] = (
        result["official"]["passed"] + result["supplementary"]["passed"] + result["contract_checks"]["passed"]
    )
    result["total"] = len(cases) + len(supplementary) + len(contract)
    if failures:
        result["error"] = "correctness or contract check failed"
        result["reason"] = "task evaluator: correctness/contract failure"
        write_json(Path(args.output) / "result.json", result)
        print(f"[evaluate] correctness failed: {json.dumps(failures)[:1500]}")
        return 1

    control_specs = _baseline_controls(baseline)
    required_controls = [("candidate", candidate), ("native", baseline.native_run),
                         ("flag_gems", baseline.flag_gems_run)]
    control_errors = []

    per_case = []
    for case in timing_cases:
        spec = case["inputs"]["spec"]
        tolerance = case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
        # Reference expectation from a dedicated fresh input.
        ref_in = make_input(reference, case)
        ref_out = reference.run(ref_in)
        torch.cuda.synchronize()
        # Candidate and both pooled baselines must validate strictly on fresh inputs.
        for label, fn in required_controls:
            try:
                probe = make_input(reference, case)
                guards, orig, meta_before = _prepare_guarded(probe)
                out = fn(probe)
                torch.cuda.synchronize()
                _assert_input_unchanged(probe, guards, orig, meta_before, label="x")
                _check_output(out, probe, ref_out, tolerance, record_bits=False)
            except Exception as exc:  # noqa: BLE001
                result["error"] = f"timing input check failed for {label}: {type(exc).__name__}: {exc}"
                result["reason"] = "task evaluator: timed-input validation failure"
                write_json(Path(args.output) / "result.json", result)
                print("[evaluate] " + result["error"])
                return 1
        # Informational controls (other native bindings, torch.compile) are
        # validated tolerantly: a control that fails or cannot compile is
        # recorded and skipped for that case, never failing the candidate.
        active_control_specs = []
        for ctl_key, ctl_label, fn in control_specs:
            try:
                probe = make_input(reference, case)
                guards, orig, meta_before = _prepare_guarded(probe)
                out = fn(probe)
                torch.cuda.synchronize()
                _assert_input_unchanged(probe, guards, orig, meta_before, label="x")
                _check_output(out, probe, ref_out, tolerance, record_bits=False)
                active_control_specs.append((ctl_key, ctl_label, fn))
            except Exception as exc:  # noqa: BLE001
                entry = {"case": case.get("name"), "control": ctl_key,
                         "error": f"{type(exc).__name__}: {exc}"}
                control_errors.append(entry)
                print(f"[evaluate] control {ctl_key} skipped on {case.get('name')}: "
                      f"{type(exc).__name__}: {exc}")
        controls = required_controls + [(key, fn) for key, _label, fn in active_control_specs]
        # Independent mutable input tensors per implementation: an error in one
        # impl must never contaminate the data another impl is timed on.
        inputs = {label: make_input(reference, case) for label, _fn in controls}
        numel = int(inputs["candidate"].numel())
        iters = timing_iters(numel)

        def mk(label, fn):
            def call():
                return fn(inputs[label])
            return call

        pool_fns = [
            mk("candidate", candidate),
            mk("native", baseline.native_run),
            mk("flag_gems", baseline.flag_gems_run),
        ]
        pool_labels = ["candidate", "native", "flag_gems"]
        for ctl_key, _ctl_label, fn in active_control_specs:
            pool_fns.append(mk(ctl_key, fn))
            pool_labels.append(ctl_key)
        medians, samples = bench_pool(pool_fns, pool_labels, iters)
        cand_ms = medians["candidate"]
        native_ms = medians["native"]
        flag_gems_ms = medians["flag_gems"]
        baseline_ms = min(native_ms, flag_gems_ms)
        ratio = baseline_ms / cand_ms if cand_ms > 0 else 0.0
        row = {
            "name": case.get("name"),
            "dtype": spec.get("dtype"),
            "shape": spec.get("shape"),
            "numel": numel,
            "iters": iters,
            "tolerance": tolerance,
            "baseline_ms": round(baseline_ms, 6),
            "candidate_ms": round(cand_ms, 6),
            "speedup": round(ratio, 4),
            "native_ms": round(native_ms, 6),
            "native_speedup": round(native_ms / cand_ms if cand_ms > 0 else 0.0, 4),
            "flag_gems_ms": round(flag_gems_ms, 6),
            "flag_gems_speedup": round(flag_gems_ms / cand_ms if cand_ms > 0 else 0.0, 4),
            "baseline_source": "native" if native_ms <= flag_gems_ms else "flag_gems",
            "samples": {
                "candidate_ms": [round(v, 6) for v in samples["candidate"]],
                "native_ms": [round(v, 6) for v in samples["native"]],
                "flag_gems_ms": [round(v, 6) for v in samples["flag_gems"]],
            },
            "_active_controls": [ctl_key for ctl_key, _ctl_label, _fn in active_control_specs],
            "_ratio": ratio,
            "_native_ratio": native_ms / cand_ms if cand_ms > 0 else 0.0,
            "_flag_gems_ratio": flag_gems_ms / cand_ms if cand_ms > 0 else 0.0,
        }
        for ctl_key, _ctl_label, _fn in active_control_specs:
            ms = medians.get(ctl_key)
            if ms is not None:
                row[f"{ctl_key}_ms"] = round(ms, 6)
                row[f"{ctl_key}_speedup"] = round(ms / cand_ms if cand_ms > 0 else 0.0, 4)
                row["samples"][f"{ctl_key}_ms"] = [round(v, 6) for v in samples[ctl_key]]
                row[f"_{ctl_key}_ratio"] = ms / cand_ms if cand_ms > 0 else 0.0
        per_case.append(row)
        print(
            f"[evaluate] {case.get('name')} dtype={spec.get('dtype')} shape={spec.get('shape')} numel={numel} "
            f"iters={iters} native={native_ms:.4f}ms flag_gems={flag_gems_ms:.4f}ms cand={cand_ms:.4f}ms "
            f"speedup={ratio:.3f}"
            + "".join(
                f" {ctl_key}={medians[ctl_key]:.4f}ms"
                for ctl_key, _ctl_label, _fn in active_control_specs
                if ctl_key in medians
            )
        )

    ratios = [row.pop("_ratio") for row in per_case]
    native_ratios = [row.pop("_native_ratio") for row in per_case]
    flag_gems_ratios = [row.pop("_flag_gems_ratio") for row in per_case]
    control_ratios = {ctl_key: [] for ctl_key, _ctl_label, _fn in control_specs}
    for row in per_case:
        active_keys = row.pop("_active_controls")
        for ctl_key in active_keys:
            ratio = row.pop(f"_{ctl_key}_ratio", None)
            if ratio is not None:
                control_ratios[ctl_key].append(ratio)
    raw_score = _geomean(ratios)
    result["timed_cases"] = len(per_case)
    result["timing"] = per_case
    result["control_errors"] = control_errors
    result["timing_protocol"] = {
        "warmup_rounds": TIMING_WARMUP,
        "trials": TIMING_TRIALS,
        "iters_by_numel": [list(x) for x in TIMING_ITERS_BY_NUMEL],
        "large_iters": TIMING_ITERS_LARGE,
        "timing": "torch.cuda.Event around a batch of iters calls, divided by iters; median of 11 trials; odd trials reversed",
        "interleaving": "candidate, native, FlagGems and controls timed interleaved in each trial on independent input tensors",
        "input_reset": "none required: hardswish is out-of-place and does not mutate its input",
        "baseline_denominator": "baseline_ms = min(native_ms, flag_gems_ms); score = geomean(baseline_ms / candidate_ms)",
    }
    result["raw_score"] = round(raw_score, 6)
    result["score"] = round(raw_score, 4)
    result["native_geo_mean"] = round(_geomean(native_ratios), 4)
    result["flag_gems_geo_mean"] = round(_geomean(flag_gems_ratios), 4)
    for ctl_key, values in control_ratios.items():
        if values:
            result[f"{ctl_key}_geo_mean"] = round(_geomean(values), 4)
    result["min_speedup"] = round(min(ratios), 4) if ratios else 0.0
    checks = _checks_block(result, cases)
    checks["task_evaluate"] = {"status": "passed"}
    result["checks"] = checks
    result["status"] = "passed"
    result["full_passed"] = True
    write_json(Path(args.output) / "result.json", result)
    print(
        f"[evaluate] SUMMARY status=passed score={result['score']} raw_score={result['raw_score']} "
        f"native_geo={result['native_geo_mean']} flag_gems_geo={result['flag_gems_geo_mean']} "
        f"timed_cases={result['timed_cases']}"
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description="hardswish trusted task evaluator")
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("HIP/ROCm (torch.cuda) device is required for hardswish task evaluation")
        torch.cuda.set_device(DEVICE_INDEX)
        if args.mode == "preflight":
            return run_preflight(args)
        return run_evaluate(args)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        payload = {
            "mode": args.mode,
            "status": "failed",
            "passed": 0,
            "full_passed": False,
            "score": 0.0,
            "raw_score": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
            "failed_cases": [{"case_id": None, "suite": args.mode, "error": f"{type(exc).__name__}: {exc}"}],
            "source_sha256": sha256_file(Path(args.source).resolve()) if Path(args.source).is_file() else "",
        }
        name = "preflight.json" if args.mode == "preflight" else "result.json"
        write_json(Path(args.output) / name, payload)
        return 1


if __name__ == "__main__":
    sys.exit(main())
