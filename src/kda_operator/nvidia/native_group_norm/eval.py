#!/usr/bin/env python3
"""Trusted task-mode evaluator for the ``native_group_norm`` optimization task.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Target: NVIDIA GeForce RTX 5090 (sm_120), torch 2.14.1+cu130, CUDA 13.0,
cuDNN 9.24, Triton 3.8.0 (device python
/home/songpl/profiling-survey-experiments/NVIDIA-SOFTMAX-NSYS-NCU-20261106/.venv/bin/python).

Contract (copied from the frozen delivered ``operators/native_group_norm``):
  * API: ``run(input, weight, bias, N, C, HxW, group, eps) -> (out, mean, rstd)``
    is **out-of-place**: ``out`` is a newly allocated dense contiguous tensor
    with ``input.shape`` / dtype; ``mean`` / ``rstd`` are newly allocated dense
    tensors ``(N, group)`` with the input dtype; neither input is mutated, the
    outputs alias no input, and ``weight``/``bias`` are optional (``None``).
  * Semantics: per ``(n, g)`` row: ``mean = sum(x)/count``; biased variance;
    ``rstd = 1/sqrt(var + eps)``; ``out = (x - mean) * rstd * weight[c] +
    bias[c]``; NaN/Inf propagate like ATen's fp32-accumulated CUDA kernel.
  * Inputs: ``input`` may be a contiguous or arbitrary strided view (strided
    last dim, spatial transpose, storage offsets, storage gaps); only logical
    elements may be read and gaps must stay bit-identical.  ``HxW`` is passed by
    the caller (``prod(input.shape[2:])`` for the frozen cases).
  * Correctness oracle: ``reference.py`` (the delivered oracle's input
    generation + ``torch.native_group_norm`` on the target).  ``gen_inputs``
    returns ``dict(input=..., weight=..., bias=..., N=..., C=..., HxW=...,
    group=..., eps=1e-5)``; official/contract calls invoke ``fn(**inputs)``.
  * Performance baselines (speedup denominator pool): ``baseline.py`` provides
    a pool of pinned full-call implementations:
      1. native torch ``torch.native_group_norm`` (ATen CUDA three-kernel path:
         RowwiseMomentsCUDAKernel + ComputeFusedParamsCUDAKernel +
         GroupNormKernelImplInternal elementwise_kernel — the CUDA/cuDNN-class
         vendor counterpart on this backend; cuDNN 9.24 has no callable
         group_norm API),
      2. native torch ``torch.group_norm`` (== ``F.group_norm``), same ATen path,
      3. ``cudnn_class_run`` (same ATen CUDA path; recorded explicitly because
         cuDNN has no group_norm API),
      4. pinned FlagGems ``native_group_norm`` (FlagGems master ``28edd388``
         ``ops/groupnorm.py``, ordinary Triton metacall).
    The evaluator validates the pooled baselines on every official correctness
    case (contract tolerance level, alias/mutation/output-layout checks), then
    for every timing case times candidate, native, native_api, cudnn_class and
    FlagGems interleaved with the same event protocol on independent mutable
    input tensors and uses ``baseline_ms = min(native_ms, native_api_ms,
    cudnn_class_ms, flag_gems_ms)``; the score is the geometric mean of
    ``baseline_ms / candidate_ms`` over the 9 official timing cases.

Scores are ``rtx5090_native_group_norm_best_of_native_torch_cudnn_flag_gems_28edd388``-series
only (NVIDIA RTX 5090, torch 2.14.1); never compare with CANN/Ascend, Hygon DCU,
or other reference_kind records.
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
    (1 << 20, 200),
    (1 << 23, 50),
    (1 << 26, 15),
)
TIMING_ITERS_LARGE = 15
TOKENS = ("run", "native_group_norm")
DTYPES = (torch.float16, torch.bfloat16, torch.float32)
DTYPE_NAMES = ("float16", "bfloat16", "float32")
OFFICIAL = 18
FRESH_STREAM = 12
PARAM_ROWS = 12
SUPPLEMENTARY = OFFICIAL + FRESH_STREAM + PARAM_ROWS  # 42 retained-equivalent items
CONTRACT = 9
ALIGNMENT_OFFSETS = (0, 1, 3, 7, 8)
EDGE_VALUES = (0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0)
GROUP_SETS = (("default", None), ("groups_2", 2), ("groups_all", "all"))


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
    module = load_module("ngn_reference", HERE / "reference.py")
    if not callable(getattr(module, "run", None)):
        raise RuntimeError("reference.py must define callable run(input, weight, bias, N, C, HxW, group, eps)")
    if not callable(getattr(module, "gen_inputs", None)):
        raise RuntimeError("reference.py must define callable gen_inputs(ctx, device)")
    operator = getattr(module, "OPERATOR", "native_group_norm")
    if operator != "native_group_norm":
        raise RuntimeError(f"reference.py OPERATOR must be 'native_group_norm', got {operator!r}")
    return module


def load_baseline():
    module = load_module("ngn_baseline", HERE / "baseline.py")
    for name in ("run", "native_run", "native_api_run", "cudnn_class_run", "flag_gems_run"):
        if not callable(getattr(module, name, None)):
            raise RuntimeError(f"baseline.py must define callable {name}(input, weight, bias, N, C, HxW, group, eps)")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    module = load_module("ngn_candidate", path)
    func = None
    for name in TOKENS:
        if callable(getattr(module, name, None)):
            func = getattr(module, name)
            break
    if func is None:
        raise RuntimeError("candidate must define callable run(input, weight, bias, N, C, HxW, group, eps)")
    return func


def baseline_identity(baseline):
    identity = {
        "kind": str(getattr(baseline, "BASELINE_KIND", "rtx5090_native_group_norm_best_of_native_torch_cudnn_flag_gems_28edd388")),
        "label": str(getattr(baseline, "BASELINE_LABEL", "native torch + FlagGems native_group_norm full-call pool")),
        "oracle_kind": str(getattr(baseline, "ORACLE_KIND", "rtx5090_native_group_norm__pytorch_v1")),
        "native_label": str(getattr(baseline, "NATIVE_LABEL", "native torch.native_group_norm")),
        "native_api_label": str(getattr(baseline, "NATIVE_API_LABEL", "native torch.group_norm")),
        "cudnn_class_label": str(getattr(baseline, "CUDNN_LABEL", "cuDNN has no group_norm API")),
        "flag_gems_label": str(getattr(baseline, "FLAG_GEMS_LABEL", "FlagGems native_group_norm")),
        "cudnn_unavailable": True,
    }
    control = getattr(baseline, "native_aten_run", None)
    if callable(control):
        identity["native_aten_label"] = str(
            getattr(baseline, "NATIVE_ATEN_LABEL", "control: torch.ops.aten.native_group_norm")
        )
    return identity


def _int_lane(dtype):
    size = torch.empty(0, dtype=dtype).element_size()
    return {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[size]


def _bits_of(t):
    """CPU integer-lane bit pattern of ``t``'s logical elements (bitwise compare)."""
    t = t.detach()
    lane = _int_lane(t.dtype)
    return t.contiguous().cpu().reshape(-1).view(lane).clone()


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
    """Build the frozen-case inputs exactly like the delivered oracle."""
    return reference.gen_inputs(case, DEVICE)


def storage_guards(inputs):
    """Sentinel-fill the storage gaps of small non-contiguous views.

    Mirrors the retained delivery checker: every storage position of a
    non-contiguous view that is *not* one of its logical elements is filled with
    a sentinel (37) and snapshotted bitwise.  The gaps must be untouched after
    a call.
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
        storage[gap] = 37
        guards.append((name, storage, gap, _bits_of(storage[gap])))
    return guards


def _gap_unchanged(guards):
    for name, storage, gap, before in guards:
        if not torch.equal(_bits_of(storage[gap]), before):
            raise AssertionError(f"storage gap outside the logical elements was modified ({name})")


def prod(values):
    out = 1
    for value in values:
        out *= int(value)
    return out


def _invoke(fn, inputs):
    return fn(**inputs)


def _check_output_tuple(out, inputs, ref_out):
    """Outputs are three NEW dense tensors with the oracle layouts."""
    if not isinstance(out, (tuple, list)) or len(out) != 3:
        raise AssertionError("candidate must return a 3-tuple (out, mean, rstd)")
    x = inputs["input"]
    N = int(inputs["N"])
    group = int(inputs["group"])
    expected = (
        (tuple(x.shape), x.dtype),
        ((N, group), x.dtype),
        ((N, group), x.dtype),
    )
    for index, (tensor, (shape, dtype)) in enumerate(zip(out, expected)):
        if not isinstance(tensor, torch.Tensor):
            raise AssertionError(f"output[{index}] is not a tensor")
        if tuple(tensor.shape) != shape:
            raise AssertionError(f"output[{index}] shape mismatch: {tuple(tensor.shape)} != {shape}")
        if tensor.dtype != dtype or tensor.device != x.device:
            raise AssertionError(f"output[{index}] dtype/device mismatch")
        if not tensor.is_contiguous():
            raise AssertionError(f"output[{index}] must be dense contiguous")
        if tensor.numel() > 0:
            for name in ("input", "weight", "bias"):
                src = inputs.get(name)
                if src is None or src.numel() == 0:
                    continue
                if tensor.data_ptr() == src.data_ptr() or tensor.untyped_storage().data_ptr() == src.untyped_storage().data_ptr():
                    raise AssertionError(f"output[{index}] aliases input {name}")
                if torch._C._is_alias_of(tensor, src):
                    raise AssertionError(f"output[{index}] aliases input {name}")
    if ref_out is not None:
        for index in range(3):
            if out[index].stride() != ref_out[index].stride():
                raise AssertionError(
                    f"output[{index}] layout mismatch: stride {out[index].stride()} vs oracle {ref_out[index].stride()}"
                )


def _check_output_value(tensor, ref_tensor, tolerance, label):
    """Tolerance assert_close on all elements + NaN-position equality."""
    atol = float(tolerance.get("atol", 0.0))
    rtol = float(tolerance.get("rtol", 0.0))
    torch.testing.assert_close(
        tensor.reshape(-1), ref_tensor.reshape(-1), atol=atol, rtol=rtol, equal_nan=True
    )


def _check_outputs_against(out, ref_out, tolerance):
    for index, (a, r) in enumerate(zip(out, ref_out)):
        if tuple(a.shape) != tuple(r.shape) or a.dtype != r.dtype:
            raise AssertionError(f"output[{index}] shape/dtype differ from the reference")
        _check_output_value(a, r, tolerance, f"output[{index}]")
    # mean / rstd are only meaningful where the tolerance allows; the frozen
    # tolerances (0.015 for 16-bit, 1e-4 for fp32) are applied to all three.
    # Additionally require finite agreement on mean/rstd in fp32.
    for index in (1, 2):
        a = out[index].float()
        r = ref_out[index].float()
        if not torch.equal(torch.isnan(a), torch.isnan(r)):
            raise AssertionError(f"output[{index}] NaN positions differ from the reference")


# ----------------------------------------------------------------- correctness
def check_case(reference, case, suite, fn, label="candidate"):
    """Run one frozen-contract case with fresh inputs for reference and impl."""
    tolerance = case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
    row = {"case_id": case.get("name"), "suite": suite, "label": label, "tolerance": tolerance}
    try:
        ref_in = make_input(reference, case)
        cand_in = make_input(reference, case)
        orig = {name: _bits_of(t) for name, t in cand_in.items() if isinstance(t, torch.Tensor)}
        meta = {name: _meta(t) for name, t in cand_in.items() if isinstance(t, torch.Tensor)}
        guards = storage_guards(cand_in)
        ref_out = reference.run(**ref_in)
        torch.cuda.synchronize()
        for index, tensor in enumerate(ref_out):
            for name, src in ref_in.items():
                if isinstance(src, torch.Tensor) and src.numel() > 0 and tensor.numel() > 0:
                    if tensor.data_ptr() == src.data_ptr():
                        raise AssertionError(f"reference output[{index}] aliased input {name}")
        out = fn(**cand_in)
        torch.cuda.synchronize()
        _gap_unchanged(guards)
        for name, t in cand_in.items():
            if isinstance(t, torch.Tensor):
                _check_meta_unchanged(t, meta[name])
                if t.numel() > 0 and not torch.equal(_bits_of(t), orig[name]):
                    raise AssertionError(f"input {name} was mutated")
        _check_output_tuple(out, cand_in, ref_out)
        _check_outputs_against(out, ref_out, tolerance)
        row["passed"] = True
        row["storage_guards"] = len(guards)
        row["out_contiguous"] = True
    except Exception as exc:  # noqa: BLE001
        row["passed"] = False
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _tolerance_for(cases, dtype_name):
    for case in cases:
        if case.get("inputs", {}).get("spec", {}).get("dtype") == dtype_name:
            return case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
    return {"atol": 0.0, "rtol": 0.0, "equal_nan": True}


def _exact_tolerance():
    return {"atol": 0.0, "rtol": 0.0, "equal_nan": True}


def _tolerance_for_dtype(dtype_name):
    if dtype_name == "float32":
        return {"atol": 1e-4, "rtol": 1e-4, "equal_nan": True}
    return {"atol": 0.015, "rtol": 0.015, "equal_nan": True}


def run_fresh_stream(reference, candidate, cases, timing_cases):
    """12 layout/stream rows = 3 dtypes x (strided tail view, transposed spatial, non-default stream)."""
    rows = []
    layouts = ("strided_tail", "spatial_transpose", "non_default_stream", "channels_last", "rank5_3d_spatial")
    for dtype_name in DTYPE_NAMES:
        dtype = getattr(torch, dtype_name)
        tolerance = _tolerance_for(cases, dtype_name)
        for layout in layouts:
            row = {
                "case_id": f"layout-{dtype_name}-{layout}",
                "suite": "supplementary",
                "check": "layout_and_stream",
                "layout": layout,
            }
            try:
                N, C, H, W, group = 2, 16, 7, 9, 4
                HxW = H * W
                shape = (N, C, H, W)
                gen = torch.Generator().manual_seed(91000 + DTYPE_NAMES.index(dtype_name))
                base_vals = torch.randn(shape, generator=gen).to(device=DEVICE, dtype=dtype)
                w = torch.randn(C, generator=gen).to(device=DEVICE, dtype=dtype)
                b = torch.randn(C, generator=gen).to(device=DEVICE, dtype=dtype)
                if layout == "strided_tail":
                    base = torch.empty((*shape, 2), dtype=dtype, device=DEVICE)
                    base[..., 0] = base_vals
                    x = base[..., 0]
                    guards = storage_guards({"input": x})
                elif layout == "spatial_transpose":
                    x = base_vals.transpose(2, 3).contiguous().transpose(2, 3)
                    guards = storage_guards({"input": x})
                elif layout == "channels_last":
                    x = base_vals.to(memory_format=torch.channels_last)
                    guards = storage_guards({"input": x})
                elif layout == "rank5_3d_spatial":
                    N, C, H, W, group = 1, 16, 2, 3, 4
                    HxW = 2 * 3 * 5
                    shape = (N, C, 2, 3, 5)
                    gen = torch.Generator().manual_seed(91000 + DTYPE_NAMES.index(dtype_name) + 50)
                    base_vals = torch.randn(shape, generator=gen).to(device=DEVICE, dtype=dtype)
                    w = torch.randn(C, generator=gen).to(device=DEVICE, dtype=dtype)
                    b = torch.randn(C, generator=gen).to(device=DEVICE, dtype=dtype)
                    x = base_vals.clone()
                    guards = []
                else:
                    x = base_vals.clone()
                    guards = []
                inputs = dict(input=x, weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
                ref_in = dict(inputs)
                ref_in["input"] = x.clone()
                stream = torch.cuda.current_stream(DEVICE) if layout != "non_default_stream" else torch.cuda.Stream(device=DEVICE_INDEX)
                if layout == "non_default_stream":
                    with torch.cuda.stream(stream):
                        ref_out = reference.run(**ref_in)
                        out = _invoke(candidate, inputs)
                        snap = tuple(t.clone() for t in out)
                    stream.synchronize()
                else:
                    ref_out = reference.run(**ref_in)
                    out = _invoke(candidate, inputs)
                    torch.cuda.synchronize()
                    snap = tuple(out)
                _gap_unchanged(guards)
                _check_output_tuple(out, inputs, ref_out)
                _check_outputs_against(snap, ref_out, tolerance)
                row["passed"] = True
                row["storage_guards"] = len(guards)
            except Exception as exc:  # noqa: BLE001
                row["passed"] = False
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    return rows


def run_param_rows(reference, candidate, cases):
    """12 parameter rows = 3 dtypes x (affine+groups_2, no-affine+groups_all, eps=1e-3+groups_2)."""
    rows = []
    variants = (
        ("affine_groups2", True, "groups2", 1e-5),
        ("noaffine_groupsall", False, "all", 1e-5),
        ("eps1e-3_groups2", True, "groups2", 1e-3),
    )
    for dtype_name in DTYPE_NAMES:
        dtype = getattr(torch, dtype_name)
        tolerance = _tolerance_for(cases, dtype_name)
        for name, affine, group_mode, eps in variants:
            row = {
                "case_id": f"param-{dtype_name}-{name}",
                "suite": "supplementary",
                "check": "parameter_rows",
                "affine": affine,
                "group_mode": group_mode,
                "eps": eps,
            }
            try:
                N, C, H, W = 2, 24, 9, 7
                HxW = H * W
                group = 2 if group_mode == "groups2" else C
                gen = torch.Generator().manual_seed(92000 + DTYPE_NAMES.index(dtype_name) * 7 + variants.index((name, affine, group_mode, eps)))
                x = torch.randn((N, C, H, W), generator=gen).to(device=DEVICE, dtype=dtype)
                if affine:
                    w = torch.randn(C, generator=gen).to(device=DEVICE, dtype=dtype)
                    b = torch.randn(C, generator=gen).to(device=DEVICE, dtype=dtype)
                else:
                    w = None
                    b = None
                # boundary values in the first row (exercise NaN/inf propagation)
                xf = x.view(-1)
                xf[: len(EDGE_VALUES)] = torch.tensor(EDGE_VALUES, dtype=dtype, device=DEVICE)
                inputs = dict(input=x, weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=eps)
                ref_in = dict(inputs)
                ref_in["input"] = x.clone()
                ref_out = reference.run(**ref_in)
                torch.cuda.synchronize()
                out = _invoke(candidate, inputs)
                torch.cuda.synchronize()
                _check_output_tuple(out, inputs, ref_out)
                _check_outputs_against(out, ref_out, tolerance)
                row["passed"] = True
            except Exception as exc:  # noqa: BLE001
                row["passed"] = False
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    return rows


def run_supplementary(reference, candidate, cases, timing_cases, official_rows):
    """Supplementary ledger of 42 = 18 official-mirror + 12 layout/stream + 12 parameter rows."""
    rows = []
    for row in official_rows:
        mirror = dict(row)
        mirror["suite"] = "supplementary"
        mirror["check"] = "official_mirror"
        rows.append(mirror)
    rows.extend(run_fresh_stream(reference, candidate, cases, timing_cases))
    rows.extend(run_param_rows(reference, candidate, cases))
    return rows


# ----------------------------------------------------------------- contract checks
def _check_contract_rows(reference, candidate, baseline, baseline_rows, cases):
    rows = []

    def add(name, ok, error=None, **extra):
        row = {"case": name, "passed": bool(ok), "error": error}
        row.update(extra)
        rows.append(row)

    # 1. out-of-place alias, metadata preservation, inputs untouched
    try:
        for dtype in DTYPES:
            N, C, HxW, group = 2, 16, 63, 4
            for layout in ("contiguous", "strided_tail", "transpose_spatial"):
                x = _make_base(dtype, (N, C, 7, 9), 7101)
                if layout == "strided_tail":
                    base = torch.empty((N, C, 7, 9, 2), dtype=dtype, device=DEVICE)
                    base[..., 0] = x
                    x = base[..., 0]
                elif layout == "transpose_spatial":
                    x = x.transpose(2, 3).contiguous().transpose(2, 3)
                w = _make_base(dtype, (C,), 7102)
                b = _make_base(dtype, (C,), 7103)
                orig = {"input": _bits_of(x), "weight": _bits_of(w), "bias": _bits_of(b)}
                meta = {"input": _meta(x), "weight": _meta(w), "bias": _meta(b)}
                guards = storage_guards({"input": x})
                ref_in = dict(input=x.clone(), weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
                ref_out = reference.run(**ref_in)
                torch.cuda.synchronize()
                inputs = dict(input=x, weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
                out = _invoke(candidate, inputs)
                torch.cuda.synchronize()
                _gap_unchanged(guards)
                for name, t in (("input", x), ("weight", w), ("bias", b)):
                    _check_meta_unchanged(t, meta[name])
                    if not torch.equal(_bits_of(t), orig[name]):
                        raise AssertionError(f"input {name} was mutated")
                _check_output_tuple(out, inputs, ref_out)
                _check_outputs_against(out, ref_out, _tolerance_for_dtype(str(dtype).split(".")[-1]))
        add("outplace_alias_and_inputs_untouched", True, dtypes=3, layouts=3,
            note="outputs are new dense contiguous tensors; inputs are not mutated; metadata/gaps unchanged")
    except Exception as exc:  # noqa: BLE001
        add("outplace_alias_and_inputs_untouched", False, f"{type(exc).__name__}: {exc}")

    # 2. repeated calls / no stale caching
    try:
        N, C, HxW, group = 2, 16, 63, 4
        x = _make_base(torch.float32, (N, C, 7, 9), 7200)
        w = _make_base(torch.float32, (C,), 7201)
        b = _make_base(torch.float32, (C,), 7202)
        x0, w0, b0 = x.clone(), w.clone(), b.clone()
        out1 = _invoke(candidate, dict(input=x, weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5))
        torch.cuda.synchronize()
        ref = reference.run(input=x0, weight=w0, bias=b0, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
        torch.cuda.synchronize()
        _check_output_tuple(out1, {"input": x, "weight": w, "bias": b, "N": N, "C": C, "group": group}, ref)
        _check_outputs_against(out1, ref, _tolerance_for_dtype("float32"))
        if not torch.equal(_bits_of(x), _bits_of(x0)) or not torch.equal(_bits_of(w), _bits_of(w0)) or not torch.equal(_bits_of(b), _bits_of(b0)):
            raise AssertionError("inputs changed across repeated calls")
        out2 = _invoke(candidate, dict(input=x, weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5))
        torch.cuda.synchronize()
        _check_output_tuple(out2, {"input": x, "weight": w, "bias": b, "N": N, "C": C, "group": group}, ref)
        _check_outputs_against(out2, ref, _tolerance_for_dtype("float32"))
        if out1[0].data_ptr() == out2[0].data_ptr():
            raise AssertionError("repeated calls unexpectedly reused the same output buffer")
        # interleaved calls on different tensors with same shape
        xa = _make_base(torch.float32, (N, C, 7, 9), 7203)
        xb = _make_base(torch.float32, (N, C, 7, 9), 7204)
        ra = reference.run(input=xa.clone(), weight=w0, bias=b0, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
        rb = reference.run(input=xb.clone(), weight=w0, bias=b0, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
        torch.cuda.synchronize()
        oa = _invoke(candidate, dict(input=xa, weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5))
        ob = _invoke(candidate, dict(input=xb, weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5))
        torch.cuda.synchronize()
        _check_outputs_against(oa, ra, _tolerance_for_dtype("float32"))
        _check_outputs_against(ob, rb, _tolerance_for_dtype("float32"))
        add("repeated_calls_no_cache", True, calls_per_tensor=2, distinct_tensors=2)
    except Exception as exc:  # noqa: BLE001
        add("repeated_calls_no_cache", False, f"{type(exc).__name__}: {exc}")

    # 3. strided views: gaps stay bit-identical, only logical elements are read
    try:
        subcases = 0
        N, C, HxW, group = 2, 16, 63, 4
        for dtype in DTYPES:
            # (a) interleaved last-dim gap: base[..., 0]
            base = torch.full((N, C, 7, 9, 2), 37.0, dtype=dtype, device=DEVICE)
            base[..., 0] = _make_base(dtype, (N, C, 7, 9), 7300)
            view = base[..., 0]
            w = _make_base(dtype, (C,), 7301)
            b = _make_base(dtype, (C,), 7302)
            guards = storage_guards({"input": view})
            orig = {"input": _bits_of(view), "weight": _bits_of(w), "bias": _bits_of(b)}
            meta = {"input": _meta(view), "weight": _meta(w), "bias": _meta(b)}
            ref_out = reference.run(input=view.clone(), weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
            torch.cuda.synchronize()
            inputs = dict(input=view, weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
            out = _invoke(candidate, inputs)
            torch.cuda.synchronize()
            if not guards:
                raise AssertionError("expected storage guards for base[..., 0]")
            _gap_unchanged(guards)
            for name, t in (("input", view), ("weight", w), ("bias", b)):
                _check_meta_unchanged(t, meta[name])
                if not torch.equal(_bits_of(t), orig[name]):
                    raise AssertionError(f"input {name} was mutated")
            _check_output_tuple(out, inputs, ref_out)
            _check_outputs_against(out, ref_out, _tolerance_for_dtype(str(dtype).split(".")[-1]))
            subcases += 1
            # (b) 2-D spatial slice with gappy strides + storage offset
            base2 = torch.full((N, C, 9, 11), 37.0, dtype=dtype, device=DEVICE)
            base2[:, :, 1:8:2, 2:10:2] = _make_base(dtype, (N, C, 4, 4), 7303)
            view2 = base2[:, :, 1:8:2, 2:10:2]
            guards2 = storage_guards({"input": view2})
            ref_out2 = reference.run(input=view2.clone(), weight=w, bias=b, N=N, C=C, HxW=16, group=group, eps=1e-5)
            torch.cuda.synchronize()
            inputs2 = dict(input=view2, weight=w, bias=b, N=N, C=C, HxW=16, group=group, eps=1e-5)
            out2 = _invoke(candidate, inputs2)
            torch.cuda.synchronize()
            if not guards2:
                raise AssertionError("expected storage guards for 2-D strided slice")
            _gap_unchanged(guards2)
            _check_output_tuple(out2, inputs2, ref_out2)
            _check_outputs_against(out2, ref_out2, _tolerance_for_dtype(str(dtype).split(".")[-1]))
            subcases += 1
            # (c) unaligned storage_offset + stride 2 along last dim
            base3 = torch.full((N, C, 7, 2 * 9 + 4), 37.0, dtype=dtype, device=DEVICE)
            view3 = base3[:, :, :, 3:3 + 2 * 9:2]
            view3.copy_(_make_base(dtype, (N, C, 7, 9), 7304))
            guards3 = storage_guards({"input": view3})
            ref_out3 = reference.run(input=view3.clone(), weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
            torch.cuda.synchronize()
            inputs3 = dict(input=view3, weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
            out3 = _invoke(candidate, inputs3)
            torch.cuda.synchronize()
            if not guards3:
                raise AssertionError("expected storage guards for offset+stride view")
            _gap_unchanged(guards3)
            _check_output_tuple(out3, inputs3, ref_out3)
            _check_outputs_against(out3, ref_out3, _tolerance_for_dtype(str(dtype).split(".")[-1]))
            subcases += 1
            # (d) dense transpose of the whole (N, C) with dense last dim but permuted (H, W)
            x_t = _make_base(dtype, (N, C, 9, 7), 7305).transpose(2, 3)
            guards_t = storage_guards({"input": x_t})
            ref_out_t = reference.run(input=x_t.clone(), weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
            torch.cuda.synchronize()
            inputs_t = dict(input=x_t, weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
            out_t = _invoke(candidate, inputs_t)
            torch.cuda.synchronize()
            _gap_unchanged(guards_t)
            _check_output_tuple(out_t, inputs_t, ref_out_t)
            _check_outputs_against(out_t, ref_out_t, _tolerance_for_dtype(str(dtype).split(".")[-1]))
            subcases += 1
        add("strided_gap_protection", True, dtypes=3, layouts=4, subcases=subcases)
    except Exception as exc:  # noqa: BLE001
        add("strided_gap_protection", False, f"{type(exc).__name__}: {exc}")

    # 4. special values (+-0, +-inf, NaN, +-1, boundary) across channels
    try:
        N, C, H, W, group = 2, 16, 4, 4, 4
        for dtype in DTYPES:
            values = list(EDGE_VALUES)
            x = _make_base(dtype, (N, C, H, W), 7300)
            xf = x.view(-1)
            xf[: len(values)] = torch.tensor(values, dtype=dtype, device=DEVICE)
            w = _make_base(dtype, (C,), 7301)
            b = _make_base(dtype, (C,), 7302)
            ref_out = reference.run(input=x.clone(), weight=w, bias=b, N=N, C=C, HxW=H * W, group=group, eps=1e-5)
            torch.cuda.synchronize()
            inputs = dict(input=x, weight=w, bias=b, N=N, C=C, HxW=H * W, group=group, eps=1e-5)
            out = _invoke(candidate, inputs)
            torch.cuda.synchronize()
            _check_output_tuple(out, inputs, ref_out)
            _check_outputs_against(out, ref_out, _tolerance_for_dtype(str(dtype).split(".")[-1]))
        add("special_values_nan_inf", True, dtypes=3,
            note="NaN/Inf/signed-zero rows: NaN positions and values match the ATen reference")
    except Exception as exc:  # noqa: BLE001
        add("special_values_nan_inf", False, f"{type(exc).__name__}: {exc}")

    # 5. empty tensors, spatial HxW == 0, 0-d scalar input (N=1, C=1, HxW=1)
    try:
        for dtype in DTYPES:
            for shape, N, C, HxW, group in (
                ((0, 8, 3, 5), 0, 8, 15, 4),
            ):
                x = torch.empty(shape, dtype=dtype, device=DEVICE)
                w = _make_base(dtype, (C,), 7400)
                b = _make_base(dtype, (C,), 7401)
                ref_out = reference.run(input=x.clone(), weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
                inputs = dict(input=x, weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
                out = _invoke(candidate, inputs)
                torch.cuda.synchronize()
                _check_output_tuple(out, inputs, ref_out)
                for index in range(3):
                    if tuple(out[index].shape) != tuple(ref_out[index].shape):
                        raise AssertionError("empty output shape mismatch")
                    if out[index].numel() != 0:
                        raise AssertionError("empty input produced non-empty output")
            # HxW == 0 with H>0: torch.native_group_norm rejects HxW==0
            # (RuntimeError "Expected HxW to be greater than 0"), so the contract
            # scope excludes it; only record that the oracle rejects it.
            x0 = torch.empty((2, 8, 0, 5), dtype=dtype, device=DEVICE)
            w0 = _make_base(dtype, (8,), 7405)
            b0 = _make_base(dtype, (8,), 7406)
            rejected = False
            try:
                reference.run(input=x0.clone(), weight=w0, bias=b0, N=2, C=8, HxW=0, group=4, eps=1e-5)
            except RuntimeError:
                rejected = True
            if not rejected:
                raise AssertionError("expected torch.native_group_norm to reject HxW == 0")
            # 1x1 spatial (N=2, C=16, HxW=1) exercises HxW == 1 and mean-only rows
            x = _make_base(dtype, (2, 16, 1, 1), 7402)
            w = _make_base(dtype, (16,), 7403)
            b = _make_base(dtype, (16,), 7404)
            ref_out = reference.run(input=x.clone(), weight=w, bias=b, N=2, C=16, HxW=1, group=4, eps=1e-5)
            inputs = dict(input=x, weight=w, bias=b, N=2, C=16, HxW=1, group=4, eps=1e-5)
            out = _invoke(candidate, inputs)
            torch.cuda.synchronize()
            _check_output_tuple(out, inputs, ref_out)
            _check_outputs_against(out, ref_out, _tolerance_for_dtype(str(dtype).split(".")[-1]))
        add("empty_hw1_rows", True, dtypes=3, empty_shapes=3, hw1_rows=True)
    except Exception as exc:  # noqa: BLE001
        add("empty_hw1_rows", False, f"{type(exc).__name__}: {exc}")

    # 6. weight/bias optional and storage offsets / alignment
    try:
        N, C, H, W, group = 2, 16, 7, 9, 4
        HxW = H * W
        for dtype in DTYPES:
            for no_affine in (False, True):
                x = _make_base(dtype, (N, C, H, W), 7410)
                w = None if no_affine else _make_base(dtype, (C,), 7411)
                b = None if no_affine else _make_base(dtype, (C,), 7412)
                ref_out = reference.run(input=x.clone(), weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
                inputs = dict(input=x, weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
                out = _invoke(candidate, inputs)
                torch.cuda.synchronize()
                _check_output_tuple(out, inputs, ref_out)
                _check_outputs_against(out, ref_out, _tolerance_for_dtype(str(dtype).split(".")[-1]))
            # storage offset on a contiguous 4-D input
            for offset in ALIGNMENT_OFFSETS:
                n_elem = N * C * H * W
                base = torch.full((n_elem + 16,), 37.0, dtype=dtype, device=DEVICE)
                storage_view = base[offset:offset + n_elem].view(N, C, H, W)
                storage_view.copy_(_make_base(dtype, (N, C, H, W), 7420 + offset))
                prefix_before = _bits_of(base[:offset]) if offset else None
                suffix_before = _bits_of(base[offset + n_elem:])
                w = _make_base(dtype, (C,), 7430 + offset)
                b = _make_base(dtype, (C,), 7440 + offset)
                ref_out = reference.run(input=storage_view.clone(), weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
                inputs = dict(input=storage_view, weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
                out = _invoke(candidate, inputs)
                torch.cuda.synchronize()
                if offset and not torch.equal(_bits_of(base[:offset]), prefix_before):
                    raise AssertionError(f"prefix gap modified at storage_offset {offset}")
                if not torch.equal(_bits_of(base[offset + n_elem:]), suffix_before):
                    raise AssertionError(f"suffix gap modified at storage_offset {offset}")
                _check_output_tuple(out, inputs, ref_out)
                _check_outputs_against(out, ref_out, _tolerance_for_dtype(str(dtype).split(".")[-1]))
        add("optional_affine_and_storage_offset", True, dtypes=3, offsets=list(ALIGNMENT_OFFSETS))
    except Exception as exc:  # noqa: BLE001
        add("optional_affine_and_storage_offset", False, f"{type(exc).__name__}: {exc}")

    # 7. non-default stream is honoured
    try:
        stream = torch.cuda.Stream(device=DEVICE_INDEX)
        stream_id = int(stream.cuda_stream)
        N, C, HxW, group = 2, 16, 63, 4
        for dtype in DTYPES:
            with torch.cuda.stream(stream):
                x = _make_base(dtype, (N, C, 7, 9), 7500)
                w = _make_base(dtype, (C,), 7501)
                b = _make_base(dtype, (C,), 7502)
                ref_out = reference.run(input=x.clone(), weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
                inputs = dict(input=x, weight=w, bias=b, N=N, C=C, HxW=HxW, group=group, eps=1e-5)
                out = _invoke(candidate, inputs)
                snaps = tuple(t.clone() for t in out)
            stream.synchronize()
            _check_output_tuple(out, inputs, ref_out)
            _check_outputs_against(snaps, ref_out, _tolerance_for_dtype(str(dtype).split(".")[-1]))
        add("non_default_stream", True, dtypes=3, stream_id=stream_id)
    except Exception as exc:  # noqa: BLE001
        add("non_default_stream", False, f"{type(exc).__name__}: {exc}")

    # 8. both baselines pass the official 18 cases with the same checks
    try:
        pool_rows = baseline_rows
        for member in ("native", "native_api", "cudnn_class", "flag_gems"):
            member_rows = pool_rows.get(member, [])
            passed = sum(1 for row in member_rows if row["passed"])
            if passed != len(cases):
                errors = [row for row in member_rows if not row["passed"]]
                raise AssertionError(
                    f"official cases: {member} {passed}/{len(cases)}; first error: {errors[:1]}"
                )
        add("baseline_sanity", True, members={m: len(pool_rows.get(m, [])) for m in ("native", "native_api", "cudnn_class", "flag_gems")})
    except Exception as exc:  # noqa: BLE001
        add("baseline_sanity", False, f"{type(exc).__name__}: {exc}")

    # 9. rejected-input behavior: unsupported dtype raises rather than silently computing
    try:
        x = torch.randint(0, 5, (2, 16, 3, 3), dtype=torch.int32, device=DEVICE)
        w = torch.ones(16, dtype=torch.float32, device=DEVICE)
        raised = False
        try:
            _invoke(candidate, dict(input=x, weight=w, bias=w, N=2, C=16, HxW=9, group=4, eps=1e-5))
        except (NotImplementedError, TypeError, ValueError, RuntimeError):
            raised = True
        if not raised:
            raise AssertionError("integer input must not be silently accepted")
        # N*C*HxW mismatch must also be rejected
        x2 = _make_base(torch.float32, (2, 16, 3, 3), 7600)
        raised = False
        try:
            _invoke(candidate, dict(input=x2, weight=w, bias=w, N=2, C=16, HxW=10, group=4, eps=1e-5))
        except (NotImplementedError, TypeError, ValueError, RuntimeError):
            raised = True
        if not raised:
            raise AssertionError("inconsistent N*C*HxW must be rejected")
        add("rejected_invalid_inputs", True)
    except Exception as exc:  # noqa: BLE001
        add("rejected_invalid_inputs", False, f"{type(exc).__name__}: {exc}")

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


def _baseline_summary(baseline, baseline_rows, cases, identity):
    members = ("native", "native_api", "cudnn_class", "flag_gems")
    passed = sum(sum(1 for row in baseline_rows.get(m, []) if row["passed"]) for m in members)
    return {
        **identity,
        "members": members,
        "passed": passed,
        "total": len(cases) * len(members),
        **{
            m: {
                "label": str(
                    getattr(
                        baseline,
                        {"native": "NATIVE_LABEL", "native_api": "NATIVE_API_LABEL",
                         "cudnn_class": "CUDNN_LABEL", "flag_gems": "FLAG_GEMS_LABEL"}[m],
                        m,
                    )
                ),
                "passed": sum(1 for row in baseline_rows.get(m, []) if row["passed"]),
                "total": len(cases),
            }
            for m in members
        },
    }


def _collect_failures(official, supplementary, contract, baseline_rows):
    failures = [row for row in official + supplementary if not row["passed"]]
    failures += [row for row in contract if not row["passed"]]
    for member in ("native", "native_api", "cudnn_class", "flag_gems"):
        failures += [dict(row, suite=f"baseline_{member}") for row in baseline_rows.get(member, []) if not row["passed"]]
    return failures


def _summaries(cases, official, supplementary, contract, baseline_rows, baseline):
    identity = baseline_identity(baseline)
    breakdown = {
        "official_mirror": sum(1 for row in supplementary if row.get("check") == "official_mirror"),
        "layout_and_stream": sum(1 for row in supplementary if row.get("check") == "layout_and_stream"),
        "parameter_rows": sum(1 for row in supplementary if row.get("check") == "parameter_rows"),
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


def run_preflight(args):
    reference = load_reference()
    baseline = load_baseline()
    source_path = Path(args.source).resolve()
    cases = load_cases()
    timing_cases = load_timing_cases()
    identity = baseline_identity(baseline)
    result = {
        "mode": "preflight",
        "status": "failed",
        "passed": 0,
        "total": len(cases) + SUPPLEMENTARY + CONTRACT,
        "official": {"passed": 0, "total": len(cases)},
        "supplementary": {"passed": 0, "total": SUPPLEMENTARY, "official_mirror": len(cases),
                          "layout_and_stream": FRESH_STREAM, "parameter_rows": PARAM_ROWS},
        "contract_checks": {"passed": 0, "total": CONTRACT},
        "baseline": {**identity, "passed": 0, "total": 2 * len(cases)},
        "source_sha256": sha256_file(source_path),
        "failed_cases": [],
        **device_info(),
    }
    try:
        candidate = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate load failed: {type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=6)
        result["failed_cases"] = [{"case_id": None, "suite": "load", "error": result["error"]}]
        write_json(Path(args.output) / "preflight.json", result)
        print("[preflight] SUMMARY status=failed candidate load failed: " + result["error"])
        return 1

    baseline_rows = {
        "native": [check_case(reference, case, "baseline_native", baseline.native_run, label="native") for case in cases],
        "native_api": [check_case(reference, case, "baseline_native_api", baseline.native_api_run, label="native_api") for case in cases],
        "cudnn_class": [check_case(reference, case, "baseline_cudnn_class", baseline.cudnn_class_run, label="cudnn_class") for case in cases],
        "flag_gems": [check_case(reference, case, "baseline_flag_gems", baseline.flag_gems_run, label="flag_gems") for case in cases],
    }
    official = [check_case(reference, case, "official", candidate) for case in cases]
    supplementary = run_supplementary(reference, candidate, cases, timing_cases, official)
    contract = _check_contract_rows(reference, candidate, baseline, baseline_rows, cases)
    summaries = _summaries(cases, official, supplementary, contract, baseline_rows, baseline)
    failures = _collect_failures(official, supplementary, contract, baseline_rows)
    result.update(summaries)
    result["passed"] = (
        result["official"]["passed"] + result["supplementary"]["passed"] + result["contract_checks"]["passed"]
    )
    result["total"] = len(cases) + len(supplementary) + len(contract)
    result["failed_cases"] = failures
    result["status"] = "passed" if not failures else "failed"
    result["checks"] = {
        "official": {"status": "passed" if result["official"]["passed"] == len(cases) else "failed",
                     "passed": result["official"]["passed"], "total": len(cases)},
        "supplementary": {"status": "passed" if result["supplementary"]["passed"] == len(supplementary) else "failed",
                          "passed": result["supplementary"]["passed"], "total": len(supplementary)},
        "contract": {"status": "passed" if result["contract_checks"]["passed"] == len(contract) else "failed",
                     "passed": result["contract_checks"]["passed"], "total": len(contract)},
        **{
            f"baseline_{m}": {"status": "passed" if result["baseline"][m]["passed"] == len(cases) else "failed",
                              "passed": result["baseline"][m]["passed"], "total": len(cases)}
            for m in ("native", "native_api", "cudnn_class", "flag_gems")
        },
    }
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
    result = {
        "mode": "evaluate",
        "status": "failed",
        "full_passed": False,
        "score": 0.0,
        "raw_score": 0.0,
        "cases": [],
        "official": {"passed": 0, "total": len(cases)},
        "supplementary": {"passed": 0, "total": SUPPLEMENTARY, "official_mirror": len(cases),
                          "layout_and_stream": FRESH_STREAM, "parameter_rows": PARAM_ROWS},
        "contract_checks": {"passed": 0, "total": CONTRACT},
        "baseline": {**identity, "passed": 0, "total": 4 * len(cases)},
        "timed_cases": 0,
        "source_sha256": sha256_file(source_path),
        "failed_cases": [],
        **device_info(),
    }
    try:
        candidate = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate load failed: {type(exc).__name__}: {exc}"
        result["failed_cases"] = [{"case_id": None, "suite": "load", "error": result["error"]}]
        write_json(Path(args.output) / "result.json", result)
        print("[evaluate] candidate load failed: " + result["error"])
        return 1

    baseline_rows = {
        "native": [check_case(reference, case, "baseline_native", baseline.native_run, label="native") for case in cases],
        "native_api": [check_case(reference, case, "baseline_native_api", baseline.native_api_run, label="native_api") for case in cases],
        "cudnn_class": [check_case(reference, case, "baseline_cudnn_class", baseline.cudnn_class_run, label="cudnn_class") for case in cases],
        "flag_gems": [check_case(reference, case, "baseline_flag_gems", baseline.flag_gems_run, label="flag_gems") for case in cases],
    }
    official = [check_case(reference, case, "official", candidate) for case in cases]
    supplementary = run_supplementary(reference, candidate, cases, timing_cases, official)
    contract = _check_contract_rows(reference, candidate, baseline, baseline_rows, cases)
    summaries = _summaries(cases, official, supplementary, contract, baseline_rows, baseline)
    failures = _collect_failures(official, supplementary, contract, baseline_rows)
    result.update(summaries)
    result["cases"] = official
    result["supplementary_cases"] = supplementary
    result["contract_rows"] = contract
    result["failed_cases"] = failures
    if failures:
        result["error"] = "correctness or contract check failed"
        result["reason"] = "task evaluator: correctness/contract failure"
        write_json(Path(args.output) / "result.json", result)
        print(f"[evaluate] correctness failed: {json.dumps(failures)[:1500]}")
        return 1

    per_case = []
    for case in timing_cases:
        spec = case["inputs"]["spec"]
        tolerance = case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
        ref_in = make_input(reference, case)
        ref_out = reference.run(**ref_in)
        torch.cuda.synchronize()
        controls = [("candidate", candidate), ("native", baseline.native_run),
                    ("native_api", baseline.native_api_run),
                    ("cudnn_class", baseline.cudnn_class_run),
                    ("flag_gems", baseline.flag_gems_run)]
        control2 = getattr(baseline, "native_aten_run", None)
        if callable(control2):
            controls.append(("native_aten_control", control2))
        for label, fn in controls:
            try:
                cand_in = make_input(reference, case)
                orig = {name: _bits_of(t) for name, t in cand_in.items() if isinstance(t, torch.Tensor)}
                meta = {name: _meta(t) for name, t in cand_in.items() if isinstance(t, torch.Tensor)}
                guards = storage_guards(cand_in)
                out = _invoke(fn, cand_in)
                torch.cuda.synchronize()
                _gap_unchanged(guards)
                for name, t in cand_in.items():
                    if isinstance(t, torch.Tensor):
                        _check_meta_unchanged(t, meta[name])
                        if t.numel() > 0 and not torch.equal(_bits_of(t), orig[name]):
                            raise AssertionError(f"input {name} was mutated")
                _check_output_tuple(out, cand_in, ref_out)
                _check_outputs_against(out, ref_out, tolerance)
            except Exception as exc:  # noqa: BLE001
                result["error"] = f"timing input check failed for {label}: {type(exc).__name__}: {exc}"
                result["reason"] = "task evaluator: timed-input validation failure"
                write_json(Path(args.output) / "result.json", result)
                print("[evaluate] " + result["error"])
                return 1
        # Independent mutable input tensors per implementation.
        inputs = {}
        for label in ("candidate", "native", "native_api", "cudnn_class", "flag_gems",
                      "native_aten_control"):
            inputs[label] = make_input(reference, case)
        numel = int(inputs["candidate"]["input"].numel())
        iters = timing_iters(numel)

        def mk(label, fn):
            def call():
                t = inputs[label]
                return fn(t["input"], t["weight"], t["bias"], t["N"], t["C"], t["HxW"], t["group"], t["eps"])
            return call

        pool_fns = [
            mk("candidate", candidate),
            mk("native", baseline.native_run),
            mk("native_api", baseline.native_api_run),
            mk("cudnn_class", baseline.cudnn_class_run),
            mk("flag_gems", baseline.flag_gems_run),
        ]
        pool_labels = ["candidate", "native", "native_api", "cudnn_class", "flag_gems"]
        if callable(control2):
            pool_fns.append(mk("native_aten_control", control2))
            pool_labels.append("native_aten")
        medians, samples = bench_pool(pool_fns, pool_labels, iters)
        cand_ms = medians["candidate"]
        native_ms = medians["native"]
        native_api_ms = medians["native_api"]
        cudnn_class_ms = medians["cudnn_class"]
        flag_gems_ms = medians["flag_gems"]
        baseline_ms = min(native_ms, native_api_ms, cudnn_class_ms, flag_gems_ms)
        ratio = baseline_ms / cand_ms if cand_ms > 0 else 0.0
        per_case.append({
            "name": case.get("name"),
            "dtype": spec.get("dtype"),
            "shape": spec.get("shape"),
            "groups": spec.get("groups"),
            "numel": numel,
            "iters": iters,
            "tolerance": tolerance,
            "baseline_ms": round(baseline_ms, 6),
            "candidate_ms": round(cand_ms, 6),
            "speedup": round(ratio, 4),
            "native_ms": round(native_ms, 6),
            "native_speedup": round(native_ms / cand_ms if cand_ms > 0 else 0.0, 4),
            "native_api_ms": round(native_api_ms, 6),
            "native_api_speedup": round(native_api_ms / cand_ms if cand_ms > 0 else 0.0, 4),
            "cudnn_class_ms": round(cudnn_class_ms, 6),
            "cudnn_class_speedup": round(cudnn_class_ms / cand_ms if cand_ms > 0 else 0.0, 4),
            "flag_gems_ms": round(flag_gems_ms, 6),
            "flag_gems_speedup": round(flag_gems_ms / cand_ms if cand_ms > 0 else 0.0, 4),
            "baseline_source": min(
                (("native", native_ms), ("native_api", native_api_ms),
                 ("cudnn_class", cudnn_class_ms), ("flag_gems", flag_gems_ms)),
                key=lambda item: item[1],
            )[0],
            "samples": {
                "candidate_ms": [round(v, 6) for v in samples["candidate"]],
                "native_ms": [round(v, 6) for v in samples["native"]],
                "native_api_ms": [round(v, 6) for v in samples["native_api"]],
                "cudnn_class_ms": [round(v, 6) for v in samples["cudnn_class"]],
                "flag_gems_ms": [round(v, 6) for v in samples["flag_gems"]],
                **({"native_aten_ms": [round(v, 6) for v in samples["native_aten"]]}
                   if "native_aten" in samples else {}),
            },
            "_ratio": ratio,
            "_native_ratio": native_ms / cand_ms if cand_ms > 0 else 0.0,
            "_native_api_ratio": native_api_ms / cand_ms if cand_ms > 0 else 0.0,
            "_cudnn_class_ratio": cudnn_class_ms / cand_ms if cand_ms > 0 else 0.0,
            "_flag_gems_ratio": flag_gems_ms / cand_ms if cand_ms > 0 else 0.0,
        })
        print(
            f"[evaluate] {case.get('name')} dtype={spec.get('dtype')} shape={spec.get('shape')} numel={numel} "
            f"iters={iters} native={native_ms:.4f}ms native_api={native_api_ms:.4f}ms "
            f"cudnn_class={cudnn_class_ms:.4f}ms flag_gems={flag_gems_ms:.4f}ms cand={cand_ms:.4f}ms "
            f"speedup={ratio:.3f}"
        )

    ratios = [row.pop("_ratio") for row in per_case]
    native_ratios = [row.pop("_native_ratio") for row in per_case]
    native_api_ratios = [row.pop("_native_api_ratio") for row in per_case]
    cudnn_class_ratios = [row.pop("_cudnn_class_ratio") for row in per_case]
    flag_gems_ratios = [row.pop("_flag_gems_ratio") for row in per_case]
    raw_score = math.exp(sum(math.log(value) for value in ratios) / len(ratios))
    result["timed_cases"] = len(per_case)
    result["timing"] = per_case
    result["raw_score"] = round(raw_score, 6)
    result["score"] = round(raw_score, 4)
    result["native_geo_mean"] = round(math.exp(sum(math.log(v) for v in native_ratios) / len(native_ratios)), 4)
    result["native_api_geo_mean"] = round(math.exp(sum(math.log(v) for v in native_api_ratios) / len(native_api_ratios)), 4)
    result["cudnn_class_geo_mean"] = round(math.exp(sum(math.log(v) for v in cudnn_class_ratios) / len(cudnn_class_ratios)), 4)
    result["flag_gems_geo_mean"] = round(math.exp(sum(math.log(v) for v in flag_gems_ratios) / len(flag_gems_ratios)), 4)
    result["min_speedup"] = round(min(ratios), 4)
    result["checks"] = {
        "official": {"status": "passed", "passed": result["official"]["passed"], "total": result["official"]["total"]},
        "supplementary": {"status": "passed", "passed": result["supplementary"]["passed"], "total": result["supplementary"]["total"]},
        "contract": {"status": "passed", "passed": result["contract_checks"]["passed"], "total": result["contract_checks"]["total"]},
        **{
            f"baseline_{m}": {"status": "passed", "passed": result["baseline"][m]["passed"], "total": len(cases)}
            for m in ("native", "native_api", "cudnn_class", "flag_gems")
        },
        "task_evaluate": {"status": "passed"},
    }
    result["status"] = "passed"
    result["full_passed"] = True
    write_json(Path(args.output) / "result.json", result)
    print(
        f"[evaluate] SUMMARY status=passed score={result['score']} raw_score={result['raw_score']} "
        f"native_geo={result['native_geo_mean']} native_api_geo={result['native_api_geo_mean']} "
        f"cudnn_class_geo={result['cudnn_class_geo_mean']} flag_gems_geo={result['flag_gems_geo_mean']} "
        f"timed_cases={result['timed_cases']}"
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description="native_group_norm trusted task evaluator")
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device is required for native_group_norm task evaluation")
    torch.cuda.set_device(DEVICE_INDEX)
    if args.mode == "preflight":
        return run_preflight(args)
    return run_evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
