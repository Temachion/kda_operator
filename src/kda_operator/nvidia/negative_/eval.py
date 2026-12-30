#!/usr/bin/env python3
"""Trusted task-mode evaluator for ``negative_`` on RTX 5090 (CUDA).

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Contract
--------
``negative_(A)`` is an in-place negation: it mutates every logical element of
``A`` in place and returns an alias of ``A``; shape, dtype, device, strides,
storage_offset, data pointer and storage pointer of ``A`` are unchanged.
Negation is the exact IEEE sign-bit flip (``+0 <-> -0``, ``+inf <-> -inf``,
finite values exact; NaN positions stay NaN, NaN sign/payload bits are not part
of the contract).  Non-contiguous views only touch their logical elements: the
storage gaps between them are never written.  Empty tensors are a no-op and 0-d
scalars are supported.  The frozen dtype scope is float16 / bfloat16 / float32
(``correctness.jsonl`` / ``timing.jsonl`` from the delivered ``negative_``
contract).

Correctness is checked against the frozen delivered contract (18 cases +
``reference.py``, which calls CUDA ``A.neg_()``) and against supplementary
layout, dtype, special-value, alignment, stream, gap-protection and repeated
call checks.

Performance baseline
--------------------
The pinned performance baseline is a pool of full-call in-place implementations
(``baseline.py``, provenance in ``baseline-notes.md``):

1. ``native_tensor`` — ``A.neg_()`` from torch 2.14.1+cu130, the vendor CUDA
   ATen in-place kernel (the CUDA/cuDNN-class high-performance counterpart;
   cuDNN 9.24 exposes no callable/PyTorch ``negative_``/``neg_`` API, only a
   C/C++ graph pointwise mode).
2. ``native_torch`` — ``torch.neg_(A)`` from the same stack, which dispatches
   to the same ATen CUDA kernel with lower Python call overhead on small shapes.
3. ``flag_gems`` — pinned FlagGems commit
   ``28edd388faff9e982e7fbb3a196e54a2eda30e59`` ``negative_`` -> ``neg_``
   ``pointwise_dynamic`` full-call adapter.

A control entry ``torch.ops.aten.neg_`` is timed for transparency but never
enters ``baseline_ms``.  Candidate and baselines are timed as full Python calls
in the same process, stream and clock state, interleaved back-to-back; per-case
``baseline_ms = min(native_tensor_ms, native_torch_ms, flag_gems_ms)``;
``score`` is the geometric mean of ``baseline_ms / cand_ms`` over the 12 frozen
``timing.jsonl`` cases.  All device work in the candidate must be Triton (gate
strict_triton).
"""

import argparse
import copy
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
DEVICE = "cuda:0"
DEVICE_INDEX = 0
OP_NAME = "negative_"

WARMUP_MS = 500
TIMING_ROUNDS = 9
ALIGNMENT_OFFSETS = (0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32)
DTYPE_NAMES = ("float16", "bfloat16", "float32")
ADDITIONAL_LAYOUT_KINDS = (
    "empty",
    "scalar",
    "offset",
    "transpose",
    "slice2d",
    "permuted3d",
    "tail",
)


# --------------------------------------------------------------------- helpers


def sha256_file(path):
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_candidate(path):
    module = load_module("negative_candidate", path)
    if not hasattr(module, "run"):
        raise AttributeError("candidate must define run(A)")
    return module.run


def load_baseline():
    module = load_module("negative_baseline", HERE / "baseline.py")
    if not hasattr(module, "BASELINES"):
        raise AttributeError("baseline.py must define BASELINES")
    return module


def load_reference():
    return load_module("negative_reference", HERE / "reference.py")


def _int_lane(dtype):
    import torch

    size = torch.empty(0, dtype=dtype).element_size()
    return {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[size]


def _bits_of(t):
    """CPU integer-lane bit pattern of ``t``'s logical elements (bitwise compare)."""
    import torch

    t = t.detach()
    lane = _int_lane(t.dtype) if t.dtype != torch.bool else torch.uint8
    return t.contiguous().cpu().reshape(-1).view(lane).clone()


def _signbit(t):
    """Logical-sign-bit tensor (works for fp16/bf16/fp32 on any layout)."""
    t = t.detach()
    lane = _int_lane(t.dtype)
    flat = t.contiguous().reshape(-1).view(lane)
    return (flat < 0).reshape(t.shape)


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
    for key in (
        "shape",
        "dtype",
        "device",
        "stride",
        "storage_offset",
        "data_ptr",
        "storage_ptr",
        "numel",
    ):
        if after[key] != before[key]:
            raise AssertionError(
                f"in-place call changed the input {key}: {before[key]} -> {after[key]}"
            )


def _make_base(dtype, shape, seed, device=DEVICE):
    import torch

    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator).to(device=device, dtype=dtype)


def make_input(reference, case):
    """Build the frozen-case input exactly like the delivered oracle."""
    return reference.gen_inputs(case, DEVICE)["A"]


def storage_guards(inputs):
    """Sentinel-fill storage gaps of small non-contiguous views.

    Mirrors the retained delivery checker: every storage position of a
    non-contiguous view that is *not* one of its logical elements is filled with
    a sentinel (37) and snapshotted bitwise.  The gaps must be untouched after
    an in-place call.
    """
    import torch

    guards = []
    for name, tensor in inputs.items():
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.is_contiguous()
            or tensor.numel() > 65536
        ):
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
    import torch

    for name, storage, gap, before in guards:
        if not torch.equal(_bits_of(storage[gap]), before):
            raise AssertionError(
                f"storage gap outside the logical elements was modified ({name})"
            )


def _check_alias(out, A):
    """``negative_`` must return a tensor aliasing the mutated input ``A``."""
    import torch

    if not isinstance(out, torch.Tensor):
        raise AssertionError("candidate did not return a tensor")
    if not (out is A or torch._C._is_alias_of(out, A)):
        raise AssertionError("negative_ must be in-place and return an alias of the input")
    if out.data_ptr() != A.data_ptr():
        raise AssertionError("returned alias does not point at the mutated input elements")
    if tuple(out.shape) != tuple(A.shape):
        raise AssertionError(
            f"returned alias shape mismatch: {tuple(out.shape)} != {tuple(A.shape)}"
        )
    if tuple(out.stride()) != tuple(A.stride()):
        raise AssertionError(
            f"returned alias stride mismatch: {tuple(out.stride())} != {tuple(A.stride())}"
        )
    if out.storage_offset() != A.storage_offset():
        raise AssertionError(
            f"returned alias storage_offset mismatch: {out.storage_offset()} != {A.storage_offset()}"
        )
    if out.dtype != A.dtype or out.device != A.device:
        raise AssertionError("returned alias dtype/device mismatch")


def _check_inplace_values(A, ref_values, orig, tolerance, strict_signbits=True):
    """Check mutated input against reference values and exact IEEE negation.

    ``orig`` is the logical snapshot before the call.  NaN sign bits are
    excluded from the reference comparison (native bf16 NaN sign behaviour can
    differ); NaN positions must stay NaN.  With ``strict_signbits=True`` (all
    candidate checks) sign bits of every non-NaN element -- signed zeros and
    infinities included -- must be the exact flip of the input.  With
    ``strict_signbits=False`` (FlagGems baseline sanity only) signed-zero sign
    bits are not required to match, because FlagGems' ``-x`` kernel may return
    ``+0.0`` for both zeros; non-zero elements must still be exact negations.
    """
    import torch

    atol = float(tolerance.get("atol", 0.0))
    rtol = float(tolerance.get("rtol", 0.0))
    a = A.reshape(-1)
    r = ref_values.reshape(-1)
    o = orig.reshape(-1)
    torch.testing.assert_close(a, r, atol=atol, rtol=rtol, equal_nan=True)
    if not torch.equal(torch.isnan(a), torch.isnan(r)):
        raise AssertionError("NaN mask mismatch against the reference")
    if not torch.equal(torch.isinf(a), torch.isinf(r)):
        raise AssertionError("infinity mask mismatch against the reference")
    inf_ref = torch.isinf(r)
    if bool(inf_ref.any().item()):
        if not torch.equal(_signbit(a[inf_ref]), _signbit(r[inf_ref])):
            raise AssertionError("signed-infinity mismatch against the reference")
    if strict_signbits:
        zero_ref = r == 0
        if bool(zero_ref.any().item()):
            if not torch.equal(_signbit(a[zero_ref]), _signbit(r[zero_ref])):
                raise AssertionError("signed-zero mismatch against the reference")
    nonnan_orig = ~torch.isnan(o)
    if bool(nonnan_orig.any().item()):
        if not torch.equal(a[nonnan_orig], -o[nonnan_orig]):
            raise AssertionError("non-NaN values are not the exact negation of the input")
        if strict_signbits:
            if not torch.equal(_signbit(a[nonnan_orig]), ~_signbit(o[nonnan_orig])):
                raise AssertionError("sign bits of non-NaN elements did not flip")
        else:
            nonzero_orig = nonnan_orig & (o != 0)
            if bool(nonzero_orig.any().item()):
                if not torch.equal(_signbit(a[nonzero_orig]), ~_signbit(o[nonzero_orig])):
                    raise AssertionError("sign bits of non-zero elements did not flip")


# ---------------------------------------------------------------- correctness


def check_case(reference, case, suite, fn, label="candidate", strict_signbits=True):
    """Run one frozen-contract case with fresh inputs for reference and impl."""
    import torch

    tolerance = case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
    row = {
        "case_id": case.get("name"),
        "suite": suite,
        "label": label,
        "tolerance": tolerance,
    }
    try:
        ref_in = make_input(reference, case)
        cand_in = make_input(reference, case)
        orig = cand_in.clone()
        meta_before = _meta(cand_in)
        guards = storage_guards({"A": cand_in})
        ref_out = reference.run(ref_in)
        torch.cuda.synchronize()
        if not (ref_out is ref_in or torch._C._is_alias_of(ref_out, ref_in)):
            raise AssertionError("reference oracle did not return an alias of its input")
        out = fn(cand_in)
        torch.cuda.synchronize()
        _gap_unchanged(guards)
        _check_alias(out, cand_in)
        _check_meta_unchanged(cand_in, meta_before)
        _check_inplace_values(
            cand_in, ref_in, orig, tolerance, strict_signbits=strict_signbits
        )
        # ``negative_`` must not be a no-op on non-empty data.
        if cand_in.numel() > 0 and torch.equal(_bits_of(cand_in), _bits_of(orig)):
            raise AssertionError("input storage was not modified in place (no-op)")
        row["passed"] = True
        row["storage_guards"] = len(guards)
        row["returned_identity"] = bool(out is cand_in)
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


def run_fresh_stream(reference, candidate, cases, timing_cases):
    """Representative cases x 2 streams (current + non-default), fresh seeds."""
    import torch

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
                tolerance = fresh.get("tolerance") or {
                    "atol": 0.0,
                    "rtol": 0.0,
                    "equal_nan": True,
                }
                with torch.cuda.stream(stream):
                    ref_in = make_input(reference, fresh)
                    cand_in = make_input(reference, fresh)
                    orig = cand_in.clone()
                    meta_before = _meta(cand_in)
                    guards = storage_guards({"A": cand_in})
                    reference.run(ref_in)
                    out = candidate(cand_in)
                    # Snapshots are queued on the caller stream: if the
                    # candidate launched elsewhere, a global sync would hide it.
                    cand_snap = cand_in.clone()
                    ref_snap = ref_in.clone()
                stream.synchronize()
                _gap_unchanged(guards)
                _check_alias(out, cand_in)
                _check_meta_unchanged(cand_in, meta_before)
                _check_inplace_values(cand_snap, ref_snap, orig, tolerance)
                row["passed"] = True
                row["storage_guards"] = len(guards)
            except Exception as exc:  # noqa: BLE001
                row["passed"] = False
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    return rows


def _additional_makers(dtype):
    import torch

    return {
        "empty": lambda original: torch.empty(0, dtype=dtype, device=DEVICE),
        "scalar": lambda original: original[0, 0].clone(),
        "offset": lambda original: original.flatten()[1:67],
        "transpose": lambda original: original.t(),
        "slice2d": lambda original: original[1:8:2, 2:12:3],
        "permuted3d": lambda original: original.flatten()[:72].reshape(3, 4, 6).permute(2, 0, 1),
        "tail": lambda original: original.flatten()[:113],
    }


def run_additional(reference, candidate, cases):
    """27 additional checks: 3 dtypes x 9 kinds (layout, alignment, signed zero)."""
    import torch

    rows = []
    for dtype_name in DTYPE_NAMES:
        dtype = getattr(torch, dtype_name)
        tolerance = _tolerance_for(cases, dtype_name)
        makers = _additional_makers(dtype)
        for kind in ADDITIONAL_LAYOUT_KINDS:
            row = {
                "case_id": f"additional-torch.{dtype_name}-{kind}",
                "suite": "supplementary",
                "check": "independent_layout_semantics",
            }
            try:
                original = _make_base(dtype, (9, 13), 91731)
                variants = [makers[kind](original)]
                if kind == "permuted3d":
                    # Rank-9 non-contiguous view (permuted leading axes) to
                    # exercise rank>8 strided paths.  Use ascending/reversed
                    # strides with a gapped last axis so _merge_dims cannot
                    # collapse the view to rank <= 8.
                    rank9_base = _make_base(dtype, (2,) * 8 + (6,), 91732)
                    variants.append(
                        rank9_base[..., ::2].permute(8, 7, 6, 5, 4, 3, 2, 1, 0)
                    )
                for variant_index, x in enumerate(variants):
                    orig = x.clone()
                    meta_before = _meta(x)
                    guards = storage_guards({"A": x})
                    ref_x = x.clone()
                    reference.run(ref_x)
                    out = candidate(x)
                    torch.cuda.synchronize()
                    _gap_unchanged(guards)
                    _check_alias(out, x)
                    _check_meta_unchanged(x, meta_before)
                    _check_inplace_values(x, ref_x, orig, tolerance)
                row["passed"] = True
                row["subcases"] = len(variants)
                row["storage_guards"] = len(guards)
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
            cpu = torch.randn((1024,), generator=torch.Generator().manual_seed(110730)).to(
                dtype=dtype
            )
            base = torch.full((1024 + 32,), 37.0, dtype=dtype, device=DEVICE)
            for offset in ALIGNMENT_OFFSETS:
                base.fill_(37.0)
                x = base[offset : offset + 1024]
                x.copy_(cpu)
                orig = x.clone()
                meta_before = _meta(x)
                prefix_before = _bits_of(base[:offset]) if offset else None
                suffix_before = _bits_of(base[offset + 1024 :])
                ref_x = x.clone()
                reference.run(ref_x)
                out = candidate(x)
                torch.cuda.synchronize()
                if offset and not torch.equal(_bits_of(base[:offset]), prefix_before):
                    raise AssertionError(f"prefix gap modified at storage_offset {offset}")
                if not torch.equal(_bits_of(base[offset + 1024 :]), suffix_before):
                    raise AssertionError(f"suffix gap modified at storage_offset {offset}")
                _check_alias(out, x)
                _check_meta_unchanged(x, meta_before)
                if x.storage_offset() != offset:
                    raise AssertionError("storage_offset changed")
                _check_inplace_values(x, ref_x, orig, tolerance)
            row.update(passed=True, offset_sequence=list(ALIGNMENT_OFFSETS), elements=1024)
        except Exception as exc:  # noqa: BLE001
            row["passed"] = False
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

        row = {
            "case_id": f"additional-torch.{dtype_name}-signed-zero",
            "suite": "supplementary",
            "check": "signed_zero_and_extremes",
        }
        try:
            # Canonical values plus raw bit patterns: signed zeros, subnormals,
            # min-normal, max-finite, infinities and multiple NaN payloads.
            if dtype == torch.float16:
                bits = [
                    0x0000, 0x8000, 0x7E00, 0xFE00, 0x7C01, 0xFE01,
                    0x7C00, 0xFC00, 0x0001, 0x8001, 0x03FF, 0x83FF,
                    0x0400, 0x8400, 0x7BFF, 0xFBFF,
                ]
            elif dtype == torch.bfloat16:
                bits = [
                    0x0000, 0x8000, 0x7FC0, 0xFFC0, 0x7F81, 0xFF81,
                    0x7F80, 0xFF80, 0x0001, 0x8001, 0x007F, 0x807F,
                    0x0080, 0x8080, 0x7F7F, 0xFF7F,
                ]
            else:
                bits = [
                    0x00000000, 0x80000000, 0x7FC00000, 0xFFC00000,
                    0x7F800001, 0xFF800001, 0x7F800000, 0xFF800000,
                    0x00000001, 0x80000001, 0x007FFFFF, 0x807FFFFF,
                    0x00800000, 0x80800000, 0x7F7FFFFF, 0xFF7FFFFF,
                ]
            width_mask = 0xFFFFFFFF if dtype == torch.float32 else 0xFFFF
            sign_bit = 0x80000000 if dtype == torch.float32 else 0x8000
            if dtype == torch.float32:
                signed = [b - (1 << 32) if b >= (1 << 31) else b for b in bits]
                cpu = torch.tensor(signed, dtype=torch.int32).view(dtype)
            else:
                signed = [b - (1 << 16) if b >= (1 << 15) else b for b in bits]
                cpu = torch.tensor(signed, dtype=torch.int16).view(dtype)
            x = cpu.to(DEVICE)
            ref_x = cpu.to(DEVICE)
            orig = x.clone()
            reference.run(ref_x)
            out = candidate(x)
            torch.cuda.synchronize()
            _check_alias(out, x)
            a = x.reshape(-1)
            r = ref_x.reshape(-1)
            o = orig.reshape(-1)
            # NaN sign is not compared with the native target reference.
            torch.testing.assert_close(a, r, atol=0.0, rtol=0.0, equal_nan=True)
            if not torch.equal(torch.isnan(a), torch.isnan(r)):
                raise AssertionError("NaN mask mismatch in signed-zero check")
            if not torch.equal(torch.isinf(a), torch.isinf(r)):
                raise AssertionError("infinity mask mismatch in signed-zero check")
            got_bits = [int(v) & width_mask for v in _bits_of(a).tolist()]
            for index, value_bits in enumerate(bits):
                nan_in = (
                    (value_bits & 0x7F800000) == 0x7F800000
                    and (value_bits & 0x007FFFFF) != 0
                    if dtype == torch.float32
                    else (
                        (value_bits & 0x7C00) == 0x7C00
                        and (value_bits & 0x03FF) != 0
                        if dtype == torch.float16
                        else (value_bits & 0x7F80) == 0x7F80
                        and (value_bits & 0x007F) != 0
                    )
                )
                if nan_in:
                    if not bool(torch.isnan(a[index]).item()):
                        raise AssertionError(
                            f"NaN bit pattern {hex(value_bits)} did not stay NaN"
                        )
                else:
                    expected_bits = (value_bits ^ sign_bit) & width_mask
                    if got_bits[index] != expected_bits:
                        raise AssertionError(
                            f"bit pattern mismatch for {hex(value_bits)}: "
                            f"got {hex(got_bits[index])}, expected {hex(expected_bits)}"
                        )
            zero_mask = r == 0
            candidate_zero_signbits = _signbit(a[zero_mask]).tolist()
            target_zero_signbits = _signbit(r[zero_mask]).tolist()
            cpu_zero_signbits = _signbit((-cpu)[zero_mask.cpu()]).tolist()
            if candidate_zero_signbits != [True, False]:
                raise AssertionError(
                    f"negation of [+0, -0] must be [-0, +0], got signbits {candidate_zero_signbits}"
                )
            if candidate_zero_signbits != target_zero_signbits or target_zero_signbits != cpu_zero_signbits:
                raise AssertionError(
                    "signed-zero signbits disagree with the target/CPU IEEE reference"
                )
            inf_mask = torch.isinf(r)
            candidate_inf_signbits = _signbit(a[inf_mask]).tolist()
            if candidate_inf_signbits != [True, False]:
                raise AssertionError(
                    f"negation of [+inf, -inf] must be [-inf, +inf], got signbits {candidate_inf_signbits}"
                )
            if not torch.equal(torch.isnan(a), torch.isnan(o)):
                raise AssertionError("NaN mask changed after negative_")
            row.update(
                passed=True,
                target_reference="target PyTorch oracle (A.neg_())",
                candidate_zero_signbits=candidate_zero_signbits,
                target_zero_signbits=target_zero_signbits,
                cpu_ieee_zero_signbits=cpu_zero_signbits,
                candidate_nan_signbit=bool(_signbit(a[2:3]).item()),
                nan_signbit_excluded_from_reference_match=True,
                bit_patterns=len(bits),
                subnormals_and_max_finite_checked=True,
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


# ------------------------------------------------------------ contract checks


def run_baseline_sanity(reference, baselines, cases):
    """Every pool baseline must pass the 18 official correctness cases."""
    rows = {}
    strict_by_name = {
        "native_tensor": True,
        "native_torch": True,
        "flag_gems": False,
    }
    for name, _label, fn in baselines:
        rows[name] = [
            check_case(
                reference,
                case,
                "baseline_sanity",
                fn,
                label=name,
                strict_signbits=strict_by_name.get(name, False),
            )
            for case in cases
        ]
    return rows


def _check_contract_rows(reference, candidate, baselines, baseline_rows, cases):
    import torch

    rows = []

    def add(name, ok, error=None, **extra):
        row = {"case": name, "passed": bool(ok), "error": error}
        row.update(extra)
        rows.append(row)

    # 1. in-place alias, metadata preservation, input mutation
    try:
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            layouts = {
                "contiguous": _make_base(dtype, (7, 9), 7102),
                "transpose": _make_base(dtype, (6, 8), 7103).t(),
            }
            base = torch.full((6, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            base[..., 0] = _make_base(dtype, (6, 7), 7101)
            layouts["strided"] = base[..., 0]
            for layout, x in layouts.items():
                orig = x.clone()
                meta_before = _meta(x)
                guards = storage_guards({"A": x})
                out = candidate(x)
                torch.cuda.synchronize()
                _gap_unchanged(guards)
                _check_alias(out, x)
                _check_meta_unchanged(x, meta_before)
                _check_inplace_values(x, -orig, orig, _exact_tolerance())
                if not torch.equal(_signbit(x), ~_signbit(orig)):
                    raise AssertionError(f"sign bits did not flip for {layout}")
                if torch.equal(_bits_of(x), _bits_of(orig)):
                    raise AssertionError(f"input storage was not modified in place for {layout}")
        add(
            "inplace_alias_and_input_mutation",
            True,
            dtypes=3,
            layouts=3,
            note="returns an alias of A; metadata and gaps unchanged",
        )
    except Exception as exc:  # noqa: BLE001
        add("inplace_alias_and_input_mutation", False, f"{type(exc).__name__}: {exc}")

    # 2. repeated calls / no stale caching
    try:
        x = _make_base(torch.float32, (17, 33), 7200)
        orig = x.clone()
        ptr = x.data_ptr()
        out1 = candidate(x)
        torch.cuda.synchronize()
        _check_alias(out1, x)
        if x.data_ptr() != ptr:
            raise AssertionError("input data pointer changed across calls")
        torch.testing.assert_close(x, -orig, atol=0.0, rtol=0.0, equal_nan=True)
        out2 = candidate(x)
        torch.cuda.synchronize()
        _check_alias(out2, x)
        torch.testing.assert_close(x, orig, atol=0.0, rtol=0.0, equal_nan=True)
        # Interleaved calls on distinct tensors must not reuse stale values.
        a = _make_base(torch.float32, (17, 33), 7201)
        b = _make_base(torch.float32, (17, 33), 7202)
        a0, b0 = a.clone(), b.clone()
        out_a = candidate(a)
        out_b = candidate(b)
        torch.cuda.synchronize()
        _check_alias(out_a, a)
        _check_alias(out_b, b)
        torch.testing.assert_close(a, -a0, atol=0.0, rtol=0.0, equal_nan=True)
        torch.testing.assert_close(b, -b0, atol=0.0, rtol=0.0, equal_nan=True)
        if a.data_ptr() == b.data_ptr():
            raise AssertionError("test tensors unexpectedly share a pointer")
        out_a2 = candidate(a)
        torch.cuda.synchronize()
        _check_alias(out_a2, a)
        torch.testing.assert_close(a, a0, atol=0.0, rtol=0.0, equal_nan=True)
        torch.testing.assert_close(b, -b0, atol=0.0, rtol=0.0, equal_nan=True)
        # Repeated calls on a strided view restore it and keep gaps intact.
        base = torch.full((8, 9, 2), 37.0, dtype=torch.float32, device=DEVICE)
        base[..., 0] = _make_base(torch.float32, (8, 9), 7203)
        view = base[..., 0]
        view0 = view.clone()
        guards = storage_guards({"A": view})
        out_v1 = candidate(view)
        out_v2 = candidate(view)
        torch.cuda.synchronize()
        _gap_unchanged(guards)
        _check_alias(out_v1, view)
        _check_alias(out_v2, view)
        torch.testing.assert_close(view, view0, atol=0.0, rtol=0.0, equal_nan=True)
        # Same shape/dtype after fresh allocations and dtype switches: a pointer
        # cache keyed only by address must not mis-mutate the new tensor.
        for dtype, seed in (
            (torch.float32, 7210),
            (torch.float16, 7211),
            (torch.bfloat16, 7212),
        ):
            p1 = _make_base(dtype, (64,), seed)
            p1_0 = p1.clone()
            out_p1 = candidate(p1)
            torch.cuda.synchronize()
            _check_alias(out_p1, p1)
            torch.testing.assert_close(p1, -p1_0, atol=0.0, rtol=0.0, equal_nan=True)
            del p1, out_p1
            p2 = _make_base(dtype, (64,), seed + 100)
            p2_0 = p2.clone()
            out_p2 = candidate(p2)
            torch.cuda.synchronize()
            _check_alias(out_p2, p2)
            torch.testing.assert_close(p2, -p2_0, atol=0.0, rtol=0.0, equal_nan=True)
        # Refill after a call: a candidate caching values/results would return
        # stale data.  Negating twice restores, but refilling must not.
        x = _make_base(torch.float32, (256,), 7213)
        candidate(x)
        torch.cuda.synchronize()
        x.fill_(3.25)
        out = candidate(x)
        torch.cuda.synchronize()
        _check_alias(out, x)
        torch.testing.assert_close(
            x, torch.full_like(x, -3.25), atol=0.0, rtol=0.0, equal_nan=True
        )
        # Force allocator address reuse where possible and swap dtype at the
        # same address; a plan cache keyed only by address must not mis-mutate.
        reuse_observed = False
        reuse_attempts = 0
        for attempt in range(64):
            reuse_attempts = attempt + 1
            first = _make_base(torch.float32, (128,), 7220 + attempt)
            first_ptr = first.data_ptr()
            first_0 = first.clone()
            out_first = candidate(first)
            torch.cuda.synchronize()
            _check_alias(out_first, first)
            torch.testing.assert_close(
                first, -first_0, atol=0.0, rtol=0.0, equal_nan=True
            )
            del first, out_first
            second = _make_base(torch.float32, (128,), 7300 + attempt)
            if second.data_ptr() == first_ptr:
                reuse_observed = True
                second_0 = second.clone()
                out_second = candidate(second)
                torch.cuda.synchronize()
                _check_alias(out_second, second)
                torch.testing.assert_close(
                    second, -second_0, atol=0.0, rtol=0.0, equal_nan=True
                )
                break
            del second
        cross_dtype_reuse = False
        for attempt in range(64):
            fp32 = _make_base(torch.float32, (128,), 7400 + attempt)
            fp32_ptr = fp32.data_ptr()
            del fp32
            fp16 = _make_base(torch.float16, (256,), 7500 + attempt)
            if fp16.data_ptr() == fp32_ptr:
                cross_dtype_reuse = True
                fp16_0 = fp16.clone()
                out_fp16 = candidate(fp16)
                torch.cuda.synchronize()
                _check_alias(out_fp16, fp16)
                torch.testing.assert_close(
                    fp16, -fp16_0, atol=0.0, rtol=0.0, equal_nan=True
                )
                break
            del fp16
        add(
            "repeated_calls_no_cache",
            True,
            calls_per_tensor=2,
            distinct_tensors=3,
            dtype_switch=True,
            refill_checked=True,
            pointer_reuse_observed=reuse_observed,
            pointer_reuse_attempts=reuse_attempts,
            cross_dtype_pointer_reuse_observed=cross_dtype_reuse,
        )
    except Exception as exc:  # noqa: BLE001
        add("repeated_calls_no_cache", False, f"{type(exc).__name__}: {exc}")

    # 3. strided views: gaps stay bit-identical, only logical elements are written
    try:
        subcases = 0
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            # (a) interleaved last-dim gap: base[..., 0]
            base = torch.full((5, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            base[..., 0] = _make_base(dtype, (5, 7), 7300)
            view = base[..., 0]
            orig = view.clone()
            guards = storage_guards({"A": view})
            out = candidate(view)
            torch.cuda.synchronize()
            if not guards:
                raise AssertionError("expected storage guards for base[..., 0]")
            _gap_unchanged(guards)
            _check_alias(out, view)
            _check_inplace_values(view, -orig, orig, _exact_tolerance())
            subcases += 1
            # (b) strided 1-D view: base[1::2]
            base1 = torch.full((257,), 37.0, dtype=dtype, device=DEVICE)
            view1 = base1[1::2]
            view1.copy_(_make_base(dtype, (128,), 7301))
            orig1 = view1.clone()
            guards1 = storage_guards({"A": view1})
            out = candidate(view1)
            torch.cuda.synchronize()
            if not guards1:
                raise AssertionError("expected storage guards for base[1::2]")
            _gap_unchanged(guards1)
            _check_alias(out, view1)
            _check_inplace_values(view1, -orig1, orig1, _exact_tolerance())
            subcases += 1
            # (c) 2-D gappy slice with storage_offset
            base2 = torch.full((10, 11), 37.0, dtype=dtype, device=DEVICE)
            base2[1:8:2, 2:10:2] = _make_base(dtype, (4, 4), 7302)
            view2 = base2[1:8:2, 2:10:2]
            orig2 = view2.clone()
            guards2 = storage_guards({"A": view2})
            out = candidate(view2)
            torch.cuda.synchronize()
            if not guards2:
                raise AssertionError("expected storage guards for slice2d")
            _gap_unchanged(guards2)
            _check_alias(out, view2)
            _check_inplace_values(view2, -orig2, orig2, _exact_tolerance())
            subcases += 1
            # (d) dense transpose: no gap, every logical element must be covered
            transposed = _make_base(dtype, (6, 8), 7303).t()
            orig_t = transposed.clone()
            guards_t = storage_guards({"A": transposed})
            out = candidate(transposed)
            torch.cuda.synchronize()
            _gap_unchanged(guards_t)
            _check_alias(out, transposed)
            _check_inplace_values(transposed, -orig_t, orig_t, _exact_tolerance())
            subcases += 1
            # (e) unaligned storage_offset + stride 2: only logical positions change
            base3 = torch.full((600,), 37.0, dtype=dtype, device=DEVICE)
            view3 = base3[3 : 3 + 2 * 256 : 2]
            view3.copy_(_make_base(dtype, (256,), 7304))
            orig3 = view3.clone()
            guards3 = storage_guards({"A": view3})
            out = candidate(view3)
            torch.cuda.synchronize()
            if not guards3:
                raise AssertionError("expected storage guards for offset+stride view")
            _gap_unchanged(guards3)
            _check_alias(out, view3)
            _check_inplace_values(view3, -orig3, orig3, _exact_tolerance())
            subcases += 1
        add("strided_gap_protection", True, dtypes=3, layouts=5, subcases=subcases)
    except Exception as exc:  # noqa: BLE001
        add("strided_gap_protection", False, f"{type(exc).__name__}: {exc}")

    # 4. special values (+-0, +-inf, NaN, +-1) and exact sign bits
    try:
        values = [0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0]
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            cpu = torch.tensor(values, dtype=dtype)
            x = cpu.to(DEVICE)
            ref_x = cpu.to(DEVICE)
            reference.run(ref_x)
            out = candidate(x)
            torch.cuda.synchronize()
            _check_alias(out, x)
            a = x.reshape(-1)
            r = ref_x.reshape(-1)
            torch.testing.assert_close(a, r, atol=0.0, rtol=0.0, equal_nan=True)
            if not torch.equal(torch.isnan(a), torch.isnan(r)):
                raise AssertionError("NaN mask mismatch in special values")
            if not torch.equal(torch.isinf(a), torch.isinf(r)):
                raise AssertionError("infinity mask mismatch in special values")
            zero_mask = r == 0
            if _signbit(a[zero_mask]).tolist() != [True, False]:
                raise AssertionError("negation of [+0, -0] must have signbits [True, False]")
            if not torch.equal(_signbit(a[zero_mask]), _signbit(r[zero_mask])):
                raise AssertionError("signed-zero signbits differ from the target reference")
            inf_mask = torch.isinf(r)
            if _signbit(a[inf_mask]).tolist() != [True, False]:
                raise AssertionError("negation of [+inf, -inf] must have signbits [True, False]")
            if not torch.equal(_signbit(a[inf_mask]), _signbit(r[inf_mask])):
                raise AssertionError("signed-infinity signbits differ from the target reference")
            if a[5].item() != 1.0 or a[6].item() != -1.0:
                raise AssertionError("negation of [-1, 1] is not [1, -1]")
            if not bool(torch.isnan(a[2]).item()):
                raise AssertionError("NaN input no longer NaN")
            # Same special values through a strided view with sentinel gap.
            base = torch.full((7, 2), 37.0, dtype=dtype, device=DEVICE)
            view = base[..., 0]
            view.copy_(cpu.to(DEVICE))
            orig = view.clone()
            guards = storage_guards({"A": view})
            ref_v = view.clone()
            reference.run(ref_v)
            out = candidate(view)
            torch.cuda.synchronize()
            _gap_unchanged(guards)
            _check_alias(out, view)
            _check_inplace_values(view, ref_v, orig, _exact_tolerance())
        add(
            "special_values_and_signbits",
            True,
            dtypes=3,
            note="NaN sign bit excluded from native-reference match; NaN positions, signed zeros and signed infinities checked",
        )
    except Exception as exc:  # noqa: BLE001
        add("special_values_and_signbits", False, f"{type(exc).__name__}: {exc}")

    # 5. empty tensors and 0-d scalars / scalar views
    try:
        empty_shapes = ((0,), (0, 5), (2, 0, 3), (0, 0))
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for shape in empty_shapes:
                x = torch.empty(shape, dtype=dtype, device=DEVICE)
                meta_before = _meta(x)
                out = candidate(x)
                torch.cuda.synchronize()
                _check_alias(out, x)
                _check_meta_unchanged(x, meta_before)
                if x.numel() != 0:
                    raise AssertionError("empty tensor changed numel")
            # 0-d contiguous scalar
            scalar = _make_base(dtype, (), 7300)
            orig = scalar.clone()
            meta_before = _meta(scalar)
            out = candidate(scalar)
            torch.cuda.synchronize()
            _check_alias(out, scalar)
            _check_meta_unchanged(scalar, meta_before)
            _check_inplace_values(scalar, -orig, orig, _exact_tolerance())
            # 0-d scalar view inside a larger storage: only the selected element changes
            base = torch.full((8,), 37.0, dtype=dtype, device=DEVICE)
            base[3] = -2.5
            prefix_before = _bits_of(base[:3])
            suffix_before = _bits_of(base[4:])
            view = base[3]
            meta_before = _meta(view)
            out = candidate(view)
            torch.cuda.synchronize()
            _check_alias(out, view)
            _check_meta_unchanged(view, meta_before)
            if not torch.equal(_bits_of(base[:3]), prefix_before):
                raise AssertionError("0-d view write escaped into preceding storage")
            if not torch.equal(_bits_of(base[4:]), suffix_before):
                raise AssertionError("0-d view write escaped into following storage")
            if view.reshape(-1)[0].item() != 2.5:
                raise AssertionError(f"0-d view negation wrong: {view.item()}")
        add(
            "empty_and_scalar",
            True,
            dtypes=3,
            empty_shapes=list(empty_shapes),
            scalar_views=True,
        )
    except Exception as exc:  # noqa: BLE001
        add("empty_and_scalar", False, f"{type(exc).__name__}: {exc}")

    # 6. storage offsets / non-16-byte-aligned offsets across dtypes
    try:
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for offset in ALIGNMENT_OFFSETS:
                base = torch.full((1024 + 40,), 37.0, dtype=dtype, device=DEVICE)
                x = base[offset : offset + 1024]
                x.copy_(_make_base(dtype, (1024,), 7400 + offset))
                orig = x.clone()
                meta_before = _meta(x)
                prefix_before = _bits_of(base[:offset]) if offset else None
                suffix_before = _bits_of(base[offset + 1024 :])
                out = candidate(x)
                torch.cuda.synchronize()
                _check_alias(out, x)
                _check_meta_unchanged(x, meta_before)
                if offset and not torch.equal(_bits_of(base[:offset]), prefix_before):
                    raise AssertionError(f"prefix gap modified at storage_offset {offset}")
                if not torch.equal(_bits_of(base[offset + 1024 :]), suffix_before):
                    raise AssertionError(f"suffix gap modified at storage_offset {offset}")
                _check_inplace_values(x, -orig, orig, _exact_tolerance())
            # 2-D storage_offset + non-contiguous slice with gaps
            base2 = torch.full((8, 33), 37.0, dtype=dtype, device=DEVICE)
            view = base2[1:7, 0:31]
            view.copy_(_make_base(dtype, (6, 31), 7410))
            orig = view.clone()
            meta_before = _meta(view)
            guards = storage_guards({"A": view})
            out = candidate(view)
            torch.cuda.synchronize()
            _gap_unchanged(guards)
            _check_alias(out, view)
            _check_meta_unchanged(view, meta_before)
            _check_inplace_values(view, -orig, orig, _exact_tolerance())
            # unaligned storage_offset + stride 2
            base3 = torch.full((2112,), 37.0, dtype=dtype, device=DEVICE)
            view3 = base3[3 : 3 + 2 * 1024 : 2]
            view3.copy_(_make_base(dtype, (1024,), 7420))
            orig = view3.clone()
            meta_before = _meta(view3)
            guards = storage_guards({"A": view3})
            out = candidate(view3)
            torch.cuda.synchronize()
            _gap_unchanged(guards)
            _check_alias(out, view3)
            _check_meta_unchanged(view3, meta_before)
            _check_inplace_values(view3, -orig, orig, _exact_tolerance())
        add(
            "storage_offset_and_alignment",
            True,
            dtypes=3,
            offsets=list(ALIGNMENT_OFFSETS),
            offset_2d=True,
            unaligned_strided=True,
        )
    except Exception as exc:  # noqa: BLE001
        add("storage_offset_and_alignment", False, f"{type(exc).__name__}: {exc}")

    # 7. non-default streams are honoured (alternating + ordering trap + fresh)
    try:
        streams = [
            torch.cuda.Stream(device=DEVICE_INDEX),
            torch.cuda.Stream(device=DEVICE_INDEX),
        ]
        stream_ids = [int(stream.cuda_stream) for stream in streams]
        stream_checks = 0
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for index, stream in enumerate(streams * 2):
                with torch.cuda.stream(stream):
                    x = _make_base(dtype, (8, 17), 7500 + index)
                    ref_x = _make_base(dtype, (8, 17), 7500 + index)
                    orig = x.clone()
                    meta_before = _meta(x)
                    reference.run(ref_x)
                    out = candidate(x)
                    cand_snap = x.clone()
                    ref_snap = ref_x.clone()
                stream.synchronize()
                _check_alias(out, x)
                _check_meta_unchanged(x, meta_before)
                _check_inplace_values(cand_snap, ref_snap, orig, _exact_tolerance())
                stream_checks += 1
            # Ordering trap on a non-default stream: fill_ then candidate then
            # clone are all queued on that stream; a stale/default-stream launch
            # would race with the fill and clone.
            stream = streams[0]
            x = torch.empty((256,), dtype=dtype, device=DEVICE)
            with torch.cuda.stream(stream):
                x.fill_(1.5)
                orig = x.clone()
                out = candidate(x)
                snap = x.clone()
            stream.synchronize()
            _check_alias(out, x)
            _check_inplace_values(snap, -orig, orig, _exact_tolerance())
            stream_checks += 1
            # A brand-new stream for each call.
            fresh_stream = torch.cuda.Stream(device=DEVICE_INDEX)
            with torch.cuda.stream(fresh_stream):
                xf = _make_base(dtype, (32,), 7600)
                of = xf.clone()
                out = candidate(xf)
                snap = xf.clone()
            fresh_stream.synchronize()
            _check_alias(out, xf)
            _check_inplace_values(snap, -of, of, _exact_tolerance())
            stream_checks += 1
        # Back on the default stream after non-default work.
        xd = _make_base(torch.float32, (64,), 7700)
        od = xd.clone()
        out = candidate(xd)
        torch.cuda.synchronize()
        _check_alias(out, xd)
        _check_inplace_values(xd, -od, od, _exact_tolerance())
        stream_checks += 1
        add(
            "non_default_stream",
            True,
            dtypes=3,
            stream_ids=stream_ids,
            stream_checks=stream_checks,
            fresh_stream_per_call=True,
        )
    except Exception as exc:  # noqa: BLE001
        add("non_default_stream", False, f"{type(exc).__name__}: {exc}")

    # 8. every pool baseline passes the official 18 cases with the same checks
    try:
        for name, _label, _fn in baselines:
            rows_b = baseline_rows.get(name, [])
            passed = sum(1 for row in rows_b if row["passed"])
            if passed != len(cases):
                errors = [row for row in rows_b if not row["passed"]]
                raise AssertionError(
                    f"official cases: {name} {passed}/{len(cases)}; first error: {errors[:2]}"
                )
        add(
            "baseline_sanity",
            True,
            passed_by_baseline={
                name: sum(1 for row in baseline_rows.get(name, []) if row["passed"])
                for name, _label, _fn in baselines
            },
            total=len(cases),
        )
    except Exception as exc:  # noqa: BLE001
        add("baseline_sanity", False, f"{type(exc).__name__}: {exc}")

    return rows


# -------------------------------------------------------------------- timing


def _timing_iters(numel):
    """Per-sample batched call count chosen by element count (fixed per case)."""
    if numel <= 1024:
        return 1000
    if numel <= 65536:
        return 500
    if numel <= 1048576:
        return 100
    return 30


def interleaved_timing(
    candidate_run, baselines, controls, reference_module, inputs, case
):
    """Interleaved full-call timing in one process, stream and clock state.

    Every implementation (candidate, pool baselines, controls) gets its own
    copy of the case inputs and the same full-call timing scope.  Each is
    verified once, warmed up for the same wall time, then measured in
    ``TIMING_ROUNDS`` rounds of batched CUDA-event samples with the starting
    order rotated per round so no implementation is systematically favoured by
    order or clock drift.  Per-implementation latency is the median of the
    nine round samples.  ``baseline_ms`` is the per-case minimum over the pool
    baselines; controls never enter it.
    """
    import torch

    tol = case["tolerance"]
    expected_inputs = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()}
    expected = reference_module.run(**expected_inputs)

    cand_inputs = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()}
    base_inputs = []
    for name, label, fn in baselines:
        base_inputs.append(
            (
                name,
                label,
                fn,
                {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()},
                name != "flag_gems",
            )
        )
    control_inputs = []
    for name, label, fn in controls:
        control_inputs.append(
            (
                name,
                label,
                fn,
                {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()},
                True,
            )
        )

    out = candidate_run(**cand_inputs)
    _check_alias(out, cand_inputs["A"])
    _check_inplace_values(
        cand_inputs["A"],
        expected,
        inputs["A"],
        {"atol": 0.0, "rtol": 0.0, "equal_nan": True},
        strict_signbits=True,
    )
    for name, _label, fn, args, strict in base_inputs:
        out = fn(**args)
        _check_alias(out, args["A"])
        _check_inplace_values(
            args["A"],
            expected,
            inputs["A"],
            tol,
            strict_signbits=strict,
        )
    for name, _label, fn, args, strict in control_inputs:
        out = fn(**args)
        _check_alias(out, args["A"])
        _check_inplace_values(
            args["A"],
            expected,
            inputs["A"],
            tol,
            strict_signbits=strict,
        )
    torch.cuda.synchronize(DEVICE)

    impls = [("candidate", candidate_run, cand_inputs)]
    for name, _label, fn, args, _strict in base_inputs:
        impls.append((name, fn, args))
    for name, _label, fn, args, _strict in control_inputs:
        impls.append((name, fn, args))

    # Equal warmup wall time per implementation before any measurement.
    warmup_s = WARMUP_MS / 1000.0
    for _name, fn, args in impls:
        deadline = time.perf_counter() + warmup_s
        while time.perf_counter() < deadline:
            fn(**args)
    torch.cuda.synchronize(DEVICE)

    iters = _timing_iters(inputs["A"].numel())
    stream = torch.cuda.current_stream(DEVICE_INDEX)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = {name: [] for name, _fn, _args in impls}
    for round_index in range(TIMING_ROUNDS):
        shift = round_index % len(impls)
        order = impls[shift:] + impls[:shift]
        for name, fn, args in order:
            start.record(stream)
            for _ in range(iters):
                fn(**args)
            end.record(stream)
            end.synchronize()
            samples[name].append(start.elapsed_time(end) / iters)

    trials = {name: sorted(values) for name, values in samples.items()}
    medians = {
        name: values[len(values) // 2] for name, values in trials.items()
    }
    pool_names = [entry[0] for entry in base_inputs]
    control_names = [entry[0] for entry in control_inputs]
    base_ms = {name: medians[name] for name in pool_names}
    baseline_ms = min(base_ms.values())
    baseline_name = min(base_ms, key=base_ms.get)
    control_ms = {entry[0]: medians[entry[0]] for entry in control_inputs}
    return dict(
        cand_ms=medians["candidate"],
        baseline_ms=baseline_ms,
        baseline_name=baseline_name,
        baseline_ms_by_name=base_ms,
        control_ms_by_name=control_ms,
        cand_trials_ms=trials["candidate"],
        baseline_trials_ms={name: trials[name] for name in pool_names},
        control_trials_ms={name: trials[name] for name in control_names},
        iters=iters,
        rounds=TIMING_ROUNDS,
        warmup_ms=WARMUP_MS,
    )


def _contract_identity():
    names = (
        "definition.json",
        "reference.py",
        "correctness.jsonl",
        "timing.jsonl",
        "baseline.py",
        "flag_gems_baseline.py",
        "eval.py",
        "task.json",
        "starter.py",
        "baseline-notes.md",
        "PROVENANCE.md",
        "provenance/upstream_compat.py",
        "provenance/generated_neg_rank1_bptr_t512.patched.py",
        "provenance/generated_neg_rank2_bptr_t512.patched.py",
        "provenance/generated_neg_rank3_bptr_t512.patched.py",
    )
    return {name: sha256_file(HERE / name) for name in names if (HERE / name).exists()}


def preflight(source_path, output_dir):
    import torch

    torch.set_num_threads(1)
    torch.cuda.set_device(DEVICE_INDEX)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_run = load_candidate(source_path)
    baseline_module = load_baseline()
    reference_module = load_reference()
    cases = read_jsonl(HERE / "correctness.jsonl")
    timing_cases = read_jsonl(HERE / "timing.jsonl")

    baselines = list(baseline_module.BASELINES)
    controls = list(getattr(baseline_module, "CONTROLS", ()))
    official = [
        check_case(reference_module, case, "official", candidate_run) for case in cases
    ]
    supplementary = run_supplementary(
        reference_module, candidate_run, cases, timing_cases, official
    )
    baseline_rows = run_baseline_sanity(reference_module, baselines, cases)
    contract = _check_contract_rows(
        reference_module, candidate_run, baselines, baseline_rows, cases
    )

    passed = (
        sum(1 for row in official if row["passed"])
        + sum(1 for row in supplementary if row["passed"])
        + sum(1 for row in contract if row["passed"])
    )
    total = len(official) + len(supplementary) + len(contract)
    result = dict(
        schema="negative__rtx5090.eval.preflight/v1",
        operator=OP_NAME,
        gpu=torch.cuda.get_device_name(DEVICE_INDEX),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        status="PASSED" if passed == total else "FAILED",
        passed=passed,
        total=total,
        source_sha256=sha256_file(source_path),
        contract_identity=_contract_identity(),
        official={
            "passed": sum(1 for row in official if row["passed"]),
            "total": len(official),
        },
        supplementary={
            "passed": sum(1 for row in supplementary if row["passed"]),
            "total": len(supplementary),
            "official_mirror": sum(
                1 for row in supplementary if row.get("check") == "official_mirror"
            ),
            "fresh_stream": sum(
                1 for row in supplementary if row.get("check") == "fresh_input_and_stream"
            ),
            "additional": sum(
                1
                for row in supplementary
                if row.get("check") not in ("official_mirror", "fresh_input_and_stream")
            ),
        },
        contract_checks={
            "passed": sum(1 for row in contract if row["passed"]),
            "total": len(contract),
        },
        baseline_sanity={
            "passed": sum(
                1 for rows in baseline_rows.values() for row in rows if row["passed"]
            ),
            "total": sum(len(rows) for rows in baseline_rows.values()),
            "by_baseline": {
                name: {
                    "passed": sum(1 for row in rows if row["passed"]),
                    "total": len(rows),
                }
                for name, rows in baseline_rows.items()
            },
        },
        official_cases=official,
        supplementary_cases=supplementary,
        contract_rows=contract,
        baseline_rows=baseline_rows,
    )
    (output_dir / "preflight.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    return result


def evaluate(source_path, output_dir):
    import torch

    torch.set_num_threads(1)
    torch.cuda.set_device(DEVICE_INDEX)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_run = load_candidate(source_path)
    baseline_module = load_baseline()
    reference_module = load_reference()
    cases = read_jsonl(HERE / "correctness.jsonl")
    timing_cases = read_jsonl(HERE / "timing.jsonl")

    baselines = list(baseline_module.BASELINES)
    controls = list(getattr(baseline_module, "CONTROLS", ()))
    official = [
        check_case(reference_module, case, "official", candidate_run) for case in cases
    ]
    supplementary = run_supplementary(
        reference_module, candidate_run, cases, timing_cases, official
    )
    baseline_rows = run_baseline_sanity(reference_module, baselines, cases)
    contract = _check_contract_rows(
        reference_module, candidate_run, baselines, baseline_rows, cases
    )
    correctness_ok = all(row["passed"] for row in official + supplementary + contract)

    timing_rows = []
    speedups = []
    if correctness_ok:
        for case in timing_cases:
            row = dict(
                uuid=case["name"],
                phase="timing",
                case=case["name"],
                status="FAILED",
                speedup=None,
                latency_ms=None,
                baseline_latency_ms=None,
                baseline_name=None,
                baseline_latencies_ms={},
                control_latencies_ms={},
                log="",
            )
            try:
                torch.cuda.empty_cache()
                inputs = reference_module.gen_inputs(copy.deepcopy(case), DEVICE)
                observed = interleaved_timing(
                    candidate_run,
                    baselines,
                    controls,
                    reference_module,
                    inputs,
                    case,
                )
                cand_ms = observed["cand_ms"]
                baseline_ms = observed["baseline_ms"]
                row.update(
                    status="PASSED",
                    speedup=baseline_ms / cand_ms,
                    latency_ms=cand_ms,
                    baseline_latency_ms=baseline_ms,
                    baseline_name=observed["baseline_name"],
                    baseline_latencies_ms=observed["baseline_ms_by_name"],
                    control_latencies_ms=observed["control_ms_by_name"],
                    candidate_trials_ms=observed["cand_trials_ms"],
                    baseline_trials_ms=observed["baseline_trials_ms"],
                    control_trials_ms=observed["control_trials_ms"],
                    iters=observed["iters"],
                    rounds=observed["rounds"],
                )
                speedups.append(row["speedup"])
            except Exception as exc:  # noqa: BLE001
                row["log"] = f"{type(exc).__name__}: {exc}"
            timing_rows.append(row)
    else:
        for case in timing_cases:
            timing_rows.append(
                dict(
                    uuid=case["name"],
                    phase="timing",
                    case=case["name"],
                    status="SKIPPED",
                    speedup=None,
                    latency_ms=None,
                    baseline_latency_ms=None,
                    baseline_name=None,
                    baseline_latencies_ms={},
                    log="skipped: correctness/contract failed",
                )
            )

    timing_ok = (
        len(timing_rows) == len(timing_cases)
        and all(row["status"] == "PASSED" for row in timing_rows)
    )
    geo = 0.0
    min_speedup = 0.0
    if speedups:
        geo = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
        min_speedup = min(speedups)
    full_passed = bool(correctness_ok and timing_ok and speedups)
    score = geo if full_passed else 0.0
    worst = (
        min(timing_rows, key=lambda row: row.get("speedup") or 0.0)
        if timing_rows
        else None
    )
    result = dict(
        schema="negative__rtx5090.eval/v1",
        operator=OP_NAME,
        gpu=torch.cuda.get_device_name(DEVICE_INDEX),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        reference=(
            "CUDA/PyTorch in-place Tensor.neg_() "
            "(reference.py == delivered references/pytorch oracle semantics)"
        ),
        baseline=baseline_module.BASELINE_LABEL,
        baseline_reference_kind=baseline_module.BASELINE_KIND,
        baseline_candidates=[
            {"name": name, "label": label, "timed": True}
            for name, label, _fn in baselines
        ]
        + [baseline_module.CUDNN_UNAVAILABLE],
        controls=[
            {"name": name, "label": label, "timed": True, "in_baseline_pool": False}
            for name, label, _fn in controls
        ],
        source_sha256=sha256_file(source_path),
        contract_identity=_contract_identity(),
        status="PASSED" if full_passed else "FAILED",
        score=score,
        geo_mean=geo,
        min_speedup=min_speedup,
        worst_workload_uuid=worst["uuid"] if worst else None,
        correctness_passed=sum(
            1 for row in official + supplementary + contract if row["passed"]
        ),
        correctness_total=len(official) + len(supplementary) + len(contract),
        official_passed=sum(1 for row in official if row["passed"]),
        official_total=len(official),
        supplementary_passed=sum(1 for row in supplementary if row["passed"]),
        supplementary_total=len(supplementary),
        contract_passed=sum(1 for row in contract if row["passed"]),
        contract_total=len(contract),
        baseline_sanity={
            "passed": sum(
                1 for rows in baseline_rows.values() for row in rows if row["passed"]
            ),
            "total": sum(len(rows) for rows in baseline_rows.values()),
            "by_baseline": {
                name: {
                    "passed": sum(1 for row in rows if row["passed"]),
                    "total": len(rows),
                }
                for name, rows in baseline_rows.items()
            },
        },
        timing_passed=sum(1 for row in timing_rows if row["status"] == "PASSED"),
        timing_total=len(timing_rows),
        full_passed=full_passed,
        cases=official,
        supplementary_cases=supplementary,
        contract_rows=contract,
        per_workload=timing_rows,
        settings=dict(
            warmup_ms=WARMUP_MS,
            rounds=TIMING_ROUNDS,
            iters_by_numel={
                "<=1024": 1000,
                "<=65536": 500,
                "<=1048576": 100,
                "otherwise": 30,
            },
            timing_scope=(
                "full Python call; batched CUDA-event span per call; median of "
                "9 order-rotated rounds; equal 500 ms warmup per implementation"
            ),
            baseline_pool=(
                "per-case min(native A.neg_(), native torch.neg_(A), "
                "flag_gems negative_)"
            ),
            control="torch.ops.aten.neg_ (timed, excluded from baseline_ms)",
        ),
        checks={
            "task_evaluate": {
                "status": "passed" if full_passed else "failed",
            },
            "official": {
                "passed": sum(1 for row in official if row["passed"]),
                "total": len(official),
            },
            "supplementary": {
                "passed": sum(1 for row in supplementary if row["passed"]),
                "total": len(supplementary),
            },
            "contract": {
                "passed": sum(1 for row in contract if row["passed"]),
                "total": len(contract),
            },
            "baseline_sanity": {
                "passed": sum(
                    1 for rows in baseline_rows.values() for row in rows if row["passed"]
                ),
                "total": sum(len(rows) for rows in baseline_rows.values()),
            },
        },
        reason=(
            "All frozen correctness, supplementary and contract checks passed and every "
            "timing case was measured against the per-case minimum of the native-ATen "
            "and FlagGems baselines."
            if full_passed
            else "Correctness/supplementary/contract or timing failed; see cases and per_workload."
        ),
        recorded_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    (output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preflight", "evaluate"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "preflight":
        result = preflight(args.source, args.output)
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "passed": result["passed"],
                    "total": result["total"],
                    "official": result["official"],
                    "supplementary": result["supplementary"],
                    "contract": result["contract_checks"],
                    "baseline_sanity": result["baseline_sanity"],
                }
            )
        )
        return 0 if result["status"] == "PASSED" else 1
    result = evaluate(args.source, args.output)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "score",
                    "geo_mean",
                    "min_speedup",
                    "correctness_passed",
                    "correctness_total",
                    "timing_passed",
                    "timing_total",
                    "full_passed",
                )
            }
        )
    )
    return 0 if result["full_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
