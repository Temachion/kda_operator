#!/usr/bin/env python3
"""Trusted task-mode evaluator for ``subtract_`` on RTX 5090 (CUDA).

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Contract
--------
``subtract_(A, B, *, alpha=1)`` is an in-place subtraction: it mutates every
logical element of ``A`` to ``A - B * alpha`` and returns an alias of ``A``;
shape, dtype, device, strides, storage_offset, data pointer and storage pointer
of ``A`` are unchanged, and ``B`` is read-only (its metadata and storage must
be unchanged).  ``A`` and ``B`` may be broadcast-conforming (``B`` scalar,
per-row broadcast or same-shape) and either may be a non-contiguous view; only
the logical elements are touched, so the storage gaps between them are never
written.  Empty tensors are a no-op and 0-d scalars are supported.  The frozen
dtype scope is float16 / bfloat16 / float32 (``correctness.jsonl`` /
``timing.jsonl`` from the delivered ``subtract_`` contract).

Correctness is checked against the frozen delivered contract (18 cases +
``reference.py``, which calls CUDA ``A.sub_(B, alpha=alpha)``) and against
supplementary layout, dtype, broadcast, special-value, alignment, stream,
gap-protection and repeated call checks.

Performance baseline
--------------------
The pinned performance baseline is a pool of full-call in-place implementations
(``baseline.py``, provenance in ``baseline-notes.md``):

1. ``native_tensor`` — ``A.sub_(B, alpha=alpha)`` from torch 2.14.1+cu130, the
   vendor CUDA ATen in-place kernel (the CUDA/cuDNN-class high-performance
   counterpart; cuDNN 9.24 exposes no callable/PyTorch ``subtract_``/``sub_``
   API, only a C/C++ graph pointwise mode).
2. ``native_torch`` — ``torch.subtract_(A, B, alpha=alpha)`` from the same
   stack, which dispatches to the same ATen CUDA kernel with another Python
   entry.
3. ``flag_gems`` — pinned FlagGems commit
   ``28edd388faff9e982e7fbb3a196e54a2eda30e59`` ``subtract_`` -> ``sub_`` ->
   ``pointwise_dynamic`` full-call adapter.

A control entry ``torch.ops.aten.sub_.Tensor`` is timed for transparency but
never enters ``baseline_ms``.  Candidate and baselines are timed as full Python
calls in the same process, stream and clock state, interleaved back-to-back;
per-case ``baseline_ms = min(native_tensor_ms, native_torch_ms, flag_gems_ms)``;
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
OP_NAME = "subtract_"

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
BROADCAST_KINDS = (
    "broadcast_row",
    "broadcast_scalar_per_row",
    "broadcast_3d_last",
    "broadcast_rows_2d",
    "strided_b_view",
    "strided_a_contiguous_b",
    "contiguous_a_strided_b",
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
    module = load_module("subtract_candidate", path)
    if not hasattr(module, "run"):
        raise AttributeError("candidate must define run(A, B, *, alpha=1)")
    return module.run


def load_baseline():
    module = load_module("subtract_baseline", HERE / "baseline.py")
    if not hasattr(module, "BASELINES"):
        raise AttributeError("baseline.py must define BASELINES")
    return module


def load_reference():
    return load_module("subtract_reference", HERE / "reference.py")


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
    """Build the frozen-case inputs exactly like the delivered oracle.

    Returns the oracle's ``gen_inputs`` dict: ``A``, ``B`` and scalar ``alpha``.
    """
    return reference.gen_inputs(case, DEVICE)


def _clone_inputs(inputs):
    """Independent copy of a generated input dict (tensors cloned, scalars kept)."""
    import torch

    return {
        key: (value.clone() if torch.is_tensor(value) else value)
        for key, value in inputs.items()
    }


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
    """``subtract_`` must return a tensor aliasing the mutated input ``A``."""
    import torch

    if not isinstance(out, torch.Tensor):
        raise AssertionError("candidate did not return a tensor")
    if not (out is A or torch._C._is_alias_of(out, A)):
        raise AssertionError("subtract_ must be in-place and return an alias of the input")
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
    """Check the mutated ``A`` against the reference-run ``A`` and frozen tolerance.

    ``orig`` is the logical snapshot of ``A`` before the call.  This is a
    subtraction (not a sign flip): the comparison is the frozen tolerance
    ``assert_close(..., equal_nan=True)`` plus exact NaN / infinity mask
    agreement.  The ``strict_signbits`` argument is accepted for signature
    compatibility with the other operators' evaluator; for ``subtract_`` all
    implementations (candidate and baselines) are compared with the same
    frozen tolerance, because the arithmetic is not an exact bitwise operation
    (fp16/bf16 inputs are promoted per ATen/Triton opmath).  ``orig`` is used
    only to assert the call actually modified non-empty data.
    """
    import torch

    atol = float(tolerance.get("atol", 0.0))
    rtol = float(tolerance.get("rtol", 0.0))
    a = A.reshape(-1)
    r = ref_values.reshape(-1)
    torch.testing.assert_close(a, r, atol=atol, rtol=rtol, equal_nan=True)
    if not torch.equal(torch.isnan(a), torch.isnan(r)):
        raise AssertionError("NaN mask mismatch against the reference")
    if not torch.equal(torch.isinf(a), torch.isinf(r)):
        raise AssertionError("infinity mask mismatch against the reference")
    inf_ref = torch.isinf(r)
    if bool(inf_ref.any().item()):
        if not torch.equal(_signbit(a[inf_ref]), _signbit(r[inf_ref])):
            raise AssertionError("signed-infinity mismatch against the reference")


def _check_readonly_input(B, before_bits, tolerance):
    """``B`` must be unmodified (metadata + logical values + gaps untouched)."""
    import torch

    if not torch.equal(_bits_of(B), before_bits):
        raise AssertionError("read-only input B was modified by the in-place call")


# ---------------------------------------------------------------- correctness


def check_case(reference, case, suite, fn, label="candidate", strict_signbits=True):
    """Run one frozen-contract case with fresh inputs for reference and impl.

    ``fn`` has the candidate/baseline contract ``fn(A, B, *, alpha=alpha)``.
    ``strict_signbits`` is accepted for signature compatibility with the other
    operators' evaluator (see ``_check_inplace_values``).
    """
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
        orig_a = cand_in["A"].clone()
        meta_a_before = _meta(cand_in["A"])
        meta_b_before = _meta(cand_in["B"])
        b_bits_before = _bits_of(cand_in["B"])
        guards = storage_guards({"A": cand_in["A"], "B": cand_in["B"]})
        ref_out = reference.run(ref_in["A"], ref_in["B"], alpha=ref_in["alpha"])
        torch.cuda.synchronize()
        if not (ref_out is ref_in["A"] or torch._C._is_alias_of(ref_out, ref_in["A"])):
            raise AssertionError("reference oracle did not return an alias of its input")
        out = fn(cand_in["A"], cand_in["B"], alpha=cand_in["alpha"])
        torch.cuda.synchronize()
        _gap_unchanged(guards)
        _check_alias(out, cand_in["A"])
        _check_meta_unchanged(cand_in["A"], meta_a_before)
        _check_meta_unchanged(cand_in["B"], meta_b_before)
        _check_readonly_input(cand_in["B"], b_bits_before, tolerance)
        _check_inplace_values(
            cand_in["A"], ref_in["A"], orig_a, tolerance, strict_signbits=strict_signbits
        )
        # ``subtract_`` must not be a no-op on non-empty data.
        if cand_in["A"].numel() > 0 and torch.equal(_bits_of(cand_in["A"]), _bits_of(orig_a)):
            raise AssertionError("input storage was not modified in place (no-op)")
        row["passed"] = True
        row["storage_guards"] = len(guards)
        row["returned_identity"] = bool(out is cand_in["A"])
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
                    orig = cand_in["A"].clone()
                    meta_a_before = _meta(cand_in["A"])
                    meta_b_before = _meta(cand_in["B"])
                    b_bits_before = _bits_of(cand_in["B"])
                    guards = storage_guards({"A": cand_in["A"], "B": cand_in["B"]})
                    reference.run(ref_in["A"], ref_in["B"], alpha=ref_in["alpha"])
                    out = candidate(cand_in["A"], cand_in["B"], alpha=cand_in["alpha"])
                    # Snapshots are queued on the caller stream: if the
                    # candidate launched elsewhere, a global sync would hide it.
                    cand_snap = cand_in["A"].clone()
                    ref_snap = ref_in["A"].clone()
                    b_snap = cand_in["B"].clone()
                stream.synchronize()
                _gap_unchanged(guards)
                _check_alias(out, cand_in["A"])
                _check_meta_unchanged(cand_in["A"], meta_a_before)
                _check_meta_unchanged(cand_in["B"], meta_b_before)
                _check_readonly_input(b_snap, b_bits_before, tolerance)
                _check_inplace_values(cand_snap, ref_snap, orig, tolerance)
                row["passed"] = True
                row["storage_guards"] = len(guards)
            except Exception as exc:  # noqa: BLE001
                row["passed"] = False
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    return rows


def _additional_pairs(dtype):
    """Build ``(A, B)`` layout pairs for the independent layout checks.

    Every kind constructs a valid broadcast-conforming pair; ``B`` is a
    separate storage from ``A`` so the read-only check is meaningful.  The
    ``permuted3d`` kind also returns a second rank-9 non-contiguous pair.
    """
    import torch

    base_a = _make_base(dtype, (9, 13), 91731)
    base_b = _make_base(dtype, (9, 13), 91741)

    pairs = {
        "empty": (
            torch.empty(0, dtype=dtype, device=DEVICE),
            torch.empty(0, dtype=dtype, device=DEVICE),
        ),
        "scalar": (base_a[0, 0].clone(), base_b[0, 0].clone()),
        "offset": (
            base_a.flatten()[1:67],
            _make_base(dtype, (66,), 91743),
        ),
        "transpose": (
            base_a.t(),
            _make_base(dtype, (9, 13), 91744).t(),
        ),
        "slice2d": (
            base_a[1:8:2, 2:12:3],
            _make_base(dtype, (9, 13), 91745)[1:8:2, 2:12:3],
        ),
        "permuted3d": (
            base_a.flatten()[:72].reshape(3, 4, 6).permute(2, 0, 1),
            _make_base(dtype, (72,), 91746).reshape(3, 4, 6).permute(2, 0, 1),
        ),
        "tail": (
            base_a.flatten()[:113],
            _make_base(dtype, (113,), 91747),
        ),
    }
    return pairs


def _additional_broadcast_pairs(dtype):
    """``(A, B)`` pairs covering B-broadcast, strided views and mixed layouts."""
    import torch

    def rnd(shape, seed):
        return _make_base(dtype, shape, seed)

    def strided_view(shape, seed, gap=True):
        base = _make_base(dtype, (*shape, 2), seed)
        if gap:
            base[..., 1] = 37.0
        return base[..., 0]

    pairs = {
        # B scalar-per-row broadcast [17] over A [8, 17]
        "broadcast_row": (rnd((8, 17), 91801), rnd((17,), 91802)),
        # B single-element broadcast [1] over A [8, 17]
        "broadcast_scalar_per_row": (rnd((8, 17), 91803), rnd((1,), 91804)),
        # rank-3 last-axis broadcast [5] over A [4, 3, 5]
        "broadcast_3d_last": (rnd((4, 3, 5), 91805), rnd((5,), 91806)),
        # B per-row [8, 1] over A [8, 17]
        "broadcast_rows_2d": (rnd((8, 17), 91807), rnd((8, 1), 91808)),
        # strided B view (gapped storage), contiguous A
        "strided_b_view": (rnd((8, 17), 91809), strided_view((8, 17), 91810)),
        # strided A view (gapped storage), contiguous B
        "strided_a_contiguous_b": (strided_view((8, 17), 91811), rnd((8, 17), 91812)),
        # strided B as a transpose (dense, non-contiguous), contiguous A
        "contiguous_a_strided_b": (
            rnd((8, 17), 91813),
            rnd((17, 8), 91814).t(),
        ),
    }
    return pairs


def _run_layout_pair(reference, candidate, a, b, alpha, tolerance, label):
    """Run one (A, B) pair through reference and candidate and check every contract."""
    import torch

    orig_a = a.clone()
    meta_a_before = _meta(a)
    meta_b_before = _meta(b)
    b_bits_before = _bits_of(b)
    guards = storage_guards({"A": a, "B": b})
    ref_a = a.clone()
    ref_b = b.clone()
    reference.run(ref_a, ref_b, alpha=alpha)
    out = candidate(a, b, alpha=alpha)
    torch.cuda.synchronize()
    _gap_unchanged(guards)
    _check_alias(out, a)
    _check_meta_unchanged(a, meta_a_before)
    _check_meta_unchanged(b, meta_b_before)
    _check_readonly_input(b, b_bits_before, tolerance)
    _check_inplace_values(a, ref_a, orig_a, tolerance)
    if a.numel() > 0 and torch.equal(_bits_of(a), _bits_of(orig_a)):
        raise AssertionError(f"{label}: input storage was not modified in place (no-op)")
    return guards


def run_additional(reference, candidate, cases):
    """30+ additional checks: 3 dtypes x 10 groups (layout, alignment, special, broadcast)."""
    import torch

    rows = []
    alpha = 0.5
    for dtype_name in DTYPE_NAMES:
        dtype = getattr(torch, dtype_name)
        tolerance = _tolerance_for(cases, dtype_name)
        pairs = _additional_pairs(dtype)
        for kind in ADDITIONAL_LAYOUT_KINDS:
            row = {
                "case_id": f"additional-torch.{dtype_name}-{kind}",
                "suite": "supplementary",
                "check": "independent_layout_semantics",
            }
            try:
                a, b = pairs[kind]
                variants = [(a, b)]
                if kind == "permuted3d":
                    # Rank-9 non-contiguous view (permuted leading axes) to
                    # exercise rank>8 strided paths.  Use ascending/reversed
                    # strides with a gapped last axis so _merge_dims cannot
                    # collapse the view to rank <= 8.
                    rank9_base = _make_base(dtype, (2,) * 8 + (6,), 91732)
                    rank9_base_b = _make_base(dtype, (2,) * 8 + (6,), 91733)
                    variants.append(
                        (
                            rank9_base[..., ::2].permute(8, 7, 6, 5, 4, 3, 2, 1, 0),
                            rank9_base_b[..., ::2].permute(8, 7, 6, 5, 4, 3, 2, 1, 0),
                        )
                    )
                guards = []
                for variant_index, (va, vb) in enumerate(variants):
                    guards = _run_layout_pair(
                        reference, candidate, va, vb, alpha, tolerance, kind
                    )
                row["passed"] = True
                row["subcases"] = len(variants)
                row["storage_guards"] = len(guards)
            except Exception as exc:  # noqa: BLE001
                row["passed"] = False
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)

        row = {
            "case_id": f"additional-torch.{dtype_name}-broadcast-layouts",
            "suite": "supplementary",
            "check": "broadcast_and_mixed_layouts",
        }
        try:
            bcast_pairs = _additional_broadcast_pairs(dtype)
            for kind in BROADCAST_KINDS:
                a, b = bcast_pairs[kind]
                _run_layout_pair(reference, candidate, a, b, alpha, tolerance, kind)
            # A strided broadcast B: B view [17] from a gapped [17, 2] storage.
            base_b = _make_base(dtype, (17, 2), 91820)
            base_b[:, 1] = 37.0
            a = _make_base(dtype, (8, 17), 91821)
            _run_layout_pair(
                reference, candidate, a, base_b[..., 0], alpha, tolerance,
                "strided_broadcast_b",
            )
            row["passed"] = True
            row["kinds"] = list(BROADCAST_KINDS) + ["strided_broadcast_b"]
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
            cpu_a = torch.randn((1024,), generator=torch.Generator().manual_seed(110730)).to(
                dtype=dtype
            )
            cpu_b = torch.randn((1024,), generator=torch.Generator().manual_seed(110731)).to(
                dtype=dtype
            )
            base_a = torch.full((1024 + 32,), 37.0, dtype=dtype, device=DEVICE)
            base_b = torch.full((1024 + 32,), 37.0, dtype=dtype, device=DEVICE)
            for offset in ALIGNMENT_OFFSETS:
                base_a.fill_(37.0)
                base_b.fill_(37.0)
                x = base_a[offset : offset + 1024]
                y = base_b[offset : offset + 1024]
                x.copy_(cpu_a)
                y.copy_(cpu_b)
                orig_a = x.clone()
                meta_a_before = _meta(x)
                meta_b_before = _meta(y)
                prefix_before = _bits_of(base_a[:offset]) if offset else None
                suffix_before = _bits_of(base_a[offset + 1024 :])
                b_prefix_before = _bits_of(base_b[:offset]) if offset else None
                b_suffix_before = _bits_of(base_b[offset + 1024 :])
                ref_a = x.clone()
                reference.run(ref_a, y, alpha=alpha)
                out = candidate(x, y, alpha=alpha)
                torch.cuda.synchronize()
                if offset and not torch.equal(_bits_of(base_a[:offset]), prefix_before):
                    raise AssertionError(f"prefix gap modified at storage_offset {offset}")
                if not torch.equal(_bits_of(base_a[offset + 1024 :]), suffix_before):
                    raise AssertionError(f"suffix gap modified at storage_offset {offset}")
                if offset and not torch.equal(_bits_of(base_b[:offset]), b_prefix_before):
                    raise AssertionError(f"B prefix gap modified at storage_offset {offset}")
                if not torch.equal(_bits_of(base_b[offset + 1024 :]), b_suffix_before):
                    raise AssertionError(f"B suffix gap modified at storage_offset {offset}")
                _check_alias(out, x)
                _check_meta_unchanged(x, meta_a_before)
                _check_meta_unchanged(y, meta_b_before)
                if x.storage_offset() != offset:
                    raise AssertionError("storage_offset changed")
                _check_inplace_values(x, ref_a, orig_a, tolerance)
            row.update(passed=True, offset_sequence=list(ALIGNMENT_OFFSETS), elements=1024)
        except Exception as exc:  # noqa: BLE001
            row["passed"] = False
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

        row = {
            "case_id": f"additional-torch.{dtype_name}-special-values",
            "suite": "supplementary",
            "check": "special_values_and_extremes",
        }
        try:
            # Canonical special values for both operands: +-0, NaN, +-inf, -1, 1.
            edge = [0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0]
            cpu_a = torch.tensor(edge, dtype=dtype)
            cpu_b = torch.tensor(
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, float("nan")], dtype=dtype
            )
            a = cpu_a.to(DEVICE)
            b = cpu_b.to(DEVICE)
            ref_a = cpu_a.to(DEVICE)
            ref_b = cpu_b.to(DEVICE)
            reference.run(ref_a, ref_b, alpha=alpha)
            out = candidate(a, b, alpha=alpha)
            torch.cuda.synchronize()
            _check_alias(out, a)
            _check_inplace_values(a, ref_a, a.clone(), tolerance)
            # NaN positions must remain NaN wherever the reference is NaN.
            if not torch.equal(torch.isnan(a), torch.isnan(ref_a)):
                raise AssertionError("NaN mask mismatch in special-values check")
            if not torch.equal(torch.isinf(a), torch.isinf(ref_a)):
                raise AssertionError("infinity mask mismatch in special-values check")
            # Same special values through a gapped strided view.
            base_a = torch.full((7, 2), 37.0, dtype=dtype, device=DEVICE)
            base_b = torch.full((7, 2), 37.0, dtype=dtype, device=DEVICE)
            view_a = base_a[..., 0]
            view_b = base_b[..., 0]
            view_a.copy_(cpu_a.to(DEVICE))
            view_b.copy_(cpu_b.to(DEVICE))
            _run_layout_pair(
                reference, candidate, view_a, view_b, alpha, tolerance,
                "special-values-strided",
            )
            row.update(
                passed=True,
                target_reference="target PyTorch oracle (A.sub_(B, alpha=alpha))",
                special_values=[0.0, -0.0, "nan", "inf", "-inf", -1.0, 1.0],
                nan_mask_checked=True,
                inf_mask_checked=True,
                strided_view_checked=True,
            )
        except Exception as exc:  # noqa: BLE001
            row["passed"] = False
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


def run_supplementary(reference, candidate, cases, timing_cases, official_rows):
    """Supplementary ledger of 66 = 18 official-mirror + 18 fresh-stream + 30 additional.

    The 30 additional rows are 3 dtypes x 10 groups: the 7 layout kinds, the
    B-broadcast / strided-B / mixed-layout group, the alignment sequence and
    the special-values group.
    """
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
    """Every pool baseline must pass the 18 official correctness cases.

    ``subtract_`` is a tolerance-compared arithmetic operation (not an exact
    sign flip), so every baseline is checked with the same frozen case
    tolerance and the same read-only-``B`` / gap-protection checks.
    """
    rows = {}
    for name, _label, fn in baselines:
        rows[name] = [
            check_case(
                reference,
                case,
                "baseline_sanity",
                fn,
                label=name,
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

    alpha = 0.5
    tol_by_dtype = {getattr(torch, name): _tolerance_for(cases, name) for name in DTYPE_NAMES}

    # 1. in-place alias, metadata preservation, A mutation, B read-only
    try:
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            tol = tol_by_dtype[dtype]
            layouts = {
                "contiguous": (
                    _make_base(dtype, (7, 9), 7102),
                    _make_base(dtype, (7, 9), 7104),
                ),
                "transpose": (
                    _make_base(dtype, (6, 8), 7103).t(),
                    _make_base(dtype, (6, 8), 7105).t(),
                ),
            }
            base_a = torch.full((6, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            base_a[..., 0] = _make_base(dtype, (6, 7), 7101)
            base_b = torch.full((6, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            base_b[..., 0] = _make_base(dtype, (6, 7), 7106)
            layouts["strided"] = (base_a[..., 0], base_b[..., 0])
            for layout, (x, y) in layouts.items():
                orig_x = x.clone()
                meta_x_before = _meta(x)
                meta_y_before = _meta(y)
                y_bits_before = _bits_of(y)
                guards = storage_guards({"A": x, "B": y})
                out = candidate(x, y, alpha=alpha)
                torch.cuda.synchronize()
                _gap_unchanged(guards)
                _check_alias(out, x)
                _check_meta_unchanged(x, meta_x_before)
                _check_meta_unchanged(y, meta_y_before)
                _check_readonly_input(y, y_bits_before, tol)
                ref_x = orig_x.clone()
                ref_y = y.clone()
                reference.run(ref_x, ref_y, alpha=alpha)
                _check_inplace_values(x, ref_x, orig_x, tol)
                if torch.equal(_bits_of(x), _bits_of(orig_x)):
                    raise AssertionError(f"input storage was not modified in place for {layout}")
        add(
            "inplace_alias_and_input_mutation",
            True,
            dtypes=3,
            layouts=3,
            note="returns an alias of A; A metadata/gaps unchanged; B read-only (meta + values + gaps)",
        )
    except Exception as exc:  # noqa: BLE001
        add("inplace_alias_and_input_mutation", False, f"{type(exc).__name__}: {exc}")

    # 2. repeated calls / no stale caching
    try:
        tol = tol_by_dtype[torch.float32]
        x = _make_base(torch.float32, (17, 33), 7200)
        y = _make_base(torch.float32, (17, 33), 7201)
        orig = x.clone()
        y0 = y.clone()
        ptr = x.data_ptr()
        out1 = candidate(x, y, alpha=alpha)
        torch.cuda.synchronize()
        _check_alias(out1, x)
        if x.data_ptr() != ptr:
            raise AssertionError("input data pointer changed across calls")
        expected1 = orig - y0 * alpha
        torch.testing.assert_close(x, expected1, atol=tol["atol"], rtol=tol["rtol"], equal_nan=True)
        if not torch.equal(y, y0):
            raise AssertionError("B modified on first call")
        # Second call on the same tensor must subtract again from the new A.
        expected2 = expected1 - y0 * alpha
        out2 = candidate(x, y, alpha=alpha)
        torch.cuda.synchronize()
        _check_alias(out2, x)
        torch.testing.assert_close(x, expected2, atol=tol["atol"], rtol=tol["rtol"], equal_nan=True)
        if not torch.equal(y, y0):
            raise AssertionError("B modified on second call")
        # Interleaved calls on distinct (A, B) pairs must not reuse stale values.
        a1 = _make_base(torch.float32, (17, 33), 7202)
        b1 = _make_base(torch.float32, (17, 33), 7203)
        a2 = _make_base(torch.float32, (17, 33), 7204)
        b2 = _make_base(torch.float32, (17, 33), 7205)
        a1_0, b1_0, a2_0, b2_0 = a1.clone(), b1.clone(), a2.clone(), b2.clone()
        out_a = candidate(a1, b1, alpha=alpha)
        out_b = candidate(a2, b2, alpha=alpha)
        torch.cuda.synchronize()
        _check_alias(out_a, a1)
        _check_alias(out_b, a2)
        torch.testing.assert_close(a1, a1_0 - b1_0 * alpha, atol=tol["atol"], rtol=tol["rtol"], equal_nan=True)
        torch.testing.assert_close(a2, a2_0 - b2_0 * alpha, atol=tol["atol"], rtol=tol["rtol"], equal_nan=True)
        if a1.data_ptr() == a2.data_ptr():
            raise AssertionError("test tensors unexpectedly share a pointer")
        out_a2 = candidate(a1, b1, alpha=alpha)
        torch.cuda.synchronize()
        _check_alias(out_a2, a1)
        torch.testing.assert_close(
            a1, a1_0 - 2.0 * b1_0 * alpha, atol=tol["atol"], rtol=tol["rtol"], equal_nan=True
        )
        torch.testing.assert_close(a2, a2_0 - b2_0 * alpha, atol=tol["atol"], rtol=tol["rtol"], equal_nan=True)
        # Repeated calls on a strided view restore it and keep gaps intact.
        base_a = torch.full((8, 9, 2), 37.0, dtype=torch.float32, device=DEVICE)
        base_a[..., 0] = _make_base(torch.float32, (8, 9), 7206)
        base_b = torch.full((8, 9, 2), 37.0, dtype=torch.float32, device=DEVICE)
        base_b[..., 0] = _make_base(torch.float32, (8, 9), 7207)
        view_a = base_a[..., 0]
        view_b = base_b[..., 0]
        view_a0, view_b0 = view_a.clone(), view_b.clone()
        guards = storage_guards({"A": view_a, "B": view_b})
        out_v1 = candidate(view_a, view_b, alpha=alpha)
        out_v2 = candidate(view_a, view_b, alpha=alpha)
        torch.cuda.synchronize()
        _gap_unchanged(guards)
        _check_alias(out_v1, view_a)
        _check_alias(out_v2, view_a)
        torch.testing.assert_close(
            view_a, view_a0 - 2.0 * view_b0 * alpha,
            atol=tol["atol"], rtol=tol["rtol"], equal_nan=True,
        )
        if not torch.equal(view_b, view_b0):
            raise AssertionError("strided B modified across repeated calls")
        # Same shape/dtype after fresh allocations and dtype switches: a pointer
        # cache keyed only by address must not mis-subtract the new tensor.
        for dtype, seed in (
            (torch.float32, 7210),
            (torch.float16, 7211),
            (torch.bfloat16, 7212),
        ):
            tol_d = tol_by_dtype[dtype]
            p1 = _make_base(dtype, (64,), seed)
            q1 = _make_base(dtype, (64,), seed + 50)
            p1_0, q1_0 = p1.clone(), q1.clone()
            out_p1 = candidate(p1, q1, alpha=alpha)
            torch.cuda.synchronize()
            _check_alias(out_p1, p1)
            torch.testing.assert_close(
                p1, p1_0 - q1_0 * alpha, atol=tol_d["atol"], rtol=tol_d["rtol"], equal_nan=True
            )
            del p1, q1, out_p1
            p2 = _make_base(dtype, (64,), seed + 100)
            q2 = _make_base(dtype, (64,), seed + 150)
            p2_0, q2_0 = p2.clone(), q2.clone()
            out_p2 = candidate(p2, q2, alpha=alpha)
            torch.cuda.synchronize()
            _check_alias(out_p2, p2)
            torch.testing.assert_close(
                p2, p2_0 - q2_0 * alpha, atol=tol_d["atol"], rtol=tol_d["rtol"], equal_nan=True
            )
        # Refill after a call: a candidate caching values/results would return
        # stale data.
        x = _make_base(torch.float32, (256,), 7213)
        y = _make_base(torch.float32, (256,), 7214)
        candidate(x, y, alpha=alpha)
        torch.cuda.synchronize()
        x.fill_(3.25)
        y.fill_(1.25)
        out = candidate(x, y, alpha=alpha)
        torch.cuda.synchronize()
        _check_alias(out, x)
        torch.testing.assert_close(
            x, torch.full_like(x, 3.25 - 1.25 * alpha), atol=0.0, rtol=0.0, equal_nan=True
        )
        # Force allocator address reuse and swap dtype at the same address; a
        # plan cache keyed only by address must not mis-subtract.
        reuse_observed = False
        reuse_attempts = 0
        for attempt in range(64):
            reuse_attempts = attempt + 1
            first = _make_base(torch.float32, (128,), 7220 + attempt)
            first_b = _make_base(torch.float32, (128,), 7220 + attempt)
            first_ptr = first.data_ptr()
            first_0, first_b0 = first.clone(), first_b.clone()
            out_first = candidate(first, first_b, alpha=alpha)
            torch.cuda.synchronize()
            _check_alias(out_first, first)
            torch.testing.assert_close(
                first, first_0 - first_b0 * alpha, atol=0.0, rtol=0.0, equal_nan=True
            )
            del first, first_b, out_first
            second = _make_base(torch.float32, (128,), 7300 + attempt)
            second_b = _make_base(torch.float32, (128,), 7300 + attempt)
            if second.data_ptr() == first_ptr:
                reuse_observed = True
                second_0, second_b0 = second.clone(), second_b.clone()
                out_second = candidate(second, second_b, alpha=alpha)
                torch.cuda.synchronize()
                _check_alias(out_second, second)
                torch.testing.assert_close(
                    second, second_0 - second_b0 * alpha, atol=0.0, rtol=0.0, equal_nan=True
                )
                break
            del second, second_b
        cross_dtype_reuse = False
        for attempt in range(64):
            fp32 = _make_base(torch.float32, (128,), 7400 + attempt)
            fp32_b = _make_base(torch.float32, (128,), 7400 + attempt)
            fp32_ptr = fp32.data_ptr()
            del fp32, fp32_b
            fp16 = _make_base(torch.float16, (256,), 7500 + attempt)
            fp16_b = _make_base(torch.float16, (256,), 7500 + attempt)
            if fp16.data_ptr() == fp32_ptr:
                cross_dtype_reuse = True
                tol_d = tol_by_dtype[torch.float16]
                fp16_0, fp16_b0 = fp16.clone(), fp16_b.clone()
                out_fp16 = candidate(fp16, fp16_b, alpha=alpha)
                torch.cuda.synchronize()
                _check_alias(out_fp16, fp16)
                torch.testing.assert_close(
                    fp16, fp16_0 - fp16_b0 * alpha,
                    atol=tol_d["atol"], rtol=tol_d["rtol"], equal_nan=True,
                )
                break
            del fp16, fp16_b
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

    # 3. strided views: gaps of both A and B stay bit-identical, only logical
    # elements are written; mixed layouts supported
    try:
        subcases = 0
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            tol = tol_by_dtype[dtype]
            # (a) interleaved last-dim gap: base[..., 0] for A and B
            base_a = torch.full((5, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            base_a[..., 0] = _make_base(dtype, (5, 7), 7300)
            base_b = torch.full((5, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            base_b[..., 0] = _make_base(dtype, (5, 7), 7301)
            view_a, view_b = base_a[..., 0], base_b[..., 0]
            guards = storage_guards({"A": view_a, "B": view_b})
            if not guards:
                raise AssertionError("expected storage guards for base[..., 0]")
            _run_layout_pair(reference, candidate, view_a, view_b, alpha, tol, "gap-lastdim")
            subcases += 1
            # (b) strided 1-D view: base[1::2] for A, contiguous B
            base1 = torch.full((257,), 37.0, dtype=dtype, device=DEVICE)
            view1 = base1[1::2]
            view1.copy_(_make_base(dtype, (128,), 7302))
            _run_layout_pair(
                reference, candidate, view1, _make_base(dtype, (128,), 7303), alpha, tol,
                "gap-1d-a",
            )
            subcases += 1
            # (c) contiguous A, strided 1-D B: base[1::2]
            base1b = torch.full((257,), 37.0, dtype=dtype, device=DEVICE)
            view1b = base1b[1::2]
            view1b.copy_(_make_base(dtype, (128,), 7304))
            _run_layout_pair(
                reference, candidate, _make_base(dtype, (128,), 7305), view1b, alpha, tol,
                "gap-1d-b",
            )
            subcases += 1
            # (d) 2-D gappy slice with storage_offset for both A and B
            base2a = torch.full((10, 11), 37.0, dtype=dtype, device=DEVICE)
            base2a[1:8:2, 2:10:2] = _make_base(dtype, (4, 4), 7306)
            base2b = torch.full((10, 11), 37.0, dtype=dtype, device=DEVICE)
            base2b[1:8:2, 2:10:2] = _make_base(dtype, (4, 4), 7307)
            _run_layout_pair(
                reference, candidate, base2a[1:8:2, 2:10:2], base2b[1:8:2, 2:10:2],
                alpha, tol, "gap-slice2d",
            )
            subcases += 1
            # (e) dense transpose: no gap, every logical element must be covered
            _run_layout_pair(
                reference, candidate,
                _make_base(dtype, (6, 8), 7308).t(),
                _make_base(dtype, (6, 8), 7309).t(),
                alpha, tol, "transpose",
            )
            subcases += 1
            # (f) unaligned storage_offset + stride 2 for both A and B
            base3a = torch.full((600,), 37.0, dtype=dtype, device=DEVICE)
            view3a = base3a[3 : 3 + 2 * 256 : 2]
            view3a.copy_(_make_base(dtype, (256,), 7310))
            base3b = torch.full((600,), 37.0, dtype=dtype, device=DEVICE)
            view3b = base3b[3 : 3 + 2 * 256 : 2]
            view3b.copy_(_make_base(dtype, (256,), 7311))
            _run_layout_pair(
                reference, candidate, view3a, view3b, alpha, tol, "offset-stride2",
            )
            subcases += 1
            # (g) non-contiguous A with contiguous B (transposed A)
            _run_layout_pair(
                reference, candidate,
                _make_base(dtype, (8, 17), 7312).t(),
                _make_base(dtype, (17, 8), 7313),
                alpha, tol, "noncontig-a-contig-b",
            )
            subcases += 1
            # (h) contiguous A with non-contiguous B (transposed B)
            _run_layout_pair(
                reference, candidate,
                _make_base(dtype, (17, 8), 7314),
                _make_base(dtype, (8, 17), 7315).t(),
                alpha, tol, "contig-a-noncontig-b",
            )
            subcases += 1
            # (i) strided A and strided B with different layouts
            base4a = torch.full((9, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            base4a[..., 0] = _make_base(dtype, (9, 7), 7316)
            _run_layout_pair(
                reference, candidate,
                base4a[..., 0],
                _make_base(dtype, (7, 9), 7317).t(),
                alpha, tol, "strided-a-transpose-b",
            )
            subcases += 1
        add("strided_gap_protection", True, dtypes=3, layouts=9, subcases=subcases)
    except Exception as exc:  # noqa: BLE001
        add("strided_gap_protection", False, f"{type(exc).__name__}: {exc}")

    # 4. special values (+-0, +-inf, NaN, +-1) for both A and B
    try:
        edge = [0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0]
        edge_b = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, float("nan")]
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            tol = tol_by_dtype[dtype]
            cpu_a = torch.tensor(edge, dtype=dtype)
            cpu_b = torch.tensor(edge_b, dtype=dtype)
            x = cpu_a.to(DEVICE)
            y = cpu_b.to(DEVICE)
            ref_x = cpu_a.to(DEVICE)
            ref_y = cpu_b.to(DEVICE)
            y_bits_before = _bits_of(y)
            reference.run(ref_x, ref_y, alpha=alpha)
            out = candidate(x, y, alpha=alpha)
            torch.cuda.synchronize()
            _check_alias(out, x)
            _check_readonly_input(y, y_bits_before, tol)
            _check_inplace_values(x, ref_x, x.clone(), tol)
            if not torch.equal(torch.isnan(x), torch.isnan(ref_x)):
                raise AssertionError("NaN mask mismatch in special values")
            if not torch.equal(torch.isinf(x), torch.isinf(ref_x)):
                raise AssertionError("infinity mask mismatch in special values")
            if not bool(torch.isnan(x[2]).item()):
                raise AssertionError("NaN input no longer NaN")
            # Same special values through a gapped strided view.
            base_x = torch.full((7, 2), 37.0, dtype=dtype, device=DEVICE)
            base_y = torch.full((7, 2), 37.0, dtype=dtype, device=DEVICE)
            view_x = base_x[..., 0]
            view_y = base_y[..., 0]
            view_x.copy_(cpu_a.to(DEVICE))
            view_y.copy_(cpu_b.to(DEVICE))
            _run_layout_pair(
                reference, candidate, view_x, view_y, alpha, tol, "special-strided",
            )
        add(
            "special_values_and_signbits",
            True,
            dtypes=3,
            note=(
                "special value sets for A and B; NaN/inf masks checked against the "
                "target reference; NaN sign bit is excluded from the contract"
            ),
        )
    except Exception as exc:  # noqa: BLE001
        add("special_values_and_signbits", False, f"{type(exc).__name__}: {exc}")

    # 5. empty tensors and 0-d scalars / scalar views
    try:
        empty_shapes = ((0,), (0, 5), (2, 0, 3), (0, 0))
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            tol = tol_by_dtype[dtype]
            for shape in empty_shapes:
                x = torch.empty(shape, dtype=dtype, device=DEVICE)
                y = torch.empty(shape, dtype=dtype, device=DEVICE)
                meta_x_before = _meta(x)
                meta_y_before = _meta(y)
                out = candidate(x, y, alpha=alpha)
                torch.cuda.synchronize()
                _check_alias(out, x)
                _check_meta_unchanged(x, meta_x_before)
                _check_meta_unchanged(y, meta_y_before)
                if x.numel() != 0:
                    raise AssertionError("empty tensor changed numel")
            # 0-d contiguous scalars for both A and B
            scalar_a = _make_base(dtype, (), 7318)
            scalar_b = _make_base(dtype, (), 7319)
            orig_a = scalar_a.clone()
            meta_a_before = _meta(scalar_a)
            meta_b_before = _meta(scalar_b)
            ref_a = scalar_a.clone()
            ref_b = scalar_b.clone()
            guards = storage_guards({"A": scalar_a, "B": scalar_b})
            reference.run(ref_a, ref_b, alpha=alpha)
            out = candidate(scalar_a, scalar_b, alpha=alpha)
            torch.cuda.synchronize()
            _gap_unchanged(guards)
            _check_alias(out, scalar_a)
            _check_meta_unchanged(scalar_a, meta_a_before)
            _check_meta_unchanged(scalar_b, meta_b_before)
            _check_inplace_values(scalar_a, ref_a, orig_a, tol)
            # 0-d scalar view inside a larger storage: only the selected element changes
            base = torch.full((8,), 37.0, dtype=dtype, device=DEVICE)
            base[3] = -2.5
            base_b = torch.full((8,), 37.0, dtype=dtype, device=DEVICE)
            base_b[3] = 1.25
            prefix_before = _bits_of(base[:3])
            suffix_before = _bits_of(base[4:])
            b_prefix_before = _bits_of(base_b[:3])
            b_suffix_before = _bits_of(base_b[4:])
            view = base[3]
            view_b = base_b[3]
            meta_before = _meta(view)
            meta_b_before = _meta(view_b)
            out = candidate(view, view_b, alpha=alpha)
            torch.cuda.synchronize()
            _check_alias(out, view)
            _check_meta_unchanged(view, meta_before)
            _check_meta_unchanged(view_b, meta_b_before)
            if not torch.equal(_bits_of(base[:3]), prefix_before):
                raise AssertionError("0-d view write escaped into preceding storage")
            if not torch.equal(_bits_of(base[4:]), suffix_before):
                raise AssertionError("0-d view write escaped into following storage")
            if not torch.equal(_bits_of(base_b[:3]), b_prefix_before):
                raise AssertionError("0-d view write escaped into preceding B storage")
            if not torch.equal(_bits_of(base_b[4:]), b_suffix_before):
                raise AssertionError("0-d view write escaped into following B storage")
            expected_val = torch.tensor(-2.5, dtype=dtype) - torch.tensor(1.25, dtype=dtype) * alpha
            if not torch.allclose(
                view.reshape(-1)[0].float(), expected_val.float(),
                atol=tol["atol"], rtol=tol["rtol"],
            ):
                raise AssertionError(f"0-d view subtraction wrong: {view.item()}")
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
            tol = tol_by_dtype[dtype]
            for offset in ALIGNMENT_OFFSETS:
                base = torch.full((1024 + 40,), 37.0, dtype=dtype, device=DEVICE)
                x = base[offset : offset + 1024]
                x.copy_(_make_base(dtype, (1024,), 7400 + offset))
                y = _make_base(dtype, (1024,), 7450 + offset)
                orig = x.clone()
                meta_before = _meta(x)
                y_before = _bits_of(y)
                prefix_before = _bits_of(base[:offset]) if offset else None
                suffix_before = _bits_of(base[offset + 1024 :])
                ref_x = orig.clone()
                reference.run(ref_x, y, alpha=alpha)
                out = candidate(x, y, alpha=alpha)
                torch.cuda.synchronize()
                _check_alias(out, x)
                _check_meta_unchanged(x, meta_before)
                _check_readonly_input(y, y_before, tol)
                if offset and not torch.equal(_bits_of(base[:offset]), prefix_before):
                    raise AssertionError(f"prefix gap modified at storage_offset {offset}")
                if not torch.equal(_bits_of(base[offset + 1024 :]), suffix_before):
                    raise AssertionError(f"suffix gap modified at storage_offset {offset}")
                _check_inplace_values(x, ref_x, orig, tol)
            # 2-D storage_offset + non-contiguous slice with gaps
            base2 = torch.full((8, 33), 37.0, dtype=dtype, device=DEVICE)
            view = base2[1:7, 0:31]
            view.copy_(_make_base(dtype, (6, 31), 7410))
            _run_layout_pair(
                reference, candidate, view, _make_base(dtype, (6, 31), 7411), alpha, tol,
                "offset-2d",
            )
            # unaligned storage_offset + stride 2
            base3 = torch.full((2112,), 37.0, dtype=dtype, device=DEVICE)
            view3 = base3[3 : 3 + 2 * 1024 : 2]
            view3.copy_(_make_base(dtype, (1024,), 7420))
            _run_layout_pair(
                reference, candidate, view3, _make_base(dtype, (1024,), 7421), alpha, tol,
                "offset-stride2-unaligned",
            )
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
            tol = tol_by_dtype[dtype]
            for index, stream in enumerate(streams * 2):
                with torch.cuda.stream(stream):
                    x = _make_base(dtype, (8, 17), 7500 + index)
                    y = _make_base(dtype, (8, 17), 7550 + index)
                    ref_x = x.clone()
                    ref_y = y.clone()
                    orig = x.clone()
                    y_bits_before = _bits_of(y)
                    meta_a_before = _meta(x)
                    meta_b_before = _meta(y)
                    reference.run(ref_x, ref_y, alpha=alpha)
                    out = candidate(x, y, alpha=alpha)
                    cand_snap = x.clone()
                    ref_snap = ref_x.clone()
                    b_snap = y.clone()
                stream.synchronize()
                _check_alias(out, x)
                _check_meta_unchanged(x, meta_a_before)
                _check_meta_unchanged(y, meta_b_before)
                _check_readonly_input(b_snap, y_bits_before, tol)
                _check_inplace_values(cand_snap, ref_snap, orig, tol)
                stream_checks += 1
            # Ordering trap on a non-default stream: fill_ then candidate then
            # clone are all queued on that stream; a stale/default-stream launch
            # would race with the fill and clone.
            stream = streams[0]
            x = torch.empty((256,), dtype=dtype, device=DEVICE)
            y = torch.empty((256,), dtype=dtype, device=DEVICE)
            with torch.cuda.stream(stream):
                x.fill_(1.5)
                y.fill_(0.5)
                orig = x.clone()
                y_orig = y.clone()
                out = candidate(x, y, alpha=alpha)
                snap = x.clone()
            stream.synchronize()
            _check_alias(out, x)
            expected = orig - y_orig * alpha
            _check_inplace_values(snap, expected, orig, tol)
            stream_checks += 1
            # A brand-new stream for each call.
            fresh_stream = torch.cuda.Stream(device=DEVICE_INDEX)
            with torch.cuda.stream(fresh_stream):
                xf = _make_base(dtype, (32,), 7600)
                yf = _make_base(dtype, (32,), 7601)
                of = xf.clone()
                yf0 = yf.clone()
                out = candidate(xf, yf, alpha=alpha)
                snap = xf.clone()
            fresh_stream.synchronize()
            _check_alias(out, xf)
            _check_inplace_values(snap, of - yf0 * alpha, of, tol)
            stream_checks += 1
        # Back on the default stream after non-default work.
        xd = _make_base(torch.float32, (64,), 7700)
        yd = _make_base(torch.float32, (64,), 7701)
        od = xd.clone()
        yd0 = yd.clone()
        out = candidate(xd, yd, alpha=alpha)
        torch.cuda.synchronize()
        _check_alias(out, xd)
        _check_inplace_values(xd, od - yd0 * alpha, od, tol_by_dtype[torch.float32])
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
    copy of the case inputs ``A``, ``B`` (and scalar ``alpha``) and the same
    full-call timing scope ``fn(A, B, alpha=alpha)``.  Each is verified once
    (``A`` matches the reference-run ``A`` within the frozen tolerance, returns
    the in-place ``A`` alias, ``B`` is unmodified), warmed up for the same wall
    time, then measured in ``TIMING_ROUNDS`` rounds of batched CUDA-event
    samples with the starting order rotated per round so no implementation is
    systematically favoured by order or clock drift.  Per-implementation
    latency is the median of the nine round samples.  ``baseline_ms`` is the
    per-case minimum over the pool baselines; controls never enter it.
    """
    import torch

    tol = case["tolerance"]
    expected_inputs = _clone_inputs(inputs)
    expected = reference_module.run(
        expected_inputs["A"], expected_inputs["B"], alpha=expected_inputs["alpha"]
    )

    cand_inputs = _clone_inputs(inputs)
    base_inputs = []
    for name, label, fn in baselines:
        base_inputs.append((name, label, fn, _clone_inputs(inputs)))
    control_inputs = []
    for name, label, fn in controls:
        control_inputs.append((name, label, fn, _clone_inputs(inputs)))

    cand_b_meta_before = _meta(cand_inputs["B"])
    cand_b_bits_before = _bits_of(cand_inputs["B"])
    out = candidate_run(
        cand_inputs["A"], cand_inputs["B"], alpha=cand_inputs["alpha"]
    )
    _check_alias(out, cand_inputs["A"])
    _check_meta_unchanged(cand_inputs["B"], cand_b_meta_before)
    _check_readonly_input(cand_inputs["B"], cand_b_bits_before, tol)
    _check_inplace_values(cand_inputs["A"], expected, inputs["A"], tol)
    for name, _label, fn, args in base_inputs:
        B_bits_before = _bits_of(args["B"])
        out = fn(args["A"], args["B"], alpha=args["alpha"])
        _check_alias(out, args["A"])
        _check_readonly_input(args["B"], B_bits_before, tol)
        _check_inplace_values(args["A"], expected, inputs["A"], tol)
    for name, _label, fn, args in control_inputs:
        B_bits_before = _bits_of(args["B"])
        out = fn(args["A"], args["B"], alpha=args["alpha"])
        _check_alias(out, args["A"])
        _check_readonly_input(args["B"], B_bits_before, tol)
        _check_inplace_values(args["A"], expected, inputs["A"], tol)
    torch.cuda.synchronize(DEVICE)

    impls = [("candidate", candidate_run, cand_inputs)]
    for name, _label, fn, args in base_inputs:
        impls.append((name, fn, args))
    for name, _label, fn, args in control_inputs:
        impls.append((name, fn, args))

    # Equal warmup wall time per implementation before any measurement.
    warmup_s = WARMUP_MS / 1000.0
    for _name, fn, args in impls:
        deadline = time.perf_counter() + warmup_s
        while time.perf_counter() < deadline:
            fn(args["A"], args["B"], alpha=args["alpha"])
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
                fn(args["A"], args["B"], alpha=args["alpha"])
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
        "provenance/generated_sub_rank1_bptr_t512.patched.py",
        "provenance/generated_sub_rank2_bptr_t512.patched.py",
        "provenance/generated_sub_rank3_bptr_t512.patched.py",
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
        schema="subtract___rtx5090.eval.preflight/v1",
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
        schema="subtract___rtx5090.eval/v1",
        operator=OP_NAME,
        gpu=torch.cuda.get_device_name(DEVICE_INDEX),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        reference=(
            "CUDA/PyTorch in-place A.sub_(B, alpha=alpha) "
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
                "per-case min(native A.sub_(B, alpha=alpha), native "
                "torch.subtract_(A, B, alpha=alpha), flag_gems subtract_)"
            ),
            control="torch.ops.aten.sub_.Tensor (timed, excluded from baseline_ms)",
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
