#!/usr/bin/env python3
"""Trusted task-mode evaluator for ``hardswish`` on RTX 5090 (CUDA).

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Contract
--------
``hardswish(x) -> out`` is an out-of-place activation: it returns a newly
allocated tensor with the same shape, dtype and device as ``x``; ``x`` is not
mutated (bit-identical before/after) and ``out`` neither aliases nor shares
storage with ``x``.  The output is dense (non-overlapping and dense).  Native
``F.hardswish`` output layout follows PyTorch's TensorIterator: for contiguous
and gappy-strided inputs it is contiguous, for dense non-contiguous inputs
(transpose, channels-last) it preserves dense strides, and size-1 dimensions
may be canonicalized.  This evaluator therefore requires dense output, and
requires contiguous output where the native reference output is contiguous;
dense non-contiguous output is accepted for dense-transpose and other exotic
dense layouts, and a candidate may also return contiguous dense output there.

Semantics follow the target PyTorch ``F.hardswish(x) = x * clamp(x + 3, 0, 6) / 6``
within the frozen per-case tolerance (fp16/bf16 atol=rtol=0.015, fp32
atol=rtol=0.0001, ``equal_nan=True``), which is the delivered contract
checker's comparison policy.  Values are not required to be bit-exact: the
fp32-staged Triton/FlagGems formula may differ in the last bit(s) from the
native ATen kernel, and signed zeros are not compared (native returns ``-0``
for ``x in [-3, 0)`` and ``x = -3``; ``+-0`` compare equal within tolerance).
In addition the NaN mask, infinity mask and signed infinities must match the
reference, covering ``hardswish(nan)=nan``, ``hardswish(+inf)=+inf``,
``hardswish(-inf)=nan`` (``-inf * 0``), ``x <= -3 -> 0``, ``x >= 3 -> x`` and
``-3 < x < 3 -> x*(x+3)/6``.  Non-contiguous views only read their logical
elements: the storage gaps between them stay bit-identical.  Empty tensors
return a new empty tensor, 0-d scalars and 0-d views are supported, and the
caller's current stream (including a non-default stream) is honoured.  The
frozen dtype scope is float16 / bfloat16 / float32 (``correctness.jsonl`` /
``timing.jsonl`` from the delivered ``hardswish`` contract).

Correctness is checked against the frozen delivered contract (18 cases +
``reference.py``, which calls out-of-place CUDA ``F.hardswish``) and against
supplementary layout, dtype, special-value, alignment, stream, gap-protection
and repeated-call checks.

Performance baseline
--------------------
The pinned performance baseline is a pool of full-call out-of-place
implementations (``baseline.py``, provenance in ``PROVENANCE.md`` /
``baseline-notes.md``):

1. ``native_functional`` — ``torch.nn.functional.hardswish(x)`` from torch
   2.14.1+cu130, the vendor CUDA ATen ``hardswish_kernel_cuda`` kernel (the
   CUDA/cuDNN-class high-performance counterpart; cuDNN 9.24 exposes no
   callable/PyTorch hardswish API or binding, recorded in ``CUDNN_UNAVAILABLE``).
2. ``native_c_nn`` — ``torch._C._nn.hardswish(x)`` from the same stack, which
   calls the same ATen CUDA kernel through the C++ binding.
3. ``native_aten`` — ``torch.ops.aten.hardswish(x)`` from the same stack, which
   dispatches to the same ATen CUDA kernel through the OpOverload entry.
4. ``flag_gems`` — pinned FlagGems commit
   ``28edd388faff9e982e7fbb3a196e54a2eda30e59`` ``ops/hardswish.py``
   ``hardswish`` full-call adapter (``x.contiguous()`` + ``torch.empty_like`` +
   ``hardswish_kernel``); upstream hardswish supports non-contiguous inputs, so
   all layouts are supported.

``native_nn_module`` / ``native_aten_out`` are timed for transparency but never
enter ``baseline_ms``.  Candidate and baselines are timed as full Python calls
in the same process, stream and clock state, interleaved back-to-back; per-case
``baseline_ms = min(native_functional_ms, native_c_nn_ms, native_aten_ms,
flag_gems_ms)``; ``score`` is the geometric mean of ``baseline_ms / cand_ms``
over the 12 frozen ``timing.jsonl`` cases.  All 12 timing cases are contiguous,
so every baseline entry is validated and timed on every timing case.  All
device work in the candidate must be Triton (gate strict_triton).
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
OP_NAME = "hardswish"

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
EXPECTED_OFFICIAL = 18
EXPECTED_SUPPLEMENTARY = 63
EXPECTED_CONTRACT = 8
EXPECTED_TIMING = 12

BASELINE_POLICY = (
    "All four pinned baseline pool entries (native_functional F.hardswish, "
    "native_c_nn torch._C._nn.hardswish, native_aten torch.ops.aten.hardswish, "
    "FlagGems 28edd388 hardswish) must pass all 18 official correctness cases "
    "under the out-of-place contract. Upstream FlagGems hardswish handles "
    "non-contiguous inputs via x.contiguous(), so all layouts are supported; "
    "all 12 timing cases are contiguous."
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
    module = load_module("hardswish_candidate", path)
    if not hasattr(module, "run"):
        raise AttributeError("candidate must define run(x)")
    if not callable(module.run):
        raise AttributeError("candidate run must be callable")
    return module.run


def load_baseline():
    module = load_module("hardswish_baseline", HERE / "baseline.py")
    if not hasattr(module, "BASELINES"):
        raise AttributeError("baseline.py must define BASELINES")
    return module


def load_reference():
    return load_module("hardswish_reference", HERE / "reference.py")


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
                f"out-of-place call changed the input {key}: {before[key]} -> {after[key]}"
            )


def _make_base(dtype, shape, seed, device=DEVICE):
    import torch

    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator).to(device=device, dtype=dtype)


def _make_strided(dtype, shape, seed):
    """Gappy view ``base[..., 0]`` with sentinel gaps, like the frozen oracle."""
    import torch

    base = torch.full((*shape, 2), 37.0, dtype=dtype, device=DEVICE)
    base[..., 0] = _make_base(dtype, shape, seed)
    return base[..., 0]


def make_input(reference, case):
    """Build the frozen-case input exactly like the delivered oracle."""
    return reference.gen_inputs(case, DEVICE)["x"]


def storage_guards(inputs):
    """Sentinel-fill storage gaps of small views and snapshot them bitwise.

    Every storage position of a tensor that is *not* one of its logical
    elements is filled with a sentinel (37) and snapshotted bitwise.  This
    covers non-contiguous views (gappy slices, stride-2 slices, permuted rank>8
    views) and also contiguous views with a storage_offset (prefix/suffix
    gaps) and size-1 strided views.  The gaps must stay bit-identical after an
    out-of-place call.
    """
    import torch

    guards = []
    for name, tensor in inputs.items():
        if not isinstance(tensor, torch.Tensor) or tensor.numel() > 65536:
            continue
        if any(stride < 0 for stride in tensor.stride()):
            continue
        size = tensor.untyped_storage().nbytes() // tensor.element_size()
        if size == 0 or size > 262144:
            continue
        indices = torch.full(
            tuple(tensor.shape), tensor.storage_offset(), dtype=torch.int64
        )
        for dim, (length, stride) in enumerate(zip(tensor.shape, tensor.stride())):
            shape = [1] * tensor.ndim
            shape[dim] = length
            indices += torch.arange(length).reshape(shape) * stride
        occupied = torch.zeros(size, dtype=torch.bool)
        if indices.numel():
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


def _is_dense(t):
    """True when ``t`` is non-overlapping and dense (storage fully covered)."""
    import torch

    if t.numel() == 0:
        return True
    try:
        return bool(torch.ops.aten.is_non_overlapping_and_dense(t))
    except Exception:  # noqa: BLE001 - fall back to an equivalent own check
        pass
    pairs = [
        (int(size), int(stride))
        for size, stride in zip(t.shape, t.stride())
        if int(size) != 1
    ]
    pairs.sort(key=lambda item: item[1])
    expected = 1
    for size, stride in pairs:
        if stride != expected:
            return False
        expected *= size
    return True


def _check_reference_out(ref_out, ref_x, ref_orig_bits):
    """The oracle must be out-of-place and must not mutate its own input."""
    import torch

    if not isinstance(ref_out, torch.Tensor):
        raise AssertionError("reference oracle did not return a tensor")
    if (
        tuple(ref_out.shape) != tuple(ref_x.shape)
        or ref_out.dtype != ref_x.dtype
        or ref_out.device != ref_x.device
    ):
        raise AssertionError("reference oracle output metadata mismatch")
    if ref_out is ref_x or torch._C._is_alias_of(ref_out, ref_x):
        raise AssertionError("reference oracle output aliases its input")
    if ref_x.numel() > 0:
        if ref_out.data_ptr() == ref_x.data_ptr():
            raise AssertionError("reference oracle output reuses the input data pointer")
        if (
            ref_out.untyped_storage().data_ptr()
            == ref_x.untyped_storage().data_ptr()
        ):
            raise AssertionError("reference oracle output shares the input storage")
    if not _is_dense(ref_out):
        raise AssertionError(
            f"reference oracle output is not dense: stride {ref_out.stride()}"
        )
    if not torch.equal(_bits_of(ref_x), ref_orig_bits):
        raise AssertionError("reference oracle mutated its input")


def _check_out_tensor(out, x, ref_out=None):
    """Enforce the out-of-place output contract: fresh, dense, layout rule."""
    import torch

    if not isinstance(out, torch.Tensor):
        raise AssertionError("candidate did not return a tensor")
    if tuple(out.shape) != tuple(x.shape):
        raise AssertionError(
            f"output shape mismatch: {tuple(out.shape)} != {tuple(x.shape)}"
        )
    if out.dtype != x.dtype or out.device != x.device:
        raise AssertionError("output dtype/device mismatch")
    if out is x:
        raise AssertionError("candidate returned the input tensor itself")
    if torch._C._is_alias_of(out, x):
        raise AssertionError("candidate output aliases the input")
    if x.numel() > 0:
        if out.data_ptr() == x.data_ptr():
            raise AssertionError("candidate output reuses the input data pointer")
        if out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr():
            raise AssertionError("candidate output shares the input's storage")
    elif out.numel() == 0 and x.numel() > 0:
        if (
            out.untyped_storage().nbytes() > 0
            and out.untyped_storage().data_ptr()
            == x.untyped_storage().data_ptr()
        ):
            raise AssertionError("empty candidate output shares the input's storage")
    if not _is_dense(out):
        raise AssertionError(
            "candidate output is not dense (non-overlapping and dense): "
            f"shape={tuple(out.shape)} stride={out.stride()}"
        )
    if ref_out is not None:
        if not _is_dense(ref_out):
            raise AssertionError("reference output unexpectedly not dense")
        if ref_out.is_contiguous() and not out.is_contiguous():
            raise AssertionError(
                "candidate output must be contiguous where native F.hardswish output "
                f"is contiguous: got stride {out.stride()} for shape {tuple(out.shape)}"
            )
    elif x.is_contiguous() and not out.is_contiguous():
        raise AssertionError(
            f"contiguous input requires contiguous output, got stride {out.stride()}"
        )


def _check_outplace_values(out, ref_out, tolerance):
    """Tolerance ``assert_close`` + NaN/inf masks and signed-infinity equality.

    ``assert_close(equal_nan=True)`` enforces the frozen per-case atol/rtol and
    NaN positions, which is exactly the delivered contract checker's policy:
    hardswish is not bit-exact in the tolerance sense (the fp32-staged
    Triton/FlagGems formula may differ in the last bit(s) from the native ATen
    kernel), so non-NaN bits are deliberately NOT compared.  Signed zeros are
    not compared either: native returns ``-0`` for ``x in [-3, 0)`` and
    ``x = -3``, while a candidate may return ``+0``; ``+-0`` compare equal
    within tolerance and the delivered checker only uses tolerance.  The NaN
    mask, infinity mask and signed infinities must still match the reference
    (NaN payload/sign of the ATen kernel is unspecified and not compared).
    """
    import torch

    atol = float(tolerance.get("atol", 0.0))
    rtol = float(tolerance.get("rtol", 0.0))
    a = out.reshape(-1)
    r = ref_out.reshape(-1)
    torch.testing.assert_close(a, r, atol=atol, rtol=rtol, equal_nan=True)
    if not torch.equal(torch.isnan(a), torch.isnan(r)):
        raise AssertionError("NaN mask mismatch against the reference")
    if not torch.equal(torch.isinf(a), torch.isinf(r)):
        raise AssertionError("infinity mask mismatch against the reference")
    inf_ref = torch.isinf(r)
    if bool(inf_ref.any().item()):
        if not torch.equal(_signbit(a[inf_ref]), _signbit(r[inf_ref])):
            raise AssertionError("signed-infinity mismatch against the reference")


def _check_input_untouched(x, orig_bits):
    import torch

    if not torch.equal(_bits_of(x), orig_bits):
        raise AssertionError("input tensor was mutated (hardswish must be out-of-place)")


def _verify_one(reference, candidate, ref_x, cand_x, tolerance, expect_guards=None):
    """Run reference on ``ref_x`` and candidate on ``cand_x``; enforce contract."""
    import torch

    ref_orig = _bits_of(ref_x)
    orig = _bits_of(cand_x)
    meta_before = _meta(cand_x)
    guards = storage_guards({"x": cand_x})
    if expect_guards is True and not guards:
        raise AssertionError("expected storage guards for non-contiguous input")
    if expect_guards is False and guards:
        raise AssertionError("unexpected storage gaps for dense input")
    ref_out = reference.run(x=ref_x)
    torch.cuda.synchronize()
    _check_reference_out(ref_out, ref_x, ref_orig)
    out = candidate(x=cand_x)
    torch.cuda.synchronize()
    _gap_unchanged(guards)
    _check_meta_unchanged(cand_x, meta_before)
    _check_input_untouched(cand_x, orig)
    _check_out_tensor(out, cand_x, ref_out)
    _check_outplace_values(out, ref_out, tolerance)
    return out, ref_out, guards


def _resolve_boundary(dtype):
    """Exact ``-3``/``+3`` boundaries and their dtype nextafter neighbours."""
    import torch

    boundary = torch.tensor([-3.0, 3.0], dtype=dtype)
    lower = torch.nextafter(boundary, torch.full_like(boundary, -float("inf")))
    upper = torch.nextafter(boundary, torch.full_like(boundary, float("inf")))
    return (
        float(boundary[0].item()),
        float(boundary[1].item()),
        float(lower[0].item()),
        float(lower[1].item()),
        float(upper[0].item()),
        float(upper[1].item()),
    )


def _special_values(dtype):
    """Ordered hardswish special-value ladder as ``(name, float_value)`` pairs.

    Values are computed in ``dtype`` so nextafter neighbours, tiny/max/eps are
    the exact dtype-representable values; they are returned as Python floats
    and re-materialised with ``torch.tensor(..., dtype=dtype)``.
    """
    import torch

    info = torch.finfo(dtype)
    _, _, neg3_lo, pos3_lo, neg3_hi, pos3_hi = _resolve_boundary(dtype)
    return [
        ("pos_zero", 0.0),
        ("neg_zero", -0.0),
        ("nan", float("nan")),
        ("pos_inf", float("inf")),
        ("neg_inf", float("-inf")),
        ("neg1", -1.0),
        ("pos1", 1.0),
        ("neg_half", -0.5),
        ("pos_half", 0.5),
        ("neg1p5", -1.5),
        ("pos1p5", 1.5),
        ("neg2p5", -2.5),
        ("pos2p5", 2.5),
        ("neg3", -3.0),
        ("pos3", 3.0),
        ("neg3p5", -3.5),
        ("pos3p5", 3.5),
        ("na_neg3_lo", neg3_lo),
        ("na_neg3_hi", neg3_hi),
        ("na_pos3_lo", pos3_lo),
        ("na_pos3_hi", pos3_hi),
        ("tiny", float(info.tiny)),
        ("neg_tiny", -float(info.tiny)),
        ("max", float(info.max)),
        ("neg_max", -float(info.max)),
        ("eps", float(info.eps)),
        ("neg_eps", -float(info.eps)),
    ]


def _boundary_ladder(dtype):
    """Delivered checker boundary ladder as ordered ``(name, float_value)`` pairs.

    Matches ``check_semantics_pytorch.py`` for hardswish: the explicit boundary
    list followed by ``nextafter(boundary, -inf)``, the boundaries themselves
    and ``nextafter(boundary, +inf)`` for ``boundary = [-3, 3]``.
    """
    import torch

    info = torch.finfo(dtype)
    boundary_values = _resolve_boundary(dtype)
    neg3, pos3, neg3_lo, pos3_lo, neg3_hi, pos3_hi = boundary_values
    return [
        ("neg_inf", -float("inf")),
        ("neg_max", -float(info.max)),
        ("neg3p5", -3.5),
        ("neg3", neg3),
        ("neg2p5", -2.5),
        ("neg_zero", -0.0),
        ("pos_zero", 0.0),
        ("pos_half", 0.5),
        ("pos2p5", 2.5),
        ("pos3", pos3),
        ("pos3p5", 3.5),
        ("max", float(info.max)),
        ("pos_inf", float("inf")),
        ("nan", float("nan")),
        ("na_neg3_lo", neg3_lo),
        ("na_pos3_lo", pos3_lo),
        ("boundary_neg3", neg3),
        ("boundary_pos3", pos3),
        ("na_neg3_hi", neg3_hi),
        ("na_pos3_hi", pos3_hi),
    ]


_NEAR_ZERO_NAMES = frozenset(
    ("pos_zero", "neg_zero", "tiny", "neg_tiny", "eps", "neg_eps")
)


def _assert_hardswish_special_values(out, values, tolerance):
    """Explicit numerical assertions for hardswish special values/boundaries.

    ``values`` is an ordered sequence of ``(name, float_value)`` pairs.
    Semantics asserted per element:

    * NaN input -> NaN output;
    * ``+inf`` -> ``+inf``;
    * ``-inf`` -> NaN (``-inf * 0``);
    * ``|x|`` near zero or ``x <= -3`` -> output within ``atol`` of 0 (the
      zero's sign is not enforced: native returns ``-0`` for ``x < -3``);
    * ``x >= 3`` -> ``close(got, x)``;
    * ``-3 < x < 3`` -> ``close(got, x*(x+3)/6)``;

    where ``close(got, expected)`` is
    ``abs(got - expected) <= atol + rtol * abs(expected)`` with the case
    tolerance.

    Target PyTorch evaluates ``x * clamp(x + 3, 0, 6) / 6`` in fp32 (also for
    fp16/bf16 inputs) with the multiplication before the division.  For finite
    ``x > finfo(float32).max / 6`` (which includes bf16 and fp32 ``finfo.max``)
    the intermediate ``x * 6`` overflows to ``+inf``, so the target result is
    ``+inf`` instead of the mathematical identity ``x``; that exact target
    behaviour is accepted here.
    """
    import math
    import torch

    atol = float(tolerance.get("atol", 0.0))
    rtol = float(tolerance.get("rtol", 0.0))
    a = out.reshape(-1)
    if a.numel() != len(values):
        raise AssertionError(
            f"special-value output length {a.numel()} != expected {len(values)}"
        )

    def close(got, expected):
        return abs(got - expected) <= atol + rtol * abs(expected)

    for index, (name, value) in enumerate(values):
        got = float(a[index].item())
        if math.isnan(value):
            if not math.isnan(got):
                raise AssertionError(
                    f"hardswish({name}=nan) must be NaN, got {got}"
                )
            continue
        if math.isinf(value):
            if value > 0.0:
                if not (math.isinf(got) and got > 0.0):
                    raise AssertionError(
                        f"hardswish({name}=+inf) must be +inf, got {got}"
                    )
            else:
                if not math.isnan(got):
                    raise AssertionError(
                        f"hardswish({name}=-inf) must be NaN (-inf*0), got {got}"
                    )
            continue
        if name in _NEAR_ZERO_NAMES or value <= -3.0:
            if not close(got, 0.0):
                raise AssertionError(
                    f"hardswish({name}={value}) must be within atol of 0, got {got}"
                )
            continue
        if value >= 3.0:
            if value > float(torch.finfo(torch.float32).max) / 6.0:
                if not (math.isinf(got) and got > 0.0):
                    raise AssertionError(
                        f"hardswish({name}={value}) must overflow to +inf "
                        f"(target fp32 x*6 overflow), got {got}"
                    )
                continue
            expected = value
        else:
            expected = value * (value + 3.0) / 6.0
        if not close(got, expected):
            raise AssertionError(
                f"hardswish({name}={value}) = {got}, expected {expected} "
                f"(atol={atol}, rtol={rtol})"
            )


def _check_special_values_matrix(reference, candidate, dtype, values, tolerance, label):
    """Check special values flat and through a gapped ``base[..., 0]`` view.

    Compares the candidate against the reference with the case tolerance and
    runs the explicit hardswish-semantics assertions on both layouts.  Returns
    the number of storage guards created for the gapped view.
    """
    import torch

    cpu = torch.tensor([value for _name, value in values], dtype=dtype)
    x = cpu.to(DEVICE)
    orig = _bits_of(x)
    meta_before = _meta(x)
    ref_out = reference.run(x=x)
    torch.cuda.synchronize()
    _check_reference_out(ref_out, x, orig)
    out = candidate(x=x)
    torch.cuda.synchronize()
    _check_meta_unchanged(x, meta_before)
    _check_input_untouched(x, orig)
    _check_out_tensor(out, x, ref_out)
    _check_outplace_values(out, ref_out, tolerance)
    _assert_hardswish_special_values(out, values, tolerance)
    # Same special values through a strided view with sentinel gaps.
    base = torch.full((len(values), 2), 37.0, dtype=dtype, device=DEVICE)
    view = base[..., 0]
    view.copy_(cpu.to(DEVICE))
    orig_v = _bits_of(view)
    meta_v = _meta(view)
    guards = storage_guards({"x": view})
    if not guards:
        raise AssertionError(f"expected storage guards for {label} gapped view")
    ref_v = reference.run(x=view)
    torch.cuda.synchronize()
    _check_reference_out(ref_v, view, orig_v)
    out_v = candidate(x=view)
    torch.cuda.synchronize()
    _gap_unchanged(guards)
    _check_meta_unchanged(view, meta_v)
    _check_input_untouched(view, orig_v)
    _check_out_tensor(out_v, view, ref_v)
    _check_outplace_values(out_v, ref_v, tolerance)
    _assert_hardswish_special_values(out_v, values, tolerance)
    return len(guards)


# ---------------------------------------------------------------- correctness


def check_case(reference, case, suite, fn, label="candidate"):
    """Run one frozen-contract case with fresh inputs for reference and impl."""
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
        out, ref_out, guards = _verify_one(
            reference, fn, ref_in, cand_in, tolerance
        )
        row["passed"] = True
        row["storage_guards"] = len(guards)
        row["out_contiguous"] = bool(out.is_contiguous())
        row["out_dense"] = bool(_is_dense(out))
        row["out_stride"] = list(out.stride())
        row["ref_contiguous"] = bool(ref_out.is_contiguous())
        row["ref_stride"] = list(ref_out.stride())
        row["input_contiguous"] = bool(cand_in.is_contiguous())
    except Exception as exc:  # noqa: BLE001
        row["passed"] = False
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _tolerance_for(cases, dtype_name):
    for case in cases:
        if case.get("inputs", {}).get("spec", {}).get("dtype") == dtype_name:
            return case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
    return {"atol": 0.0, "rtol": 0.0, "equal_nan": True}


def run_fresh_stream(reference, candidate, cases, timing_cases):
    """Representative cases x 2 streams (current + non-default), fresh seeds."""
    import torch

    streams = [torch.cuda.current_stream(), torch.cuda.Stream(device=DEVICE_INDEX)]
    representative = {}
    for case in cases:
        spec = case.get("inputs", {}).get("spec", {})
        key = (
            spec.get("dtype", "unknown"),
            bool(spec.get("strided")),
            bool(spec.get("special")),
        )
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
                    ref_orig = _bits_of(ref_in)
                    orig = _bits_of(cand_in)
                    meta_before = _meta(cand_in)
                    guards = storage_guards({"x": cand_in})
                    ref_out = reference.run(x=ref_in)
                    out = candidate(x=cand_in)
                    # Snapshots are queued on the caller stream: if the
                    # candidate launched elsewhere, a global sync would hide it.
                    cand_snap = out.clone()
                    ref_snap = ref_out.clone()
                stream.synchronize()
                _gap_unchanged(guards)
                _check_meta_unchanged(cand_in, meta_before)
                _check_input_untouched(cand_in, orig)
                _check_reference_out(ref_out, ref_in, ref_orig)
                _check_out_tensor(out, cand_in, ref_out)
                _check_outplace_values(cand_snap, ref_snap, tolerance)
                row["passed"] = True
                row["storage_guards"] = len(guards)
                row["input_contiguous"] = bool(cand_in.is_contiguous())
            except Exception as exc:  # noqa: BLE001
                row["passed"] = False
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    return rows


def _additional_builders(dtype):
    """Builders for 7 layout kinds; each call returns a fresh tensor."""
    import torch

    def base():
        return _make_base(dtype, (9, 13), 91731)

    return {
        "empty": [lambda: torch.empty(0, dtype=dtype, device=DEVICE)],
        "scalar": [lambda: base()[0, 0].clone()],
        "offset": [lambda: base().flatten()[1:67]],
        "transpose": [
            lambda: base().t(),
            lambda: _make_base(dtype, (2, 3, 5, 7), 91733).to(
                memory_format=torch.channels_last
            ),
        ],
        "slice2d": [lambda: base()[1:8:2, 2:12:3]],
        "permuted3d": [
            lambda: base().flatten()[:72].reshape(3, 4, 6).permute(2, 0, 1),
            lambda: _make_base(dtype, (2,) * 8 + (6,), 91732)[..., ::2].permute(
                8, 7, 6, 5, 4, 3, 2, 1, 0
            ),
        ],
        "tail": [lambda: base().flatten()[:113]],
    }


def run_additional(reference, candidate, cases):
    """27 additional checks: 3 dtypes x 9 kinds (layout, alignment, special values)."""
    import torch

    rows = []
    for dtype_name in DTYPE_NAMES:
        dtype = getattr(torch, dtype_name)
        tolerance = _tolerance_for(cases, dtype_name)
        builders = _additional_builders(dtype)
        for kind in ADDITIONAL_LAYOUT_KINDS:
            row = {
                "case_id": f"additional-torch.{dtype_name}-{kind}",
                "suite": "supplementary",
                "check": "independent_layout_semantics",
            }
            try:
                subcases = 0
                guard_count = 0
                for builder in builders[kind]:
                    ref_x = builder()
                    cand_x = builder()
                    _out, _ref_out, guards = _verify_one(
                        reference, candidate, ref_x, cand_x, tolerance
                    )
                    subcases += 1
                    guard_count += len(guards)
                if kind in ("offset", "slice2d", "permuted3d", "tail") and guard_count == 0:
                    raise AssertionError(f"expected storage guards for {kind}")
                row["passed"] = True
                row["subcases"] = subcases
                row["storage_guards"] = guard_count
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
                orig = _bits_of(x)
                meta_before = _meta(x)
                prefix_before = _bits_of(base[:offset])
                suffix_before = _bits_of(base[offset + 1024 :])
                guards = storage_guards({"x": x})
                ref_out = reference.run(x=x)
                torch.cuda.synchronize()
                _check_reference_out(ref_out, x, orig)
                out = candidate(x=x)
                torch.cuda.synchronize()
                _gap_unchanged(guards)
                _check_meta_unchanged(x, meta_before)
                if not torch.equal(_bits_of(base[:offset]), prefix_before):
                    raise AssertionError(f"prefix gap modified at storage_offset {offset}")
                if not torch.equal(_bits_of(base[offset + 1024 :]), suffix_before):
                    raise AssertionError(f"suffix gap modified at storage_offset {offset}")
                _check_input_untouched(x, orig)
                _check_out_tensor(out, x, ref_out)
                _check_outplace_values(out, ref_out, tolerance)
                if x.storage_offset() != offset:
                    raise AssertionError("storage_offset changed")
            row.update(passed=True, offset_sequence=list(ALIGNMENT_OFFSETS), elements=1024)
        except Exception as exc:  # noqa: BLE001
            row["passed"] = False
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

        row = {
            "case_id": f"additional-torch.{dtype_name}-special-hardswish",
            "suite": "supplementary",
            "check": "special_hardswish_values",
        }
        try:
            values = _special_values(dtype)
            guard_count = _check_special_values_matrix(
                reference,
                candidate,
                dtype,
                values,
                tolerance,
                "special-hardswish",
            )
            row.update(
                passed=True,
                values=[str(value) for _name, value in values],
                value_names=[name for name, _value in values],
                storage_guards=guard_count,
                special_checks=(
                    "hardswish(nan)=nan, hardswish(+inf)=+inf, hardswish(-inf)=nan, "
                    "x<=-3 -> 0 (sign not enforced), x>=3 -> x, -3<x<3 -> "
                    "x*(x+3)/6, |x| near zero within atol of 0, including "
                    "nextafter(-3,+/-inf) and nextafter(3,+/-inf); flat + "
                    "gapped-view layouts"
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


# ------------------------------------------------------------ contract checks


def run_baseline_sanity(reference, baselines, cases):
    """Baseline sanity on the 18 official cases with the full contract checks.

    All four pinned pool entries (native_functional, native_c_nn, native_aten,
    flag_gems) support every official layout: upstream FlagGems hardswish
    normalises non-contiguous input via ``x.contiguous()`` and returns a
    contiguous output, which the delivered layout rule accepts for dense
    non-contiguous and gappy inputs.  Every baseline is therefore validated on
    all 18 cases, and no entry is expected to be unsupported.
    """
    rows = {name: [] for name, _label, _fn in baselines}
    for case in cases:
        spec = case.get("inputs", {}).get("spec", {})
        probe = make_input(reference, case)
        input_contiguous = bool(probe.is_contiguous())
        spec_strided = bool(spec.get("strided", False))
        for name, _label, fn in baselines:
            checked = check_case(reference, case, "baseline_sanity", fn, label=name)
            checked["input_contiguous"] = input_contiguous
            checked["spec_strided"] = spec_strided
            checked["expected_unsupported"] = False
            checked["supported"] = True
            checked["status"] = "passed" if checked["passed"] else "failed"
            rows[name].append(checked)
    return rows


def _baseline_summary(baselines, baseline_rows, cases):
    """Per-baseline counts: supported passed, upstream-unsupported, failed."""
    by_baseline = {}
    for name, _label, _fn in baselines:
        rows = baseline_rows.get(name, [])
        supported_passed = sum(
            1 for row in rows if row.get("passed") and row.get("status") != "unsupported"
        )
        unsupported = sum(1 for row in rows if row.get("status") == "unsupported")
        failed = sum(1 for row in rows if not row.get("passed"))
        contiguous_rows = [row for row in rows if row.get("input_contiguous")]
        noncontiguous_rows = [row for row in rows if not row.get("input_contiguous")]
        strided_rows = [row for row in rows if row.get("spec_strided")]
        by_baseline[name] = {
            "passed": supported_passed + unsupported,
            "total": len(rows),
            "supported_passed": supported_passed,
            "unsupported": unsupported,
            "failed": failed,
            "input_contiguous_passed": sum(
                1
                for row in contiguous_rows
                if row.get("passed") and row.get("status") != "unsupported"
            ),
            "input_contiguous_total": len(contiguous_rows),
            "input_noncontiguous_supported_passed": sum(
                1
                for row in noncontiguous_rows
                if row.get("passed") and row.get("status") != "unsupported"
            ),
            "input_noncontiguous_unsupported": sum(
                1 for row in noncontiguous_rows if row.get("status") == "unsupported"
            ),
            "input_noncontiguous_total": len(noncontiguous_rows),
            "spec_strided_supported_passed": sum(
                1
                for row in strided_rows
                if row.get("passed") and row.get("status") != "unsupported"
            ),
            "spec_strided_unsupported": sum(
                1 for row in strided_rows if row.get("status") == "unsupported"
            ),
            "spec_strided_total": len(strided_rows),
        }
    return {
        "passed": sum(entry["passed"] for entry in by_baseline.values()),
        "total": sum(entry["total"] for entry in by_baseline.values()),
        "supported_passed": sum(
            entry["supported_passed"] for entry in by_baseline.values()
        ),
        "unsupported": sum(entry["unsupported"] for entry in by_baseline.values()),
        "failed": sum(entry["failed"] for entry in by_baseline.values()),
        "by_baseline": by_baseline,
        "policy": BASELINE_POLICY,
    }


def _baseline_sanity_ok(baseline_rows, baselines, cases):
    """full_passed gate for baseline sanity (see BASELINE_POLICY)."""
    names = [name for name, _label, _fn in baselines]
    required = ("native_functional", "native_c_nn", "native_aten", "flag_gems")
    for name in required:
        if name not in names:
            return False, f"baseline pool is missing required entry {name}"
    for name in required:
        rows = baseline_rows.get(name, [])
        if len(rows) != len(cases):
            return False, f"{name} official rows {len(rows)} != {len(cases)}"
        for row in rows:
            if row.get("status") == "unsupported":
                return False, f"{name} unexpectedly unsupported on {row.get('case_id')}"
            if not row.get("passed"):
                return False, f"{name} failed {row.get('case_id')}: {row.get('error')}"
    return True, None


def _check_contract_rows(reference, candidate, baselines, baseline_rows, cases):
    import torch

    rows = []

    def add(name, ok, error=None, **extra):
        row = {"case": name, "passed": bool(ok), "error": error}
        row.update(extra)
        rows.append(row)

    def tol_for(x):
        return _tolerance_for(cases, str(x.dtype).split(".")[-1])

    # 1. out-of-place alias, input untouched, dense output / layout rule
    try:
        layouts_built = 0
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            builders = {
                "contiguous": lambda dtype=dtype: _make_base(dtype, (7, 9), 7101),
                "transpose": lambda dtype=dtype: _make_base(dtype, (6, 8), 7103).t(),
                "channels_last": lambda dtype=dtype: _make_base(
                    dtype, (2, 3, 5, 7), 7104
                ).to(memory_format=torch.channels_last),
                "strided": lambda dtype=dtype: _make_strided(dtype, (6, 7), 7102),
            }
            for layout, builder in builders.items():
                ref_x = builder()
                cand_x = builder()
                _out, _ref_out, guards = _verify_one(
                    reference,
                    candidate,
                    ref_x,
                    cand_x,
                    tol_for(cand_x),
                    expect_guards=(layout == "strided"),
                )
                layouts_built += 1
        add(
            "outplace_alias_and_input_untouched",
            True,
            dtypes=3,
            layouts=layouts_built,
            note=(
                "output is a fresh dense tensor (contiguous where native F.hardswish "
                "is contiguous; dense non-contiguous allowed for dense transpose/"
                "channels-last); input bit-identical and metadata/gaps unchanged"
            ),
        )
    except Exception as exc:  # noqa: BLE001
        add("outplace_alias_and_input_untouched", False, f"{type(exc).__name__}: {exc}")

    # 2. repeated calls / no stale caching
    try:
        x = _make_base(torch.float32, (17, 33), 7200)
        orig = _bits_of(x)
        meta_before = _meta(x)
        ref_out = reference.run(x=x)
        torch.cuda.synchronize()
        _check_reference_out(ref_out, x, orig)
        out1 = candidate(x=x)
        torch.cuda.synchronize()
        _check_meta_unchanged(x, meta_before)
        _check_input_untouched(x, orig)
        _check_out_tensor(out1, x, ref_out)
        _check_outplace_values(out1, ref_out, tol_for(x))
        out2 = candidate(x=x)
        torch.cuda.synchronize()
        _check_meta_unchanged(x, meta_before)
        _check_input_untouched(x, orig)
        _check_out_tensor(out2, x, ref_out)
        _check_outplace_values(out2, ref_out, tol_for(x))
        if out2.data_ptr() == out1.data_ptr():
            raise AssertionError("candidate reused the same output buffer across calls")
        # Interleaved calls on distinct tensors must not reuse stale values.
        a = _make_base(torch.float32, (17, 33), 7201)
        b = _make_base(torch.float32, (17, 33), 7202)
        a0, b0 = _bits_of(a), _bits_of(b)
        ref_a = reference.run(x=a)
        ref_b = reference.run(x=b)
        torch.cuda.synchronize()
        out_a = candidate(x=a)
        out_b = candidate(x=b)
        torch.cuda.synchronize()
        _check_input_untouched(a, a0)
        _check_input_untouched(b, b0)
        _check_out_tensor(out_a, a, ref_a)
        _check_outplace_values(out_a, ref_a, tol_for(a))
        _check_out_tensor(out_b, b, ref_b)
        _check_outplace_values(out_b, ref_b, tol_for(b))
        if out_a.data_ptr() == out_b.data_ptr():
            raise AssertionError("distinct calls unexpectedly reused the same output buffer")
        # Repeated calls on a strided view keep gaps intact.
        view = _make_strided(torch.float32, (8, 9), 7203)
        view0 = _bits_of(view)
        meta_v = _meta(view)
        guards = storage_guards({"x": view})
        ref_v = reference.run(x=view)
        torch.cuda.synchronize()
        out_v1 = candidate(x=view)
        out_v2 = candidate(x=view)
        torch.cuda.synchronize()
        _gap_unchanged(guards)
        _check_meta_unchanged(view, meta_v)
        _check_input_untouched(view, view0)
        _check_out_tensor(out_v1, view, ref_v)
        _check_outplace_values(out_v1, ref_v, tol_for(view))
        _check_out_tensor(out_v2, view, ref_v)
        _check_outplace_values(out_v2, ref_v, tol_for(view))
        # Same shape/dtype after fresh allocations and dtype switches: a pointer
        # cache keyed only by address must not mis-handle the new tensor.
        for dtype, seed in (
            (torch.float32, 7210),
            (torch.float16, 7211),
            (torch.bfloat16, 7212),
        ):
            p1 = _make_base(dtype, (64,), seed)
            p1_0 = _bits_of(p1)
            ref_p1 = reference.run(x=p1)
            torch.cuda.synchronize()
            out_p1 = candidate(x=p1)
            torch.cuda.synchronize()
            _check_input_untouched(p1, p1_0)
            _check_out_tensor(out_p1, p1, ref_p1)
            _check_outplace_values(out_p1, ref_p1, tol_for(p1))
            del p1, out_p1
            p2 = _make_base(dtype, (64,), seed + 100)
            p2_0 = _bits_of(p2)
            ref_p2 = reference.run(x=p2)
            torch.cuda.synchronize()
            out_p2 = candidate(x=p2)
            torch.cuda.synchronize()
            _check_input_untouched(p2, p2_0)
            _check_out_tensor(out_p2, p2, ref_p2)
            _check_outplace_values(out_p2, ref_p2, tol_for(p2))
        # Refill after a call: a candidate caching values/results would return
        # stale data.
        x = _make_base(torch.float32, (256,), 7213)
        candidate(x=x)
        torch.cuda.synchronize()
        x.fill_(1.5)
        orig_refill = _bits_of(x)
        ref_refill = reference.run(x=x)
        torch.cuda.synchronize()
        out = candidate(x=x)
        torch.cuda.synchronize()
        _check_input_untouched(x, orig_refill)
        _check_out_tensor(out, x, ref_refill)
        _check_outplace_values(out, ref_refill, tol_for(x))
        expected_refill = 1.125
        got_refill = float(out.reshape(-1)[0].item())
        if abs(got_refill - expected_refill) > (
            tol_for(x)["atol"] + tol_for(x)["rtol"] * abs(expected_refill)
        ):
            raise AssertionError(
                f"refill hardswish(1.5) wrong: {got_refill} (expected 1.125)"
            )
        # Force allocator address reuse where possible; a plan cache keyed only
        # by input address must not mis-handle the new tensor.
        reuse_observed = False
        reuse_attempts = 0
        for attempt in range(32):
            reuse_attempts = attempt + 1
            first = _make_base(torch.float32, (128,), 7220 + attempt)
            first_ptr = first.data_ptr()
            first_0 = _bits_of(first)
            out_first = candidate(x=first)
            torch.cuda.synchronize()
            _check_input_untouched(first, first_0)
            del first, out_first
            second = _make_base(torch.float32, (128,), 7300 + attempt)
            if second.data_ptr() == first_ptr:
                reuse_observed = True
                second_0 = _bits_of(second)
                ref_second = reference.run(x=second)
                torch.cuda.synchronize()
                out_second = candidate(x=second)
                torch.cuda.synchronize()
                _check_input_untouched(second, second_0)
                _check_out_tensor(out_second, second, ref_second)
                _check_outplace_values(out_second, ref_second, tol_for(second))
                break
            del second
        cross_dtype_reuse = False
        for attempt in range(32):
            fp32 = _make_base(torch.float32, (128,), 7400 + attempt)
            fp32_ptr = fp32.data_ptr()
            del fp32
            fp16 = _make_base(torch.float16, (256,), 7500 + attempt)
            if fp16.data_ptr() == fp32_ptr:
                cross_dtype_reuse = True
                fp16_0 = _bits_of(fp16)
                ref_fp16 = reference.run(x=fp16)
                torch.cuda.synchronize()
                out_fp16 = candidate(x=fp16)
                torch.cuda.synchronize()
                _check_input_untouched(fp16, fp16_0)
                _check_out_tensor(out_fp16, fp16, ref_fp16)
                _check_outplace_values(out_fp16, ref_fp16, tol_for(fp16))
                break
            del fp16
        add(
            "repeated_calls_no_cache",
            True,
            calls_per_tensor=2,
            distinct_tensors=3,
            dtype_switch=True,
            refill_checked=True,
            refill_value=1.5,
            refill_expected=1.125,
            pointer_reuse_observed=reuse_observed,
            pointer_reuse_attempts=reuse_attempts,
            cross_dtype_pointer_reuse_observed=cross_dtype_reuse,
        )
    except Exception as exc:  # noqa: BLE001
        add("repeated_calls_no_cache", False, f"{type(exc).__name__}: {exc}")

    # 3. strided views: gaps stay bit-identical, only logical elements are read
    try:
        subcases = 0
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            # (a) interleaved last-dim gap: base[..., 0]
            view = _make_strided(dtype, (5, 7), 7300)
            _verify_one(
                reference,
                candidate,
                _make_strided(dtype, (5, 7), 7300),
                view,
                tol_for(view),
                expect_guards=True,
            )
            subcases += 1
            # (b) 1-D stride-2 view
            base1 = torch.full((257,), 37.0, dtype=dtype, device=DEVICE)
            view1 = base1[1::2]
            view1.copy_(_make_base(dtype, (128,), 7301))
            ref1 = _make_strided(dtype, (128,), 7301)
            _verify_one(
                reference, candidate, ref1, view1, tol_for(view1), expect_guards=True
            )
            subcases += 1
            # (c) 2-D gappy slice with storage_offset
            base2 = torch.full((10, 11), 37.0, dtype=dtype, device=DEVICE)
            base2[1:8:2, 2:10:2] = _make_base(dtype, (4, 4), 7302)
            view2 = base2[1:8:2, 2:10:2]
            ref2 = torch.full((10, 11), 37.0, dtype=dtype, device=DEVICE)
            ref2[1:8:2, 2:10:2] = _make_base(dtype, (4, 4), 7302)
            _verify_one(
                reference,
                candidate,
                ref2[1:8:2, 2:10:2],
                view2,
                tol_for(view2),
                expect_guards=True,
            )
            subcases += 1
            # (d) dense transpose (no gaps, dense non-contiguous output allowed)
            transposed = _make_base(dtype, (6, 8), 7303).t()
            _verify_one(
                reference,
                candidate,
                _make_base(dtype, (6, 8), 7303).t(),
                transposed,
                tol_for(transposed),
                expect_guards=False,
            )
            subcases += 1
            # (e) unaligned storage_offset + stride 2
            base3 = torch.full((600,), 37.0, dtype=dtype, device=DEVICE)
            view3 = base3[3 : 3 + 2 * 256 : 2]
            view3.copy_(_make_base(dtype, (256,), 7304))
            ref3 = torch.full((600,), 37.0, dtype=dtype, device=DEVICE)
            ref3[3 : 3 + 2 * 256 : 2] = _make_base(dtype, (256,), 7304)
            _verify_one(
                reference,
                candidate,
                ref3[3 : 3 + 2 * 256 : 2],
                view3,
                tol_for(view3),
                expect_guards=True,
            )
            subcases += 1
            # (f) channels-last dense non-contiguous
            channels_last = _make_base(dtype, (2, 3, 5, 7), 7305).to(
                memory_format=torch.channels_last
            )
            _verify_one(
                reference,
                candidate,
                _make_base(dtype, (2, 3, 5, 7), 7305).to(
                    memory_format=torch.channels_last
                ),
                channels_last,
                tol_for(channels_last),
                expect_guards=False,
            )
            subcases += 1
        add("strided_gap_protection", True, dtypes=3, layouts=6, subcases=subcases)
    except Exception as exc:  # noqa: BLE001
        add("strided_gap_protection", False, f"{type(exc).__name__}: {exc}")

    # 4. hardswish special values and the delivered boundary ladder
    try:
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            dtype_name = str(dtype).split(".")[-1]
            tolerance = _tolerance_for(cases, dtype_name)
            values = _special_values(dtype)
            guard_count = _check_special_values_matrix(
                reference, candidate, dtype, values, tolerance, "special-values"
            )
            ladder = _boundary_ladder(dtype)
            ladder_guard_count = _check_special_values_matrix(
                reference, candidate, dtype, ladder, tolerance, "boundary-ladder"
            )
            if guard_count == 0 or ladder_guard_count == 0:
                raise AssertionError("expected gapped-view storage guards")
        add(
            "special_values_and_boundaries",
            True,
            dtypes=3,
            special_values=len(_special_values(torch.float32)),
            boundary_ladder=len(_boundary_ladder(torch.float32)),
            layouts=("flat", "gapped-view"),
            note=(
                "hardswish(nan)=nan, hardswish(+inf)=+inf, hardswish(-inf)=nan, "
                "x<=-3 -> 0 (+-0 accepted), x>=3 -> x, -3<x<3 -> x*(x+3)/6, "
                "|x| near zero within atol of 0; tolerance assert_close plus NaN "
                "mask, infinity mask and signed-infinity equality; delivered "
                "boundary ladder [-inf, -finfo.max, -3.5, -3, -2.5, -0., 0., 0.5, "
                "2.5, 3., 3.5, finfo.max, +inf, nan] + nextafter(-3,+/-inf), -3, "
                "3, nextafter(3,+/-inf) flat and through a gapped base[..., 0] view"
            ),
        )
    except Exception as exc:  # noqa: BLE001
        add("special_values_and_boundaries", False, f"{type(exc).__name__}: {exc}")

    # 5. empty tensors and 0-d scalars / scalar views
    try:
        empty_shapes = ((0,), (0, 5), (2, 0, 3), (0, 0))
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            tolerance = _tolerance_for(cases, str(dtype).split(".")[-1])
            for shape in empty_shapes:
                x = torch.empty(shape, dtype=dtype, device=DEVICE)
                meta_before = _meta(x)
                orig = _bits_of(x)
                ref_out = reference.run(x=x)
                torch.cuda.synchronize()
                _check_reference_out(ref_out, x, orig)
                out = candidate(x=x)
                torch.cuda.synchronize()
                _check_meta_unchanged(x, meta_before)
                _check_input_untouched(x, orig)
                _check_out_tensor(out, x, ref_out)
                _check_outplace_values(out, ref_out, tolerance)
                if x.numel() != 0 or out.numel() != 0:
                    raise AssertionError("empty tensor changed numel")
            scalar = _make_base(dtype, (), 7300)
            orig = _bits_of(scalar)
            meta_before = _meta(scalar)
            ref_out = reference.run(x=scalar)
            torch.cuda.synchronize()
            _check_reference_out(ref_out, scalar, orig)
            out = candidate(x=scalar)
            torch.cuda.synchronize()
            _check_meta_unchanged(scalar, meta_before)
            _check_input_untouched(scalar, orig)
            _check_out_tensor(out, scalar, ref_out)
            _check_outplace_values(out, ref_out, tolerance)
            if tuple(out.shape) != ():
                raise AssertionError(f"0-d scalar produced shape {tuple(out.shape)}")
            # 0-d scalar view inside larger storage: gaps must stay untouched.
            base = torch.full((8,), 37.0, dtype=dtype, device=DEVICE)
            base[3] = 1.5
            prefix_before = _bits_of(base[:3])
            suffix_before = _bits_of(base[4:])
            view = base[3]
            orig = _bits_of(view)
            meta_before = _meta(view)
            guards = storage_guards({"x": view})
            ref_out = reference.run(x=view)
            torch.cuda.synchronize()
            _check_reference_out(ref_out, view, orig)
            out = candidate(x=view)
            torch.cuda.synchronize()
            _gap_unchanged(guards)
            _check_meta_unchanged(view, meta_before)
            if not torch.equal(_bits_of(base[:3]), prefix_before):
                raise AssertionError("0-d view call escaped into preceding storage")
            if not torch.equal(_bits_of(base[4:]), suffix_before):
                raise AssertionError("0-d view call escaped into following storage")
            _check_input_untouched(view, orig)
            _check_out_tensor(out, view, ref_out)
            _check_outplace_values(out, ref_out, tolerance)
            expected_view = 1.125
            got_view = float(out.reshape(-1)[0].item())
            if abs(got_view - expected_view) > (
                tolerance["atol"] + tolerance["rtol"] * abs(expected_view)
            ):
                raise AssertionError(
                    f"0-d view hardswish(1.5) wrong: {got_view} (expected 1.125)"
                )
        add(
            "empty_and_scalar",
            True,
            dtypes=3,
            empty_shapes=list(empty_shapes),
            scalar_views=True,
            scalar_view_value=1.5,
            scalar_view_expected=1.125,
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
                orig = _bits_of(x)
                meta_before = _meta(x)
                prefix_before = _bits_of(base[:offset])
                suffix_before = _bits_of(base[offset + 1024 :])
                guards = storage_guards({"x": x})
                ref_out = reference.run(x=x)
                torch.cuda.synchronize()
                _check_reference_out(ref_out, x, orig)
                out = candidate(x=x)
                torch.cuda.synchronize()
                _gap_unchanged(guards)
                _check_meta_unchanged(x, meta_before)
                if offset and not torch.equal(_bits_of(base[:offset]), prefix_before):
                    raise AssertionError(f"prefix gap modified at storage_offset {offset}")
                if not torch.equal(_bits_of(base[offset + 1024 :]), suffix_before):
                    raise AssertionError(f"suffix gap modified at storage_offset {offset}")
                _check_input_untouched(x, orig)
                _check_out_tensor(out, x, ref_out)
                _check_outplace_values(out, ref_out, tol_for(x))
            # 2-D storage_offset + non-contiguous slice with gaps
            base2 = torch.full((8, 33), 37.0, dtype=dtype, device=DEVICE)
            view = base2[1:7, 0:31]
            view.copy_(_make_base(dtype, (6, 31), 7410))
            ref_base2 = torch.full((8, 33), 37.0, dtype=dtype, device=DEVICE)
            ref_view = ref_base2[1:7, 0:31]
            ref_view.copy_(_make_base(dtype, (6, 31), 7410))
            _verify_one(
                reference, candidate, ref_view, view, tol_for(view), expect_guards=True
            )
            # unaligned storage_offset + stride 2
            base3 = torch.full((2112,), 37.0, dtype=dtype, device=DEVICE)
            view3 = base3[3 : 3 + 2 * 1024 : 2]
            view3.copy_(_make_base(dtype, (1024,), 7420))
            ref_base3 = torch.full((2112,), 37.0, dtype=dtype, device=DEVICE)
            ref_view3 = ref_base3[3 : 3 + 2 * 1024 : 2]
            ref_view3.copy_(_make_base(dtype, (1024,), 7420))
            _verify_one(
                reference,
                candidate,
                ref_view3,
                view3,
                tol_for(view3),
                expect_guards=True,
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
            for index, stream in enumerate(streams * 2):
                with torch.cuda.stream(stream):
                    x = _make_base(dtype, (8, 17), 7500 + index)
                    orig = _bits_of(x)
                    meta_before = _meta(x)
                    ref_out = reference.run(x=x)
                    out = candidate(x=x)
                    cand_snap = out.clone()
                    ref_snap = ref_out.clone()
                stream.synchronize()
                _check_meta_unchanged(x, meta_before)
                _check_input_untouched(x, orig)
                _check_out_tensor(out, x, ref_out)
                _check_outplace_values(cand_snap, ref_snap, tol_for(x))
                stream_checks += 1
            stream = streams[0]
            x = torch.empty((256,), dtype=dtype, device=DEVICE)
            with torch.cuda.stream(stream):
                x.fill_(1.5)
                orig = _bits_of(x)
                ref_out = reference.run(x=x)
                out = candidate(x=x)
                cand_snap = out.clone()
                ref_snap = ref_out.clone()
            stream.synchronize()
            _check_input_untouched(x, orig)
            _check_out_tensor(out, x, ref_out)
            _check_outplace_values(cand_snap, ref_snap, tol_for(x))
            if abs(float(cand_snap.reshape(-1)[0].item()) - 1.125) > 1e-4:
                raise AssertionError(
                    "ordering trap hardswish(1.5) must be 1.125"
                )
            stream_checks += 1
            fresh_stream = torch.cuda.Stream(device=DEVICE_INDEX)
            with torch.cuda.stream(fresh_stream):
                xf = _make_base(dtype, (32,), 7600)
                orig = _bits_of(xf)
                ref_out = reference.run(x=xf)
                out = candidate(x=xf)
                cand_snap = out.clone()
                ref_snap = ref_out.clone()
            fresh_stream.synchronize()
            _check_input_untouched(xf, orig)
            _check_out_tensor(out, xf, ref_out)
            _check_outplace_values(cand_snap, ref_snap, tol_for(xf))
            stream_checks += 1
        xd = _make_base(torch.float32, (64,), 7700)
        orig = _bits_of(xd)
        ref_out = reference.run(x=xd)
        out = candidate(x=xd)
        torch.cuda.synchronize()
        _check_input_untouched(xd, orig)
        _check_out_tensor(out, xd, ref_out)
        _check_outplace_values(out, ref_out, tol_for(xd))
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

    # 8. baseline sanity: all four pool baselines pass all 18 official cases
    try:
        ok, reason = _baseline_sanity_ok(baseline_rows, baselines, cases)
        if not ok:
            raise AssertionError(reason)
        summary = _baseline_summary(baselines, baseline_rows, cases)["by_baseline"]
        add(
            "baseline_sanity",
            True,
            passed_by_baseline={
                name: summary[name]["passed"] for name in summary
            },
            supported_by_baseline={
                name: summary[name]["supported_passed"] for name in summary
            },
            unsupported_by_baseline={
                name: summary[name]["unsupported"] for name in summary
            },
            failed_by_baseline={name: summary[name]["failed"] for name in summary},
            total=len(cases),
            flag_gems_official_passed=summary["flag_gems"]["supported_passed"],
            flag_gems_official_total=summary["flag_gems"]["total"],
            flag_gems_unsupported=summary["flag_gems"]["unsupported"],
            flag_gems_failed=summary["flag_gems"]["failed"],
            flag_gems_contiguous_passed=summary["flag_gems"]["input_contiguous_passed"],
            flag_gems_contiguous_total=summary["flag_gems"]["input_contiguous_total"],
            flag_gems_noncontiguous_passed=summary["flag_gems"][
                "input_noncontiguous_supported_passed"
            ],
            flag_gems_noncontiguous_unsupported=summary["flag_gems"][
                "input_noncontiguous_unsupported"
            ],
            flag_gems_noncontiguous_total=summary["flag_gems"][
                "input_noncontiguous_total"
            ],
            flag_gems_spec_strided_passed=summary["flag_gems"][
                "spec_strided_supported_passed"
            ],
            flag_gems_spec_strided_unsupported=summary["flag_gems"][
                "spec_strided_unsupported"
            ],
            flag_gems_spec_strided_total=summary["flag_gems"]["spec_strided_total"],
            note=BASELINE_POLICY,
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
    copy of the case input and the same full-call timing scope.  Each is
    verified once against the reference, warmed up for the same wall time,
    then measured in ``TIMING_ROUNDS`` rounds of batched CUDA-event samples
    with the starting order rotated per round so no implementation is
    systematically favoured by order or clock drift.  Per-implementation
    latency is the median of the nine round samples.  ``baseline_ms`` is the
    per-case minimum over the pool baselines; controls never enter it.
    """
    import torch

    tol = case["tolerance"]
    expected_inputs = {
        k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()
    }
    expected = reference_module.run(**expected_inputs)
    torch.cuda.synchronize()

    cand_inputs = {
        k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()
    }
    base_inputs = []
    for name, label, fn in baselines:
        base_inputs.append(
            (
                name,
                label,
                fn,
                {
                    k: (v.clone() if torch.is_tensor(v) else v)
                    for k, v in inputs.items()
                },
            )
        )
    control_inputs = []
    for name, label, fn in controls:
        control_inputs.append(
            (
                name,
                label,
                fn,
                {
                    k: (v.clone() if torch.is_tensor(v) else v)
                    for k, v in inputs.items()
                },
            )
        )

    def validate(name, fn, args):
        before = _bits_of(args["x"])
        out = fn(**args)
        torch.cuda.synchronize()
        _check_input_untouched(args["x"], before)
        _check_out_tensor(out, args["x"], expected)
        _check_outplace_values(out, expected, tol)

    validate("candidate", candidate_run, cand_inputs)
    for name, _label, fn, args in base_inputs:
        validate(name, fn, args)
    for name, _label, fn, args in control_inputs:
        validate(name, fn, args)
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
            fn(**args)
    torch.cuda.synchronize(DEVICE)

    iters = _timing_iters(inputs["x"].numel())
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
    for name, value in medians.items():
        if not math.isfinite(value) or value <= 0.0:
            raise AssertionError(f"non-positive/non-finite timing for {name}: {value}")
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
        "provenance/flag_gems_ops_hardswish.py",
        "provenance/flag_gems_ops_hardswish_.py",
        "provenance/flag_gems_test_hardswish.py",
        "provenance/flag_gems_commit.txt",
        "provenance/cudnn-ncu-analysis.md",
        "provenance/native_entries_probe.json",
        "provenance/upstream_import_failure.txt",
        "provenance/baseline_smoke.json",
    )
    return {name: sha256_file(HERE / name) for name in names if (HERE / name).exists()}


def _device_info():
    import torch

    return {
        "gpu": torch.cuda.get_device_name(DEVICE_INDEX),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }


def _flag_gems_support(baseline_rows, baselines):
    names = [name for name, _label, _fn in baselines]
    if "flag_gems" not in names:
        return {}
    summary = _baseline_summary(baselines, baseline_rows, [])["by_baseline"][
        "flag_gems"
    ]
    rows = baseline_rows.get("flag_gems", [])
    return {
        "upstream_commit": "28edd388faff9e982e7fbb3a196e54a2eda30e59",
        "contiguous_only": False,
        "all_layouts_supported": True,
        "official_passed": summary["supported_passed"],
        "official_total": summary["total"],
        "official_spec_contiguous": sum(
            1 for row in rows if not row.get("spec_strided")
        ),
        "official_spec_strided": summary["spec_strided_total"],
        "official_input_contiguous": summary["input_contiguous_total"],
        "official_input_noncontiguous": summary["input_noncontiguous_total"],
        "spec_strided_physically_contiguous": sum(
            1
            for row in rows
            if row.get("spec_strided") and row.get("input_contiguous")
        ),
        "spec_strided_supported_passed": summary["spec_strided_supported_passed"],
        "spec_strided_unsupported": summary["spec_strided_unsupported"],
        "input_contiguous_passed": summary["input_contiguous_passed"],
        "input_noncontiguous_passed": summary[
            "input_noncontiguous_supported_passed"
        ],
        "input_noncontiguous_unsupported": summary["input_noncontiguous_unsupported"],
        "supported_passed": summary["supported_passed"],
        "unsupported": summary["unsupported"],
        "failed": summary["failed"],
        "note": BASELINE_POLICY,
    }


def _collect_failures(official, supplementary, contract, baseline_rows):
    failures = [row for row in official + supplementary if not row["passed"]]
    failures += [row for row in contract if not row["passed"]]
    for name, rows in baseline_rows.items():
        failures += [
            dict(row, suite=f"baseline_{name}")
            for row in rows
            if not row.get("passed")
        ]
    return failures


def _supplementary_breakdown(supplementary):
    return {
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
    }


def _check_summaries(official, supplementary, contract, baseline_summary, baseline_ok):
    def counts(rows):
        return {
            "passed": sum(1 for row in rows if row.get("passed")),
            "total": len(rows),
        }

    def check(rows):
        entry = counts(rows)
        entry["status"] = "passed" if entry["passed"] == entry["total"] else "failed"
        return entry

    baseline_check = {
        "status": "passed" if baseline_ok else "failed",
        "passed": baseline_summary["passed"],
        "total": baseline_summary["total"],
        "supported_passed": baseline_summary["supported_passed"],
        "unsupported": baseline_summary["unsupported"],
        "failed": baseline_summary["failed"],
        "by_baseline": baseline_summary["by_baseline"],
        "policy": baseline_summary["policy"],
    }
    return {
        "official": check(official),
        "supplementary": check(supplementary),
        "contract": check(contract),
        "baseline_sanity": baseline_check,
    }


def preflight(source_path, output_dir):
    import torch

    torch.set_num_threads(1)
    torch.cuda.set_device(DEVICE_INDEX)
    source_path = Path(source_path).resolve()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = _device_info()
    source_sha256 = sha256_file(source_path)
    result = {
        "schema": "hardswish_rtx5090.eval.preflight/v1",
        "operator": OP_NAME,
        "status": "FAILED",
        "passed": 0,
        "total": EXPECTED_OFFICIAL + EXPECTED_SUPPLEMENTARY + EXPECTED_CONTRACT,
        "source_sha256": source_sha256,
        "contract_identity": _contract_identity(),
        **device,
    }
    try:
        candidate_run = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate load failed: {type(exc).__name__}: {exc}"
        result["failed_cases"] = [
            {"case_id": None, "suite": "load", "error": result["error"]}
        ]
        (output_dir / "preflight.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf8",
        )
        print(json.dumps({"status": result["status"], "error": result["error"]}))
        return result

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
    baseline_ok, baseline_reason = _baseline_sanity_ok(baseline_rows, baselines, cases)
    baseline_summary = _baseline_summary(baselines, baseline_rows, cases)
    checks = _check_summaries(official, supplementary, contract, baseline_summary, baseline_ok)
    failures = _collect_failures(official, supplementary, contract, baseline_rows)
    passed = (
        sum(1 for row in official if row["passed"])
        + sum(1 for row in supplementary if row["passed"])
        + sum(1 for row in contract if row["passed"])
    )
    total = len(official) + len(supplementary) + len(contract)
    status = "PASSED" if (passed == total and baseline_ok) else "FAILED"
    result.update(
        status=status,
        passed=passed,
        total=total,
        official={"passed": checks["official"]["passed"], "total": len(official)},
        supplementary={
            "passed": checks["supplementary"]["passed"],
            "total": len(supplementary),
            **_supplementary_breakdown(supplementary),
        },
        contract_checks={
            "passed": checks["contract"]["passed"],
            "total": len(contract),
        },
        baseline_sanity=baseline_summary,
        flag_gems_support=_flag_gems_support(baseline_rows, baselines),
        checks=checks,
        failed_cases=failures,
        official_cases=official,
        supplementary_cases=supplementary,
        contract_rows=contract,
        baseline_rows=baseline_rows,
    )
    if not baseline_ok:
        result["baseline_error"] = baseline_reason
    (output_dir / "preflight.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "passed": result["passed"],
                "total": result["total"],
                "official": result["official"],
                "supplementary": result["supplementary"],
                "contract": result["contract_checks"],
                "baseline_sanity": {
                    "passed": baseline_summary["passed"],
                    "total": baseline_summary["total"],
                    "supported_passed": baseline_summary["supported_passed"],
                    "unsupported": baseline_summary["unsupported"],
                    "failed": baseline_summary["failed"],
                    "by_baseline": {
                        name: {
                            "passed": entry["passed"],
                            "total": entry["total"],
                            "supported_passed": entry["supported_passed"],
                            "unsupported": entry["unsupported"],
                            "failed": entry["failed"],
                        }
                        for name, entry in baseline_summary["by_baseline"].items()
                    },
                },
            }
        )
    )
    return result


def evaluate(source_path, output_dir):
    import torch

    torch.set_num_threads(1)
    torch.cuda.set_device(DEVICE_INDEX)
    source_path = Path(source_path).resolve()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = _device_info()
    source_sha256 = sha256_file(source_path)
    cases = read_jsonl(HERE / "correctness.jsonl")
    timing_cases = read_jsonl(HERE / "timing.jsonl")
    result = {
        "schema": "hardswish_rtx5090.eval/v1",
        "operator": OP_NAME,
        "status": "FAILED",
        "score": 0.0,
        "geo_mean": 0.0,
        "min_speedup": 0.0,
        "full_passed": False,
        "source_sha256": source_sha256,
        "contract_identity": _contract_identity(),
        **device,
    }
    try:
        candidate_run = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate load failed: {type(exc).__name__}: {exc}"
        result["failed_cases"] = [
            {"case_id": None, "suite": "load", "error": result["error"]}
        ]
        result["cases"] = []
        result["checks"] = {"task_evaluate": {"status": "failed"}}
        (output_dir / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf8",
        )
        print(json.dumps({"status": result["status"], "error": result["error"]}))
        return result

    baseline_module = load_baseline()
    reference_module = load_reference()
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
    baseline_ok, baseline_reason = _baseline_sanity_ok(baseline_rows, baselines, cases)
    baseline_summary = _baseline_summary(baselines, baseline_rows, cases)
    checks = _check_summaries(official, supplementary, contract, baseline_summary, baseline_ok)
    correctness_ok = all(
        row["passed"] for row in official + supplementary + contract
    ) and baseline_ok
    failures = _collect_failures(official, supplementary, contract, baseline_rows)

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
                speedup = baseline_ms / cand_ms
                if not math.isfinite(speedup) or speedup <= 0.0:
                    raise AssertionError(f"non-finite speedup: {speedup}")
                row.update(
                    status="PASSED",
                    speedup=speedup,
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
                speedups.append(speedup)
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
                    control_latencies_ms={},
                    log="skipped: correctness/contract/baseline sanity failed",
                )
            )

    timing_ok = (
        len(timing_rows) == EXPECTED_TIMING
        and all(row["status"] == "PASSED" for row in timing_rows)
    )
    geo = 0.0
    min_speedup = 0.0
    if speedups:
        geo = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
        min_speedup = min(speedups)
    full_passed = bool(correctness_ok and baseline_ok and timing_ok and speedups)
    score = geo if full_passed else 0.0
    worst = (
        min(timing_rows, key=lambda row: row.get("speedup") or 0.0)
        if timing_rows
        else None
    )
    result.update(
        reference=(
            "CUDA/PyTorch out-of-place F.hardswish(x) "
            "(reference.py == delivered oracle semantics)"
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
        status="PASSED" if full_passed else "FAILED",
        score=score,
        geo_mean=geo,
        min_speedup=min_speedup,
        worst_workload_uuid=worst["uuid"] if worst else None,
        correctness_passed=sum(
            1 for row in official + supplementary + contract if row["passed"]
        ),
        correctness_total=len(official) + len(supplementary) + len(contract),
        official_passed=checks["official"]["passed"],
        official_total=len(official),
        supplementary_passed=checks["supplementary"]["passed"],
        supplementary_total=len(supplementary),
        contract_passed=checks["contract"]["passed"],
        contract_total=len(contract),
        baseline_sanity=baseline_summary,
        flag_gems_support=_flag_gems_support(baseline_rows, baselines),
        timing_passed=sum(1 for row in timing_rows if row["status"] == "PASSED"),
        timing_total=len(timing_rows),
        full_passed=full_passed,
        cases=official,
        supplementary_cases=supplementary,
        contract_rows=contract,
        baseline_rows=baseline_rows,
        failed_cases=failures,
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
                "per-case min(native F.hardswish(x), native "
                "torch._C._nn.hardswish(x), native torch.ops.aten.hardswish(x), "
                "flag_gems 28edd388 hardswish(x))"
            ),
            control=(
                "torch.nn.Hardswish()(x) and "
                "torch.ops.aten.hardswish.out(x, out=torch.empty_like(x)) "
                "(timed, excluded from baseline_ms)"
            ),
            layout_rule=(
                "output must be a fresh dense (non-overlapping and dense) tensor; "
                "contiguous output required where native F.hardswish output is "
                "contiguous; exact stride equality not required"
            ),
            baseline_policy=BASELINE_POLICY,
        ),
        checks={
            "task_evaluate": {"status": "passed" if full_passed else "failed"},
            **checks,
        },
        reason=(
            "All frozen correctness, supplementary and contract checks passed; "
            "all four pinned baseline pool entries (native_functional "
            "F.hardswish, native_c_nn torch._C._nn.hardswish, native_aten "
            "torch.ops.aten.hardswish, FlagGems 28edd388 hardswish) passed all "
            "18 official cases; all 12 timing cases were measured against the "
            "per-case minimum of the 4-entry baseline pool."
            if full_passed
            else "Correctness/supplementary/contract/baseline sanity or timing "
            "failed; see cases, contract_rows, baseline_rows and per_workload."
        ),
        recorded_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    if not baseline_ok:
        result["baseline_error"] = baseline_reason
    (output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "score": result["score"],
                "geo_mean": result["geo_mean"],
                "min_speedup": result["min_speedup"],
                "correctness_passed": result["correctness_passed"],
                "correctness_total": result["correctness_total"],
                "timing_passed": result["timing_passed"],
                "timing_total": result["timing_total"],
                "full_passed": result["full_passed"],
                "baseline_sanity": {
                    "passed": baseline_summary["passed"],
                    "total": baseline_summary["total"],
                    "supported_passed": baseline_summary["supported_passed"],
                    "unsupported": baseline_summary["unsupported"],
                    "failed": baseline_summary["failed"],
                },
            }
        )
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preflight", "evaluate"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA device is required for the hardswish trusted task evaluator"
        )
    torch.cuda.set_device(DEVICE_INDEX)
    if args.action == "preflight":
        result = preflight(args.source, args.output)
        return 0 if result["status"] == "PASSED" else 1
    result = evaluate(args.source, args.output)
    return 0 if result["full_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
