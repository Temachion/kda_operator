#!/usr/bin/env python3
"""Trusted task-mode evaluator for ``_conj_physical`` on RTX 5090 (CUDA).

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Contract
--------
``_conj_physical(input)`` returns a **fresh** tensor (never aliasing the input)
holding the physical conjugate of the input's *logical* value:

* real dtypes: an identity-but-fresh copy (``-0.0``/NaN payloads preserved);
* complex dtypes: real unchanged, imaginary sign flipped; when the input
  carries the lazy conjugate bit, the stored value is the conjugate of the
  logical value, so the operator returns the stored value unchanged
  (``conj(conj(x)) == x``) and the output has no conjugate bit;
* layout: dense inputs keep their strides (transposed / channels-last stay
  transposed / channels-last), non-dense inputs (gappy slices, expanded views)
  return a contiguous output, matching ATen ``empty_like(preserve_format)``.

Correctness is checked against the frozen delivered contract
(``correctness.jsonl`` 8 cases + ``reference.py``, which calls CUDA
``torch.ops.aten._conj_physical``) and against supplementary layout, dtype,
special-value, alignment, stream, conjugate-bit and non-aliasing checks.  The
supplementary value checks are bit-exact against the CUDA ATen oracle (copy and
sign-flip are exact operations); the frozen contract cases use each case's
frozen ``atol``/``rtol`` tolerance.

Performance baseline
--------------------
The pinned performance baseline is a pool of two full-call implementations
(``baseline.py``, provenance in ``baseline-notes.md``):

1. ``native_aten_cuda`` — ``torch.ops.aten._conj_physical`` (ATen CUDA
   ``vectorized_elementwise_kernel``); the CUDA/cuDNN-class vendor baseline.
   cuDNN 9.24 exposes no ``_conj_physical``/conjugate API, so no cuDNN kernel
   exists to time; this gap is recorded in the result and notes.
2. ``flag_gems_28edd388`` — FlagGems ``_conj_physical`` full-call adapter
   (``copy_`` materialisation for real inputs; interleaved pair
   ``conj_physical_kernel`` with pinned ``BLOCK_SIZE=2048, num_warps=8`` for
   complex inputs).

Baseline and candidate are timed as **full calls** from the Python entry point,
in the same process, stream and clock state, interleaved back-to-back
(C-native-flag_gems repeated).  ``baseline_ms`` is the per-case minimum over
the timed baseline pool.  ``score`` = geometric mean of ``baseline_ms /
cand_ms`` over the six frozen ``timing.jsonl`` cases; ``min_speedup`` is the
worst case.  The native ATen oracle is measured as the vendor baseline, not as
a separate excluded oracle.

Only tensor metadata and host-side scheduling may appear outside the candidate;
all device work must be Triton (reviewed separately, gate is strict_triton).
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
OP_NAME = "_conj_physical"

WARMUP_MS = 1000
BENCHMARK_MS = 100
NUM_TRIALS = 3
TIMING_REPEATS_CAP = 20000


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
    module = load_module("conj_candidate", path)
    if not hasattr(module, "run"):
        raise AttributeError("candidate must define run(input)")
    return module.run


def load_baseline():
    module = load_module("conj_baseline", HERE / "baseline.py")
    if not hasattr(module, "BASELINES"):
        raise AttributeError("baseline.py must define BASELINES")
    return module


def load_reference():
    return load_module("conj_reference", HERE / "reference.py")


def bit_view(tensor):
    """Return a bit-pattern view (contiguous) for exact value comparisons."""
    import torch

    if tensor.is_complex():
        tensor = torch.view_as_real(tensor)
    if tensor.dtype == torch.bool:
        return tensor
    if tensor.dtype == torch.float16 or tensor.dtype == torch.bfloat16:
        return tensor.contiguous().view(torch.int16)
    if tensor.dtype == torch.float32:
        return tensor.contiguous().view(torch.int32)
    if tensor.dtype == torch.float64:
        return tensor.contiguous().view(torch.int64)
    if tensor.dtype == torch.complex32:
        return torch.view_as_real(tensor).contiguous().view(torch.int16)
    return tensor.contiguous()


def exact_bits_equal(actual, expected):
    """Bit-exact comparison of values, treating NaN payload/sign as don't-care.

    The CUDA ATen oracle itself differs between CPU and GPU on the sign bit of
    a NaN imaginary lane for complex128, so NaN payload/sign is not part of the
    semantic contract (the frozen tolerances use ``equal_nan=True``).  NaN
    positions must still match the NaN mask, and every non-NaN value (including
    ``-0.0``) must match its bit pattern exactly.
    """
    import torch

    if actual.is_complex():
        ar = torch.view_as_real(actual)
        er = torch.view_as_real(expected)
        for lane in (0, 1):
            a = ar[..., lane]
            e = er[..., lane]
            finite = ~torch.isnan(a)
            if not torch.equal(torch.isnan(a), torch.isnan(e)):
                return False
            if not torch.equal(bit_view(a)[finite], bit_view(e)[finite]):
                return False
        return True
    finite = ~torch.isnan(actual)
    if not torch.equal(torch.isnan(actual), torch.isnan(expected)):
        return False
    return torch.equal(bit_view(actual)[finite], bit_view(expected)[finite])


def check_value(actual, expected, tolerance, label="", exact_bits=False):
    import torch

    assert isinstance(actual, torch.Tensor), f"{label} output is not a tensor"
    assert actual.shape == expected.shape, f"{label} shape {actual.shape} != {expected.shape}"
    assert actual.dtype == expected.dtype, f"{label} dtype {actual.dtype} != {expected.dtype}"
    assert actual.device == expected.device, f"{label} device {actual.device} != {expected.device}"
    assert not actual.is_conj(), f"{label} conjugate bit leaked into output"
    assert not actual.is_neg(), f"{label} negative bit leaked into output"
    assert actual.stride() == expected.stride(), (
        f"{label} stride {actual.stride()} != {expected.stride()}"
    )
    if exact_bits:
        assert exact_bits_equal(actual, expected), f"{label} bit pattern differs"
        return
    assert torch.equal(torch.isnan(actual), torch.isnan(expected)), f"{label} NaN mask differs"
    torch.testing.assert_close(
        actual, expected, atol=tolerance["atol"], rtol=tolerance["rtol"], equal_nan=True
    )


def storage_guards(inputs):
    """Sentinel every element of a small non-contiguous view's storage that the
    view does not address, so an out-of-view write is detected."""
    import torch

    guards = []
    for name, tensor in inputs.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        if tensor.numel() == 0 or tensor.numel() > 65536:
            continue
        size = tensor.untyped_storage().nbytes() // tensor.element_size()
        if size > 262144 or any(s < 0 for s in tensor.stride()):
            continue
        index = torch.full(tuple(tensor.shape), tensor.storage_offset(), dtype=torch.int64)
        for axis, (n, stride) in enumerate(zip(tensor.shape, tensor.stride())):
            shape = [1] * tensor.ndim
            shape[axis] = n
            index += torch.arange(n).reshape(shape) * stride
        occupied = torch.zeros(size, dtype=torch.bool)
        occupied[index.flatten()] = True
        gap = (~occupied).to(tensor.device)
        if not gap.any().item():
            continue
        storage = torch.as_strided(tensor, (size,), (1,), storage_offset=0)
        storage[gap] = True if tensor.dtype == torch.bool else 37
        guards.append((name, storage, gap, storage[gap].clone()))
    return guards


# ---------------------------------------------------------------- correctness


def run_contract_cases(candidate_run, reference_module, cases):
    """Frozen correctness.jsonl cases: build with the oracle, compare against the
    CUDA ATen oracle, verify fresh output, layout parity and intact inputs."""
    import torch

    gen_inputs = reference_module.gen_inputs
    rows = []
    for case in cases:
        row = dict(case=case["name"], passed=False, check="frozen_correctness")
        try:
            ref_inputs = gen_inputs(copy.deepcopy(case), DEVICE)
            inputs = gen_inputs(copy.deepcopy(case), DEVICE)
            guards = storage_guards(inputs)
            input_before = inputs["input"].clone()
            expected = reference_module.run(**ref_inputs)
            actual = candidate_run(**inputs)
            torch.cuda.synchronize(DEVICE)
            for name, storage, gap, before in guards:
                assert torch.equal(storage[gap], before), f"wrote adjacent storage: {name}"
            torch.testing.assert_close(inputs["input"], input_before, atol=0, rtol=0, equal_nan=True)
            assert actual is not inputs["input"], "output is the input object"
            assert not torch._C._is_alias_of(actual, inputs["input"]), "output aliases input"
            check_value(actual, expected, case["tolerance"], case["name"])
            row["passed"] = True
        except Exception as error:
            row["error"] = type(error).__name__ + ": " + str(error)[:2000]
        rows.append(row)
    return rows


def _make_layout_input(kind, shape, dtype, generator):
    import torch

    if dtype.is_complex:
        base = torch.complex(
            torch.randn(shape, generator=generator, dtype=torch.float32),
            torch.randn(shape, generator=generator, dtype=torch.float32),
        ).to(dtype=dtype, device=DEVICE)
    elif dtype.is_floating_point:
        base = torch.randn(shape, generator=generator, dtype=torch.float32).to(
            dtype=dtype, device=DEVICE
        )
    elif dtype == torch.bool:
        base = torch.randint(0, 2, shape, generator=generator).to(device=DEVICE).bool()
    else:
        base = torch.randint(-9, 9, shape, generator=generator).to(dtype=dtype, device=DEVICE)
    if kind == "contiguous":
        return base
    if kind == "transposed":
        return base.transpose(-1, -2)
    if kind == "channels_last":
        return base.to(memory_format=torch.channels_last)
    if kind == "channels_last_3d":
        return base.to(memory_format=torch.channels_last_3d)
    if kind == "gappy":
        return base[..., ::2]
    if kind == "offset":
        return base.flatten()[3:3 + max(1, base.numel() // 2)]
    if kind == "tail":
        return base.flatten()[: max(1, base.numel() - 7)]
    if kind == "permuted3d":
        flat = base.flatten()
        n = flat.numel()
        dims = None
        for d0 in range(1, n + 1):
            if n % d0:
                continue
            for d1 in range(1, n // d0 + 1):
                if (n // d0) % d1 == 0:
                    dims = (d0, d1, n // (d0 * d1))
                    break
            if dims is not None:
                break
        return flat.view(dims).permute(2, 0, 1)
    if kind == "expanded":
        return base[:1].expand(base.shape[0], *base.shape[1:])
    if kind == "rank9":
        flat = base.flatten()
        n = flat.numel()
        # pad to a rank-9 tensor with a non-contiguous leading transpose
        dims = [2] * 9
        total = 2 ** 9
        if n < total:
            flat = torch.cat([flat, flat[: total - n]])
        return flat[:total].view(dims).permute(1, 0, 2, 3, 4, 5, 6, 7, 8)
    raise AssertionError(kind)


def run_supplementary(candidate_run, reference_module):
    """Layout, dtype, exact-bit, alignment, stream, conjugate-bit and alias checks."""
    import torch

    rows = []

    def record(name, check, fn):
        row = dict(case=name, passed=False, check=check)
        try:
            fn()
            row["passed"] = True
        except Exception as error:
            import traceback

            row["error"] = (
                type(error).__name__ + ": " + str(error)[:2000]
                + " || " + traceback.format_exc()[-800:]
            )
        rows.append(row)

    def compare_exact(labels, x, require_fresh=True):
        expected = torch.ops.aten._conj_physical(x)
        input_before = x.clone()
        actual = candidate_run(x)
        torch.cuda.synchronize(DEVICE)
        if require_fresh and x.numel() > 0:
            assert actual is not x, f"{labels}: output is the input object"
            assert not torch._C._is_alias_of(actual, x), f"{labels}: output aliases input"
            assert actual.data_ptr() != x.data_ptr(), f"{labels}: output shares data_ptr"
            assert actual.untyped_storage().data_ptr() != x.untyped_storage().data_ptr(), (
                f"{labels}: output shares storage"
            )
        check_value(actual, expected, {"atol": 0.0, "rtol": 0.0}, labels, exact_bits=True)
        torch.testing.assert_close(x, input_before, atol=0, rtol=0, equal_nan=True)
        # Writing through the fresh output must not touch the input.
        if actual.numel() > 0:
            if actual.dtype == torch.bool:
                actual.fill_(False)
            elif actual.dtype.is_complex:
                actual.zero_()
            else:
                actual.zero_()
            torch.cuda.synchronize(DEVICE)
            torch.testing.assert_close(x, input_before, atol=0, rtol=0, equal_nan=True)
        return actual

    # 1) frozen cases with independent seeds and fresh storage
    def frozen_contract_fresh():
        cases = read_jsonl(HERE / "correctness.jsonl")
        gen_inputs = reference_module.gen_inputs
        for case in cases:
            fresh = copy.deepcopy(case)
            fresh["seed"] = 90000 + int(case["seed"])
            inputs = gen_inputs(fresh, DEVICE)
            guards = storage_guards(inputs)
            expected = reference_module.run(**gen_inputs(copy.deepcopy(fresh), DEVICE))
            actual = candidate_run(**inputs)
            torch.cuda.synchronize(DEVICE)
            for name, storage, gap, before in guards:
                assert torch.equal(storage[gap], before), f"wrote adjacent storage: {name}"
            check_value(actual, expected, case["tolerance"], case["name"] + "-fresh")

    record("supp-frozen-cases-fresh-seeds", "independent_seed_correctness", frozen_contract_fresh)

    # 2) layout / stride preservation across dtypes
    def layout_and_dtypes():
        shapes = {
            "contiguous": (4, 3),
            "transposed": (3, 4),
            "channels_last": (2, 3, 4, 4),
            "channels_last_3d": (1, 4, 2, 3, 4),
            "gappy": (3, 8),
            "expanded": (3, 4),
            "offset": (3, 4),
            "tail": (3, 4),
            "permuted3d": (2, 3, 4),
            "rank9": (2, 2, 2, 2, 2, 2, 2, 2, 2),
        }
        dtypes = [
            torch.float16, torch.bfloat16, torch.float32, torch.float64,
            torch.int32, torch.int64, torch.bool, torch.complex64, torch.complex128,
        ]
        for dtype in dtypes:
            for kind, shape in shapes.items():
                generator = torch.Generator().manual_seed(12000 + hash((str(dtype), kind)) % 1000)
                x = _make_layout_input(kind, shape, dtype, generator)
                guards = storage_guards({"input": x})
                actual = compare_exact(f"layout-{str(dtype).split('.')[-1]}-{kind}", x)
                for name, storage, gap, before in guards:
                    assert torch.equal(storage[gap], before), (
                        f"layout-{dtype}-{kind} wrote adjacent storage: {name}"
                    )
                del actual

    record("supp-layout-dtypes", "layout_and_stride_parity", layout_and_dtypes)

    # 3) empty / scalar / zero-dimension edge cases
    def empty_scalar():
        for dtype in (torch.float32, torch.complex64, torch.int32, torch.bool):
            for shape in ((), (0,), (0, 4), (3, 0)):
                x = torch.empty(shape, dtype=dtype, device=DEVICE)
                compare_exact(f"edge-empty-{str(dtype).split('.')[-1]}-{shape}", x)

    record("supp-empty-scalar", "empty_and_scalar_semantics", empty_scalar)

    # 4) special values / NaN / signed zero bit patterns
    def special_values():
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            values = torch.tensor(
                [0.0, -0.0, float("nan"), -float("nan"), float("inf"), -float("inf"),
                 -1.0, 1.0, torch.finfo(dtype).tiny, torch.finfo(dtype).max],
                dtype=dtype, device=DEVICE,
            )
            for kind, x in (
                ("contig", values),
                ("strided", torch.stack([values, values], dim=-1)[:, 0]),
                ("offset", torch.cat([torch.full((3,), 7.0, dtype=dtype, device=DEVICE), values])[3:]),
            ):
                compare_exact(f"special-real-{str(dtype).split('.')[-1]}-{kind}", x)
        for dtype in (torch.complex64, torch.complex128):
            rdtype = torch.float32 if dtype == torch.complex64 else torch.float64
            real = torch.tensor([0.0, -0.0, float("nan"), float("inf"), -float("inf"), 1.0],
                                dtype=rdtype, device=DEVICE)
            imag = torch.tensor([-0.0, 0.0, -0.0, float("nan"), float("inf"), -1.0],
                                dtype=rdtype, device=DEVICE)
            base = torch.complex(real, imag).to(dtype=dtype)
            compare_exact(f"special-complex-{str(dtype).split('.')[-1]}-contig", base)
            compare_exact(
                f"special-complex-{str(dtype).split('.')[-1]}-transpose",
                base.reshape(2, 3).t(),
            )
            compare_exact(f"special-complex-{str(dtype).split('.')[-1]}-conj", base.conj())

    record("supp-special-values", "special_values_and_signed_zero", special_values)

    # 5) same-shape pointer alignment sequence (offsets 0, 1, 3, 0)
    def alignment_sequence():
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.complex64):
            if dtype.is_complex:
                base_cpu = torch.complex(
                    torch.randn(1024, generator=torch.Generator().manual_seed(110730)),
                    torch.randn(1024, generator=torch.Generator().manual_seed(220730)),
                ).to(dtype=dtype)
                backing = torch.full((1032,), 37.0 + 0.0j, dtype=dtype, device=DEVICE)
            else:
                base_cpu = torch.randn(1024, generator=torch.Generator().manual_seed(110730)).to(dtype=dtype)
                backing = torch.full((1032,), 37.0, dtype=dtype, device=DEVICE)
            for offset in (0, 1, 3, 0):
                backing.fill_(37.0)
                tensor = backing[offset:offset + 1024]
                tensor.copy_(base_cpu.to(DEVICE))
                compare_exact(f"align-{str(dtype).split('.')[-1]}-{offset}", tensor)
                assert torch.equal(backing[:offset], torch.full((offset,), 37.0, dtype=dtype, device=DEVICE)), (
                    "offset view wrote prefix"
                )
                assert torch.equal(
                    backing[offset + 1024:],
                    torch.full((backing.numel() - offset - 1024,), 37.0, dtype=dtype, device=DEVICE),
                ), "offset view wrote suffix"

    record("supp-alignment-sequence", "same_shape_pointer_alignment", alignment_sequence)

    # 6) fresh inputs and a non-default stream: live stream must be used
    def fresh_streams():
        cases = read_jsonl(HERE / "timing.jsonl")
        stream = torch.cuda.Stream(device=DEVICE)
        selected = [cases[0], cases[2], cases[3], cases[5]]
        for index, case in enumerate(selected):
            fresh = copy.deepcopy(case)
            fresh["seed"] = fresh.get("seed", 0) + 100003 + index
            with torch.cuda.stream(stream):
                ref_inputs = reference_module.gen_inputs(fresh, DEVICE)
                inputs = reference_module.gen_inputs(fresh, DEVICE)
                expected = reference_module.run(**ref_inputs)
                actual = candidate_run(**inputs)
                snap = actual.clone()
                expected_snap = expected.clone()
            stream.synchronize()
            check_value(snap, expected_snap, fresh["tolerance"], case["name"] + "-stream")
            # a second call after the stream has switched back must use the
            # default/current stream and fresh data
            expected2 = reference_module.run(**reference_module.gen_inputs(fresh, DEVICE))
            actual2 = candidate_run(**reference_module.gen_inputs(fresh, DEVICE))
            torch.cuda.synchronize(DEVICE)
            check_value(actual2, expected2, fresh["tolerance"], case["name"] + "-stream-live")

    record("supp-fresh-stream", "fresh_input_and_stream", fresh_streams)

    # 7) lazy conjugate-bit inputs (contiguous and transposed)
    def conj_bit_inputs():
        for dtype in (torch.complex64, torch.complex128):
            rdtype = torch.float32 if dtype == torch.complex64 else torch.float64
            base = torch.complex(
                torch.randn(4, 3, generator=torch.Generator().manual_seed(31337), dtype=rdtype),
                torch.randn(4, 3, generator=torch.Generator().manual_seed(42437), dtype=rdtype),
            ).to(dtype=dtype, device=DEVICE)
            for label, x in (
                ("contig", base.conj()),
                ("transpose", base.t().conj()),
                ("gappy", base[:, ::2].conj()),
            ):
                actual = compare_exact(f"conjbit-{str(dtype).split('.')[-1]}-{label}", x)
                # Second application: the candidate's result is a plain
                # (unresolved) tensor, so compare it against the native oracle
                # on the same result rather than assuming the input had no bit.
                again = candidate_run(actual)
                torch.cuda.synchronize(DEVICE)
                expected_again = torch.ops.aten._conj_physical(actual)
                assert exact_bits_equal(again, expected_again), (
                    f"second application mismatch for conjbit-{label}"
                )

    record("supp-conj-bit", "lazy_conjugate_bit_semantics", conj_bit_inputs)

    # 8) non-aliasing for real and complex fresh tensors
    def non_aliasing():
        for dtype in (torch.float32, torch.complex64):
            if dtype.is_complex:
                x = torch.complex(torch.randn(64, device=DEVICE), torch.randn(64, device=DEVICE))
            else:
                x = torch.randn(64, device=DEVICE)
            before = x.clone()
            actual = candidate_run(x)
            torch.cuda.synchronize(DEVICE)
            assert actual is not x
            assert not torch._C._is_alias_of(actual, x)
            assert actual.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
            if actual.dtype.is_complex:
                actual.zero_()
            else:
                actual.zero_()
            torch.cuda.synchronize(DEVICE)
            torch.testing.assert_close(x, before, atol=0, rtol=0, equal_nan=True)
            # fresh output must survive a second call with different data
            x2 = torch.ones_like(x)
            actual2 = candidate_run(x2)
            torch.cuda.synchronize(DEVICE)
            assert actual2.data_ptr() != actual.data_ptr()
            assert torch.equal(bit_view(actual2), bit_view(torch.ops.aten._conj_physical(x2)))

    record("supp-non-aliasing", "fresh_output_and_no_input_mutation", non_aliasing)

    return rows


# ------------------------------------------------------------------------ timing


def time_call(function, argument, device):
    """Median CUDA-event span of the complete call (mirrors the pinned harness)."""
    import torch

    stream = torch.cuda.current_stream(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    warmup_s = WARMUP_MS / 1000.0
    stream.synchronize()
    window_s = BENCHMARK_MS / 1000.0
    trial_means = []
    for _ in range(NUM_TRIALS):
        stream.synchronize()
        deadline = time.perf_counter() + warmup_s
        while time.perf_counter() < deadline:
            function(argument)
        torch.cuda.synchronize(device)
        calls = 0
        wall = time.perf_counter()
        while time.perf_counter() - wall < 0.05:
            function(argument)
            calls += 1
        torch.cuda.synchronize(device)
        per_call = max((time.perf_counter() - wall) / max(calls, 1), 1e-9)
        repeats = max(1, min(int(window_s / per_call), TIMING_REPEATS_CAP))
        out = None
        start.record(stream)
        for _ in range(repeats):
            out = function(argument)
        end.record(stream)
        end.synchronize()
        trial_means.append(start.elapsed_time(end) / repeats)
        del out
    trial_means.sort()
    return trial_means[len(trial_means) // 2], trial_means


def interleaved_timing(candidate_run, baselines, reference_run, inputs, case):
    """Back-to-back A/B/C timing in one process, stream and clock state.

    Candidate and every baseline get their own copy of the case inputs and the
    same full-call timing scope; blocks are C-N-F-C-N-F so all see identical
    drift.  Each timed output is verified against the CUDA ATen oracle before
    timing.  Baselines are timed for reporting and the per-case denominator is
    their minimum latency.
    """
    import torch

    tol = case["tolerance"]
    expected_inputs = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()}
    expected = reference_run(**expected_inputs)
    cand_inputs = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()}
    base_inputs = []
    for name, label, fn in baselines:
        base_inputs.append(
            (name, label, fn, {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()})
        )

    def call_cand(_args):
        return candidate_run(**cand_inputs)

    check_value(call_cand(None), expected, tol, case["name"] + "-timed-candidate")
    for name, _label, fn, args in base_inputs:
        check_value(fn(**args), expected, tol, case["name"] + f"-timed-baseline-{name}")
    torch.cuda.synchronize(DEVICE)

    cand_blocks = []
    base_blocks = {name: [] for name, _label, _fn, _args in base_inputs}
    for _ in range(2):
        cand_blocks.append(time_call(call_cand, None, DEVICE))
        for name, _label, fn, args in base_inputs:
            base_blocks[name].append(time_call(lambda _a, fn=fn, args=args: fn(**args), None, DEVICE))

    cand_ms = min(block[0] for block in cand_blocks)
    cand_trials = sorted(v for block in cand_blocks for v in block[1])
    base_ms = {}
    base_trials = {}
    for name, _label, _fn, _args in base_inputs:
        base_ms[name] = min(block[0] for block in base_blocks[name])
        base_trials[name] = sorted(v for block in base_blocks[name] for v in block[1])
    baseline_ms = min(base_ms.values())
    baseline_name = min(base_ms, key=base_ms.get)
    return dict(
        cand_ms=cand_ms,
        baseline_ms=baseline_ms,
        baseline_name=baseline_name,
        baseline_ms_by_name=base_ms,
        cand_trials_ms=cand_trials,
        baseline_trials_ms=base_trials,
    )


def evaluate(source_path, output_dir):
    import torch

    torch.set_num_threads(1)
    torch.cuda.set_device(DEVICE_INDEX)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_run = load_candidate(source_path)
    baseline_module = load_baseline()
    baselines = list(baseline_module.BASELINES)
    reference_module = load_reference()
    cases = read_jsonl(HERE / "correctness.jsonl")
    timing_cases = read_jsonl(HERE / "timing.jsonl")

    rows = run_contract_cases(candidate_run, reference_module, cases)
    rows.extend(run_supplementary(candidate_run, reference_module))

    timing_rows = []
    speedups = []
    for case in timing_cases:
        row = dict(
            uuid=case["name"], phase="timing", case=case["name"], status="FAILED",
            speedup=None, latency_ms=None, baseline_latency_ms=None,
            baseline_name=None, baseline_latencies_ms={}, log="",
        )
        try:
            torch.cuda.empty_cache()
            inputs = reference_module.gen_inputs(copy.deepcopy(case), DEVICE)
            observed = interleaved_timing(
                candidate_run, baselines, reference_module.run, inputs, case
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
                candidate_trials_ms=observed["cand_trials_ms"],
                baseline_trials_ms=observed["baseline_trials_ms"],
            )
            speedups.append(row["speedup"])
        except Exception as error:
            row["log"] = type(error).__name__ + ": " + str(error)[:2000]
        timing_rows.append(row)

    correctness_passed = sum(1 for r in rows if r["passed"])
    correctness_ok = correctness_passed == len(rows)
    timing_ok = all(r["status"] == "PASSED" for r in timing_rows)
    geo = 0.0
    min_speedup = 0.0
    if speedups:
        geo = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
        min_speedup = min(speedups)
    score = geo if (correctness_ok and timing_ok and speedups) else 0.0
    worst = min(timing_rows, key=lambda r: r.get("speedup") or 0.0) if timing_rows else None
    result = dict(
        schema="conj_physical_rtx5090.eval/v1",
        operator=OP_NAME,
        gpu=torch.cuda.get_device_name(DEVICE_INDEX),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        reference=(
            "CUDA/PyTorch aten::_conj_physical "
            "(reference.py == delivered references/pytorch oracle semantics)"
        ),
        baseline=baseline_module.BASELINE_LABEL,
        baseline_reference_kind=baseline_module.BASELINE_KIND,
        baseline_candidates=[
            {"name": name, "label": label, "timed": True}
            for name, label, _fn in baselines
        ] + [baseline_module.CUDNN_UNAVAILABLE],
        source_sha256=sha256_file(source_path),
        contract_identity={
            name: sha256_file(HERE / name)
            for name in ("definition.json", "reference.py", "correctness.jsonl", "timing.jsonl")
        },
        status="PASSED" if (correctness_ok and timing_ok and speedups) else "FAILED",
        score=score,
        geo_mean=geo,
        min_speedup=min_speedup,
        worst_workload_uuid=worst["uuid"] if worst else None,
        correctness_passed=correctness_passed,
        correctness_total=len(rows),
        timing_passed=sum(1 for r in timing_rows if r["status"] == "PASSED"),
        timing_total=len(timing_rows),
        full_passed=bool(correctness_ok and timing_ok),
        cases=rows,
        per_workload=timing_rows,
        settings=dict(warmup_ms=WARMUP_MS, benchmark_ms=BENCHMARK_MS, num_trials=NUM_TRIALS),
        checks={
            "task_evaluate": {"status": "passed" if (correctness_ok and timing_ok) else "failed"},
            "supplementary": {
                "passed": sum(1 for r in rows if r["passed"]),
                "total": len(rows),
            },
        },
        reason=(
            "All frozen correctness and supplementary checks passed and every timing case "
            "was measured against the per-case minimum of the native-ATen and FlagGems baselines."
            if (correctness_ok and timing_ok)
            else "Correctness/supplementary or timing failed; see cases."
        ),
        recorded_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    (output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    return result


def preflight(source_path, output_dir):
    import torch

    torch.set_num_threads(1)
    torch.cuda.set_device(DEVICE_INDEX)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_run = load_candidate(source_path)
    reference_module = load_reference()
    cases = read_jsonl(HERE / "correctness.jsonl")

    rows = run_contract_cases(candidate_run, reference_module, cases)
    rows.extend(run_supplementary(candidate_run, reference_module))
    passed = sum(1 for r in rows if r["passed"])
    result = dict(
        schema="conj_physical_rtx5090.eval.preflight/v1",
        status="PASSED" if passed == len(rows) else "FAILED",
        passed=passed,
        total=len(rows),
        supplementary={"passed": passed, "total": len(rows)},
        source_sha256=sha256_file(source_path),
        cases=rows,
    )
    (output_dir / "preflight.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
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
        print(json.dumps({k: result[k] for k in ("status", "passed", "total")}))
        return 0 if result["status"] == "PASSED" else 1
    result = evaluate(args.source, args.output)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status", "score", "geo_mean", "min_speedup",
                    "correctness_passed", "correctness_total",
                    "timing_passed", "timing_total", "full_passed",
                )
            }
        )
    )
    return 0 if result["full_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
