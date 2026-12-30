# Performance baseline notes — `fix` on Hygon BW1000

## Task / series

| Field | Value |
| --- | --- |
| Task | `tasks/fix_bw1000` (`hgkda.task/v1`, backend `dcu`, `gate=strict_triton`, trusted task) |
| Target | Hygon BW1000 DCU (gfx936, 80 CUs, 64 GiB HBM), ssh host `baai-bw1000`, container `kda-torchprof-bw1000` |
| Stack | `/flagos/bin/python3`: torch `2.9.0+das.opt1.dtk2604`, HIP `6.3.26045`, FlagTree Triton `3.6.0`, FlagGems `5.4.0`, cuDNN backend `2018000` (available) |
| Contract source | frozen delivery `operators/fix/` from distribution `0.9.1` hash `894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f`; `definition.json` sha `f6c9bfcb…`, `correctness.jsonl` sha `ff47b935…`, `timing.jsonl` sha `68f848b0…` (copied byte-identically) |
| Oracle kind | `dcu_fix__pytorch_v1` (correctness only; `reference.py` = delivered `references/pytorch/oracle.py`) |
| Baseline series | `dcu_fix__best_of_native_torch_flag_gems_5.4.0` (Hygon BW1000 only; never compare with CANN/Ascend, NVIDIA `native_pytorch`, or other reference kinds) |
| Baseline pool | `baseline_ms = min(native_ms, flag_gems_ms)` per timing case; score = geomean over the 12 official timing cases |

## Operator contract (frozen)

`definition.json` (`api_version v6.2`): callable `fix(self) -> out`;
outputs `out`; `effects.mutates=[]`, `effects.returns_alias_of={}` —
out-of-place, new tensor.  Truncation toward zero (`torch.fix`):
`fix(+0)=+0`, `fix(-0)=-0`, `fix(+-inf)=+-inf`, `fix(0.5)=+0.0`,
`fix(-0.5)=-0.0`, `fix(0.75)=+0.0`, `fix(-0.75)=-0.0`, `fix(+-1)=+-1`,
`fix(+-1.5)=+-1`, `fix(+-2.5)=+-2`, `fix(+-3.25)=+-3`; NaN positions stay NaN.
The task contract additionally requires `out` to be a NEW dense **contiguous**
tensor with the same shape/dtype/device as `self`, no alias with `self` or its
storage, and `self` bit-identical after the call (including storage gaps).

DCU stack behavior confirmed by the probe (see `provenance/` and the probe
report under `experiments/fix-bw1000/probe/`):

- native `torch.fix` / `torch.trunc` / `torch.ops.aten.fix` all dispatch to the
  same compiled ATen `vectorized_elementwise_kernel<4, trunc_kernel_cuda>`;
  `aten::fix` is a CompositeImplicitAutograd wrapper that decomposes to
  `aten::trunc` (one extra dispatch layer, ~2–3 us on small shapes).
- For dense non-contiguous inputs (a transpose), native `torch.fix` preserves
  the dense strides (`empty_like` preserve-format), so the native output is
  dense but **non-contiguous**.  The task contract deliberately requires the
  candidate output to be **contiguous** in all cases; the evaluator compares
  logical values (and never compares output strides against native).
- NaN payload/sign bits: native preserves fp16/fp32 NaN payloads; for bf16 it
  canonicalizes NaN to `0x7fc0`.  The frozen contract only compares NaN
  positions (`equal_nan=True`); the evaluator records whether candidate NaN
  bits match native without failing on payload/sign differences.

Frozen cases: 18 correctness cases = 3 dtypes (float16/bfloat16/float32) x 6
shapes `[1]`, `[1025]`, `[7,9]` x strided false/true (all with `special=true`,
which the delivered oracle applies only when `numel >= 7`; the `[1]` cases
therefore carry no injected edge values, and the evaluator's own
contract/additional checks cover signed zero, ±inf and NaN explicitly).
12 timing cases = 3 dtypes x shapes `[1024]`, `[65536]`, `[1048576]`,
`[4096,4096]`, all contiguous.  Per-dtype tolerances: fp16/bf16
`atol=rtol=0.015`, fp32 `atol=rtol=0.0001`, `required_matched_ratio=1.0`,
`equal_nan=true`.  The evaluator mirrors the retained supplementary ledger with
63 rows (18 official-mirror + 18 fresh-stream + 27 additional) plus 8 contract
checks.

## Baseline 1 — native ATen HIP kernel (in pool)

Entry: `torch.fix(self)` — exactly the entry the delivered oracle calls
(`return torch.fix(kwargs['self'])`).  Full-call boundary: one Python call that
allocates the output, launches the compiled ATen HIP `trunc_kernel_cuda` on the
current stream and returns the new tensor.  Probe (device 3, 2026-12-30,
interleaved event timing, 5 warmup / 11 trials, 400/200/60/20 iters):

| timing case | native torch.fix (us) | native torch.trunc (us) | torch.ops.aten.fix (us) | empty_like alloc (us) |
| --- | --- | --- | --- | --- |
| fp16 `[1024]` | 9.28 | 9.21 | 12.05 | 4.10 |
| fp16 `[65536]` | 9.90 | 9.96 | 12.71 | 4.18 |
| fp16 `[1048576]` | 10.77 | 10.79 | 13.62 | 5.09 |
| fp16 `[4096,4096]` | 54.66 | 52.67 | 55.00 | 6.78 |
| bf16 `[1024]` | 10.07 | 10.05 | 12.73 | 4.08 |
| bf16 `[65536]` | 8.40 | 8.41 | 11.20 | 4.21 |
| bf16 `[1048576]` | 11.17 | 11.17 | 13.99 | 4.82 |
| bf16 `[4096,4096]` | 52.78 | 52.79 | 53.16 | 6.34 |
| fp32 `[1024]` | 10.24 | 10.38 | 12.97 | 4.11 |
| fp32 `[65536]` | 10.70 | 10.62 | 13.37 | 4.26 |
| fp32 `[1048576]` | 11.68 | 11.52 | 14.46 | 4.73 |
| fp32 `[4096,4096]` | 104.75 | 104.76 | 105.41 | 6.78 |

`torch.fix`, `torch.trunc` and `Tensor.trunc()` hit the same ATen kernel and
are bit-identical on all 60 probe semantic cases; their differences
(≤ ~3%) are within the probe's A/A drift (mean 1.8%, max 5.2%).  No native
out-of-place entry is **clearly** faster than `torch.fix`, so the default
native entry `torch.fix(self)` is kept in the pool.  The OpOverload entry
`torch.ops.aten.fix` (~+2–3 us, composite wrapper) and direct `torch.trunc`
(same kernel, one less composite dispatch) are timed as **controls only** and
never enter `baseline_ms`.  `_foreach_trunc` / in-place `trunc_` variants were
probed and are either slower (foreach: 11.6–89 us) or violate the out-of-place
contract (in-place); they are not pooled.

## Baseline 2 — FlagGems 5.4.0 `fix` (in pool)

Installed FlagGems 5.4.0 (`/flagos/lib/python3.10/site-packages/flag_gems/ops/fix.py`,
sha `d6a5f630…`): `fix(self)` allocates `torch.empty_like(self)` and launches
`_fix_trunc_kernel` (BLOCK_SIZE=1024, 4 warps, fp32-staged
`tl.where(x_fp32 >= 0, tl.floor(x_fp32), tl.ceil(x_fp32))`).  Full call: same
Python boundary and semantics as `native_run`.  Probe:

| timing case | FlagGems fix (us) | native torch.fix (us) | winner |
| --- | --- | --- | --- |
| fp16 `[1024]` | 66.62 | 9.28 | native |
| fp16 `[65536]` | 66.83 | 9.90 | native |
| fp16 `[1048576]` | 67.94 | 10.77 | native |
| fp16 `[4096,4096]` | 72.90 | 54.66 | native |
| bf16 `[1024]` | 68.10 | 10.07 | native |
| bf16 `[65536]` | 65.03 | 8.40 | native |
| bf16 `[1048576]` | 68.16 | 11.17 | native |
| bf16 `[4096,4096]` | 72.05 | 52.78 | native |
| fp32 `[1024]` | 67.70 | 10.24 | native |
| fp32 `[65536]` | 68.43 | 10.70 | native |
| fp32 `[1048576]` | 70.05 | 11.68 | native |
| fp32 `[4096,4096]` | 108.38 | 104.75 | native |

FlagGems is ~7x slower than native on small/medium shapes (host-side launch
overhead) and close to native on the memory-bandwidth-bound fp32 4096x4096
case (108 vs 105 us).  The other FlagGems entries were probed as comparators:
`fix_out` (48–61 us) and `fix_` (54–61 us) are out-variant/in-place and do not
match the out-of-place full-call boundary; `experimental_ops.trunc` (83–90 us)
and `ops.trunc_` pointwise (179–185 us) are slower; `ops/fix.fix` is therefore
the right out-of-place FlagGems full-call comparator.

Known limitation of FlagGems 5.4.0 `fix`: `_launch_fix_kernel` asserts
`x.is_contiguous() and out.is_contiguous()` ("Only contiguous tensors are
supported").  On the 18 official correctness cases it therefore passes the 12
cases PyTorch considers contiguous — the 9 contiguous cases plus the 3
`shape=[1]` strided cases (size-1 tensors are contiguous regardless of stride)
— and raises `AssertionError` on the 6 multi-element strided cases
(`[1025]`/`[7,9]`, strided true, 3 dtypes each).  All 12 timing cases are
contiguous, so FlagGems is timed faithfully on every timing case; the evaluator
records the 6 strided cases as `unsupported` in baseline sanity and never
silently replaces them.  Baseline sanity in the evaluator requires native
18/18 and FlagGems 12/12 supported (6 documented unsupported).

Semantics of FlagGems `fix` from the probe: non-NaN values are bit-identical to
native on all supported cases (signed zeros and ±inf included); NaN positions
match; NaN payload bits differ from native only for bfloat16 (`0x7fff` vs
native `0x7fc0`), which is outside the frozen contract (`equal_nan=True`).

## cuDNN / hipDNN

cuDNN 9.24 (`torch.backends.cudnn.version() == 2018000`) is installed and
available, but exposes **no `fix` / `trunc` pointwise primitive or PyTorch
binding**: the graph backend only defines pointwise mode enums for
add/mul/min/max/div/mod/pow/sub/abs/ceil/cos/exp/floor/log/neg/rsqrt/sin/sqrt/
tan/erf/identity/reciprocal/atan2 and fused activations; there is no
`CUDNN_POINTWISE_TRUNC`/`FIX` entry and `aten::fix`/`aten::trunc` never
dispatch to cuDNN.  `fix` is a memory-bound elementwise ATen operation, so the
CUDA/cuDNN-class vendor counterpart for this operator is the native ATen HIP
kernel.  Recorded in `baseline.py::CUDNN_UNAVAILABLE` and in every evaluator
result (`cudnn_unavailable: true`).

## FlagGems import side effects

`baseline.py` imports `flag_gems.ops.fix.fix` directly; `flag_gems.enable` is
never called and no dispatch table is monkeypatched.  The probe confirmed
`aten::fix` / `aten::trunc` dispatch and kernels are identical before/after the
import.  Importing FlagGems 5.4.0 prints a one-time `UserWarning` from
`torch/library.py` about overriding the previously registered
`aten::cudnn_convolution` kernel; `fix`/`trunc` dispatch is unaffected.
`baseline.py` is imported before any timing so all implementations run in the
same process.

## Why this is the fair full-call counterpart

Every pooled member allocates a fresh output, launches its device kernel on the
current stream and returns the new tensor from one Python call; no member
pre-allocates outputs or wraps a partial sub-graph.  Scores are
`dcu_fix__best_of_native_torch_flag_gems_5.4.0`-series only.

## Starter round-0 evidence

See `PROVENANCE.md` for the exact hashes and the preflight/evaluate counts of
the delivered `starter.py` (strict Triton, flat masked contiguous kernel +
rank-generic strided kernel, BLOCK 1024 / 4 warps, no host launcher caching).
