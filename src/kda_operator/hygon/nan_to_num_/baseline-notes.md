# Performance baseline: `nan_to_num_` on Hygon BW1000 (DCU)

This task's **performance baseline** (speedup denominator) is the per-case
faster of two pinned full-call in-place implementations, timed interleaved in
the same evaluator process on the same device.  The correctness oracle
(`reference.py` = delivered `gen_inputs` + `A.nan_to_num_(nan, posinf, neginf)`
on the target) is kept separate from the denominator.

## Target stack (probe `env_check.json`)

| Field | Value |
| --- | --- |
| Device | Hygon BW1000 DCU, `torch.cuda.get_device_name()` = `BW`, `gfx936:sramecc+:xnack-` (major 9 / minor 3) |
| Compute / memory | 80 CUs, 64 GiB HBM (65,520 MB reported), 8 MiB L2 |
| Container / host | `kda-torchprof-bw1000` on ssh host `baai-bw1000` |
| Device selection | physical HCU 3: `HIP_VISIBLE_DEVICES=3 DTK_VISIBLE_DEVICES=3`, `ROCR_VISIBLE_DEVICES` unset (setting it breaks torch init); override `KDA_NTN_DEVICE` 0..7 |
| Python / torch | `/flagos/bin/python3` (3.10.20), torch `2.9.0` (`2.9.0+das.opt1.dtk2604` build), HIP `6.3.26045` |
| Triton / FlagGems | FlagTree Triton `3.6.0` (`/opt/flagtree/triton`), FlagGems `5.4.0` |
| cuDNN / frameworks | cuDNN version `2018000`, enabled & available; vLLM `0.24.0`, apex `1.7.0`, flash_attn `2.8.3`, torchvision `0.24.0`, transformers `5.17.0` installed |

## Baseline pool

### 1. Native vendor implementation (`native_run`)

| Field | Value |
| --- | --- |
| Callable | `A.nan_to_num_()` (Tensor method, no-argument default full call); explicit parameters via `A.nan_to_num_(nan, posinf, neginf)` |
| Stack | torch `2.9.0` (`2.9.0+das.opt1.dtk2604`), HIP `6.3.26045`, Hygon BW1000 (`gfx936`) |
| Kernel | ATen native CUDA/HIP in-place kernel `at::native::nan_to_num_kernel_cuda` launched on the current stream (`vectorized_elementwise_kernel<4, ...>` for fp32, `<8, ...>` for fp16/bf16); returns the mutated `A` alias; no allocation |
| Role | the CUDA/cuDNN-class high-performance implementation on this backend |

**Why the native ATen HIP kernel is the vendor counterpart (cuDNN / framework
check).**  The installed cuDNN (`version 2018000`, `enabled=True`,
`available=True`) exposes **no `nan_to_num_` / `nan_to_num` API**: the only
cuDNN-related symbols in `torch._C` are convolution/batch-norm/benchmark/SDP
controls (`_cudnn`, `_cudnn_set_conv_benchmark_empty_cache`,
`_get_cudnn_allow_tf32`, `_get_cudnn_batch_norm_reserve_space_size`,
`_cuda_get/set_cudnn_benchmark_limit`, `_has_cudnn`, `_set_sdp_use_cudnn`, ...),
the Python `cudnn` module is absent (`ModuleNotFoundError`), and
`torch.backends.cudnn` has no `nan_to_num` surface.  The probe also enumerated
the installed frameworks (`vllm 0.24.0`, `apex 1.7.0`, `flash_attn 2.8.3`,
`torchvision 0.24.0`, `transformers 5.17.0`): none provides an in-place
`nan_to_num_` vendor kernel baseline.  `torch._foreach` has 88 attributes but
none is `nan_to_num` (`torch_foreach_attrs = []`, `aten::foreach_nan_to_num_`
has an empty schema), and `torch` exposes only the two expected entries
`torch.nan_to_num` / `torch.nan_to_num_`.  For this operator the vendor
high-performance counterpart on Hygon DCU is therefore the native ATen HIP
in-place kernel — the HIP counterpart of the CUDA implementation in the same
PyTorch release.  It is one Python full call that launches the compiled ATen
kernel on the current stream and returns `A`; no output allocation is involved.

Evidence: `/work/kda-nan-to-num/probe/results/env_check.json` and
`/work/kda-nan-to-num/probe/raw/env_check_stdout.txt` (copied to
`experiments/nan-to-num-bw1000/builder/probe-evidence/`).

**Native call form (probe `call_form_probe.json`).**  The frozen delivered
oracle calls `A.nan_to_num_(nan, posinf, neginf)`; the canonical default full
call is the no-argument `A.nan_to_num_()`.  The probe measured all call forms
cleanly with an interleaved A/B/A/A protocol (us/call, median of 11 trials):

| case | default `A.nan_to_num_()` | explicit `(0., None, None)` | `(None, None, None)` | `aten.nan_to_num_()` | `aten.nan_to_num_(0., None, None)` |
| --- | --- | --- | --- | --- | --- |
| fp16 [1024] | **5.622** | 5.980 | 5.659 | 8.507 | 9.127 |
| fp16 [65536] | **5.670** | 6.119 | 5.724 | 8.619 | 9.174 |
| fp16 [1048576] | **6.275** | 6.600 | 6.253 | 9.304 | 9.880 |
| fp16 [4096, 4096] | **53.336** | 55.656 | 53.424 | 53.640 | 54.248 |
| bf16 [1024] | **5.718** | 6.062 | 5.787 | 8.666 | 9.352 |
| bf16 [65536] | **5.830** | 6.190 | 5.872 | 8.796 | 9.398 |
| bf16 [1048576] | **6.117** | 6.485 | 6.152 | 9.269 | 9.805 |
| bf16 [4096, 4096] | **54.184** | 54.272 | 54.288 | 54.640 | 54.624 |
| fp32 [1024] | **5.794** | 6.178 | 5.852 | 8.618 | 9.209 |
| fp32 [65536] | **5.886** | 6.244 | 5.904 | 8.709 | 9.335 |
| fp32 [1048576] | **6.317** | 6.645 | 6.347 | 9.280 | 9.864 |
| fp32 [4096, 4096] | **104.408** | 104.648 | 106.800 | 104.936 | 104.808 |

Verdict: **the default no-argument `A.nan_to_num_()` is the fastest fair native
full-call entry** — faster than the explicit `(0., None, None)` form by
0.088–2.32 us on all 12 cases (typically ~0.3–0.4 us on small/medium shapes);
`(None, None, None)` sits between them and is slightly/noisier slower than
default.  The profiler (`call_form_probe.json:profiler_kernels`) shows the
**same** `nan_to_num_kernel_cuda` kernel for every form, so the difference is
host-side argument conversion/validation overhead, not device work.  The
OpOverload entry `torch.ops.aten.nan_to_num_` is ~2.9–3.8 us slower than the
Tensor method on small/medium shapes and is therefore **excluded from the
baseline pool** and kept only as `native_aten_run`/`native_aten_ms` control.

**Pinned timing boundary (lead decision).**  `eval.py` keeps
`TIMING_EXPLICIT_ORACLE_BOUNDARY = False`: the timed loop calls **every**
implementation through one uniform default full call `fn(t)` — candidate
`run(t)`, native `A.nan_to_num_()`, FlagGems `nan_to_num_(t)`, control
`aten.nan_to_num_(t)`.  This pins the fastest fair native full call for the
denominator and gives the candidate the same boundary.  Flipping that single
constant to `True` switches candidate, native, FlagGems and control together to
the explicit frozen-oracle call `fn(t, 0.0, None, None)`; `native_run` already
supports both (`A.nan_to_num_()` when all parameters are `None`, otherwise
`A.nan_to_num_(nan, posinf, neginf)`).  Correctness/supplementary/contract
checks always call every implementation through the frozen-oracle keyword
boundary `fn(A=..., nan=0., posinf=None, neginf=None)` (see below).  The
`evaluate` result records `"timing_boundary": "defaults"` (or
`"explicit_oracle"`).

### 2. FlagGems implementation (`flag_gems_run`)

| Field | Value |
| --- | --- |
| Package | `flag_gems 5.4.0` installed in the FlagOS container image |
| Callable | `flag_gems.ops.nan_to_num_.nan_to_num_(A, nan, posinf, neginf)` |
| Orchestration | installed `ops/nan_to_num_.py` resolves `posinf=None -> finfo(dtype).max`, `neginf=None -> finfo(dtype).min`, `nan=None -> 0.0`, then calls `nan_to_num_func(A, nan, posinf, neginf, out0=A)` from `ops/nan_to_num.py`: `pointwise_dynamic(is_tensor=[True, False, False, False], promotion_methods=[(0, "DEFAULT")]) @triton.jit`, kernel `x_nan = isnan(x.to(fp32)); x_posinf = x == +inf; x_neginf = x == -inf; x = where(x_nan, nan, x); x = where(x_posinf, posinf, x); x = where(x_neginf, neginf, x)` with `out0=A` (in-place, returns `A` alias) |
| Provenance copies | `provenance/flag_gems_ops_nan_to_num_.py` (sha256 `7f1caadc...`), `provenance/flag_gems_ops_nan_to_num.py` (`98aa6e1d...`); no Hygon backend override for `nan_to_num_` in 5.4.0 |

Full call: the same Python boundary and semantics as `native_run`.  The
FlagGems package is imported only for its op function; `flag_gems.enable()` is
never called and no dispatch table is monkeypatched (probe verified the
`aten::nan_to_num_` and `aten::nan_to_num` dispatch dumps are identical
before/after importing `flag_gems`; only a `cudnn_convolution` spec override is
registered at import).

**Measured FlagGems latency:** 0.146–0.156 ms/call, essentially flat across the
12 timing cases (dominated by the `pointwise_dynamic` host path), so FlagGems is
slower than native on every timing case (`baseline_source = native` for all 12;
native/FlagGems ratio 1.49x at fp32 4096x4096 to 19.7x on small fp16, geomean
11.12x).  FlagGems remains in the pool as a pinned Triton-library comparator.

**FlagGems 5.4.0 behaviour on this operator is bit-exact — no deviation found.**
Unlike the `negative_` task (where FlagGems 5.4.0's `-x` kernel did not flip the
sign bit of `+0.0`), probe `baseline_correctness.json` measured 0 deviations for
`nan_to_num_` across:

| suite | rows | passed | bitwise mismatch vs native |
| --- | --- | --- | --- |
| official 18 cases x {native, flag_gems} | 36 | 36 | none |
| explicit parameter sets (3 dtypes x 2 layouts x 3 sets) x {native, flag_gems} | 36 | 36 | none |
| edge layouts (empty, 0-d, offsets, transpose, gappy, negative strides, channels-last, ...) x 2 impls | 168 | 168 | none |
| non-default stream (3 dtypes x 2 impls) | 6 | 6 | none |

This includes the explicit-parameter triples `defaults (0., None, None)`,
`finite (2.5, 3., -4.)` and `nonfinite (inf, 0., -0.)` — FlagGems preserves the
negative-zero sign of `neginf=-0.0` and matches native bit-for-bit.  The
baseline sanity rows in `eval.py` are still evaluated at the **frozen official
contract tolerance** (`assert_close` + NaN/inf masks + alias + metadata + gap
guards + conditional mutation), not by weakening candidate checks; the
candidate is checked strictly (bit-exact non-NaN output vs reference and
bit-exact finite/±0 pass-through).

**Import effect / measurement state.**  Probe observed `import flag_gems`
shifts native latency by ~4.5% median (max ~33.6% on the first small case in a
solo pre- vs post-import comparison; pool comparison median ~6.0%, max ~38.7%),
attributed to measurement order/device state rather than a dispatch change (the
dispatch dumps and ATen kernel are identical).  The evaluator imports
`baseline.py` (hence `flag_gems`) before any timing and times candidate, native,
FlagGems and the control interleaved in one process, so the comparison is
self-consistent.  Probe's primary baseline matrix (below) used the explicit
oracle-callable form for its `native_ms` column and also measured the default
no-arg form in `native_default_ms`; the `call_form_probe.json` A/B/A/A run above
is the cleaner call-form comparison.

**A/A noise (probe):** native A/A relative difference median 0.52% / max 2.62%;
FlagGems A/A median 0.16% / max 0.92% (11-trial medians, separate mutable
tensors).  This bounds the noise floor of the per-case speedup.

## Out-of-place reference (not a baseline)

`torch.nan_to_num(A)` (out-of-place, allocates a new tensor, returns it and
leaves `A` unchanged) was measured in its own interleaved pool as a reference
only:

| dtype | shape | out-of-place ms | returns alias | input unchanged | bitwise equal to in-place native |
| --- | --- | --- | --- | --- | --- |
| float16 | [1024] / [65536] / [1048576] | 0.012466 / 0.012928 / 0.013555 | false | true | true |
| bfloat16 | [1024] / [65536] / [1048576] | 0.012396 / 0.012673 / 0.013621 | false | true | true |
| float32 | [1024] / [65536] / [1048576] | 0.012744 / 0.012982 / 0.013832 | false | true | true |
| float16 / bfloat16 / float32 | [4096, 4096] | 0.053984 / 0.053032 / 0.104056 | false | true | true |

It allocates and is not in-place, so it is not eligible for the baseline pool
and never enters `baseline_ms` or the score.

## Full-call boundary and scoring

- All implementations (candidate, native, flag_gems, native_aten control) are
  timed as one Python full call on the same device/current stream/clock state,
  in-place on their own mutable tensor; no caching of results is allowed and no
  cross-implementation tensor sharing is allowed.  Timing boundary is the
  uniform default call `fn(t)` (`TIMING_EXPLICIT_ORACLE_BOUNDARY = False`).
- Official, fresh-stream, nan-parameter and contract checks use the
  frozen-oracle keyword boundary `fn(A=..., nan=0., posinf=None, neginf=None)`.
- For each of the 12 official timing cases (float16/bfloat16/float32 x
  `[1024]`, `[65536]`, `[1048576]`, `[4096,4096]`; see `timing.jsonl`) the
  evaluator runs an interleaved event-timed loop (4-way: candidate, native,
  FlagGems, native_aten control; 5 warmup rounds, 11 trials, order reversed on
  alternating trials; `iters` = 400 for <=1024, 200 for <=65536, 60 for
  <=1048576, 20 otherwise).  `batch_ms(fn, iters)` wraps `iters` calls in CUDA
  events and divides by `iters`; per-implementation latency is the median over
  the 11 trial samples.
- `baseline_ms = min(native_ms, flag_gems_ms)` and
  `speedup = baseline_ms / candidate_ms`; `score` is the geometric mean over
  the 12 timing cases.  Per-case `native_ms` / `flag_gems_ms` /
  `native_aten_ms` and their separate speedups (`native_speedup`,
  `flag_gems_speedup`, `native_aten_speedup`), `baseline_source` and the 11
  trial samples are reported so each family can be inspected.
- Before timing, candidate, both pool baselines and the control are validated on
  fresh inputs for every timing case (alias, metadata, values vs the reference;
  candidate strict bit-exact finite pass-through, baselines at the case
  tolerance).  The timing inputs contain no NaN/inf, so the reference output
  equals the input and **mutation is not required** for timing validation; any
  failure aborts timing with `status="failed"`, `full_passed=false`,
  `score=0.0`.
- Every baseline is validated on all 18 official correctness cases before any
  timing; mutation is required only where the reference changes the input (the
  12 official cases with NaN/±inf; the 6 shape-[1] cases are finite and
  unchanged).

## Probe baseline matrix (12 timing cases, 2026-12-29, device index 3)

Source: `/work/kda-nan-to-num/probe/results/baseline_matrix.csv` (copied to
`experiments/nan-to-num-bw1000/builder/probe-evidence/baseline_matrix.csv`).
`native_ms` in the probe matrix is the **explicit** oracle-callable form
`A.nan_to_num_(0., None, None)`; `native_default_ms` is the default no-arg
`A.nan_to_num_()` used by this task's pinned timing boundary.  `baseline_ms`
in the probe is `min(native_explicit, flag_gems)`; all 12 sources are native.
Latencies are ms/call (probe medians of 11 trials; separate mutable tensor per
impl, 5 warmups, odd trials reversed).

| case | dtype | shape | iters | native default ms | native explicit ms | flag_gems ms | native_aten control ms | out-of-place ms | baseline source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| timing-0 | float16 | [1024] | 400 | 0.007542 | 0.007873 | 0.152136 | 0.010270 | 0.012466 | native |
| timing-1 | float16 | [65536] | 200 | 0.007338 | 0.007681 | 0.151281 | 0.010310 | 0.012928 | native |
| timing-2 | float16 | [1048576] | 60 | 0.007763 | 0.008368 | 0.150387 | 0.010979 | 0.013555 | native |
| timing-3 | float16 | [4096, 4096] | 20 | 0.057024 | 0.054736 | 0.154256 | 0.056760 | 0.053984 | native |
| timing-4 | bfloat16 | [1024] | 400 | 0.007468 | 0.007818 | 0.150210 | 0.010296 | 0.012396 | native |
| timing-5 | bfloat16 | [65536] | 200 | 0.007452 | 0.007726 | 0.150438 | 0.010446 | 0.012673 | native |
| timing-6 | bfloat16 | [1048576] | 60 | 0.007901 | 0.008323 | 0.150587 | 0.011216 | 0.013621 | native |
| timing-7 | bfloat16 | [4096, 4096] | 20 | 0.054696 | 0.053880 | 0.153920 | 0.054344 | 0.053032 | native |
| timing-8 | float32 | [1024] | 400 | 0.007522 | 0.007842 | 0.150100 | 0.010208 | 0.012744 | native |
| timing-9 | float32 | [65536] | 200 | 0.007566 | 0.007919 | 0.150814 | 0.010368 | 0.012982 | native |
| timing-10 | float32 | [1048576] | 60 | 0.007947 | 0.008499 | 0.150408 | 0.011195 | 0.013832 | native |
| timing-11 | float32 | [4096, 4096] | 20 | 0.104832 | 0.104888 | 0.155992 | 0.105408 | 0.104056 | native |

(The probe matrix absolute native numbers are ~1–2 us higher than the
`call_form_probe` A/B/A/A numbers and the evaluator's smoke numbers, consistent
with the measured import/order effect; the ordering — native ≪ FlagGems, native
OpOverload control slower on small/medium — is identical across all three
measurement passes.  The evaluator's own pinned baseline is measured in the same
process/order as the candidate, so the score is self-consistent.)

## Measured smoke results (`starter.py`)

`starter.py` is the simple strict-Triton round-0 candidate (fp32-staged
compare/select, flat masked kernel for contiguous inputs, rank-generic strided
kernel for non-contiguous views with dropped size-1 dims / merged stride chains
and leading-dimension recursion above rank 8, block 1024 / 4 warps, no host
launcher caching).  Source sha256:
`226ea7f7cedb237c177565807a0f30dc4ab74a204b2f4806be73cfe684645f5d`.

**Preflight** (`experiments/nan-to-num-bw1000/builder/preflight-smoke/preflight.json`,
sha256 `ab3825f3...`): `status=passed, passed=80/80` — official 18/18,
supplementary 54/54 (18 official-mirror + 18 fresh-stream + 18 nan-parameter),
contract checks 8/8, baseline sanity 36/36 (native 18/18, FlagGems 18/18).
Recorded device: `BW`, device_count 1, torch 2.9.0, HIP 6.3.26045, triton 3.6.0,
flag_gems 5.4.0, `HIP_VISIBLE_DEVICES=3`, `DTK_VISIBLE_DEVICES=3`,
`ROCR_VISIBLE_DEVICES=null`.

**Evaluate** (`experiments/nan-to-num-bw1000/builder/evaluate-smoke/result.json`,
sha256 `bb7bcf21...`, log `evaluate-smoke.log`): `status=passed,
full_passed=true, score=0.2347, raw_score=0.234672, native_geo_mean=0.2347,
flag_gems_geo_mean=2.992, timed_cases=12, timing_boundary=defaults`, 80/80
candidate checks and 36/36 baseline rows.  (An earlier smoke run before the
fresh-stream representative change scored 0.2435; both are in the expected
round-0 0.2–0.3 band.)

| case | dtype | shape | iters | native ms (no-arg) | flag_gems ms | starter ms | native_aten control ms | baseline source | speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| timing-0 | float16 | [1024] | 400 | 0.005998 | 0.145208 | 0.042233 | 0.009526 | native | 0.1420 |
| timing-1 | float16 | [65536] | 200 | 0.006098 | 0.145894 | 0.042588 | 0.009633 | native | 0.1432 |
| timing-2 | float16 | [1048576] | 60 | 0.006635 | 0.146093 | 0.043323 | 0.010384 | native | 0.1531 |
| timing-3 | float16 | [4096, 4096] | 20 | 0.057056 | 0.150080 | 0.061840 | 0.055504 | native | 0.9226 |
| timing-4 | bfloat16 | [1024] | 400 | 0.006055 | 0.146188 | 0.042643 | 0.009577 | native | 0.1420 |
| timing-5 | bfloat16 | [65536] | 200 | 0.006241 | 0.146297 | 0.042738 | 0.009659 | native | 0.1460 |
| timing-6 | bfloat16 | [1048576] | 60 | 0.006784 | 0.146848 | 0.043624 | 0.010408 | native | 0.1555 |
| timing-7 | bfloat16 | [4096, 4096] | 20 | 0.056144 | 0.150048 | 0.061136 | 0.056104 | native | 0.9183 |
| timing-8 | float32 | [1024] | 400 | 0.006585 | 0.147929 | 0.043211 | 0.009840 | native | 0.1524 |
| timing-9 | float32 | [65536] | 200 | 0.006123 | 0.146581 | 0.042609 | 0.009622 | native | 0.1437 |
| timing-10 | float32 | [1048576] | 60 | 0.006707 | 0.146909 | 0.043603 | 0.010355 | native | 0.1538 |
| timing-11 | float32 | [4096, 4096] | 20 | 0.107096 | 0.152712 | 0.110048 | 0.106056 | native | 0.9732 |

Interpretation: for small/medium shapes the starter is CPU/host-dispatch bound
on the standard Triton metacall (~42–44 us/call), while native `A.nan_to_num_()`
dispatches in ~6–7 us; at 4096x4096 the kernel execution dominates and the
starter reaches 0.92–0.97x of native.  The probe's kernel sweep (separate,
candidate-side) measures the direct compiled Triton launcher path, so the task
has clear optimization headroom above the round-0 score (threshold 1.0).

**Evaluator rejection smoke.**  A deliberately wrong no-op candidate
(`experiments/nan-to-num-bw1000/builder/broken_candidate.py`, sha256
`157d6560e16066df472be66727cecf6e530901d10d1d1f4bfceda5d13a52813c`, returns
`A` unmodified) was run through `remote_eval.py preflight`: exit **1**,
`status=failed, passed=19/80` (official 6/18 — only the six finite shape-[1]
cases pass, supplementary 12/54, contract 1/8, baseline 36/36), 61 failed cases,
first failure `AssertionError: Tensor-likes are not close!` on
`nan_to_num_-correctness-2` (NaN/±inf not replaced).  Evidence:
`experiments/nan-to-num-bw1000/builder/broken-preflight/preflight.json`
(sha256 `54f90d42...`) and `broken-preflight.log`.  Independent starter edge
testing (`builder/test_starter.py`, log `builder/test_starter.log`, 104/104 checks: all 18 official cases,
defaults/finite/nonfinite/none params contiguous+strided, transpose, permuted3d,
empties, 0-d scalars and 0-d views, offsets 0/1/3/7/8, unaligned stride-2,
rank-10 non-contiguous, non-default stream, int no-op, baseline explicit
params) passed on the device.

## Provenance of local material

- Container FlagGems 5.4.0 files (copied into `provenance/`):
  - `provenance/flag_gems_ops_nan_to_num_.py` — sha256 `7f1caadc9745c8404d01f6b7c445f66689f69304a7dbe9c5995e1072ce32bad8`
  - `provenance/flag_gems_ops_nan_to_num.py` — sha256 `98aa6e1d1296e15343e349e03948d4427849b5a5777ec9d7de464416c16eb27e`
- Delivered contract material: `operators/nan_to_num_/contracts/` (copied
  byte-identically as `definition.json`, `correctness.jsonl`, `timing.jsonl`);
  delivered oracle `contracts/oracle.py` (sha256 `ffdc1f14...`) copied to
  `provenance/delivery_contracts_oracle.py`; delivered retained source sha256
  `8db3017f41401d6eaa16584fca0ae77b27022244ceeea14e3afbf0e40c4000c3`.
  See `PROVENANCE.md` for the full hash table.
- Probe baseline evidence (remote `/work/kda-nan-to-num/probe/results/` and
  `raw/`): `baseline.json` (`aa324720...`), `baseline_matrix.csv`
  (`12b47b19...`), `baseline_correctness.json` (`25eef250...`),
  `call_form_probe.json` (`935f82d7...`), `env_check.json` (`6b8e968a...`);
  copies under `experiments/nan-to-num-bw1000/builder/probe-evidence/`.

## Hardware assumptions and score-series isolation

- Hygon BW1000 DCU (`BW`, `gfx936:sramecc+:xnack-`, 80 CUs, 64 GiB HBM, 8 MiB
  L2), torch 2.9.0, HIP `6.3.26045`, FlagTree Triton 3.6.0, FlagGems 5.4.0,
  inside container `kda-torchprof-bw1000` on ssh host `baai-bw1000`.
- `remote_eval.py` selects the device with `HIP_VISIBLE_DEVICES` /
  `DTK_VISIBLE_DEVICES` (default index 3, override `KDA_NTN_DEVICE` 0..7) and
  unsets `ROCR_VISIBLE_DEVICES`; all GPU work serializes on
  `/work/kda-nan-to-num/gpu.lock`; Triton kernels share
  `/work/kda-nan-to-num/triton-cache`; task work dirs live under
  `/work/kda-nan-to-num/task-runs`.
- Scores are `dcu_nan_to_num__best_of_native_torch_flag_gems_5.4.0`-series only;
  never compare with CANN/Ascend, NVIDIA `native_pytorch`, or other
  `reference_kind` records.  `reference_kind` `dcu_nan_to_num__pytorch_v1`
  identifies the correctness oracle; baseline and oracle kinds are distinct
  fields in `task.json` and every result JSON.
