# Baseline notes — `hardswish` on Hygon BW1000 (DCU)

This file records the performance-baseline choice, provenance, target semantics
observations, and the probe evidence that justifies them.  It is **not** the
correctness oracle (`reference.py`) and never overrides the frozen contract
(`definition.json`, `correctness.jsonl`, `timing.jsonl`).

## Target / series

| Field | Value |
| --- | --- |
| Task | `tasks/hardswish_bw1000` (`hgkda.task/v1`, backend `dcu`, `gate=strict_triton`, trusted task) |
| Target | Hygon BW1000 DCU (`BW`, gfx936 `sramecc+:xnack-`, 80 CUs, 64 GiB HBM, 8 visible HCUs), ssh host `baai-bw1000`, container `kda-torchprof-bw1000` |
| Stack | `/flagos/bin/python3`: `torch.__version__ == 2.9.0` (pip metadata `torch 2.9.0+das.opt1.dtk2604`), HIP `6.3.26045`, FlagTree Triton `3.6.0`, FlagGems `5.4.0` |
| Contract source | frozen delivery `operators/hardswish/` from distribution `0.9.1` hash `894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f`; `definition.json` sha `83fe53c2…`, `correctness.jsonl` sha `0cf70789…`, `timing.jsonl` sha `24b10b38…` (copied byte-identically from `contracts/`) |
| Oracle kind | `dcu_hardswish__pytorch_v1` (correctness only; `reference.py` = delivered `references/pytorch/oracle.py`, byte-identical sha `4f08e36c…`) |
| Baseline series | `dcu_hardswish__best_of_native_torch_flag_gems_5.4.0` (Hygon BW1000 only; never compare with CANN/Ascend, NVIDIA `native_pytorch`, or other reference kinds) |
| Baseline pool | `baseline_ms = min(native_ms, flag_gems_ms)` per timing case; score = geomean over the 12 official timing cases |

Device selection: `HIP_VISIBLE_DEVICES=3 DTK_VISIBLE_DEVICES=3` (container
`cuda:0`), `ROCR_VISIBLE_DEVICES` unset; `TRITON_CACHE_DIR=/work/kda-hardswish/triton-cache`,
`OMP_NUM_THREADS=1`; every device run (probe, preflight, evaluate) serialises on
`flock /work/kda-hardswish/gpu.lock`.  The prober's initial idle check (device
message, 17:0x local / 09:0x container) found all 8 HCUs idle at 0% HCU/VRAM and
selected physical device 3; the builder's own `hy-smi` check immediately before
the final runs also showed all 8 HCUs idle (0% HCU, 0–1% VRAM).  Always re-check
`hy-smi` before a long run (shared host).

Probe artifacts: container `/work/kda-hardswish/probe/` (scripts, `raw/`,
`results/`), local copy `experiments/hardswish-bw1000/probe/`.  At the time this
task was built the results available and reconciled here were
`env_api.json`, `fg_surface.json`, `cudnn_surface.json`, `semantics.json`,
`timing.json`, `host_overhead.json`, `import_effect.json`; `alt_impl.json`
(framework/cuDNN search plus torch.compile default/dynamic modes) was also
available; `report.md` was still being finalized by the prober at task
finalization (it only consolidates the evidence above and does not affect the
evaluator — see below).

## Operator contract (frozen)

`definition.json` (`api_version v6.2`): callable `hardswish(x) -> out`; outputs
`out`; `effects.mutates=[]`, `effects.returns_alias_of={}` — out-of-place, new
tensor.  Semantics: `hardswish(x) = x * clamp(x + 3, 0, 6) / 6`, evaluated by
the target PyTorch reference `torch.nn.functional.hardswish` in fp32 opmath
(`x * min(max(x + 3, 0), 6) * (1/6)`, then cast to the input dtype).  The task
contract additionally requires `out` to be a NEW dense **contiguous** tensor
with the same shape/dtype/device as `x`, no alias with `x` or its storage, and
`x` bit-identical after the call (including storage gaps).

### Target semantics measured on BW1000 (probe `semantics.json`, `fg_surface.json` + evaluator preflight)

hardswish is **not** a bit-exact operation.  The evaluator never hard-codes
special-value expectations; every expected value comes from the target
`F.hardswish` output at run time.  Measured target behaviour (native
`F.hardswish` / `_C._nn` / `aten.default` / `aten.packet` are bit-identical):

- `-inf` → **NaN in every dtype**: fp16 `0xfe00` (negative NaN), bf16 `0x7fc0`,
  fp32 `0xffc00000` (negative NaN).  `+inf` → `+inf`.  `+65504` stays `65504`;
  `-65504` → zero.
- **Signed zeros are dtype-dependent on the target**: fp16 returns `+0.0`
  (`0x0000`) for `-0.0` and for every finite `x <= -3` (e.g. `-3.5 → 0x0000`),
  while bf16/fp32 preserve `-0.0` (`0x8000` / `0x80000000`) for `-0.0` and for
  `x <= -3`.  This was measured directly on the target: `fg_surface.json`
  `quick_layout_facts` ref bits and `semantics.json` `edge_vector` /
  `signed_zero_and_range` show fp16 `native_expected_bits[5] = 0x0000` vs CPU
  PyTorch `0x8000`; our preflight boundary vector shows fp16 reference values
  `0.0` at inputs `-0.0`, `-3.5`, `-3.0` and zero sign bits all `False`, while
  bf16/fp32 show `-0.0` and sign bits `True`.  This differs from CPU PyTorch
  (fp16 CPU keeps `-0.0`).  The oracle is the **target** `F.hardswish`, and the
  frozen tolerance treats `+0.0` and `-0.0` as equal, so signed-zero sign bits
  are **recorded observations only and never gate pass/fail**.
- Boundary `±3`: `-3.0` → `-0.0` (fp16 `+0.0`), `nextafter(-3, +inf)` →
  small negative (`fp32 -1.19209e-07`), `+3.0` → `3.0`, `nextafter(3, +inf)` →
  `3.00000024`/`3.00000048` depending on entry (within fp32 tolerance; FlagGems
  fp32 differs by ≤1 ulp at `x` just above 3).
- **NaN payload/sign bits are not uniform across implementations**: native bf16
  NaN is `0x7fc0`; FlagGems bf16 NaN is `0x7fff`; the round-0 starter bf16 NaN
  is `0x7fff` too.  fp16/fp32 NaN bit patterns match native for FlagGems and the
  starter.  Nan payload/sign bits are excluded from the contract (NaN positions
  are compared; payload match is recorded as `nan_bits_match_native`).

Consequently `_check_values` requires: frozen per-dtype tolerance
(`atol=rtol=0.015` for fp16/bf16, `atol=rtol=0.0001` for fp32,
`equal_nan=True`), an exact NaN mask, and an exact infinity mask with matching
infinity sign bits; it records `nan_bits_match_native`, `nonnan_bits_match`,
`nonnan_total`, and `bit_match_ratio` without failing on non-NaN bit or
signed-zero differences.

Frozen cases: 18 correctness cases = 3 dtypes (float16/bfloat16/float32) × 6
shapes `[1]`, `[1025]`, `[7,9]` × strided false/true (all with `special=true`,
which the delivered oracle applies only when `numel >= 7`; the `[1]` cases
therefore carry no injected edge values, and the evaluator's own
contract/additional checks cover `-inf`, NaN, signed zero and ±3 boundary
values explicitly).  12 timing cases = 3 dtypes × shapes `[1024]`, `[65536]`,
`[1048576]`, `[4096,4096]`, all contiguous.  Per-dtype tolerances:
fp16/bf16 `atol=rtol=0.015`, fp32 `atol=rtol=0.0001`,
`required_matched_ratio=1.0`, `equal_nan=true`.

## Baseline pool

`baseline.py` provides two pinned **full-call out-of-place** implementations and
the evaluator uses `baseline_ms = min(native_ms, flag_gems_ms)` per timing case:

1. **Native (pinned)**: `torch._C._nn.hardswish(x)` (`NATIVE_POOL_KEY =
   "native_c_nn"`), torch 2.9.0.  This is the builtin C binding that
   `torch.nn.functional.hardswish` (the delivered oracle entry) is a Python
   wrapper around; all callable native entries dispatch to the same native ATen
   CUDA/HIP kernel
   `vectorized_elementwise_kernel<8, at::native::hardswish_kernel...>` (verified
   by `env_api.json` profiler; `aten::hardswish` is a native CUDA op, not a
   composite decomposition).  Full call: one Python call allocates a fresh
   output, launches the compiled kernel on the current stream and returns the
   new tensor.
2. **FlagGems 5.4.0**: `flag_gems.ops.hardswish.hardswish(x)`.  Installed source
   (`ops/hardswish.py`, sha `180657de…`) materialises `x_contig = x.contiguous()`,
   allocates `torch.empty_like(x_contig)` and launches `hardswish_kernel`
   (BLOCK_SIZE=1024, fp32-staged `xf * min(max(xf+3,0),6) * (1/6)`).  It returns
   a new dense contiguous tensor.  Unlike FlagGems 5.4.0 `fix`, it does **not**
   assert contiguous input: non-contiguous inputs are copied through
   `x.contiguous()` (probe `quick_layout_facts`: strided input OK, output
   contiguous, no alias, input not mutated).  It therefore supports **all 18
   official correctness cases** (`semantics.json` `official_correctness` /
   `summary.official_pass_by_entry`: `fg_ops_hardswish: 18/18`), so
   `FLAG_GEMS_UNSUPPORTED_CASES = ()` and baseline sanity is native 18/18 +
   FlagGems 18/18 = 36/36.  All 12 timing cases are contiguous, where
   `x.contiguous()` is a no-op.

### Why `native_c_nn` is the pinned native pool entry

Probe `timing.json` measured all callable entries on the 12 official timing
cases (interleaved full call; 5 warmup / 11 trials, odd trials reversed; 400 /
200 / 60 / 20 iters; median; physical GPU 3 under `gpu.lock`).  Entry medians
(µs):

| case | dtype | shape | `F.hardswish` (oracle) | `_C._nn.hardswish` (pinned) | `aten.hardswish` packet | `aten.default` | `aten.out` + fresh `empty_like` | `aten.out` prealloc | `aten.hardswish_` inplace | FlagGems `hardswish` | baseline (native) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | float16 | [1024] | 11.91 | **11.74** | 14.43 | 14.54 | 18.51 | 10.67 | 10.41 | 78.99 | 11.74 |
| 1 | float16 | [65536] | 12.01 | **11.63** | 14.42 | 14.42 | 18.46 | 10.66 | 9.56 | 78.67 | 11.63 |
| 2 | float16 | [1048576] | 12.55 | **12.28** | 15.42 | 15.40 | 19.37 | 11.36 | 10.24 | 79.33 | 12.28 |
| 3 | float16 | [4096,4096] | 54.70 | **52.64** | 53.75 | 53.56 | 55.50 | 53.24 | 53.70 | 83.29 | 52.64 |
| 4 | bfloat16 | [1024] | 12.06 | **11.80** | 14.56 | 14.70 | 18.46 | 10.64 | 9.58 | 78.57 | 11.80 |
| 5 | bfloat16 | [65536] | 12.31 | **12.02** | 14.85 | 14.86 | 18.78 | 10.84 | 9.78 | 79.30 | 12.02 |
| 6 | bfloat16 | [1048576] | 13.12 | **12.73** | 15.85 | 15.89 | 19.90 | 11.60 | 10.44 | 79.56 | 12.73 |
| 7 | bfloat16 | [4096,4096] | **53.31** | 53.38 | 56.19 | 53.89 | 56.59 | 53.49 | 54.47 | 82.50 | 53.31 |
| 8 | float32 | [1024] | 11.91 | **11.56** | 14.30 | 14.52 | 17.97 | 10.51 | 9.49 | 76.88 | 11.56 |
| 9 | float32 | [65536] | 12.20 | **11.86** | 14.63 | 14.73 | 18.28 | 10.73 | 9.60 | 77.08 | 11.86 |
| 10 | float32 | [1048576] | 13.03 | **12.73** | 15.59 | 15.78 | 19.35 | 11.64 | 10.39 | 78.18 | 12.73 |
| 11 | float32 | [4096,4096] | **102.14** | 104.56 | 104.27 | 102.71 | 103.24 | 102.18 | 103.94 | 106.76 | 102.14 |
| geo-mean | | | 18.82 | **18.45** | 21.76 | 21.75 | 25.97 | 17.18 | 16.03 | 81.27 | |

- **`_C._nn.hardswish` is the fastest fair native full-call entry** (geo-mean
  18.45 µs), beating `F.hardswish` on the 10 host-bound cases by 0.17–0.38 µs
  (1.4–3.2%) and tying it within kernel-bound noise on the four 4096² cases;
  `F.hardswish` is ~0.8% slower geo because of its Python wrapper
  (`has_torch_function_unary` + call).  The probe's per-case native best is
  `_C._nn` on 10/12 cases and `F` on the two kernel-bound cases where the
  difference (0.07 µs bf16 4096², 2.4 µs fp32 4096²) is inside A/A drift
  (`C_nn` A/A 0.65% mean / 2.19% max; `F` 1.05% / 3.08%).  The pinned
  `_C._nn` still beats FlagGems on all 12 cases, so the pool denominator is
  unambiguous; `NATIVE_POOL_KEY = "native_c_nn"` is confirmed by the probe and
  by our own evaluate (below).
- The oracle entry `F.hardswish`, `torch.ops.aten.hardswish` and
  `torch.ops.aten.hardswish.default` are timed as **controls only** (not
  pooled); `aten.hardswish.out` with a fresh output in the wrapper is also a
  control.  None of them ever enters `baseline_ms`.
- **Not fair full call (not pooled, not even evaluator controls)**:
  `aten.hardswish.out` with a *preallocated* out (17.18 µs geo) and
  `aten.hardswish_` in-place (16.03 µs geo) are faster floor references because
  they omit output allocation / violate out-of-place; FlagGems
  `hardswish_out` prealloc (64.19 µs) and `hardswish_` in-place (61.78 µs) are
  likewise not the same boundary.  They are reported in the probe only.
- **FlagGems** is 3.6–6.6× slower than native on the 12 timing cases (geo 81.27
  µs; host-bound ~77–80 µs small/medium and ~82–83 µs 16-bit 4096², ~107 µs
  fp32 4096²).  Native wins the probe pool 12/12.
- **Host-overhead decomposition** (`host_overhead.json`, fp32 `[1024]`):
  native `F.hardswish` host enqueue median 9.32 µs (wall 9.66 µs),
  `_C._nn.hardswish` ~9.4–9.9 µs; FlagGems `ops.hardswish` host enqueue
  73.19 µs (wall 73.60 µs) — the FlagGems small/medium cost is almost entirely
  the Python/Triton launcher path, not the ~3 µs device kernel.  A bare
  `empty_like` allocation control is ~3.6 µs host / ~4.0 µs event.  Random vs
  zero-filled data gives the same timings within noise
  (`partD_data_independence`), so input distribution is not a confounder.

### torch.compile (probe-only, never pooled, NOT in evaluator CONTROLS)

`torch.compile` / Inductor was run by the prober as a probe-only control
(`alt_impl.json`, `torch_compile.modes.default` / `dynamic`, all 12 timing
cases): `torch.compile(F.hardswish)` lowers hardswish to a Triton elementwise
kernel and **matches eager bit-for-bit** (`matches_eager=true`,
`bits_equal_eager_ratio=1.0`, 0 failures), but its full-call medians are
16.16–17.37 µs on small/medium shapes vs native 9.7–10.7 µs (+60–65% slower;
dynamic mode 19.6–22.2 µs), 54.0–56.1 µs vs 53.2–55.6 µs on 16-bit 4096² and
103.35 vs 102.81 µs on fp32 4096² (break-even only on the largest
kernel-bound case, inside noise).  It is a JIT compiler wrapper, not a vendor
library, and is not a legitimate baseline candidate (guard/wrapper overhead);
`other_impl_conclusion.torch_compile_inductor` records the same.  Per lead
review it is deliberately **not** in `baseline.CONTROLS` and is never invoked
by the evaluator: per dtype/shape Inductor compile/guard behaviour on this DCU
stack is not a pinned vendor full-call implementation and must not be able to
fail a candidate evaluation.  `baseline.py` keeps a lazy `torch_compile_run`
helper for probe reproducibility but `CONTROLS` contains only `native_f`,
`native_aten`, `native_aten_default`, `native_out`; the evaluator also
validates optional controls tolerantly (a failed control is recorded in
`control_errors` and skipped for that case, never failing the candidate).
`torch.compile` never enters `baseline_ms`.

Other frameworks (probe `alt_impl.json` `framework_search`): no hardswish
implementation exists in installed `vllm`, `apex`, `flash_attn`, `triton`,
`transformer_engine`, `deep_gemm`, `sglang` or `xformers`; torch and FlagGems
are the only installed hardswish implementations (`torch._inductor/cpp_utils.py`
mentions hardswish only for CPU C++ codegen).  `other_impl_conclusion`:
`cudnn_hipdnn_hardswish = unavailable`, `flag_gems = only third-party GPU
hardswish implementation installed`.

### cuDNN / hipDNN

`torch.backends.cudnn.version()` reports **`2018000`** (enabled and available),
but on this DTK stack that is a **MIOpen/hipDNN shim**, not a real cuDNN 9.24
(probe `cudnn_surface.json`): `torch.backends.cudnn` exposes only internal `m`;
`torch._C` has no hardswish symbol and no cuDNN graph API binding
(`torch._C._cudnn` has only RNNMode/getVersion/is_cuda); the `aten::hardswish`
dispatch table has no CUDNN key (CPU/CUDA/Autograd/Meta/Tracer/FuncTorchBatched);
`/opt/dtk/include/miopen/cudnn_mocker.hpp` activation modes are
SIGMOID/RELU/TANH/CLIPPED_RELU/ELU/IDENTITY/SWISH with **no HARDSWISH**; the
MIOpen activation enum has no hardswish; the hipDNN headers/libs
(`libMIOpen.so`, `libhipdnn.so` exist under `/opt/dtk/lib`) contain no hardswish
symbol.  So cuDNN/hipDNN has no hardswish activation API or PyTorch binding, and
the CUDA/cuDNN-class vendor counterpart for this memory-bound elementwise op is
the native ATen HIP kernel.  Recorded in `baseline.py::CUDNN_UNAVAILABLE` and in
every evaluator result (`cudnn_unavailable: true`, `cudnn` detail object).

### FlagGems import side effects

`baseline.py` imports `flag_gems.ops.hardswish.hardswish` directly;
`flag_gems.enable` is never called and no dispatch table is monkeypatched.
Probe `fg_surface.json` / `env_api.json` confirm the `aten::hardswish`,
`aten::hardswish.out`, `aten::hardswish_`, `aten::hardswish_backward` and
`aten::hardsigmoid` dispatch dumps are **byte-identical** before/after the
import; the only changed key is the unrelated `aten::cudnn_convolution`
(FlagGems 5.4.0 registers its patched convolution at import, emitting the
one-time `UserWarning` about overriding a previously registered CUDA kernel).
`import_effect.json` records the same dispatch hashes before/after
(`aten::hardswish = 5f67053ee9b01e14`, `aten::hardswish_ = 0d6c8628e47b11d6`
both unchanged; `aten::cudnn_convolution` changed) and an import time of
~5.3 s.
`flag_gems.__init__` registers no hardswish entries until `enable()` is called
(`registry_entries_in_init.hardswish = false`).  `baseline.py` is imported
before any timing so both implementations run in the same process.

### Timing protocol in the evaluator

The evaluator mirrors the probe protocol for all timed entries (candidate,
pinned native, FlagGems, and the four native controls): 5 warmup rounds, 11
trials, odd trials reversed, iters 400 / 200 / 60 / 20 by numel
(≤1024 / ≤65536 / ≤1048576 / larger); `torch.cuda.Event` around a batch of
`iters` full calls divided by `iters`; median of the 11 trials; independent
input tensor per entry (an error in one implementation never contaminates
another); **no input reset** is required because hardswish is out-of-place and
does not mutate its input (verified: `_assert_input_unchanged` on every timed
probe, plus probe `x_unchanged_after_case: true` on all 12 cases).
`baseline_ms = min(native_ms, flag_gems_ms)`; `speedup = baseline_ms /
candidate_ms`; score = geomean of the 12 speedups.  `timing_protocol` is stored
in `result.json`.

## Evaluator ledger

- **18 official correctness cases** (frozen `correctness.jsonl`), oracle =
  `reference.py` (`F.hardswish` on the target).
- **63 supplementary rows** = 18 official-mirror + 18 fresh-stream (9
  representative cases × current/non-default stream, fresh seeds) + 27
  additional (3 dtypes × 9: 7 layouts `empty`, `scalar`, `offset`, `transpose`,
  `slice2d`, `permuted3d`, `tail`; alignment sequence offsets 0/1/3/7/8 on 1024
  elements; special/boundary vector in flat and `base[..., 0]` strided layouts).
- **8 contract checks**:
  1. `outplace_new_contiguous_and_input_unchanged` — new dense contiguous
     output, no alias, input logical bits and storage gaps unchanged, across
     contiguous/transpose/strided-tail/gappy-slice for 3 dtypes;
  2. `repeated_calls_no_cache` — repeated and interleaved calls return distinct
     fresh buffers; first output not overwritten; inputs unchanged;
  3. `strided_gap_protection` — `base[...,0]`, `base[1::2]`, gappy 2-D slice,
     dense transpose and unaligned offset+stride views; gaps bit-identical;
  4. `special_values_and_signed_zero` — target-driven boundary vector
     `[-inf, -65504, -3.5, -3, -2.5, -0, 0, 0.5, 2.5, 3, 3.5, 65504, +inf, NaN,
     nextafter(-3), nextafter(3)]` in flat and strided layouts; pass/fail only
     on frozen tolerance + `equal_nan` + NaN mask + infinity mask/sign;
     `-inf` result, signed-zero sign bits, NaN payload bits, zero positions and
     bit-match statistics are recorded observations (no hard-coded guesses);
  5. `empty_and_scalar` — empty shapes `(0,)`, `(0,5)`, `(2,0,3)`, `(0,7,9)`,
     0-d contiguous scalar and 0-d scalar view inside a larger storage, with
     reference-candidate comparison and neighbour storage guards;
  6. `storage_offset_and_alignment` — offsets 0/1/3/7/8, 2-D storage-offset
     slice with gaps, unaligned offset+stride 2;
  7. `non_default_stream` — non-default stream + caller-stream snapshots;
  8. `baseline_sanity` — native 18/18 and FlagGems 18/18 (declared unsupported
     set `()`).
- **Baseline sanity**: native 18/18, FlagGems 18/18 → 36/36.
- **Controls** are validated on fresh timing inputs and timed, but never pooled;
  a control failure is recorded in `control_errors` and skipped for that case
  (candidate/pool failures remain fatal).

## Starter round-0 evidence

The starter is deliberately simple (strict Triton; flat masked contiguous kernel
+ rank-generic strided kernel; BLOCK 1024 / 4 warps; fp32 opmath; no host
caching).  Final validation (see `PROVENANCE.md` for exact hashes and output
locations):

- Static gate: `static_passed: true`, `issues: []`, `bridge_candidates: []`,
  `triton_kernels: ["_hardswish_value", "_hardswish_flat",
  "_hardswish_strided"]`, `portability.required: false`.
- Preflight: `status=passed`, `89/89` (`official 18/18`, `supplementary 63/63`,
  `contract 8/8`), `baseline 36/36`.
- Two evaluate runs on the same starter (one before a wording-only cuDNN/label
  cleanup, one on the final files) both passed with `score` 0.2679 / 0.255 and
  `raw_score` 0.267936 / 0.254963; the spread is host-bound A/A drift on the
  ~11 µs native denominator (the starter itself stayed ~64–65 µs small/medium).
  The final-file run is authoritative: `status=passed`, `full_passed=true`,
  `score=0.255` (`raw_score=0.254963`), `timed_cases=12`,
  `control_errors=[]`.  Geomeans: native (denominator) `0.255`, FlagGems
  `1.1437`; controls `native_f 0.2622`, `native_aten 0.2959`,
  `native_aten_default 0.2914`, `native_out 0.3511`; `min_speedup=0.1651`.
  Native wins the pool on all 12 timing cases (`baseline_source=native` 12/12).
- Starter latency ~63.6–65.5 µs small/medium (Triton metacall/host overhead),
  68.4 / 69.7 µs 16-bit 4096², 105.9 µs fp32 4096² vs pinned native
  ~10.7–11.9 µs small/medium and 52.8 / 53.7 / 104.2 µs at 4096²; FlagGems
  ~74–76 µs small/medium, 79.0–80.0 µs 16-bit 4096², 106.7 µs fp32 4096².
  The round-0 `score=0.255` is below the 1.0 threshold by design; it is a
  correct strict-Triton starting point, not a tuned candidate.
- Bit-match evidence from the preflight boundary vector and official cases: the
  starter is bit-identical to native on all 18 non-NaN boundary elements and
  on the official cases (`bit_match_ratio = 1.0`; fp32 boundary
  `nextafter(3,+inf)` matches `3.00000048`), NaN positions match everywhere;
  NaN payload bits match native for fp16/fp32 and differ for bf16 (starter
  `0x7fff` vs native `0x7fc0`, outside the contract).  Signed-zero sign bits:
  fp16 target and starter both `+0.0` for `-0.0`/`x <= -3`; bf16/fp32 both
  preserve `-0.0` (`zero_signbits_match: true` for all 3 dtypes, but this is
  observation-only and not required).

## Provenance / how to re-run

- Task directory: `tasks/hardswish_bw1000/` (`task.json`, `eval.py`,
  `baseline.py`, `reference.py`, `starter.py`, `remote_eval.py`, `PROVENANCE.md`,
  `provenance/`).
- Probe artifacts: container `/work/kda-hardswish/probe/` and local
  `experiments/hardswish-bw1000/probe/` (see `results/timing.json`,
  `results/semantics.json`, `results/env_api.json`, `results/fg_surface.json`,
  `results/cudnn_surface.json`, `results/host_overhead.json`,
  `results/import_effect.json`; `alt_impl.json` with torch.compile
  default/dynamic evidence was reconciled from the container; `report.md` was
  still being finalized by the prober, and only consolidates the same evidence
  without affecting the evaluator).
- Remote evaluation (serialized on `/work/kda-hardswish/gpu.lock`, device 3):
  `cd tasks/hardswish_bw1000 && python3 remote_eval.py preflight --source starter.py --output <dir>`
  and `python3 remote_eval.py evaluate --source starter.py --output <dir>`.
  Formal runs must go through `kda_advance`/`kda_start` so results stay
  SHA-bound (`KDA_HARDSWISH_DEVICE` overrides the device).
- Scores are comparable only within
  `dcu_hardswish__best_of_native_torch_flag_gems_5.4.0` on this BW1000 device
  series; never compare with CANN/Ascend, NVIDIA `native_pytorch`, or other
  reference kinds.
