# Performance baseline: `negative_` on Hygon BW1000 (DCU)

This task's **performance baseline** (speedup denominator) is the per-case
faster of two pinned full-call in-place implementations, timed interleaved in
the same evaluator process on the same device.  The correctness oracle
(`reference.py` = delivered `gen_inputs` + `torch.ops.aten.neg_` on the target)
is kept separate from the denominator.

## Baseline pool

### 1. Native vendor implementation (`native_run`)

| Field | Value |
| --- | --- |
| Callable | `A.neg_()` (Tensor method entry, same as the delivered oracle's `getattr(a, 'neg_')()`) |
| Stack | torch `2.9.0+das.opt1.dtk2604`, HIP `6.3.26045`, Hygon BW1000 (gfx936), 80 CUs, 64 GiB |
| Kernel | ATen native CUDA/HIP in-place kernel launched on the current stream; returns the mutated `A` alias; no allocation |
| Role | the CUDA/cuDNN-class high-performance implementation on this backend |

`cuDNN` itself ships no `negative_` / `neg_` API (probe checked the installed
cuDNN surface: only convolution/pooling/norm/attention-style primitives; no
elementwise negation).  For this operator the vendor high-performance
counterpart on Hygon DCU is the native ATen HIP kernel — the HIP counterpart of
the CUDA implementation in the same PyTorch release.  It is one Python full
call that launches the compiled ATen kernel on the current stream and returns
`A`; no output allocation is involved.

**Entry-point correction (measured by probe):** the two native Python entries
have clearly different host overhead on this stack:

| Entry | small/medium shapes (1K-1M) | 4096x4096 fp16/bf16 | 4096x4096 fp32 |
| --- | --- | --- | --- |
| `A.neg_()` (Tensor method, **baseline**) | ~6.0-7.2 us | ~54-56 us | ~104-106 us |
| `torch.ops.aten.neg_(A)` (OpOverload, control only) | ~8.2-9.3 us | ~54-55 us | ~105-106 us |

`A.neg_()` is both faster and the exact entry point the delivered oracle uses
(`getattr(a, 'neg_')()`), so it is the fair full-call boundary and is what
`native_run` calls.  `torch.ops.aten.neg_(A)` is kept as `native_aten_run` and
is reported by the evaluator as `native_aten_ms` / `native_aten_speedup`
**purely as a control**; it never enters `baseline_ms` or the score.

### 2. FlagGems implementation (`flag_gems_run`)

| Field | Value |
| --- | --- |
| Package | `flag_gems 5.4.0` installed in the FlagOS container image |
| Callable | `flag_gems.ops.negative_.negative_(A)` |
| Orchestration | installed `ops/negative_.py` is an API alias dispatching to installed `ops/neg.py`: `pointwise_dynamic(promotion_methods=[(0, "DEFAULT")]) @triton.jit def neg_func(x): return -x`; `neg_(A) = neg_func(A, out0=A)` (in-place, returns `A` alias) |
| Provenance copies | `provenance/flag_gems_ops_negative_.py` (sha256 `b05ec46c...`), `flag_gems_ops_neg.py` (`4e03497e...`), `flag_gems_ops_negative.py` (`06b21e2f...`); no Hygon backend override for `neg`/`negative_` in 5.4.0 |

Full call: the same Python boundary and semantics as `native_run`.  The
FlagGems package is imported only for its op function; `flag_gems.enable()` is
never called and no dispatch table is monkeypatched.

**Measured FlagGems latency:** ~137-143 us/call, essentially flat across the 12
timing cases (dominated by the `pointwise_dynamic` host path), so FlagGems is
slower than native on every timing case and `baseline = min(native, flag_gems)`
is always `native` for this task.  FlagGems remains in the pool as a pinned
Triton-library comparator.

**Known FlagGems 5.4.0 deviation (signed zero):** the installed `-x` kernel
does not flip the sign bit of zero.  For the frozen special input
`[0., -0., nan, inf, -inf, -1., 1.]`:

| impl | result | zero signbits | inf signbits | NaN signbit (fp16/bf16/fp32) |
| --- | --- | --- | --- | --- |
| native `A.neg_()` / `aten.neg_` | `[-0., +0., nan, -inf, +inf, 1., -1.]` | `[True, False]` | `[True, False]` | flipped / kept / flipped |
| starter (XOR Triton) | `[-0., +0., nan, -inf, +inf, 1., -1.]` | `[True, False]` | `[True, False]` | flipped / flipped / flipped |
| FlagGems 5.4.0 `negative_` | `[+0., +0., nan, -inf, +inf, 1., -1.]` | `[False, False]` | `[True, False]` | flipped / kept / flipped |

This is within the frozen official contract tolerance
(`torch.testing.assert_close` treats `+0 == -0`, `equal_nan=True`) and FlagGems
never wins the `min` here, so the baseline sanity rows for FlagGems use the
official-contract rules (tolerance + NaN/inf masks + exact non-zero negation +
alias + metadata + gap + in-place mutation) without requiring the signed-zero
sign bits to match native.  The **candidate** is checked strictly: official
cases, supplementary (`signed-zero` additional rows, `fresh-stream` exact flip)
and contract checks all require correct signed-zero and signed-inf sign bits,
and NaN positions must stay NaN (NaN sign bits are intentionally not compared
with native, because native bf16 `aten.neg_` keeps the NaN sign bit while
fp16/fp32 flip it).  `flag_gems` passes 18/18 official baseline rows under this
policy; the deviation is recorded here and in the evaluator output.

**Import effect:** probe verified the `aten::neg_` dispatch dump and kernel are
identical before/after importing `flag_gems` (only a `cudnn_convolution` spec
override is registered at import).  Probe observed a ~5% native latency shift
between the before-import and after-import measurement passes, attributed to
measurement order/device state.  The evaluator imports `baseline.py` (and hence
`flag_gems`) before any timing and times candidate, native, FlagGems and the
control in one interleaved process, so the comparison is self-consistent.

## Full-call boundary and scoring

- All implementations (candidate, native, flag_gems, native_aten control) are
  timed as one Python full call `fn(tensor) -> out` on the same device/current
  stream/clock state, in-place on their own mutable tensor; no caching of
  results is allowed and no cross-implementation tensor sharing is allowed.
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
  fresh inputs for every timing case (alias, metadata, `assert_close` at the
  case tolerance, exact non-NaN negation, masks/sign bits as applicable); any
  failure aborts timing with `status="failed"`, `full_passed=false`,
  `score=0.0`.
- Every baseline is validated on all 18 official correctness cases before any
  timing.

## Measured smoke results (`starter.py`, 2026-12-28, device index 3)

`starter.py` is the simple strict-Triton round-0 candidate (flat masked kernel
for contiguous inputs, rank-generic strided kernel for non-contiguous views,
exact XOR sign-bit flip, block 1024 / 4 warps, no host launcher caching).  It
passes `preflight` 89/89 (official 18/18, supplementary 63/63, contract 8/8,
baseline 36/36) and `evaluate` with `status=passed, full_passed=true`,
`score=0.2536` (`raw_score=0.253641`), `native_geo_mean=0.2536`,
`flag_gems_geo_mean=3.0273`.

Source sha256: `2a6c126cbcf9719d0282857d18c6f8bbe205448aa7e068944059802e89bf4edf`.
Evidence: `/home/songpl/orca/projects/kda/experiments/negative-bw1000/builder/evaluate-smoke/result.json`.

| case | dtype | shape | native ms (`A.neg_()`) | flag_gems ms | starter ms | native_aten control ms | baseline source | speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| negative_-timing-0 | float16 | [1024] | 0.006029 | 0.139972 | 0.039950 | 0.008164 | native | 0.1509 |
| negative_-timing-1 | float16 | [65536] | 0.006607 | 0.138958 | 0.039106 | 0.008622 | native | 0.1690 |
| negative_-timing-2 | float16 | [1048576] | 0.006907 | 0.138509 | 0.040096 | 0.009229 | native | 0.1723 |
| negative_-timing-3 | float16 | [4096, 4096] | 0.055808 | 0.141096 | 0.060232 | 0.054074 | native | 0.9266 |
| negative_-timing-4 | bfloat16 | [1024] | 0.006075 | 0.138314 | 0.038538 | 0.008199 | native | 0.1576 |
| negative_-timing-5 | bfloat16 | [65536] | 0.006546 | 0.139054 | 0.039162 | 0.008694 | native | 0.1671 |
| negative_-timing-6 | bfloat16 | [1048576] | 0.006944 | 0.137965 | 0.039848 | 0.009341 | native | 0.1743 |
| negative_-timing-7 | bfloat16 | [4096, 4096] | 0.054752 | 0.141184 | 0.061176 | 0.055440 | native | 0.8950 |
| negative_-timing-8 | float32 | [1024] | 0.006063 | 0.139471 | 0.038965 | 0.008110 | native | 0.1556 |
| negative_-timing-9 | float32 | [65536] | 0.006543 | 0.138983 | 0.039547 | 0.008597 | native | 0.1655 |
| negative_-timing-10 | float32 | [1048576] | 0.006992 | 0.139872 | 0.041339 | 0.009333 | native | 0.1691 |
| negative_-timing-11 | float32 | [4096, 4096] | 0.103856 | 0.144752 | 0.106664 | 0.105669 | native | 0.9737 |

Interpretation: for small/medium shapes the starter is CPU/host-dispatch bound
on the standard Triton metacall (~39-41 us/call), while native `A.neg_()`
dispatches in ~6-7 us; at 4096x4096 the kernel execution dominates and the
starter reaches 0.90-0.97x of native.  The probe measured that the direct
compiled Triton launcher path removes most of the host overhead, so the task
has clear optimization headroom above the round-0 score (threshold 1.0).

Probe baseline evidence (same device, independent interleaved 3-way run):
`/home/songpl/orca/projects/kda/experiments/negative-bw1000/probe/results/baseline.json`
and `env_check.json`; native `A.neg_()` 0.0063-0.0072 ms small/medium / 0.0544
(fp16), 0.0546 (bf16), 0.1046 (fp32) ms at 4096x4096; FlagGems 0.137-0.144 ms;
`torch.ops.aten.neg_` 0.0083-0.0091 ms small/medium; native_AA relative
difference median ~0.2%.

## Provenance of local material

- Local FlagGems checkout:
  `Ascend-Optimization/development/dependencies/third_party/FlagGems`
  commit `28edd388faff9e982e7fbb3a196e54a2eda30e59`; installed container files
  are byte-identical to that commit's `src/flag_gems/ops/{negative_,neg,negative}.py`.
- Provenance copies under `provenance/` (excluded from the run snapshot):
  - `flag_gems_ops_negative_.py` — sha256 `b05ec46cb0d95ec9491863132d6630715557767ccd5367be82153edd424339d9`
  - `flag_gems_ops_neg.py` — sha256 `4e03497e4dbcc8bf479eda69f6338a4f89308b7a4ef27ce4404333fbe478e689`
  - `flag_gems_ops_negative.py` — sha256 `06b21e2fbe7d5f1ed807e899fa6630fb1570b3c2d3008f0a1ffbcddf6bec1505`
- Delivered contract material: `operators/negative_/contracts/` (copied
  byte-identically as `definition.json`, `correctness.jsonl`, `timing.jsonl`);
  delivered retained source sha256 `a3c2c0641053bd2da97f548b8124d5e550a0a418dae3fa3512e14cc18007a0ad`.
  See `PROVENANCE.md` for the full hash table.

## Hardware assumptions and score-series isolation

- Hygon BW1000 DCU (`gfx936:sramecc+:xnack-`, 80 CUs, 64 GiB HBM, 8 MiB L2),
  torch 2.9.0, HIP/ROCm `6.3.26045`, FlagTree Triton 3.6.0, FlagGems 5.4.0,
  inside container `kda-torchprof-bw1000` on ssh host `baai-bw1000`.
- `remote_eval.py` selects the device with `HIP_VISIBLE_DEVICES` /
  `DTK_VISIBLE_DEVICES` (default index 3, override `KDA_NEG_DEVICE` 0..7) and
  unsets `ROCR_VISIBLE_DEVICES`; all GPU work serializes on
  `/work/kda-negative/gpu.lock`; Triton kernels share
  `/work/kda-negative/triton-cache`.
- Scores are `dcu_negative__best_of_native_torch_flag_gems_5.4.0`-series only;
  never compare with CANN/Ascend, NVIDIA `native_pytorch`, or other
  `reference_kind` records.  `reference_kind` `dcu_negative__pytorch_v1`
  identifies the correctness oracle; baseline and oracle kinds are distinct
  fields in `task.json` and every result JSON.
