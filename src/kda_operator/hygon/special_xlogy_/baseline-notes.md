# Baseline notes — `special_xlogy_` on Hygon BW1000 (DCU)

This file records the performance-baseline choice, provenance, and the probe
evidence that justifies it.  It is **not** the correctness oracle
(`reference.py`) and never overrides the frozen contract
(`definition.json`, `correctness.jsonl`, `timing.jsonl`).

## Target stack

- SSH host `baai-bw1000`, container `kda-torchprof-bw1000`, workspace
  `/work/kda-xlogy` (host `/data/zhanghanle25z-kda/kda-xlogy`).
- Hygon BW1000 DCU (`BW`, gfx936, 8 visible devices, 64 GiB HBM), device index
  `3` selected with `DTK_VISIBLE_DEVICES=3 HIP_VISIBLE_DEVICES=3` (unset
  `ROCR_VISIBLE_DEVICES`), interpreter `/flagos/bin/python3`.
- torch `2.9.0+das.opt1.dtk2604`, HIP `6.3.26045`, FlagTree Triton `3.6.0`,
  FlagGems `5.4.0`.
- Probe artifacts (remote `/work/kda-xlogy/probe/`, local
  `experiments/special-xlogy-bw1000/probe/`):
  `env_check.json`, `fg_surface.json`, `correctness_sanity.json`,
  `semantics.json`, `timing.json`, `host_overhead.json`, `import_effect.json`,
  `alt_impl.json`, and `report.md`.

## Performance baseline pool

`baseline.py` provides two pinned **full-call in-place** implementations and the
evaluator uses `baseline_ms = min(native_ms, flag_gems_ms)` per timing case:

1. **Native high-performance vendor entry** — `A.xlogy_(B)` (Tensor method),
   torch `2.9.0+das.opt1.dtk2604`.  Dispatch dump: `aten::xlogy_.Tensor` has a
   CUDA (HIP) kernel registered in `RegisterCUDA_0.cpp`; the profiler confirms
   `A.xlogy_(B)` and `torch.xlogy` launch
   `at::native::vectorized_elementwise_kernel<..., at::native::BinaryFunctor<
   ..., xlogy_kernel_cuda ...>>`.  This is the same entry point the delivered
   oracle uses (`kwargs['A'].xlogy_(kwargs['B'])`), so it is the fair full-call
   boundary: one Python call, no output allocation, returns the mutated input
   alias on the current stream.  `torch.ops.aten.xlogy_` (OpOverload) is timed
   only as a control (`native_aten_run`) and is not in the pool; it is
   equivalent to `A.xlogy_` within A/A noise for large shapes and slightly
   slower for host-bound shapes.

2. **FlagGems 5.4.0** — `flag_gems.ops.special_xlogy.special_xlogy_(A, B)`
   (in-place `pointwise_dynamic` Triton kernel with `out0=A`).  It is the
   direct FlagGems implementation of the same operator name.  It supports
   strided A and B operands, returns the mutated input alias, and passes all 18
   official correctness cases; `FLAG_GEMS_UNSUPPORTED_CASES = ()`.
   `flag_gems.ops.xlogy_.xlogy_` is an equivalent in-place FlagGems alternative
   (same pointwise kernel family; measured within a few percent of
   `special_xlogy_` and faster only on some large cases); it is not pooled
   separately because native wins every timing case by a wide margin (see
   below).

### Why these two (and not cuDNN / torch.compile / other frameworks)

- **cuDNN / hipDNN:** `torch.backends.cudnn.version() == 2018000`, enabled, but
  it exposes no `xlogy` attribute; `torch._C` has no cudnn-xlogy symbol;
  `/opt/dtk/include/hipdnn` headers and any cudnn libraries contain no `xlogy`
  hits; `aten::xlogy.Tensor` dispatch keys are CPU/CUDA only (no `CUDNN` key).
  cuDNN/hipDNN has no xlogy primitive or binding, so the native ATen HIP/CUDA
  kernel is the CUDA/cuDNN-class vendor counterpart on this backend.
- **Other frameworks:** `vllm`, `apex`, `flash_attn`, `triton`,
  `transformer_engine`, `deep_gemm`, `sglang`, `xformers` in the container
  contain no `xlogy` implementation; torch and FlagGems are the only installed
  xlogy implementations.
- **`torch.compile` / Inductor:** measured as a control, not a baseline.  The
  compiled call is 125-138 us vs 6-9 us eager on a 1024-element fp32 case
  (compiled/eager +1340% to +1866%, dominated by guard/wrapper overhead; first
  call compiles for 0.1-4.9 s) and lowers to the same ATen/Triton kernels.  It
  is not a pinned full-call implementation and is not pooled.
- **FlagGems `experimental_ops` xlogy entries:** excluded from the pool.  Both
  `experimental_ops/xlogy.py::xlogy_Tensor` and
  `experimental_ops/xlogy_.py::xlogy__Tensor` violate the oracle's NaN
  precedence: with `A == 0` and `B` NaN they return `0` instead of NaN (outside
  the frozen tolerance; 2-4 class mismatches on the edge matrix).  The in-place
  variant additionally rejects non-contiguous input (`RuntimeError: self must be
  contiguous.`, 6/18 official strided cases unsupported).  They are not
  correctness-equivalent to the oracle and therefore cannot be the performance
  denominator.

## Baseline sanity (probe + evaluator)

- `correctness_sanity.json` (18 official cases, oracle-generated strided A and
  contiguous positive B):
  - native `A.xlogy_(B)`, `torch.ops.aten.xlogy_`, `torch.xlogy`,
    `torch.special.xlogy`: 18/18 pass, 0 unsupported.
  - FlagGems `ops.special_xlogy_` and `ops.xlogy_`: 18/18 pass, 0 unsupported.
  - FlagGems `exp_xlogy__Tensor` (in-place): 12/18 pass, 6 unsupported
    (multi-element strided A); `exp_xlogy_Tensor` (out-of-place): 18/18 on the
    official positive-B cases, but fails the broader NaN-precedence edge checks.
- Evaluator `baseline_sanity`: native 18/18, FlagGems 18/18, total 36/36,
  unsupported 0 (declared `FLAG_GEMS_UNSUPPORTED_CASES = ()`).
- `semantics.json` edge matrix (14x14 A/B values, fp16/bf16/fp32):
  native `A.xlogy_(B)`, `torch.xlogy`, FlagGems `ops.special_xlogy_` and
  `ops.xlogy_` have 0 class mismatches and 0 tolerance failures against the
  target reference (FlagGems differs only in bf16 NaN payload bits, which are
  not constrained).  Experimental entries have 2-4 class/tolerance failures.
- Note on `special_xlogy_` input generation: the delivered oracle only strides
  `A` (`base[..., 0]`); `B` is always contiguous and strictly positive
  (`abs(randn)+0.05`).  Broader B values/layouts (B NaN with A=0, B 0/-0/±inf/
  negative, B strided, broadcast B) are exercised by the evaluator's
  supplementary/contract checks.

## Timing evidence (probe, 12 official cases)

Probe protocol: full-call `torch.cuda.Event` timing around a batch of calls;
5 warmup rounds, 11 trials, odd trials reversed, iters 400/200/60/20 by numel;
independent mutable A per entry, A restored from a pristine copy before each
trial (outside the timed region); median of 11 trials.  Device 3.  This probe
ran while a CPU-only verification job was also active on the control host, so
host-bound cases are noisier than a clean formal run; the native-vs-FlagGems
winner is unambiguous regardless (native wins 12/12 by 1.6-20x).

The trusted evaluator uses the same reset-per-trial protocol for all four
timed entries (candidate, native, FlagGems, and the optional `native_aten`
control) and records it in `result.json` under `timing_protocol`:
`special_xlogy_` is in-place and non-idempotent (each call multiplies `A` by
`log(B)`), so without a reset the mutable `A` degenerates to zeros/infinities
after a few dozen calls and stops representing the operator's input
distribution.  The reset copy is outside the timed event window.

| case | dtype | shape | native best us | FlagGems best us | winner | baseline us |
| --- | --- | --- | ---: | ---: | --- | ---: |
| timing-0 | float16 | [1024] | 7.190 | 152.483 | native | 7.190 |
| timing-1 | float16 | [65536] | 5.699 | 151.448 | native | 5.699 |
| timing-2 | float16 | [1048576] | 10.088 | 151.061 | native | 10.088 |
| timing-3 | float16 | [4096, 4096] | 87.344 | 156.184 | native | 87.344 |
| timing-4 | bfloat16 | [1024] | 6.888 | 154.104 | native | 6.888 |
| timing-5 | bfloat16 | [65536] | 7.316 | 153.877 | native | 7.316 |
| timing-6 | bfloat16 | [1048576] | 14.352 | 158.344 | native | 14.352 |
| timing-7 | bfloat16 | [4096, 4096] | 95.296 | 177.456 | native | 95.296 |
| timing-8 | float32 | [1024] | 7.882 | 154.044 | native | 7.882 |
| timing-9 | float32 | [65536] | 5.814 | 156.303 | native | 5.814 |
| timing-10 | float32 | [1048576] | 13.224 | 159.392 | native | 13.224 |
| timing-11 | float32 | [4096, 4096] | 157.064 (`aten.xlogy_`; `A.xlogy_` 159.256) | 163.144 | native | 157.064 |

Probe findings that frame the optimization:

- **Host-bound small/medium cases:** native `A.xlogy_` host enqueue is
  ~5.5 us (fp32 1024) with event-timed full call ~6.9-8.0 us; FlagGems
  `special_xlogy_` is ~151-159 us (dominated by the `pointwise_dynamic` Python
  path, ~154 us host enqueue).  A raw compiled Triton launcher + lean host path
  has the headroom to match/beat native on these cases.
- **Memory-bound large cases:** copy_ (2 streams) is ~1.24-1.30 TB/s;
  3-stream `mul_` is ~81.3 us (fp16/bf16 4096²) and ~159.7 us (fp32 4096²);
  native `xlogy_` is ~87.3 us (fp16), ~95.3 us (bf16), ~159.3 us (fp32) at
  4096².  fp32 4096² is at the 3-stream bandwidth envelope; 16-bit 4096² has
  ~6-14 us of log-compute headroom above `mul_`.
- **A/A drift:** native duplicate mean 2.0% / max 5.6%; FlagGems duplicate mean
  1.1% / max 7.0% (host-bound cases noisiest).  Small differences inside this
  band are not progress.
- **Import effect:** importing FlagGems changes only the unrelated
  `aten::cudnn_convolution` registration; all `aten::xlogy*` and
  `aten::special_xlogy*` dispatch dumps are byte-identical before/after import.
  Pre/post-import timing drift was dominated by run-order/CPU-state noise, not
  by import.  `flag_gems.enable()` is never called.
- **Target-native semantic quirk:** for `B == 1` and finite nonzero `A`, the
  native fp16 kernel returns `+0.0` for every finite `A` (verified for
  A in [-65504, 65504] and sizes 1..1025), while bfloat16/float32 return
  `sign(A) * 0`.  The frozen tolerance (`assert_close`, `equal_nan=True`) treats
  ±0 as equal, and the delivered checker does not constrain signed zeros, so
  the evaluator does not require exact signed-zero agreement; NaN/inf masks and
  signed infinities remain exact.

## Provenance / how to re-run

- Task directory: `tasks/special_xlogy__bw1000/` (`task.json`, `eval.py`,
  `baseline.py`, `reference.py`, `starter.py`, `remote_eval.py`,
  `PROVENANCE.md`, `provenance/`).
- Probe scripts: `experiments/special-xlogy-bw1000/probe/scripts/`; raw results
  under `.../probe/results/` and remote `/work/kda-xlogy/probe/`.
- Remote evaluation (serialized on `/work/kda-xlogy/gpu.lock`, device 3):
  `cd tasks/special_xlogy__bw1000 && python3 remote_eval.py evaluate --source <candidate.py> --output <dir>`.
  Formal runs must go through `kda_advance` so results stay SHA-bound.
- Scores are comparable only within
  `dcu_special_xlogy__best_of_native_torch_flag_gems_5.4.0` on this BW1000
  device series; never compare with CANN/Ascend, NVIDIA `native_pytorch`, or
  other reference kinds.
