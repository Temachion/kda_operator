# Performance baseline: `hardswish` on RTX 5090 (CUDA)

## Choice: pinned baseline pool

The user asked for the performance baseline to include the high-performance
CUDA/cuDNN-class implementation **and** the FlagGems implementation.  The
evaluator therefore times a **pool** of pinned full-call out-of-place
implementations and uses the per-case minimum as the speedup denominator:

```text
baseline_ms = min(native_functional_ms, native_c_nn_ms, native_aten_ms,
                  flag_gems_ms)
```

All entries are full Python calls `fn(x)` that read `x` (never mutate it), allocate
a fresh output tensor, return it, and perform all device work on the live current
stream.  The candidate has the same out-of-place full-call boundary and the same
frozen dtype/shape/layout contract.

1. **Native ATen CUDA — three pinned entries** from `torch 2.14.1+cu130`
   (CUDA 13.0, RTX 5090 / sm_120).  All three dispatch to the **same** compiled
   ATen CUDA out-of-place elementwise kernel on the current stream; their Python
   entry overhead differs slightly, so all three are pinned and the per-case
   minimum is used:
   - `native_functional` — `torch.nn.functional.hardswish(x)`, the same entry as
     the delivered correctness oracle (`return F.hardswish(kwargs['x'])`);
   - `native_c_nn` — `torch._C._nn.hardswish(x)`, the ATen binding called by the
     functional entry (in the smoke run it is the fastest native entry on most
     cases);
   - `native_aten` — `torch.ops.aten.hardswish(x)`, the OpOverload entry (about
     0.7-1.0 us slower in Python on small/medium shapes).

   `torch.profiler` on `F.hardswish(x)` / `torch._C._nn.hardswish(x)` /
   `torch.ops.aten.hardswish(x)` shows the identical CUDA kernel:

   ```text
   void at::native::vectorized_elementwise_kernel<4,
     at::native::(anonymous namespace)::hardswish_kernel(at::TensorIterator&)::...
       {lambda(c10::Half)#1}, std::array<char*, 2ul>, false>(int, ...)
   ```

   and `torch.equal(F.hardswish(x), torch.ops.aten.hardswish(x))` is `True`.
   All three allocate a fresh output tensor (preserve-format `empty_like`
   semantics: contiguous/gappy input -> contiguous output; dense non-contiguous
   input such as transpose or channels-last preserves its dense strides) and
   never mutate `x`.

   Two further native entries are pinned as **timed controls only** (they never
   enter `baseline_ms`):
   - `native_nn_module` — `torch.nn.Hardswish()(x)` (module call wrapper around
     the same ATen kernel; slightly slower than the functional/ATen binding);
   - `native_aten_out` — `torch.ops.aten.hardswish.out(x,
     out=torch.empty_like(x))` (explicit fresh output tensor, same ATen kernel).

   `torch.compile(F.hardswish)` was probed informationally (see
   `provenance/cudnn-ncu-analysis.md`): it is a shape-specialized
   graph-compiled path with ~27-33 us Python guard/compile overhead on
   small/medium shapes (far slower than the ~6.4-7.4 us native full call) and
   only ~4% faster on one fp32 4096x4096 probe; it is not a vendor CUDA/cuDNN
   primitive and is not pinned in the baseline pool.

## cuDNN

cuDNN 9.24 (`torch.backends.cudnn.version() == 92400`) is installed and usable
as a library, but it exposes **no hardswish activation/pointwise primitive and
no PyTorch binding**:

- `cudnn_graph.h` / `cudnn_ops.h` define activation modes only as
  `CUDNN_ACTIVATION_SIGMOID=0, RELU=1, TANH=2, CLIPPED_RELU=3, ELU=4,
  IDENTITY=5, SWISH=6` (no `HARD_SWISH`), and pointwise modes
  `ADD/MUL/MIN/MAX/DIV/MOD/POW/SUB`, unary math modes and activation forwards
  `RELU/TANH/SIGMOID/ELU/GELU/SOFTPLUS/SWISH/GELU_APPROX_TANH` (no hardswish
  mode); there is no `cudnnHardSwish` API and no hardswish symbol in the
  `libcudnn*.so` libraries;
- the `cudnn` and `cudnn_frontend` Python packages are not installed in the
  evaluation venv, and `torch._C` exposes no cuDNN graph/frontend binding;
- `aten::hardswish` never dispatches to cuDNN: it dispatches to the ATen CUDA
  kernel `at::native::hardswish_kernel` via `vectorized_elementwise_kernel`.
- honest caveat: internal cuDNN engine libraries contain CUTLASS-epilogue tag
  strings (`kHardSwish`, `hard_swish`, `ScaledHardSwish` in
  `libcudnn_engines_precompiled.so.9`; `kHardSwish`, `hard_swish` in
  `libcudnn_engines_tensor_ir.so.9`), but these are internal strings only:
  no public header enum/attribute, exported symbol (`nm -D`) or Python
  binding can request a standalone hardswish op.  Full evidence:
  `provenance/cudnn-ncu-analysis.md`.

A 5-node composition (`add -> max -> min -> mul -> mul`) is not a cuDNN
hardswish primitive: it needs intermediate tensors, an out-of-place graph
output and a cuDNN graph driver/frontend binding that is not installed.  Since
`hardswish` is a memory-bound elementwise ATen operation, the CUDA/cuDNN-class
vendor counterpart is the native ATen CUDA `hardswish_kernel_cuda`.  This is
recorded in `baseline.py` (`CUDNN_UNAVAILABLE`), in `PROVENANCE.md`, in
  `provenance/cudnn-ncu-analysis.md`, and in every evaluator result
(`baseline_candidates` entry `cudnn`, `available: false`).

## FlagGems implementation (pinned commit)

Pinned FlagGems commit: `28edd388faff9e982e7fbb3a196e54a2eda30e59` (2026-12-25),
files copied to `provenance/`.  The pinned out-of-place entry
`flag_gems.ops.hardswish.hardswish(x)`:

- normalises `x_contig = x.contiguous()` (a no-op on the contiguous timing
  cases; a real contiguous copy for gappy/strided inputs, so all layouts are
  supported);
- allocates `out = torch.empty_like(x_contig)`;
- launches the generated KernelGen kernel `hardswish_kernel` with
  `BLOCK_SIZE = 1024` (default 4 warps) and grid `cdiv(n_elements, 1024)`;
- the kernel is a flat masked elementwise kernel computing in fp32:
  `xf = x.to(tl.float32); inner = tl.minimum(tl.maximum(xf + 3.0, 0.0), 6.0);
  y = xf * inner * (1.0 / 6.0); y = y.to(x.dtype)`.

Upstream `import flag_gems` cannot run standalone in the evaluation venv: the
package registry imports the optional `sqlalchemy` dependency
(`ModuleNotFoundError: No module named 'sqlalchemy'`; exact error in
`provenance/upstream_import_failure.txt`).  `flag_gems_baseline.py` is therefore
a **self-contained transcription** of the pinned `ops/hardswish.py` source and
kernel with the NVIDIA device context manager transcribed as `torch.cuda`; no
Triton-3.8 compatibility fix was needed for this simple `@triton.jit` kernel
(unlike the `pointwise_dynamic`/`libentry` campaigns).  The adapter never
imports `flag_gems`, never calls `flag_gems.enable()` and never monkeypatches
torch dispatch.  The FlagGems package is never imported and `torch.dispatch` is
untouched.

Measured FlagGems adapter full call on the smoke run is ~16.8-17.7 us on
small/medium cases, ~17.6 us on fp16/bf16 4096x4096 and ~74.4 us on fp32
4096x4096.  In the independent smoke run it won no case; in the evaluator's own
starter smoke run it was the fastest entry on fp32 4096x4096 (73.54 us vs
native 73.88-74.12 us), where all entries are bandwidth-bound at ~73-74 us and
the per-case minimum flips within run-to-run noise.  It is a required part of
the user-requested baseline pool and is timed faithfully on all 12 timing
cases.

## Evaluator protocol

- `eval.py` (schema `hardswish_rtx5090.eval/v1`; preflight schema
  `hardswish_rtx5090.eval.preflight/v1`) times the candidate, the four pool
  baselines and the two controls **interleaved in one process, stream and clock
  state**.  Each implementation receives its own fresh copy of the timed input,
  is validated once against `reference.py` (values within the frozen tolerance,
  out-of-place alias/metadata, input untouched) before warmup, then warmed up
  for the same 500 ms wall time.
- `TIMING_ROUNDS = 9`; each round times every implementation with a fixed
  per-case batch (`1000/500/100/30` calls for numel `<=1024 / <=65536 /
  <=1048576 / larger`) using CUDA events around the batch; the starting order
  rotates each round; per-implementation latency is the median of the nine
  round samples; `baseline_ms` is the per-case minimum over the four pool
  baselines; `speedup = baseline_ms / candidate_ms`; `score` is the geometric
  mean over the 12 frozen `timing.jsonl` cases.  Controls never enter
  `baseline_ms`.
- Correctness: 18 official frozen cases + 63 supplementary (18 official-mirror
  + 18 fresh-stream + 27 additional: 7 layout kinds, alignment sequence,
  hardswish special values/boundaries) + 8 contract rows: (1) out-of-place
  alias/input-untouched/dense output; (2) repeated calls, no stale cache,
  pointer reuse and cross-dtype reuse; (3) strided gap protection; (4) special
  values and `x <= -3 / x >= 3` boundary semantics flat and strided; (5)
  empty/0-d scalar and scalar views; (6) storage offsets and non-16-byte
  alignment; (7) non-default streams; (8) baseline sanity (all four pool
  baselines must pass all 18 official cases).
- Value semantics: tolerance `assert_close` from the frozen case tolerance
  (fp16/bf16 `atol = rtol = 0.015`, fp32 `atol = rtol = 0.0001`,
  `required_matched_ratio = 1.0`, `equal_nan = True`), plus NaN mask, infinity
  mask and signed-infinity equality.  Unlike `fix`, non-NaN bits are not
  required to be identical and signed zeros are not required to match
  (`-3 <= x <= 0` yields `-0` natively; tolerance treats `±0` as equal, which
  matches the delivered checker).

## Measured baseline smoke (round-0 starter, RTX 5090)

From the evaluator's interleaved protocol on the round-0 `starter.py`
(independent smoke script, same protocol; full per-round samples in
`provenance/baseline_smoke.json`):

| case | dtype / shape | F.hardswish us | `_C._nn` us | aten us | nn module us | aten.out us | FlagGems us | starter us | baseline min us (winner) | speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| timing-0 | float16 1024 | 6.537 | 6.503 | 7.411 | 7.595 | 8.215 | 16.874 | 14.895 | 6.503 (native_c_nn) | 0.4366 |
| timing-1 | float16 65536 | 6.401 | 6.330 | 7.300 | 7.478 | 8.081 | 16.847 | 14.850 | 6.330 (native_c_nn) | 0.4263 |
| timing-2 | float16 1048576 | 6.356 | 6.383 | 7.108 | 7.494 | 8.177 | 16.928 | 14.960 | 6.356 (native_functional) | 0.4248 |
| timing-3 | float16 4096x4096 | 12.902 | 12.878 | 12.917 | 12.949 | 12.987 | 17.601 | 15.539 | 12.878 (native_c_nn) | 0.8287 |
| timing-4 | bfloat16 1024 | 6.376 | 6.356 | 7.326 | 7.473 | 8.116 | 16.866 | 14.788 | 6.356 (native_c_nn) | 0.4298 |
| timing-5 | bfloat16 65536 | 6.383 | 6.363 | 7.352 | 7.513 | 8.066 | 16.818 | 14.760 | 6.363 (native_c_nn) | 0.4311 |
| timing-6 | bfloat16 1048576 | 6.460 | 6.423 | 7.151 | 7.609 | 8.234 | 17.148 | 15.249 | 6.423 (native_c_nn) | 0.4212 |
| timing-7 | bfloat16 4096x4096 | 12.877 | 12.858 | 12.909 | 12.944 | 12.954 | 17.676 | 15.472 | 12.858 (native_c_nn) | 0.8310 |
| timing-8 | float32 1024 | 6.397 | 6.371 | 7.308 | 7.458 | 8.104 | 16.908 | 14.817 | 6.371 (native_c_nn) | 0.4300 |
| timing-9 | float32 65536 | 6.394 | 6.380 | 7.287 | 7.527 | 8.105 | 16.930 | 14.890 | 6.380 (native_c_nn) | 0.4285 |
| timing-10 | float32 1048576 | 6.461 | 6.409 | 7.128 | 7.415 | 8.402 | 17.162 | 15.092 | 6.409 (native_c_nn) | 0.4247 |
| timing-11 | float32 4096x4096 | 73.783 | 73.310 | 73.313 | 73.934 | 73.456 | 74.409 | 74.043 | 73.310 (native_c_nn) | 0.9901 |

Per-case minimum: `native_c_nn` on 11 cases and `native_functional` on one
(timing-2); the four pool entries are within ~0.05-0.2 us on the small/medium
cases and within ~0.1-0.5 us on the 4096x4096 cases, so which native entry wins
flips with run-to-run noise.  Starter geomean vs this pool: `0.5126` (min
`0.4212`).  These numbers are smoke evidence only; formal results are bound to
each stage's candidate SHA under `runs-rtx5090/hardswish-*`.

The evaluator's own full run on `starter.py` (same protocol, including
correctness/supplementary/contract and timing) passed 89/89 correctness, 12/12
timing and 72/72 baseline sanity with `score = 0.5134`, `min_speedup = 0.4179`
(small/medium candidate 14.84-15.25 us vs baseline 6.35-6.47 us; fp16/bf16
4096x4096 15.31-15.51 us vs 12.84-12.85 us; fp32 4096x4096 73.38 us vs 73.54 us
FlagGems).  The baseline winner was `native_c_nn` on 11 cases and `flag_gems` on
timing-11 in that run; the per-case minimum is taken from the same-process
measurement, not from any fixed winner.

## Why this is a fair full-call counterpart

- Candidate and all baselines are out-of-place `fn(x)` full Python calls:
  each allocates a fresh dense output tensor, reads `x` without mutation and
  returns the new tensor; all launch on the live current stream.
- The baseline is not the round-0 candidate: `starter.py` is a self-written
  strict-Triton candidate (ordinary Triton metacall, block 1024 / 4 warps, flat
  masked kernel + rank-generic strided kernel), while the baseline pool is
  frozen and contains the native ATen entries and the pinned FlagGems op.
- The candidate must perform all device work in Triton (gate `strict_triton`);
  the FlagGems baseline is allowed to use its own Triton kernel and ordinary
  torch dispatch (it calls `x.contiguous()` for non-contiguous inputs).
- Inputs are generated by `reference.py` exactly like the delivered oracle; all
  12 timing cases are contiguous and use the frozen seeds/dtypes/shapes.

## Score-series isolation

The score series is
`rtx5090_best_of_native_hardswish_entries_and_flag_gems_hardswish` (matching
`baseline.py:BASELINE_KIND` and `task.json:baseline.reference_kind`).  Scores
from this task are comparable only within that reference kind and the same
RTX 5090 device/harness snapshot; they must never be mixed with CANN scores,
DCU `dcu_native_pytorch` records, or a golden-only series.  `reference_kind` in
`task.json`/results is `pytorch` (correctness oracle series);
`baseline.reference_kind` is the distinct baseline series.

## Hardware assumptions

- Device: NVIDIA GeForce RTX 5090 (sm_120), driver 580.196.07, CUDA 13.0,
  torch 2.14.1+cu130, Triton 3.8.0, cuDNN 9.24 (92400).
- No container; native CUDA path (`CUDA_VISIBLE_DEVICES=0`), device interpreter:
  `/home/songpl/profiling-survey-experiments/NVIDIA-SOFTMAX-NSYS-NCU-20261106/.venv/bin/python`
  (harmless `nvidia_cutlass_dsl` `.pth` warning on stderr).
- Nsight Compute: `/usr/local/NVIDIA-Nsight-Compute-2026.3/ncu` (2026.3.1.0;
  `/usr/local/cuda-12.4/bin/ncu` is stale and cannot profile sm_120).  See
  `provenance/cudnn-ncu-analysis.md` for NCU triage readiness.
