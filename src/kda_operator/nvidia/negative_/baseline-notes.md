# Performance baseline: `negative_` on RTX 5090 (CUDA)

## Choice (user-specified pool)

The user asked for the performance baseline to include the high-performance
CUDA/cuDNN-class implementation **and** the FlagGems implementation.  The
evaluator therefore times a **pool** and uses the per-case minimum as the
speedup denominator:

```text
baseline_ms = min(native_tensor_ms, native_torch_ms, flag_gems_ms)
```

1. **Native ATen CUDA — `A.neg_()` (`native_tensor_run`)** from
   `torch 2.14.1+cu130` (CUDA 13.0, RTX 5090 / sm_120).  It dispatches to the
   compiled ATen in-place CUDA kernel
   (`at::native::vectorized_elementwise_kernel<4, ... neg_kernel_cuda>`), runs
   on the current stream, mutates `A`, and returns `A` with no allocation.  The
   delivered oracle's entry is exactly `getattr(a, 'neg_')()`, so this is the
   oracle-parity full-call boundary.
2. **Native ATen CUDA — `torch.neg_(A)` (`native_torch_run`)** from the same
   stack.  It dispatches to the **same** ATen kernel with a different Python
   entry; on this stack it is a few tenths of a microsecond faster on some
   small shapes and ties on the large shapes.  Both native entries are pinned
   in the pool and the per-case faster one is used, so the candidate cannot
   gain an artificial speedup from comparing only against a slower Python
   wrapper.
3. **FlagGems `negative_` (`flag_gems_run`)** — FlagGems at commit
   `28edd388faff9e982e7fbb3a196e54a2eda30e59` (2026-12-25,
   `/home/songpl/orca/projects/kda/Ascend-Optimization/development/dependencies/third_party/FlagGems`):
   - `src/flag_gems/ops/negative_.py` (`negative_(A)` -> `neg_(A)`);
   - `src/flag_gems/ops/neg.py` (`@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")]) @triton.jit def neg_func(x): return -x`; `neg_(A) = neg_func(A, out0=A)`);
   - `src/flag_gems/utils/pointwise_dynamic.py` (generated tile wrapper/kernel,
     `heuristics_for_tile_size(512, *shape)`, `min(65536, num_tiles)` grid,
     `heuristics_for_num_warps(tile_size)` -> 4 warps for tile 512);
   - `src/flag_gems/utils/shape_utils.py` (`heuristics_for_tile_size`,
     `stride_order`); `src/flag_gems/utils/codegen_config_utils.py` (NVIDIA
     `CodeGenConfig(max_tile_size=512, max_grid_size=(65536,...))`);
   - `src/flag_gems/utils/libentry.py` (`@libentry()` per-call key/cache/launch
     host path).

A control entry `torch.ops.aten.neg_(A)` (OpOverload wrapper) is timed and
reported, but never enters `baseline_ms`; it is consistently ~0.9-1.0 us slower
than the two native entries on small/medium shapes (measured 5.55-5.76 us vs
4.65-4.82 us).  `torch.neg(A, out=A)` and `torch._foreach_neg_([A])` were
probed as well and are slower than the two pinned native entries
(`torch.neg(A,out=A)` 5.3-6.6 us small/medium; `_foreach_neg_` 6.2-10.3 us
small/medium and slower on 4096x4096), so they are not in the pool.

## cuDNN

cuDNN 9.24 (`torch.backends.cudnn.version() == 92400`) is installed and
available.  It exposes **no callable/PyTorch `negative_`/`neg_` API**: the graph
backend defines `CUDNN_POINTWISE_NEG = 16` only as a C/C++ graph pointwise mode
(`cudnn_graph.h:563`), there is no `cudnnNeg` function or PyTorch binding, and
`aten::neg_` never dispatches to cuDNN.  `negative_` is a memory-bound
elementwise in-place ATen operation, so the CUDA ATen kernel is the
high-performance CUDA/cuDNN-class counterpart.  This is recorded in
`baseline.py` (`CUDNN_UNAVAILABLE`), in every evaluator result
(`baseline_candidates` entry `cudnn`, `available: false`), and is not silently
replaced by another op.

## Provenance of the pinned FlagGems source

Source files copied into `provenance/` for audit, from FlagGems commit
`28edd388faff9e982e7fbb3a196e54a2eda30e59`:

- `provenance/flag_gems_ops_neg.py`
- `provenance/flag_gems_ops_negative_.py`
- `provenance/flag_gems_ops_negative.py`
- `provenance/flag_gems_src/` — `pointwise_dynamic.py`, `shape_utils.py`,
  `codegen_config_utils.py`, `tensor_wrapper.py`, `libentry.py`,
  `runtime/backend_init.py`;
- `provenance/generated_neg_rank{1,2,3}_bptr_t512.upstream_unpatched.py` — the
  generated wrappers/kernels produced by the pinned FlagGems commit on this
  stack;
- `provenance/generated_neg_rank{1,2,3}_bptr_t512.patched.py` — the same with
  only the Triton-3.8 compatibility changes;
- `provenance/upstream_compat.py` — the in-memory patch used to run the real
  upstream FlagGems package for diagnostics.

### Why the baseline adapter is self-contained

The upstream package cannot be imported standalone in the evaluation venv: its
runtime registry imports optional dependencies (`sqlalchemy` is missing).  With
`PYTHONPATH=.../FlagGems/src:/home/songpl/.cache/uv/archive-v0/0poS3SX8E4JP0qPk`
the import succeeds, but the generated `pointwise_dynamic` block-pointer kernel
fails to compile under Triton 3.8.0:

```text
AttributeError: '_aggregate_type' object has no attribute 'element_ty'
  at out0.to(out0_bptr.type.element_ty)
```

A second upstream failure appears on the first cache hit in `LibEntry.run`:
Triton 3.8's launcher needs one positional slot per kernel parameter
(constexpr values included), while the upstream 3.3-3.6 branch passes only
non-constexpr arguments (`TypeError: 'SourceFileLoader' object cannot be
interpreted as an integer`).

`flag_gems_baseline.py` is a self-contained transcription of the pinned
FlagGems orchestration, generated rank-N block-pointer wrappers/kernels and
`libentry` host path with only those two minimal Triton-3.8 compatibility
fixes (store-side `out0_ptr.type.element_ty`; returning immediately after the
cache-miss compile+launch).  `flag_gems` is never imported and
`flag_gems.enable` is never called, so torch dispatch is untouched.  The real
patched upstream package was also run for diagnostics; its full call measures
~45-48 us flat across cases, versus ~38-40 us for the self-contained adapter
(the difference is per-call module/registry/logging overhead that the
adapter's stand-in `libentry` does not reproduce).  Neither can win
`min(native, flag_gems)` on any case, so the baseline denominator is unaffected
by this gap; both numbers are reported transparently.

### Measured FlagGems behaviour on this stack

The transcribed adapter passes all 18 frozen correctness cases and all 30
supplementary checks run on the baseline: in-place alias, metadata unchanged,
gap-safe, exact non-NaN negation including signed zeros and subnormals.  On
special values, the Triton `-x` kernel flips the sign bit of zeros and
infinities like native (unlike the FlagGems 5.4.0 Hygon DCU report); NaN
positions stay NaN, while the NaN sign bit differs from native for bf16/fp32
(native canonicalizes NaN; this is excluded from the semantic contract).  The
baseline sanity rows use the frozen official tolerance with signed-zero
signbit strictness relaxed for FlagGems only (`strict_signbits=False`); every
non-zero element must still be an exact negation.

## How the baseline is run

`baseline.py` exposes `native_tensor_run`, `native_torch_run` and
`flag_gems_run` in `BASELINES`.  It does not import FlagGems and never aliases
or returns the input.  The call boundary is the full Python in-place call that
launches the kernel on the live current stream (no allocation), exactly the
candidate's scope.

Candidate and all baselines receive independently generated copies of the same
case inputs (`reference.gen_inputs`) and are timed **interleaved** in one
process, stream and clock state:

- each implementation is verified once on the timed input, then warmed up for
  the same 500 ms wall time;
- `TIMING_ROUNDS = 9` measurement rounds; each round times every implementation
  with a fixed per-case batch (`1000/500/100/30` calls for numel `<=1024 /
  <=65536 / <=1048576 / larger`) using CUDA events around the batch; the
  starting order rotates each round so no implementation is systematically
  favoured;
- per-implementation latency is the median of the nine round samples;
- `baseline_ms` is the per-case minimum over the timed pool;
  `speedup = baseline_ms / candidate_ms`.

The score series is distinct
(`rtx5090_best_of_native_tensor_neg_torch_neg_and_flag_gems_negative_`) and
must never be mixed with CANN scores, DCU `dcu_native_pytorch` records, or a
golden-only series.

## Why this is a fair full-call counterpart

- Candidate and all baselines are in-place: each mutates and returns its own
  input alias, preserving shape, dtype, device, strides, storage_offset and
  data pointer; timed outputs are checked against the CUDA ATen oracle before
  timing.
- The baseline is not the round-0 candidate: `starter.py` is a self-written
  strict-Triton candidate (ordinary Triton metacall, block 1024 / 4 warps),
  while the baseline pool stays frozen.
- The candidate must perform all device work in Triton (gate `strict_triton`);
  the FlagGems baseline is allowed to use its own Triton kernel and ordinary
  dispatch.

## Hardware assumptions

- Device: NVIDIA GeForce RTX 5090 (sm_120), driver 580.196.07, CUDA 13.0,
  torch 2.14.1+cu130, Triton 3.8.0, cuDNN 9.24.
- No container; native CUDA path (`CUDA_VISIBLE_DEVICES=0`),
  device interpreter:
  `/home/songpl/profiling-survey-experiments/NVIDIA-SOFTMAX-NSYS-NCU-20261106/.venv/bin/python`.
- Nsight Compute: `/usr/local/NVIDIA-Nsight-Compute-2026.3/ncu` (2026.3.1.0).

## Measured baseline smoke (starter, RTX 5090)

From the evaluator's interleaved protocol on the round-0 starter
(`/home/songpl/orca/projects/kda/experiments/negative-rtx5090/probe/eval-starter-new/result.json`):

| case | dtype | shape | native `A.neg_()` us | native `torch.neg_()` us | control `aten.neg_` us | FlagGems adapter us | starter us |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| timing-0 | float16 | [1024] | 4.69 | 4.73 | 5.63 | 38.74 | 12.23 |
| timing-1 | float16 | [65536] | 4.65 | 4.72 | 5.62 | 38.83 | 12.40 |
| timing-2 | float16 | [1048576] | 4.71 | 4.78 | 5.76 | 38.81 | 12.39 |
| timing-3 | float16 | [4096, 4096] | 12.94 | 12.93 | 13.03 | 39.67 | 13.45 |
| timing-4 | bfloat16 | [1024] | 4.75 | 4.79 | 5.66 | 38.37 | 12.40 |
| timing-5 | bfloat16 | [65536] | 4.73 | 4.78 | 5.66 | 38.29 | 12.35 |
| timing-6 | bfloat16 | [1048576] | 4.78 | 4.82 | 5.69 | 38.58 | 12.65 |
| timing-7 | bfloat16 | [4096, 4096] | 12.95 | 12.92 | 13.00 | 38.95 | 13.49 |
| timing-8 | float32 | [1024] | 4.67 | 4.72 | 5.61 | 39.11 | 12.19 |
| timing-9 | float32 | [65536] | 4.66 | 4.70 | 5.55 | 38.87 | 12.14 |
| timing-10 | float32 | [1048576] | 4.74 | 4.80 | 5.72 | 39.11 | 12.25 |
| timing-11 | float32 | [4096, 4096] | 30.68 | 30.65 | 30.77 | 40.22 | 31.08 |

The per-case minimum is `native_tensor` on the nine small/medium cases and
`native_torch` on the three 4096x4096 cases (all within ~0.1 us).  Starter
geomean vs this pool: `0.4819` (min `0.3752`).  The numbers above are smoke
evidence only; formal results are bound to each stage's candidate SHA under
`runs-rtx5090/negative-*`.
