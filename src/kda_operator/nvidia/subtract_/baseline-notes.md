# Performance baseline: `subtract_` on RTX 5090 (CUDA)

## Choice (user-specified pool)

The user asked for the performance baseline to include the high-performance
CUDA/cuDNN-class implementation **and** the FlagGems implementation.  The
evaluator therefore times a **pool** and uses the per-case minimum as the
speedup denominator:

```text
baseline_ms = min(native_tensor_ms, native_torch_ms, flag_gems_ms)
```

1. **Native ATen CUDA — `A.sub_(B, alpha=alpha)` (`native_tensor_run`)** from
   `torch 2.14.1+cu130` (CUDA 13.0, RTX 5090 / sm_120).  It dispatches to the
   compiled ATen in-place CUDA kernel
   (`at::native::vectorized_elementwise_kernel<4, ... sub_kernel_cuda>`), runs
   on the current stream, mutates `A`, returns `A` with no allocation, and
   reads `B` read-only.  The delivered oracle's entry is exactly
   `kwargs['A'].sub_(kwargs['B'], alpha=kwargs['alpha'])`, so this is the
   oracle-parity full-call boundary.
2. **Native ATen CUDA — `torch.subtract(A, B, alpha=alpha, out=A)`
   (`native_torch_run`)** from the same stack.  It dispatches to the **same**
   ATen in-place kernel through the functional alias with the in-place
   `out=A` destination; on this stack it is a few tenths of a microsecond
   faster on small shapes and essentially tied on the large shapes.  Both
   native entries are pinned in the pool and the per-case faster one is used,
   so the candidate cannot gain an artificial speedup from comparing only
   against a slower Python wrapper.

   *Deviation from the requested spelling*: torch 2.14.1 exposes
   `torch.subtract` (functional alias of `torch.sub`) but **no**
   `torch.subtract_` attribute (`hasattr(torch, "subtract_") == False`;
   probing `torch.subtract_(A, B, alpha=alpha)` raises
   `AttributeError: module 'torch' has no attribute 'subtract_'`).  The
   functional in-place entry is therefore `torch.subtract(A, B, alpha=alpha,
   out=A)` (verified to return `A` and mutate it in place; it is the same
   `aten::sub_.Tensor` kernel).  Both `torch.sub(..., out=A)` and
   `torch.subtract(..., out=A)` measure ~5.3-5.4 us on 1024 fp16; the
   `torch.subtract(...)` spelling is pinned (it is the "subtract" name).
3. **FlagGems `subtract_` (`flag_gems_run`)** — FlagGems at commit
   `28edd388faff9e982e7fbb3a196e54a2eda30e59` (2026-12-25,
   `/home/songpl/orca/projects/kda/Ascend-Optimization/development/dependencies/third_party/FlagGems`):
   - `src/flag_gems/ops/subtract_.py` (`subtract_(A, B, alpha=...)` ->
     `sub_(A, B, alpha=...)`);
   - `src/flag_gems/ops/sub.py`
     (`@pointwise_dynamic(is_tensor=[True, True, False],
     promotion_methods=[(0, 1, "DEFAULT")]) @triton.jit def sub_func(x, y,
     alpha): return x - y * alpha`; `sub_(A, B, alpha=...) = sub_func(A, B,
     alpha, out0=A)`);
   - `src/flag_gems/utils/pointwise_dynamic.py` (generated tile wrapper/kernel,
     `heuristics_for_tile_size(512, *shape)`, `min(65536, num_tiles)` grid,
     `heuristics_for_num_warps(tile_size)` -> 4 warps for tile 512, generated
     rank-N block-pointer kernel with `in0`/`in1`/`val0`/`out0`);
   - `src/flag_gems/utils/shape_utils.py` (`heuristics_for_tile_size`,
     `stride_order`, `broadcast_shapes`, `broadcasted_stride`);
     `src/flag_gems/utils/codegen_config_utils.py` (NVIDIA
     `CodeGenConfig(max_tile_size=512, max_grid_size=(65536,...))`);
   - `src/flag_gems/utils/libentry.py` (`@libentry()` per-call key/cache/launch
     host path; `val0` is `do_not_specialize`).

A control entry `torch.ops.aten.sub_.Tensor(A, B, alpha=alpha)` (OpOverload
wrapper) is timed and reported, but never enters `baseline_ms`; it is
consistently ~0.9-1.1 us slower than the two native entries on small/medium
shapes (measured 6.31-6.53 us vs 5.21-5.43 us on the 1024/65536/1048576
cases) and ties at 4096x4096.  `torch.sub(A, B, alpha=alpha, out=A)` (the
other functional spelling) was probed as well and measures ~5.32 us on 1024
fp16, essentially tied with `torch.subtract(..., out=A)` (~5.37 us), so it is
not separately pinned.

## cuDNN

cuDNN 9.24 (`torch.backends.cudnn.version() == 92400`) is installed and
available.  It exposes **no callable/PyTorch `subtract_`/`sub_` API**: the
graph backend defines `CUDNN_POINTWISE_SUB = 9` only as a C/C++ graph
pointwise mode (`cudnn_graph.h:554`), there is no `cudnnSub` function or
PyTorch binding, the `cudnn` Python package is not installed in the
evaluation venv (`import cudnn` -> `ModuleNotFoundError`), and `aten::sub_`
never dispatches to cuDNN.  `subtract_` is a memory-bound elementwise in-place
ATen operation, so the CUDA ATen kernel is the high-performance
CUDA/cuDNN-class counterpart.  This is recorded in `baseline.py`
(`CUDNN_UNAVAILABLE`), in every evaluator result (`baseline_candidates` entry
`cudnn`, `available: false`), and is not silently replaced by another op.

## Provenance of the pinned FlagGems source

Source files copied into `provenance/` for audit, from FlagGems commit
`28edd388faff9e982e7fbb3a196e54a2eda30e59`:

- `provenance/flag_gems_ops_subtract_.py`
- `provenance/flag_gems_ops_sub.py`
- `provenance/flag_gems_src/` — `ops/subtract_.py`, `ops/sub.py`,
  `utils/pointwise_dynamic.py`, `utils/shape_utils.py`,
  `utils/codegen_config_utils.py`, `utils/tensor_wrapper.py`,
  `utils/libentry.py`, `runtime/backend_init.py`;
- `provenance/generated_sub_rank{1,2,3}_bptr_t512.upstream_unpatched.py` — the
  generated wrappers/kernels produced by the pinned FlagGems commit on this
  stack, with the upstream store line;
- `provenance/generated_sub_rank{1,2,3}_bptr_t512.patched.py` — the same with
  only the Triton-3.8 compatibility change;
- `provenance/cache_snapshot/code_cache/` — the raw on-disk generated files as
  written by the pinned FlagGems code cache
  (`pointwise_dynamic_14d6166df582cc96a0b832e60cf1354933938e6d02779e6deff3b1aa9ec249dc_sub_func_kernel_rank_{1,2,3}_bptr_t512.py`);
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
~45-48 us flat across cases, versus ~42-43 us for the self-contained adapter
(the difference is per-call module/registry/logging overhead that the
adapter's stand-in `libentry` does not reproduce).  Neither can win
`min(native, flag_gems)` on any case, so the baseline denominator is unaffected
by this gap; both numbers are reported transparently.

### Measured FlagGems behaviour on this stack

The transcribed adapter passes all 18 frozen correctness cases and all 66
supplementary checks run on the baseline (with the candidate), plus the 18
baseline-sanity cases: in-place alias, metadata unchanged, `B` read-only,
gap-safe, broadcast (`[8,17]` with B `[17]`, `[1]`, `[8,1]`; `[4,3,5]` with B
`[5]`), strided A / strided B / mixed layouts, 0-d and empty.  Arithmetic is
the generated Triton `x - y * alpha` in the input dtype (block-pointer loads
caste to the pointer element type), the same arithmetic class as native;
all comparisons use the frozen case tolerance (atol/rtol 0.015 for fp16/bf16,
1e-4 for fp32, `equal_nan=True`).  NaN positions stay NaN; the NaN sign bit is
not part of the contract.

## How the baseline is run

`baseline.py` exposes `native_tensor_run`, `native_torch_run` and
`flag_gems_run` in `BASELINES`.  It does not import FlagGems and never aliases
or returns the input.  The call boundary is the full Python in-place call
`fn(A, B, alpha=alpha)` that launches the kernel on the live current stream (no
allocation), exactly the candidate's scope.

Candidate and all baselines receive independently generated copies of the same
case inputs (`reference.gen_inputs`) and are timed **interleaved** in one
process, stream and clock state:

- each implementation is verified once on the timed input (A matches the
  reference-run A within the frozen tolerance; returns the in-place A alias;
  B unmodified), then warmed up for the same 500 ms wall time;
- `TIMING_ROUNDS = 9` measurement rounds; each round times every implementation
  with a fixed per-case batch (`1000/500/100/30` calls for numel `<=1024 /
  <=65536 / <=1048576 / larger`) using CUDA events around the batch; the
  starting order rotates each round so no implementation is systematically
  favoured;
- per-implementation latency is the median of the nine round samples;
- `baseline_ms` is the per-case minimum over the timed pool;
  `speedup = baseline_ms / candidate_ms`.

The score series is distinct
(`rtx5090_best_of_native_tensor_sub_torch_subtract_and_flag_gems_subtract_`) and
must never be mixed with CANN scores, DCU `dcu_native_pytorch` records, or a
golden-only series.

## Why this is a fair full-call counterpart

- Candidate and all baselines are in-place: each mutates and returns its own
  A input alias, preserving shape, dtype, device, strides, storage_offset and
  data pointer; B is read-only; timed outputs are checked against the CUDA
  ATen oracle before timing.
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
(representative full run; the same protocol repeated three times scored
`0.4834`, `0.4849` and `0.4892`, and preflight passed 92/92):

| case | dtype | shape | native `A.sub_()` us | native `torch.subtract(out=A)` us | control `aten.sub_.Tensor` us | FlagGems adapter us | starter us | speedup |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| subtract_-timing-0 | float16 | [1024] | 5.21 | 5.30 | 6.38 | 42.32 | 13.75 | 0.3790 |
| subtract_-timing-1 | float16 | [65536] | 5.24 | 5.33 | 6.43 | 42.27 | 13.71 | 0.3820 |
| subtract_-timing-2 | float16 | [1048576] | 5.38 | 5.41 | 6.53 | 42.04 | 13.94 | 0.3861 |
| subtract_-timing-3 | float16 | [4096, 4096] | 15.67 | 15.69 | 15.73 | 42.50 | 16.15 | 0.9700 |
| subtract_-timing-4 | bfloat16 | [1024] | 5.23 | 5.33 | 6.40 | 41.83 | 13.59 | 0.3851 |
| subtract_-timing-5 | bfloat16 | [65536] | 5.21 | 5.34 | 6.40 | 41.51 | 13.38 | 0.3893 |
| subtract_-timing-6 | bfloat16 | [1048576] | 5.33 | 5.38 | 6.50 | 41.82 | 13.75 | 0.3874 |
| subtract_-timing-7 | bfloat16 | [4096, 4096] | 15.70 | 15.68 | 15.73 | 42.70 | 16.15 | 0.9711 |
| subtract_-timing-8 | float32 | [1024] | 5.15 | 5.32 | 6.42 | 42.14 | 13.58 | 0.3787 |
| subtract_-timing-9 | float32 | [65536] | 5.17 | 5.31 | 6.42 | 41.95 | 13.42 | 0.3857 |
| subtract_-timing-10 | float32 | [1048576] | 5.23 | 5.39 | 6.51 | 42.02 | 13.73 | 0.3807 |
| subtract_-timing-11 | float32 | [4096, 4096] | 89.35 | 89.58 | 89.44 | 89.20 | 89.75 | 0.9939 |

The per-case minimum is `native_tensor` on nine cases, `native_torch` on
timing-7 (bf16 4096x4096) and `flag_gems` on timing-11 (fp32 4096x4096; the
three native/FlagGems entries are all ~89.2-89.6 us there, within noise).  The
two native entries and FlagGems are within ~0.1-0.15 us of each other on the
small/medium cases.  Starter geomean vs this pool on this run: `0.4849` (min
`0.3787`; per-case speedups 0.3787-0.9939; the three repeated full runs gave
geomeans `0.4834`, `0.4849`, `0.4892`, so run-to-run spread is ~0.006).  The 4096x4096
float16/bfloat16 starter is within ~3% of native; the small/medium cases pay
~8 us of Python/Triton launch overhead relative to the ~5.2 us native full
call; 4096x4096 float32 is bandwidth-bound (~89 us for 3 x 64 MiB traffic).
The numbers above are smoke evidence only; formal results are bound to each
stage's candidate SHA under the runs directory.
