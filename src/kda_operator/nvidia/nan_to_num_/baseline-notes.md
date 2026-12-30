# Performance baseline: `nan_to_num_` on RTX 5090 (CUDA)

## Choice (user-specified pool)

The user asked for the performance baseline to include the high-performance
CUDA/cuDNN-class implementation **and** the FlagGems implementation.  The
evaluator therefore times a **pool** and uses the per-case minimum as the
speedup denominator:

```text
baseline_ms = min(native_tensor_ms, native_torch_ms, flag_gems_ms)
```

1. **Native ATen CUDA — `A.nan_to_num_()` (`native_tensor_run`)** from
   `torch 2.14.1+cu130` (CUDA 13.0, RTX 5090 / sm_120).  This is the same entry
   as the delivered oracle `getattr(a, 'nan_to_num_')(nan, posinf, neginf)`;
   with the default parameters the canonical full call is the no-argument
   `A.nan_to_num_()`.  It dispatches to the compiled ATen in-place CUDA kernel
   (`at::native::vectorized_elementwise_kernel<4, ... nan_to_num_kernel_cuda>`),
   runs on the current stream, mutates `A`, and returns `A` with no allocation.
2. **Native ATen CUDA — `torch.nan_to_num_(A)` (`native_torch_run`)** from the
   same stack.  It dispatches to the **same** ATen kernel with a different
   Python entry; on this stack it is within noise of the Tensor entry on most
   shapes (measured 4.45-5.34 us small/medium vs 4.57-6.19 us for the Tensor
   entry in the evaluator; see `call_form_probe.json`).  Both native entries
   are pinned in the pool and the per-case faster one is used.
3. **FlagGems `nan_to_num_` (`flag_gems_run`)** — FlagGems at commit
   `28edd388faff9e982e7fbb3a196e54a2eda30e59`:
   - `src/flag_gems/ops/nan_to_num_.py` (`nan_to_num_(A, nan, posinf, neginf)`
     resolves dtype defaults, calls `nan_to_num_func(A, nan, posinf, neginf,
     out0=A)`);
   - `src/flag_gems/ops/nan_to_num.py` (`@pointwise_dynamic(is_tensor=[True,
     False, False, False], promotion_methods=[(0, "DEFAULT")]) @triton.jit def
     nan_to_num_func(x, nan, posinf, neginf)` with fp32-staged compare/select:
     `x_nan = isnan(x.to(fp32)); x_posinf = x == +inf; x_neginf = x == -inf;
     x = where(x_nan, nan, x); where(x_posinf, posinf, x); where(x_neginf,
     neginf, x)`);
   - `src/flag_gems/utils/pointwise_dynamic.py` (generated rank-N block-pointer
     wrapper/kernel with three scalar runtime arguments, tile 512, 4 warps,
     `min(65536, num_tiles)` grid, `stride_order` for rank >= 2);
   - `src/flag_gems/utils/libentry.py` (`@libentry()` per-call key/cache/launch
     host path).

A control entry `torch.ops.aten.nan_to_num_(A)` (OpOverload wrapper) is timed
and reported, but never enters `baseline_ms`; it is consistently ~1.0-1.3 us
slower than the two native entries on small/medium shapes (measured 6.02-6.93 us
vs 4.45-6.19 us).  The explicit-parameter native forms `A.nan_to_num_(0., None,
None)` / `torch.nan_to_num_(A, nan=0., ...)` were probed as well and are
0.15-0.35 us slower or tied (within noise); they are not in the pool.

### Timing boundary

`eval.py:TIMING_EXPLICIT_ORACLE_BOUNDARY = False`: the timed loop calls
candidate and every baseline through one uniform default full call
`fn(t)` (native = no-argument `A.nan_to_num_()` / `torch.nan_to_num_(A)` /
`flag_gems_run(t)`).  Correctness checks use the frozen-oracle keyword boundary
`fn(A=..., nan=0., posinf=None, neginf=None)`.  `call_form_probe.json` measured
default vs explicit parameter forms for all six native entries: every form
launches the identical `nan_to_num_kernel_cuda` kernel; the default form is
0.01-0.35 us faster on small/medium and tied on 4096x4096 (the evaluation's own
native_tensor/native_torch rows use the default form uniformly for candidate
and baselines).

## cuDNN

cuDNN 9.24 (`torch.backends.cudnn.version() == 92400`) is installed and
available (`torch.backends.cudnn.is_available() == True`).  It exposes **no
callable/PyTorch `nan_to_num_`/`nan_to_num` API**: the graph backend defines
`CUDNN_POINTWISE_ADD/SUB/MUL/.../NEG/...` pointwise modes only (a C/C++
graph pointwise mode enum, `cudnn_graph.h:548-567`), there is no
`cudnnNanToNum`/`cudnnNan` symbol in the headers, no Python `cudnn` module is
installed (`ModuleNotFoundError`), no `torch._C` cuDNN symbol mentions
`nan_to_num`, and `aten::nan_to_num_` never dispatches to cuDNN.  `nan_to_num_`
is a memory-bound elementwise in-place ATen operation, so the CUDA ATen kernel
is the high-performance CUDA/cuDNN-class counterpart.  This is recorded in
`baseline.py` (`CUDNN_UNAVAILABLE`), in every evaluator result
(`baseline.cudnn`), and is not silently replaced by another op.

## Provenance of the pinned FlagGems source

Provenance copies live in `provenance/`:

- `provenance/flag_gems_ops_nan_to_num_.py`, `provenance/flag_gems_ops_nan_to_num.py`
- `provenance/flag_gems_src/{pointwise_dynamic.py,shape_utils.py,codegen_config_utils.py,tensor_wrapper.py,libentry.py,runtime/backend_init.py,utils_triton_lang_helper.py}`
- `provenance/generated_nan_to_num_rank{1,2,3}.py` — the wrapper + block-pointer
  kernel source materialized by `flag_gems_baseline.py` for ranks 1-3
  (transcription of `KernelGenerator.codegen_nd_tile_with_bptr` /
  `WrapperGenerator.gen_*` for the scalar-argument pointwise op; the store-side
  `out0_ptr.type.element_ty` line is the Triton-3.8 fix).

### Why the baseline adapter is self-contained

The upstream package cannot be imported standalone in the evaluation venv: its
runtime registry imports optional dependencies (`sqlalchemy` is missing).  With
`PYTHONPATH=FlagGems/src:/home/songpl/.cache/uv/archive-v0/0poS3SX8E4JP0qPk`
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
`flag_gems.enable` is never called, so torch dispatch is untouched.  The
wrapper/kernel/scalar-argument plumbing follows `pointwise_dynamic.py` for
`is_tensor=[True, False, False, False]` (three scalar inputs passed by position
between `in0` and `out0`; `@triton.jit(do_not_specialize=["val0","val1","val2"])`
on the kernel params).  Measured full call on this stack is ~42-44 us flat
across the 12 timing cases (host-dispatch dominated), so FlagGems never wins
`min(native, flag_gems)` on any case; the baseline denominator is unaffected
by host-path fidelity differences.

### Measured FlagGems behaviour on this stack

The transcribed adapter passes all 18 frozen correctness cases and the
config-consistency checks run on the baseline: in-place alias, metadata
unchanged, gap-safe, bit-exact NaN/±inf replacement (defaults and the three
checker parameter sets including `neginf=-0.0` and `nan=inf`, `posinf=0.0`),
and bit-exact finite/signed-zero pass-through for fp16/bf16/fp32.  It is
reported at the frozen official tolerance in baseline sanity rows; candidate
checks remain strict.

## Evaluator protocol

- All implementations are full Python calls with the same boundary: default
  `fn(t)` for timing, keyword `fn(A=..., nan=0., posinf=None, neginf=None)` for
  correctness/supplementary/contract checks.
- Timing (`interleaved_timing`): candidate, the three pool baselines and the
  control each get independent mutable tensors; each is warmed up for 500 ms;
  then 9 rounds of batched CUDA-event samples (`iters` = 1000 / 500 / 100 / 30
  by numel), starting order rotated per round; per-implementation latency is
  the median of the 9 round samples; `baseline_ms` is the minimum over the
  three pool baselines; `speedup = baseline_ms / candidate_ms`; `score` is the
  geometric mean over the 12 official timing cases.
- Before timing, candidate, every pool baseline and the control are validated
  on fresh inputs for each timing case (alias, metadata, values vs the
  reference; candidate strict bit-exact; pool baselines/control at the case
  tolerance).  Timing inputs are finite, so the reference output equals the
  input and mutation is not required there.
- All pool baselines (and the control) are validated on all 18 official
  correctness cases before any timing; mutation is required where the reference
  changes the input (the 12 official cases with NaN/±inf; the six shape-[1]
  cases are finite and unchanged).

## Measured starter smoke

`starter.py` (strict-Triton round-0: ordinary Triton metacall, fp32-staged
compare/select, block 1024 / 4 warps, contiguous flat kernel + rank-generic
strided kernel) on this RTX 5090 stack:

- preflight: **91/91 passed** — official 18/18, supplementary 54/54 (18
  official-mirror + 18 fresh-stream + 18 nan-parameter), contract 19/19
  (8 contract checks including baseline_sanity covering all three pool
  baselines + the control: 73/73 baseline rows).
- evaluate: `score=0.4954` (raw 0.495379, min 0.3556); candidate 12.5-14.2 us
  small/medium and 13.45-14.18 us fp16/bf16 4096², 31.23 us fp32 4096²; the
  pool baseline wins every case with native_tensor/native_torch at 4.45-6.19 us
  (small/medium), 12.96-13.05 us (fp16/bf16 4096²), 30.68 us (fp32 4096²) and
  FlagGems at 41.4-43.8 us flat.
- Interpretation: 9 small/medium cases are host-dispatch-bound (starter
  ~12.5-14.2 us full call), fp16/bf16 4096² ~0.92x, fp32 4096² ~0.98x of native;
  clear headroom above the round-0 score.
- Rejection smoke: a deliberately wrong no-op candidate fails the official
  mutation check.

## Score-series isolation

Scores are `rtx5090_best_of_native_tensor_nan_to_num_and_flag_gems_nan_to_num_`-series
only; never compare with CANN/Ascend, Hygon BW1000, or other `reference_kind`
records.  `reference_kind` in `task.json`/results is `pytorch` (correctness
oracle series); `baseline.reference_kind` is the distinct baseline series.
