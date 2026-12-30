# Performance baseline: `log2_` on RTX 5090 (CUDA)

## Choice (user-specified pool)

The user asked for the performance baseline to include the high-performance
CUDA/cuDNN-class implementation **and** the FlagGems implementation.  The
evaluator therefore times a **pool** and uses the per-case minimum as the
speedup denominator:

```text
baseline_ms = min(native_tensor_ms, native_torch_ms, flag_gems_ms)
```

1. **Native ATen CUDA — `A.log2_()` (`native_tensor_run`)** from
   `torch 2.14.1+cu130` (CUDA 13.0, RTX 5090 / sm_120).  This is the same entry
   as the delivered oracle `getattr(a, 'log2_')()`; it dispatches to the
   compiled ATen in-place CUDA kernel
   (`at::native::vectorized_elementwise_kernel<4, ... log2_kernel_cuda>`),
   runs on the current stream, mutates `A`, and returns `A` with no allocation.
2. **Native ATen CUDA — `torch.log2_(A)` (`native_torch_run`)** from the same
   stack.  It dispatches to the **same** ATen kernel with a different Python
   entry; both native entries are pinned in the pool and the per-case faster
   one is used.
3. **FlagGems `log2_` (`flag_gems_run`)** — FlagGems at commit
   `28edd388faff9e982e7fbb3a196e54a2eda30e59`:
   - `src/flag_gems/ops/log2.py` (`log2_(A)` calls
     `log2_func(A, out0=A)`);
   - `@pointwise_dynamic(promotion_methods=[(0, "COMPLEX_TO_FLOAT")])
     @triton.jit def log2_func(x): return tl.log2(x.to(tl.float32))`;
   - `src/flag_gems/utils/pointwise_dynamic.py` (generated rank-N block-pointer
     wrapper/kernel, tile 512, 4 warps, `min(65536, num_tiles)` grid,
     `stride_order` for rank >= 2);
   - `src/flag_gems/utils/libentry.py` (`@libentry()` per-call key/cache/launch
     host path).

A control entry `torch.ops.aten.log2_(A)` (OpOverload wrapper) is timed and
reported, but never enters `baseline_ms`.

## cuDNN

cuDNN 9.24 (`torch.backends.cudnn.version() == 92400`) is installed and
available.  It exposes **no callable/PyTorch `log2_`/`log2` API**: the graph
backend only defines C/C++ pointwise mode enums, there is no `cudnnLog2` entry
or PyTorch binding, and `aten::log2_` never dispatches to cuDNN.  `log2_` is a
memory-bound elementwise in-place ATen operation, so the CUDA ATen kernel is
the high-performance CUDA/cuDNN-class counterpart.  This is recorded in
`baseline.py` (`CUDNN_UNAVAILABLE`), in every evaluator result
(`baseline_candidates` entry `cudnn`, `available: false`), and is not silently
replaced by another op.

## Why the baseline adapter is self-contained

The upstream package cannot be imported standalone in the evaluation venv: its
runtime registry imports optional dependencies (`sqlalchemy` is missing).  With
a cached sqlalchemy on `PYTHONPATH` the import succeeds, but the generated
`pointwise_dynamic` block-pointer kernel fails to compile under Triton 3.8.0:

```text
AttributeError: '_aggregate_type' object has no attribute 'element_ty'
  at out0.to(out0_bptr.type.element_ty)
```

A second upstream failure appears on the first cache hit in `LibEntry.run`:
Triton 3.8's launcher needs one positional slot per kernel parameter
(constexpr values included), while the upstream 3.3-3.6 branch passes only
non-constexpr arguments.

`flag_gems_baseline.py` is a self-contained transcription of the pinned
FlagGems orchestration, generated rank-N block-pointer wrappers/kernels and
`libentry` host path with only those two minimal Triton-3.8 compatibility
fixes (store-side `out0_ptr.type.element_ty`; returning immediately after the
cache-miss compile+launch).  `flag_gems` is never imported and
`flag_gems.enable` is never called, so torch dispatch is untouched.  Measured
full call on this stack is ~39-41 us flat across the 12 timing cases
(host-dispatch dominated), so FlagGems never wins `min(native, flag_gems)` on
any case; the baseline denominator is unaffected by host-path fidelity
differences.

## Evaluator protocol

- All implementations are full Python calls with the same boundary: `fn(A)` for
  timing, `fn(A=...)` for correctness/supplementary/contract checks.
- Timing (`interleaved_timing`): candidate, the three pool baselines and the
  control each get independent mutable tensors; each is warmed up for 500 ms;
  then 9 rounds of batched CUDA-event samples (`iters` = 1000 / 500 / 100 / 30
  by numel), starting order rotated per round; per-implementation latency is
  the median of the 9 round samples; `baseline_ms` is the minimum over the
  three pool baselines; `speedup = baseline_ms / candidate_ms`; `score` is the
  geometric mean over the 12 official timing cases.
- Before timing, candidate, every pool baseline and the control are validated
  on fresh inputs for each timing case (alias, metadata, values vs the
  reference).
- Correctness: official 18 cases + supplementary 63 (18 official-mirror +
  18 fresh-stream + 27 additional: 7 layouts + alignment sequence + special
  log2 values per dtype) + contract 8 (in-place alias/mutation, repeated calls
  and pointer reuse, strided gaps, special values, empty/scalar, storage
  offsets/alignment, non-default streams, baseline sanity).  Preflight on the
  round-0 starter: 89/89 passed, baseline sanity 54/54.

## Measured baseline smoke (starter, RTX 5090)

From the evaluator's interleaved protocol on the round-0 starter
(`/tmp/log2-eval-starter/result.json`, local smoke before the formal run):

| case | dtype / shape | native `A.log2_()` us | native `torch.log2_()` us | control `aten.log2_` us | FlagGems adapter us | starter us |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| timing-0 | float16 1024 | 4.82 | 4.92 | 5.72 | 39.57 | 12.56 |
| timing-1 | float16 65536 | 4.84 | 4.91 | 5.75 | 39.84 | 12.57 |
| timing-2 | float16 1048576 | 4.86 | 4.95 | 5.82 | 39.30 | 12.74 |
| timing-3 | float16 4096x4096 | 14.94 | 14.92 | 15.02 | 40.51 | 15.39 |
| timing-4 | bfloat16 1024 | 4.69 | 4.74 | 5.59 | 39.56 | 12.47 |
| timing-5 | bfloat16 65536 | 4.70 | 4.77 | 5.61 | 39.68 | 12.46 |
| timing-6 | bfloat16 1048576 | 4.77 | 4.83 | 5.70 | 39.58 | 12.82 |
| timing-7 | bfloat16 4096x4096 | 14.93 | 14.91 | 15.00 | 40.22 | 15.40 |
| timing-8 | float32 1024 | 4.64 | 4.69 | 5.56 | 39.10 | 12.51 |
| timing-9 | float32 65536 | 4.64 | 4.70 | 5.59 | 38.71 | 12.36 |
| timing-10 | float32 1048576 | 4.73 | 4.78 | 5.66 | 39.05 | 12.71 |
| timing-11 | float32 4096x4096 | 25.26 | 25.33 | 25.32 | 40.23 | 26.20 |

The per-case minimum is `native_tensor` on the nine small/medium cases and
`native_torch` on the three 4096x4096 cases.  Starter geomean vs this pool:
`0.4773` (min `0.3707`).  These numbers are smoke evidence only; formal results
are bound to each stage's candidate SHA under `runs-rtx5090/log2-*`.

## Score-series isolation

Scores are `rtx5090_best_of_native_tensor_log2_torch_log2_and_flag_gems_log2_`-
series only; never compare with CANN/Ascend, Hygon BW1000, or other
`reference_kind` records.  `reference_kind` in `task.json`/results is `pytorch`
(correctness oracle series); `baseline.reference_kind` is the distinct baseline
series.
