# Performance baseline: `special_xlogy_` on RTX 5090 (CUDA)

## Choice (user-specified pool)

The user asked for the performance baseline to include the high-performance
CUDA/cuDNN-class implementation **and** the FlagGems implementation.  The
evaluator therefore times a **pool** and uses the per-case minimum as the
speedup denominator:

```text
baseline_ms = min(native_tensor_ms, native_torch_ms, native_xlogy_out_ms,
                  native_special_xlogy_out_ms, flag_gems_ms)
```

All entries are full Python calls `fn(A, B)` that mutate `A` in place, return
the `A` alias, leave `B` read-only, and perform no output allocation on the
frozen timing cases.

1. **Native ATen CUDA — four pinned entries** from `torch 2.14.1+cu130`
   (CUDA 13.0, RTX 5090 / sm_120):
   - `native_tensor_run` — `A.xlogy_(B)`;
   - `native_torch_run` — `torch.xlogy_(A, B)` (torch 2.14.1 does expose
     `torch.xlogy_`; verified `hasattr(torch, "xlogy_") == True`);
   - `native_xlogy_out_run` — `torch.xlogy(A, B, out=A)`;
   - `native_special_xlogy_out_run` — `torch.special.xlogy(A, B, out=A)`.

   All four dispatch to the same compiled ATen CUDA in-place kernel on the
   current stream.  `torch.profiler` on `A.xlogy_(B)` shows:

   ```text
   void at::native::vectorized_elementwise_kernel<4,
     at::native::BinaryFunctor<float, float, float,
       at::native::xlogy_kernel_cuda(at::TensorIteratorBase&)::...::{lambda(float, float)#1}>,
     std::array<char*, 3ul>, false>(int, ...)
   ```

   Their Python call overhead differs slightly on small shapes, so all four are
   pinned and the per-case minimum is used.  `A.xlogy_(B)` is also the delivered
   oracle entry (`kwargs['A'].xlogy_(kwargs['B'])`), so this is the
   oracle-parity full-call boundary.

   The OpOverload entry `torch.ops.aten.xlogy_.Tensor(A, B)` is a slower wrapper
   on the target (about 1.0-1.2 us slower than the native entries on
   small/medium cases) and is kept as a reported **control only**
   (`CONTROLS`); it never enters `baseline_ms`.

2. **FlagGems `special_xlogy_` (`flag_gems_run`)** — FlagGems at commit
   `28edd388faff9e982e7fbb3a196e54a2eda30e59` (2026-12-25,
   `/home/songpl/orca/projects/kda/Ascend-Optimization/development/dependencies/third_party/FlagGems`;
   `src/flag_gems/ops/special_xlogy.py` byte-identical to the mirror at
   `/home/songpl/result/hgkda-nvidia/FlagGems`, sha256
   `205a06cd51e9f7580c203365d573d0332a39bb35892851ace5db07ee735e3fb7`):
   - `special_xlogy_(A, B)` -> `special_xlogy_func(A, B, out0=A)` with
     `@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])`;
   - compute (`special_xlogy_func(x, y)`, fp32 staging):
     `x_fp32 = x.to(tl.float32); y_fp32 = y.to(tl.float32); y_is_nan = y_fp32
     != y_fp32; x_is_zero = x_fp32 == 0.0; log_y = tl_extra_shim.log(y_fp32);
     prod = x_fp32 * log_y; return tl.where(y_is_nan, float("nan"),
     tl.where(x_is_zero, 0.0, prod))`;
   - `tl_extra_shim` on NVIDIA: FlagGems `runtime/backend/__init__.py`
     `set_tl_extra_backend_module` computes `extra_name = vendor_info.
     triton_extra_name or _state.device_name`; the NVIDIA vendor info has
     `device_name="cuda"`, so `tl_extra_shim = triton.language.extra.cuda.
     libdevice`.  On Triton 3.8 it is imported as
     `from triton.language.extra.cuda import libdevice as tl_extra_shim` (the
     bare `triton.language.extra.libdevice` attribute does not exist on 3.8:
     `dir(triton.language.extra)` contains only `cuda` and `hip`).  The upstream
     generated module resolves `tl_extra_shim` through the scalar function's
     `__globals__` copy; the adapter injects the same CUDA libdevice module into
     the generated kernel namespace;
   - `src/flag_gems/utils/pointwise_dynamic.py`: generated tile wrapper
     `special_xlogy_func_wrapper_rank_N(in0, in1, /, *, out0)`,
     `heuristics_for_tile_size(512, *shape)`, `min(65536, num_tiles)` grid,
     `heuristics_for_num_warps(tile_size)` -> 4 warps for tile 512, generated
     rank-N block-pointer kernel with `in0`/`in1` input block pointers and
     `out0` output block pointer and `special_xlogy_func(in0, in1)` compute.
     There is no scalar input, so the generated kernel has **no `val0`** and is
     decorated with plain `@triton.jit` (no `do_not_specialize` list);
   - `src/flag_gems/utils/libentry.py`: `@libentry()` per-call argument
     collection / specialization key / kernel-cache lookup / launch host path.

## Provenance of the pinned FlagGems source

Source files copied into `provenance/` for audit, from FlagGems commit
`28edd388faff9e982e7fbb3a196e54a2eda30e59`:

| file | sha256 |
| --- | --- |
| `provenance/flag_gems_commit.txt` | `a2caedfe0a96b5c52ecdef957eea154206bfb711a10336877faa35a7d7e20484` |
| `provenance/flag_gems_ops_special_xlogy.py` | `205a06cd51e9f7580c203365d573d0332a39bb35892851ace5db07ee735e3fb7` |
| `provenance/upstream_compat.py` | `f5bb15dae3d5ba36fffc1a5f9354cd62695d6a23392beaa7c70208f3f1391847` |
| `provenance/generated_special_xlogy_rank1_bptr_t512.patched.py` | `57df70b8e279f295c2be4a44ab9d5275107fb7147e0acf67b87487e9fe2c7c41` |
| `provenance/generated_special_xlogy_rank2_bptr_t512.patched.py` | `05ecfe075ee98583e49cab1f38810eb1d8e26d12f6c2d24d699e7a1ff1c62df5` |
| `provenance/generated_special_xlogy_rank3_bptr_t512.patched.py` | `bf18bfbbee92dac9b7690d82088cc61599eeaa96e90e1205cc57bcf442b8cdad` |
| `provenance/generated_special_xlogy_rank1_bptr_t512.upstream_unpatched.py` | `19f379016994ed25a46208ade3581099711d123c4fac08bd6a3adeca6b90d9c5` |
| `provenance/generated_special_xlogy_rank2_bptr_t512.upstream_unpatched.py` | `3ea8df2b7ef7fd56f7e67df97132e896eff82f2c9e719e62a5223698bb749265` |
| `provenance/generated_special_xlogy_rank3_bptr_t512.upstream_unpatched.py` | `c98b86b0de326629b00c396ef03ea7bd1033f6d3d4ddc36d4a2879aba0b5d57f` |
| `provenance/cudnn-ncu-analysis.md` | `68f4e2456cfbaff2deee3a2b68b6d3deeda3f6adfead70014fc1b7112e930f4f` |
| `provenance/flag_gems_baseline_smoke.json` | `6ea271f7213a8cafa8a9d7c5376ffdc4b02b13ae00ea8d5839cba7571b53215f` |

Also copied for audit: `provenance/flag_gems_src/` (`ops/special_xlogy.py`,
`utils/pointwise_dynamic.py`, `utils/triton_lang_helper.py`,
`utils/shape_utils.py`, `utils/libentry.py`, `utils/codegen_config_utils.py`,
`utils/tensor_wrapper.py`, `runtime/backend/__init__.py`,
`runtime/backend/_nvidia/__init__.py`; hashes in the smoke JSON / task
`PROVENANCE.md`) and `provenance/cache_snapshot/code_cache/` (the raw on-disk
generated files written by the pinned FlagGems code cache; hashes equal the
`.patched.py` copies above).

The rank-1/2/3 generated files were produced on this stack by running the real
pinned FlagGems package with `provenance/upstream_compat.py` applied (rank-1 via
a contiguous `[64]` case, rank-2 via `[8,16] <- [16]`, rank-3 via
`[4,3,5] <- [5]`).  `.patched.py` and `.upstream_unpatched.py` differ only in the
store-side line (`out0_ptr.type.element_ty` vs `out0_bptr.type.element_ty`,
Triton 3.8 compatibility fix).  The adapter's generated wrapper source is
**byte-identical** to the wrapper in the `.patched.py` files, and its kernel
body is byte-identical apart from the `@libentry()` decorator (replaced by the
`_LibEntryLauncher` shim) and the two prepended `import triton` /
`import triton.language as tl` lines; this is checked in
`flag_gems_baseline_smoke.json` (`generated_source_consistency`, all true).

## FlagGems on Triton 3.8: upstream failures and minimal fixes

The pinned upstream package cannot run as-is in the device venv; the failures
were reproduced directly for `special_xlogy_` on this stack (RTX 5090,
torch 2.14.1+cu130, triton 3.8.0):

1. **Import**: `import flag_gems` with `PYTHONPATH=FlagGems/src` raises
   `ModuleNotFoundError: No module named 'sqlalchemy'` (via
   `flag_gems/fused/add_rms_norm.py` -> `utils/libentry.py` ->
   `utils/models/sql.py`).  Pointing `PYTHONPATH` at a cached sqlalchemy
   (`/home/songpl/.cache/uv/archive-v0/0poS3SX8E4JP0qPk`) allows the import, but
   FlagGems logs `[INFO] : FlagGems Unsupported GPU arch NVIDIA GeForce RTX
   5090 specialization` and uses the generic NVIDIA ops.
2. **Generated kernel store line** (first call): the generated block-pointer
   kernel fails to compile under Triton 3.8:

   ```text
   triton.compiler.errors.CompilationError: at 37:36:
       ...
       tl.store(out0_bptr, out0.to(out0_bptr.type.element_ty), boundary_check=(out0_stride_order0,))
                                   ^
   AttributeError("'_aggregate_type' object has no attribute 'element_ty'")
   ```

   Minimal fix: use the original pointer dtype on the store side too:
   `out0.to(out0_ptr.type.element_ty)` (the load side of the same generated
   kernel already uses `in0_ptr.type.element_ty` / `in1_ptr.type.element_ty`).
3. **`LibEntry` cache-hit launch path** (second call on the same compiled
   kernel): upstream `LibEntry.run` passes only non-constexpr args
   (`*k_args.values()`) to `CompiledKernel[grid]`; the Triton 3.8 C launcher
   expects one positional slot per kernel parameter (constexpr slots included).
   The upstream guard only handled Triton 3.3-3.6, so 3.8 hits the broken
   branch.  For `special_xlogy_` the observed failure is a **segmentation fault
   (SIGSEGV, exit 139)** on the second call (first call OK; in the `subtract_`
   run the same broken branch surfaced as
   `TypeError: 'SourceFileLoader' object cannot be interpreted as an integer`).
   The `_LibEntryLauncher` below passes all parameters in declaration order
   (constexpr values included), the minimal Triton 3.8 equivalent of the
   3.3-3.6 branch.

`flag_gems_baseline.py` is a self-contained transcription of the pinned
FlagGems orchestration, generated rank-N block-pointer wrappers/kernels and
`libentry` host path with only those two minimal Triton-3.8 compatibility fixes.
`flag_gems` is never imported and `flag_gems.enable` is never called, so torch
dispatch is untouched.

### Real upstream package diagnostic

The real patched upstream package (with `provenance/upstream_compat.py` applied)
was also run for diagnostics: it passes **18/18** official correctness cases.
Its full call is consistently ~6.5 us slower than the self-contained adapter on
small/medium cases because of per-call module/registry/logging overhead that the
adapter's stand-in `libentry` does not reproduce:

| case | adapter full call us | real upstream full call us |
| --- | ---: | ---: |
| timing-0 fp16 [1024] | 41.00 | 47.22 |
| timing-1 fp16 [65536] | 40.86 | 47.76 |
| timing-2 fp16 [1048576] | 40.93 | 47.36 |
| timing-3 fp16 [4096,4096] | 41.45 | 48.07 |
| timing-4 bf16 [1024] | 40.56 | 47.43 |
| timing-5 bf16 [65536] | 40.87 | 47.21 |
| timing-6 bf16 [1048576] | 40.80 | 47.55 |
| timing-7 bf16 [4096,4096] | 41.31 | 48.20 |
| timing-8 fp32 [1024] | 41.21 | 47.47 |
| timing-9 fp32 [65536] | 40.85 | 47.34 |
| timing-10 fp32 [1048576] | 40.88 | 47.51 |
| timing-11 fp32 [4096,4096] | 89.24 | 89.19 |

Neither entry can win `min(native, flag_gems)` on small/medium cases, and on
fp32 4096x4096 all entries are bandwidth-bound at ~89.2-89.3 us, so the baseline
denominator is unaffected by this gap; both numbers are reported transparently.

## cuDNN analysis

Full evidence, commands, and NCU triage readiness are in
`provenance/cudnn-ncu-analysis.md` (task-3).  Summary:

- cuDNN 9.24 (`torch.backends.cudnn.version() == 92400`, package
  `nvidia-cudnn-cu13 9.24.0.43`) is installed and usable as a library, but it
  exposes **no xlogy primitive and no Python/PyTorch binding**.
- `cudnn_graph.h` (`.../nvidia/cudnn/include/cudnn_graph.h`) defines only the
  primitive pointwise modes: `CUDNN_POINTWISE_LOG = 15` (line 562),
  `CUDNN_POINTWISE_MUL = 1` (line 552), `CUDNN_POINTWISE_CMP_EQ = 300` (line
  594), `CUDNN_POINTWISE_CMP_NEQ = 301` (line 595) and
  `CUDNN_POINTWISE_BINARY_SELECT = 601` (line 609).  There is no
  `CUDNN_POINTWISE_XLOGY` enum, no `cudnnXlogy` API, and no xlogy symbol in any
  `libcudnn*.so.9`; `grep -rni xlogy` over the cuDNN headers returns no match.
- The `cudnn` and `cudnn_frontend` Python packages are not installed
  (`ModuleNotFoundError`), and `torch._C` exposes no cuDNN graph/frontend
  binding (only conv/RNN/SDP helpers).
- `aten::xlogy_` never dispatches to cuDNN: it dispatches to the ATen CUDA
  kernel `at::native::xlogy_kernel_cuda` via `vectorized_elementwise_kernel`
  (profiler evidence above), and the dispatch key set has no cuDNN key.
- A multi-node composition `log -> mul -> compare/select` is not a cuDNN xlogy
  primitive: it needs at least 5-6 pointwise nodes plus intermediate tensors
  (including `CMP_NEQ(B, B)` so `(x=0, y=NaN) -> NaN` matches PyTorch), and the
  cuDNN graph pointwise descriptor is out-of-place (`X`/`B`/`T` -> `Y`), so
  satisfying the in-place `A` alias boundary would need an out-of-place graph
  run plus a copy-back kernel/memcpy.  It is not a fair single-primitive
  full-call counterpart.

This is recorded in `baseline.py` (`CUDNN_UNAVAILABLE`), in every evaluator
result (`baseline_candidates` entry `cudnn`, `available: false`), and is not
silently replaced by another op.

## Measured FlagGems adapter behaviour on this stack

`provenance/flag_gems_baseline_smoke.json` records the raw verification and
timing data.  The adapter passed **58/58** verification checks:

- `flag_gems_run` vs `A.xlogy_(B)` on contiguous 1-d/2-d/3-d, strided `A`,
  strided `B`, both strided, broadcast `B` (`[8,17] <- [17]`, `[4,3,5] <- [5]`,
  `[8,17] <- [8,1]`, `[8,17] <- scalar`, `[2,3,4,5] <- [5]`), all three dtypes;
- special-value grid (`{0, -0, nan, inf, -inf, -1, 1, 2, -2} x {0, -0, nan, inf,
  -inf, -1, 1, 2, -2}`) in fp16/bf16/fp32: exact NaN/±inf classification and
  values within the frozen tolerance; explicit precedence assertions:
  `y NaN -> NaN` even for `x == 0`; `x == 0` (both `+0` and `-0`) -> `+0.0` for
  `y` in `{0, -0, +inf, -inf, -1, 1, 2}`; else `x * log(y)` (including
  `(2, 0) -> -inf`, `(-2, 0) -> +inf`, `(2, inf) -> inf`, `(-2, inf) -> -inf`,
  `(inf, 0) -> -inf`, `(-inf, 0) -> +inf`, `(inf, 1) -> NaN`, `(2, -1) -> NaN`);
- in-place alias (output data pointer equals `A`), `A` metadata unchanged
  (shape, stride, storage_offset, dtype, device, data_ptr), `B` bitwise
  read-only, backing-storage gaps never written for strided views, empty tensor
  no-op, 0-d scalar, and a non-default CUDA stream.

All 5 pool baselines + the control pass all 18 official correctness cases
(108/108 rows) using `reference.gen_inputs`/`reference.run` with alias,
metadata, `B` read-only and frozen-tolerance value checks.  The evaluator's own
`baseline_sanity` agrees: 90/90 (5 baselines x 18).

## How the baseline is run

`baseline.py` exposes `native_tensor_run`, `native_torch_run`,
`native_xlogy_out_run`, `native_special_xlogy_out_run` and `flag_gems_run` in
`BASELINES`; it does not import FlagGems and never aliases or returns the input.
The call boundary is the full Python in-place call `fn(A, B)` that launches the
kernel on the live current stream (no allocation), exactly the candidate's scope.

Candidate and all baselines receive independently generated copies of the same
case inputs (`reference.gen_inputs`) and are timed **interleaved** in one
process, stream and clock state:

- each implementation is verified once on the timed input (`A` matches the
  reference-run `A` within the frozen tolerance; returns the in-place `A` alias;
  `B` unmodified), then warmed up for the same 500 ms wall time;
- `TIMING_ROUNDS = 9` measurement rounds; each round times every implementation
  with a fixed per-case batch (`1000/500/100/30` calls for numel `<=1024 /
  <=65536 / <=1048576 / larger`) using CUDA events around the batch; the
  starting order rotates each round so no implementation is systematically
  favoured;
- per-implementation latency is the median of the nine round samples;
- `baseline_ms` is the per-case minimum over the timed pool;
  `speedup = baseline_ms / candidate_ms`.

## Measured smoke timings (all 12 timing cases, RTX 5090)

From the interleaved protocol on the frozen timing inputs with the round-0
`starter.py` candidate (clean run; full per-round samples in
`provenance/flag_gems_baseline_smoke.json`):

| case | dtype | shape | native `A.xlogy_` us | native `torch.xlogy_` us | native `xlogy(out=A)` us | native `special.xlogy(out=A)` us | control `aten.xlogy_.Tensor` us | FlagGems adapter us | starter us | speedup |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| special_xlogy_-timing-0 | float16 | [1024] | 4.86 | 4.91 | 5.11 | 5.11 | 6.05 | 40.98 | 13.84 | 0.3514 |
| special_xlogy_-timing-1 | float16 | [65536] | 4.78 | 4.80 | 4.98 | 4.99 | 5.98 | 40.85 | 13.42 | 0.3565 |
| special_xlogy_-timing-2 | float16 | [1048576] | 4.82 | 4.88 | 5.04 | 5.07 | 6.12 | 40.64 | 13.62 | 0.3541 |
| special_xlogy_-timing-3 | float16 | [4096, 4096] | 17.82 | 17.62 | 17.59 | 17.63 | 18.05 | 41.49 | 17.63 | 0.9979 |
| special_xlogy_-timing-4 | bfloat16 | [1024] | 4.79 | 4.81 | 5.01 | 5.03 | 6.05 | 40.69 | 13.46 | 0.3562 |
| special_xlogy_-timing-5 | bfloat16 | [65536] | 4.81 | 4.82 | 5.02 | 5.06 | 6.09 | 41.01 | 13.68 | 0.3515 |
| special_xlogy_-timing-6 | bfloat16 | [1048576] | 4.85 | 4.90 | 5.05 | 5.07 | 6.10 | 41.27 | 13.59 | 0.3569 |
| special_xlogy_-timing-7 | bfloat16 | [4096, 4096] | 19.59 | 19.63 | 19.57 | 19.61 | 19.70 | 41.35 | 18.38 | 1.0645 |
| special_xlogy_-timing-8 | float32 | [1024] | 4.72 | 4.73 | 4.94 | 4.95 | 5.94 | 41.12 | 13.44 | 0.3512 |
| special_xlogy_-timing-9 | float32 | [65536] | 4.45 | 4.49 | 4.68 | 4.69 | 5.64 | 40.93 | 13.61 | 0.3270 |
| special_xlogy_-timing-10 | float32 | [1048576] | 4.67 | 4.67 | 4.71 | 4.76 | 5.81 | 40.56 | 13.46 | 0.3472 |
| special_xlogy_-timing-11 | float32 | [4096, 4096] | 89.87 | 89.26 | 89.37 | 89.93 | 89.42 | 89.30 | 90.01 | 0.9916 |

Per-case minimum: `native_tensor` on 7 cases, `native_torch` on timing-10/11,
`native_xlogy_out` on timing-3/7; `native_special_xlogy_out` and `flag_gems` win
none in this run.  The four native entries are within ~0.1-0.5 us of each other
on the small/medium cases, so the per-case winner flips with run-to-run noise
(the evaluator's clean run had `native_torch` winning 10 cases,
`native_xlogy_out` timing-3, `native_special_xlogy_out` timing-11).  On
fp32 4096x4096 the four native entries and FlagGems are all bandwidth-bound at
~89.2-89.9 us; on fp16/bf16 4096x4096 the native entries are ~17.6-19.6 us and
FlagGems ~41.3-41.5 us (host-launch-bound).

Repeatability and cross-checks:

- A second clean smoke run (GPU idle before start, ramping from 195 MHz to
  ~2917 MHz) gave baseline minima 4.78-5.01 us on small/medium cases, 17.61 us
  (fp16 4096x4096) and 19.57 us (bf16 4096x4096), 89.26 us (fp32 4096x4096);
  FlagGems 40.48-41.65 us small/medium and 89.29 us fp32 large; starter
  geomean speedup `0.4678` (vs `0.4571` in the table run).  The ~1.5-2 us
  spread on the fp16/bf16 4096x4096 cases across runs is power/clock-related;
  the small/medium baseline minima are stable to ~0.2 us.
- The evaluator's own full run on starter (`/tmp/eval_special_xlogy/result.json`,
  recorded in the smoke JSON as `evaluator_full_run_crosscheck`) passed
  correctness 92/92 and timing 12/12 with score `0.4539`: baseline minima
  4.76-4.83 us small/medium, 18.10-18.17 us fp16/bf16 4096x4096, 89.4-89.9 us
  fp32 4096x4096; FlagGems 40.5-41.6 us small/medium and 89.51 us fp32 large.
  This is the authoritative formal result; the smoke table above is evidence
  from the same protocol on the same stack.

The starter is the round-0 strict-Triton candidate (ordinary Triton metacall,
block 1024 / 4 warps), not a baseline; it pays ~8-9 us of Python/Triton launch
overhead relative to the ~4.8 us native full call on small/medium cases.  The
numbers above are smoke evidence only; formal results are bound to each stage's
candidate SHA under the runs directory.

## Why this is a fair full-call counterpart

- Candidate and all baselines are in-place: each mutates and returns its own
  `A` input alias, preserving shape, dtype, device, strides, storage_offset and
  data pointer; `B` is read-only; timed outputs are checked against the CUDA
  ATen oracle before timing.
- The baseline is not the round-0 candidate: `starter.py` is a self-written
  strict-Triton candidate (ordinary Triton metacall, block 1024 / 4 warps),
  while the baseline pool stays frozen.
- The candidate must perform all device work in Triton (gate `strict_triton`);
  the FlagGems baseline is allowed to use its own Triton kernel and ordinary
  dispatch.
- The FlagGems adapter never imports FlagGems, never calls `flag_gems.enable()`
  and never monkeypatches torch dispatch; it carries the pinned generated
  orchestration/kernels with only the two minimal Triton-3.8 fixes documented
  above.

## Score-series isolation

The score series is
`rtx5090_best_of_native_xlogy_entries_and_flag_gems_special_xlogy_` (matching
`baseline.py:BASELINE_KIND` and `task.json:baseline.reference_kind`).  Scores
from this task are comparable only within that reference kind and the same
RTX 5090 device/harness snapshot; they must never be mixed with CANN scores,
DCU `dcu_native_pytorch` records, or a golden-only series.

## Hardware assumptions

- Device: NVIDIA GeForce RTX 5090 (sm_120), driver 580.196.07, CUDA 13.0,
  torch 2.14.1+cu130, Triton 3.8.0, cuDNN 9.24 (92400).
- No container; native CUDA path (`CUDA_VISIBLE_DEVICES=0`), device interpreter:
  `/home/songpl/profiling-survey-experiments/NVIDIA-SOFTMAX-NSYS-NCU-20261106/.venv/bin/python`
  (harmless `nvidia_cutlass_dsl` `.pth` warning on stderr).
- Nsight Compute: `/usr/local/NVIDIA-Nsight-Compute-2026.3/ncu` (2026.3.1.0;
  `/usr/local/cuda-12.4/bin/ncu` is stale and cannot profile sm_120).  See
  `provenance/cudnn-ncu-analysis.md` for NCU triage readiness.
