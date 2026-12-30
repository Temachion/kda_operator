# Performance baseline: `_conj_physical` on Hygon BW1000 (DCU)

This task's **performance baseline** (speedup denominator) is the per-case
faster of two pinned full-call implementations, timed interleaved in the same
evaluator process on the same device.  The correctness oracle
(`reference.py` = `torch.ops.aten._conj_physical` on the target) is kept
separate from the denominator.

## Baseline pool

### 1. Native vendor implementation (`native_run`)

| Field | Value |
| --- | --- |
| Callable | `torch.ops.aten._conj_physical(input)` |
| Stack | torch `2.9.0+das.opt1.dtk2604`, HIP `6.3.26045`, Hygon BW1000 (gfx936), 80 CUs |
| Kernel | ATen native CUDA/HIP structured kernel (fresh `preserve_format` output + compiled device kernel on the current stream) |
| Role | the CUDA/cuDNN-class high-performance implementation on this backend |

`cuDNN` itself ships no `_conj_physical` kernel; for this elementwise operator
the vendor high-performance counterpart on Hygon DCU is the native ATen HIP
kernel (the CUDA implementation's HIP counterpart in the same PyTorch release).
This baseline is one Python call that allocates a fresh tensor and launches the
compiled ATen kernel; measured full-call ~14-15 us (float32/complex64 small and
medium) and ~20 us (complex64 1M).

### 2. FlagGems implementation (`flag_gems_run`)

| Field | Value |
| --- | --- |
| Package | `flag_gems 5.4.0` installed in the FlagOS container image |
| Orchestration | FlagGems-main `src/flag_gems/ops/_conj_physical.py` (commit `28edd388faff9e982e7fbb3a196e54a2eda30e59`), pinned in `provenance/flag_gems_ops__conj_physical.py` |
| Copy kernel | installed `flag_gems/ops/copy.py` (`copy_`, sha256 `7bffb167...`), pinned in `provenance/flag_gems_ops_copy.py` |
| Complex kernel | installed `flag_gems/ops/conj_physical.py` (`conj_physical_kernel`, sha256 `b902c24d...`) driven like FlagGems' `launch_conj_physical`: `view_as_real` pair, `grid = cdiv(n, meta["BLOCK_SIZE"])`; kernel is the libtuner-wrapped generic kernel (Hygon `tune_configs.yaml` has 9 configs) |
| Installed Hygon override | `/flagos/lib/python3.10/site-packages/flag_gems/runtime/backend/_hygon/ops/conj_physical.py`, sha256 `59eec75b...` (same bytes as FlagGems main's Hygon file), pinned in `provenance/flag_gems_hygon_ops_conj_physical.py` |

The container image's FlagGems 5.4.0 does not register `_conj_physical` itself
(only public `conj_physical`), while FlagGems main has the complete
`_conj_physical` semantics in `ops/_conj_physical.py`.  The baseline therefore
runs the FlagGems-main full-call orchestration (`_resolved` / `_materialize` /
preserve-format output / contiguous-temp fallback) on top of the *installed*
FlagGems kernels (`flag_gems copy_` + `conj_physical_kernel`), without calling
`flag_gems.enable()` so the evaluator's native oracle is unaffected.  The
module import of the FlagGems op packages alone was verified to leave native
dispatching and latency unchanged.

Measured full-call FlagGems latency on this device: ~165 us/call for float32
(dominated by the `pointwise_dynamic` copy path) and ~84 us/call for complex64
(dominated by Triton `libentry` metacall + `view_as_real` + kernel launch).

## Full-call boundary and scoring

- Both baselines and the candidate are timed as one Python full call
  `fn(input) -> out` on the same inputs, device, current stream and clock state,
  with output allocation included and no caching allowed.
- For each of the 6 official timing cases (float32 and complex64 at 1024,
  65536 and 1048576 elements; see `timing.jsonl`), the evaluator runs a 3-way
  interleaved event-timed loop (5 warmup rounds, 11 trials, order reversed on
  alternating trials) for candidate, native and FlagGems.
- `baseline_ms = min(native_ms, flag_gems_ms)` and
  `speedup = baseline_ms / candidate_ms`; `score` is the geometric mean over the
  6 timing cases.  Per-case `native_ms` / `flag_gems_ms` and their separate
  speedups are reported so each family can be inspected.
- Every baseline is validated on the 8 official correctness cases with the same
  exact-value/layout/freshness checks as the candidate before any timing, and
  all three implementations are checked again on every timed input.

## Provenance of local material

- Local FlagGems checkout: `Ascend-Optimization/development/dependencies/third_party/FlagGems`,
  commit `28edd388faff9e982e7fbb3a196e54a2eda30e59`.
- Provenance copies under `provenance/` (excluded from the run snapshot) keep
  the exact FlagGems sources used as reference material:
  - `flag_gems_ops__conj_physical.py` (sha256 `a41b5544...`)
  - `flag_gems_ops_conj_physical.py` (sha256 `99f6aafe...`, FlagGems main)
  - `flag_gems_hygon_ops_conj_physical.py` (sha256 `59eec75b...`)
  - `flag_gems_ops_copy.py` (sha256 `7bffb167...`)

## Hardware assumptions

- Hygon BW1000 DCU (`gfx936`, 80 CUs, 64 GiB HBM), torch 2.9.0,
  HIP/ROCm `6.3.26045`, FlagTree Triton 3.6.0, FlagGems 5.4.0, inside container
  `kda-torchprof-bw1000` on ssh host `baai-bw1000`.
- `remote_eval.py` selects the device with `HIP_VISIBLE_DEVICES` /
  `DTK_VISIBLE_DEVICES` (default index 3) and unsets `ROCR_VISIBLE_DEVICES`.
- Scores are `dcu_conj_physical_best_of_native_torch_flag_gems_5.4.0`-series
  only; never compare with CANN/Ascend, NVIDIA `native_pytorch`, or other
  reference kinds.
