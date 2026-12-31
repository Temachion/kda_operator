# hardswish on RTX 5090: cuDNN 9.24 absence, ATen native dispatch, torch.compile (informational), NCU readiness, and baseline fairness

Scope: provenance/evidence for the trusted task `/home/songpl/orca/projects/kda/tasks/hardswish_rtx5090/`.
All evidence below was collected read-only on the task host; nothing outside `provenance/` was modified, no packages were installed, and no formal evaluation was run.
Machine-readable data is in [`native_entries_probe.json`](native_entries_probe.json); reproduction scripts and raw logs are in `probes/`.

Stack (verified):

- device python: `/home/songpl/profiling-survey-experiments/NVIDIA-SOFTMAX-NSYS-NCU-20261106/.venv/bin/python`
- `torch 2.14.1+cu130`, `torch.version.cuda == 13.0`, `torch.backends.cudnn.version() == 92400`, `triton 3.8.0`
- GPU: `NVIDIA GeForce RTX 5090`, capability `(12, 0)` (sm_120), CUDA 13.0
- Nsight Compute: `/usr/local/NVIDIA-Nsight-Compute-2026.3/ncu`, version `2026.3.1.0 (build 38829034)`

---

## (a) cuDNN 9.24 exposes no hardswish primitive or PyTorch binding

### Install identity

`torch.backends.cudnn.version() == 92400`. The cuDNN used by torch is the venv install
`.../.venv/lib/python3.10/site-packages/nvidia/cudnn` (`nvidia-cudnn-cu13==9.24.0.43`), which is hardlinked to
`/home/songpl/.cache/uv/archive-v0/Jz5vlCPfHBRyo86t/nvidia/cudnn` (same inodes). `/proc/self/maps` after `import torch` shows only:

```
.../.venv/lib/python3.10/site-packages/nvidia/cudnn/lib/libcudnn.so.9
.../.venv/lib/python3.10/site-packages/nvidia/cudnn/lib/libcudnn_graph.so.9
```

`include/cudnn_version.h` lines 59-63: `CUDNN_MAJOR 9`, `CUDNN_MINOR 24`, `CUDNN_PATCHLEVEL 0` → `92400`.
Other cached uv archives (cuDNN 9.10.2, 9.19.0, 9.28.1) are not the version torch links; they were only checked for comparison and also contain 0 header matches.

### Header grep: zero hardswish mentions

```
$ INC=.../nvidia/cudnn/include
$ grep -rniE 'hard_?swish|hswish' "$INC"      # all 18 headers
(no matches; exit=1)
```

Also `grep -ra` for `cudnnHardSwish`, `CUDNN_ACTIVATION_HARD`, `CUDNN_POINTWISE_HARD`, `HARD_SWISH` across headers and all `libcudnn*.so.9`: `0` each.
The only `swish` tokens in public headers are `CUDNN_ACTIVATION_SWISH = 6`, `CUDNN_POINTWISE_SWISH_FWD/BWD`,
`CUDNN_ATTR_POINTWISE_SWISH_BETA`, and `cudnn{Set,Get}ActivationDescriptorSwishBeta`.

### `cudnn_graph.h` enums (line numbers in the 9.24 header)

Activation modes, `typedef enum` at line 418, `cudnnActivationMode_t` at 426:

```
419: CUDNN_ACTIVATION_SIGMOID      = 0
420: CUDNN_ACTIVATION_RELU         = 1
421: CUDNN_ACTIVATION_TANH         = 2
422: CUDNN_ACTIVATION_CLIPPED_RELU = 3
423: CUDNN_ACTIVATION_ELU          = 4
424: CUDNN_ACTIVATION_IDENTITY     = 5
425: CUDNN_ACTIVATION_SWISH        = 6
```

No `CUDNN_ACTIVATION_HARD_SWISH` / `HARD_SWISH`.

Pointwise modes, `typedef enum` at line 544, `cudnnPointwiseMode_t` at 610:

- binary (546-554): `ADD=0, MUL=1, MIN=2, MAX=3, ADD_SQUARE=5, DIV=6, MOD=7, POW=8, SUB=9`
- unary (557-571): `ABS=10, CEIL=11, COS=12, EXP=13, FLOOR=14, LOG=15, NEG=16, RSQRT=17, SIN=18, TAN=19, ERF=20, IDENTITY=21, RECIPROCAL=22, ATAN2=23` (and `SQRT=4`)
- activation forward (574-581): `RELU_FWD=100, TANH_FWD=101, SIGMOID_FWD=102, ELU_FWD=103, GELU_FWD=104, SOFTPLUS_FWD=105, SWISH_FWD=106, GELU_APPROX_TANH_FWD=107`
- activation backward (584-591), comparison (594-599), logical (602-604), special (607-609: `GEN_INDEX=501`, `BINARY_SELECT=601`)

No hardswish mode exists. A hardswish pointwise graph would require a multi-node composition (`add → max → min → mul → mul`)
with intermediates and a cuDNN graph driver/frontend binding — not a single-call vendor primitive.

### Symbol tables and internal strings

- `nm -D` over all `libcudnn*.so.9`: **no** exported symbol matching `hard_?swish|hswish`. The only exported swish
  symbols are `cudnnGetActivationDescriptorSwishBeta` / `cudnnSetActivationDescriptorSwishBeta` in
  `libcudnn.so.9` and `libcudnn_ops.so.9`.
- `grep -aoiE 'hard_?swish|hswish'` per library: 0 matches in 8 of 10 libraries;
  `libcudnn_engines_precompiled.so.9` has 3 raw strings (`kHardSwish`, `hard_swish`, `ScaledHardSwish`) and
  `libcudnn_engines_tensor_ir.so.9` has 2 (`kHardSwish`, `hard_swish`).
  **Honest caveat:** these are internal CUTLASS-epilogue/engine tag strings inside internal engine libraries,
  not public API — no public header enum/attribute and no exported symbol can request or return hardswish.
  We cannot rule out that an internal fused engine has an internal activation tag named `kHardSwish`, but there is
  no public cuDNN API (and no PyTorch binding) to request a hardswish activation or graph node, so it is
  unavailable to PyTorch. That is what "cuDNN has no hardswish primitive or PyTorch binding" means here.

### No Python cuDNN packages / no PyTorch cuDNN graph binding

- `importlib.util.find_spec("cudnn")` → `None`; `find_spec("cudnn_frontend")` → `None`.
  Installed dists matching `cudnn`: only `nvidia-cudnn-cu13==9.24.0.43` (shared libs + headers, no Python module).
- `torch._C._cudnn` exposes only: `RNNMode, getCompileVersion, getRuntimeVersion, getVersionInt, is_cuda`.
- `torch._C` `cudnn`-named attributes are benchmark/deterministic/TF32/conv/RNN/SDP helpers only
  (`_get_cudnn_benchmark`, `_get_cudnn_depthwise_kernel`, `_can_use_cudnn_attention`, `_cudnn_clear_dropout_state`, …);
  there is **no** cuDNN graph/frontend binding.
- `torch._C._dispatch_dump("aten::hardswish")` / `_dispatch_dump_table("aten::hardswish")`: CUDA kernel registered at
  `build/aten/src/ATen/RegisterCUDA_0.cpp:40914`; there is no `CUDNN`/cuDNN dispatch key or kernel entry for
  `aten::hardswish` (see `probes/aten_dispatch_dump.txt`).

---

## (b) Native dispatch: all three entries hit the same ATen CUDA kernel, never cuDNN

Probe: `probes/probe_native.py`; `torch.profiler.profile(activities=[ProfilerActivity.CUDA])`, 3 calls after 2 warmups,
CUDA activity events filtered and de-duplicated. Inputs: `[1024]`, `[1048576]`, `[4096, 4096]` fp16 and `[4096, 4096]` fp32.

For `F.hardswish(x)`, `torch._C._nn.hardswish(x)`, `torch.ops.aten.hardswish(x)`, `torch.nn.Hardswish()(x)` and
`torch.ops.aten.hardswish.out(x, out=empty_like(x))`, the **only** CUDA kernel event captured in every case is the
ATen out-of-place elementwise kernel (exact observed name for fp16):

```
void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::hardswish_kernel(at::TensorIterator&)::{lambda()#1}::operator()() const::{lambda()#3}::operator()() const::{lambda(c10::Half)#1}, std::array<char*, 2ul>, false>(int, at::native::(anonymous namespace)::hardswish_kernel(at::TensorIterator&)::{lambda()#1}::operator()() const::{lambda()#3}::operator()() const::{lambda(c10::Half)#1}, std::array<char*, 2ul>)
```

and for fp32 the same template with `::{lambda()#2}::operator()() const::{lambda(float)#1}`. No cuDNN kernel appears.
(Note: the exact lambda chain in torch 2.14.1 is `{lambda()#1}::{lambda()#3}::{lambda(c10::Half)#1}`; it has the
expected `vectorized_elementwise_kernel<4, …hardswish_kernel…>` shape.)
Every entry produced exactly 3 kernel events for 3 calls with a single unique kernel name.

Bit-identity: comparing raw bit patterns via `.view(int16/int32)` over `{1024, 65536, 1048576, 4096×4096} × {fp16, bf16, fp32} × {special=False, special=True}`
(48 cases, the `special=True` inputs include `0, -0, nan, inf, -inf, -1, 1`), `F.hardswish(x)`,
`torch._C._nn.hardswish(x)`, `torch.ops.aten.hardswish(x)`, `torch.nn.Hardswish()(x)` and
`torch.ops.aten.hardswish.out(x, out=empty_like(x))` are **all bit-identical** to `F.hardswish(x)` —
including NaN and `-0` bit patterns (`bit_identity.all_bit_identical == true`).

---

## (c) `torch.compile` probe — informational only, NOT pinned in the baseline pool

`torch.compile(F.hardswish)` (default Inductor backend, shape-specialized, dynamic=False) was measured for the four
requested cases, 3 independent interleaved runs, same timing method as the evaluator (9 rounds, rotated order,
batched CUDA events / iters; `iters` = 1000 for 1024, 100 for 1M, 30 for 4096×4096). Compiled output was bit-identical
to native (`max_abs_diff_vs_native == 0.0`) in all 12 case/runs. Inductor kernel name (visible in profiler):
**`triton_poi_fused_hardswish_0`** (one launch per call).

| shape / dtype | native event median (us) | compile event median (us) | compile/native | delta (us) | compile first-call (s) |
| --- | --- | --- | --- | --- | --- |
| 1024 fp16 | 8.38 | 26.88 | 3.22× (3.14-3.25) | +18.54 | 2.27-2.38 |
| 1048576 fp16 | 8.58 | 30.00 | 3.49× (3.49-3.51) | +21.42 | 0.12-0.20 |
| 4096×4096 fp16 | 12.81 | 33.46 | 2.61× (2.59-2.62) | +20.64 | 0.10-0.18 |
| 4096×4096 fp32 | 72.75 | 70.99 | 0.976× (0.970-0.977) | -1.77 | 0.06 |

The first case paid cold TorchInductor compile (~2.3 s); later cases ran with warm Inductor/Triton disk cache
(0.06-0.2 s) — on a cold cache each new shape pays a seconds-scale compile cost.

**Why torch.compile is NOT pinned in `baseline.py`:**
1. It is a shape-specialized graph-compiled path (TorchInductor-generated Triton kernel `triton_poi_fused_hardswish_0`),
   not a vendor cuDNN/CUDA primitive; its kernel is a compiler artifact that changes with torch/Inductor versions.
2. It adds ~18-21 us of Python guard/dispatch overhead on small/medium shapes — 2.6× to 3.5× slower than the ~8-13 us
   native ATen full call (1024 fp16: 26.9 vs 8.4 us; 1M fp16: 30.0 vs 8.6 us; 4096² fp16: 33.5 vs 12.8 us).
3. Only on fp32 4096×4096 was it faster in these probes, by ~1.7-2.2 us (~2.3-3.0%, ratio 0.970-0.977) — within
   measurement noise for a GPU-bound case (an earlier exploratory probe saw ~4%; our 3-run median is ~2.4%) — which does
   not justify pinning a non-primitive, shape-specialized compiler path. It is excluded from `BASELINES`; the native
   entries and FlagGems are the pinned pool. (Raw data: `probes/torch_compile_probe_run{1,2,3}.json`.)

---

## (d) Native entry full-call timing probe

Method (mirrors `eval.py::interleaved_timing`, see `probes/probe_native.py`): per shape/dtype, every entry is warmed up
(5 calls + 100 ms wall) then measured in 9 rounds with entry order rotated per round; primary metric is batched
CUDA-event elapsed / iters (`iters` = 1000 for 1024, 500 for 65536, 100 for 1M, 30 for 4096×4096), reported as median
of the 9 rounds. A secondary host `perf_counter` loop (CPU dispatch+launch, one sync after loop) was also recorded.
Median **full-call** timings (us), 9 rounds:

| shape | dtype | F.hardswish | `_C._nn.hardswish` | `aten.hardswish` | `nn.Hardswish()(x)` (control) | `aten.hardswish.out` (control) | winner (pool) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | fp16 | 8.23 | 8.12 | 8.93 | 9.05 | 10.07 | native_c_nn |
| 1024 | bf16 | 8.25 | 8.13 | 8.99 | 9.10 | 10.09 | native_c_nn |
| 1024 | fp32 | 8.21 | 8.12 | 8.92 | 9.08 | 10.08 | native_c_nn |
| 65536 | fp16 | 8.21 | 8.10 | 8.96 | 9.05 | 10.08 | native_c_nn |
| 65536 | bf16 | 8.26 | 8.12 | 8.96 | 9.09 | 10.05 | native_c_nn |
| 65536 | fp32 | 8.18 | 8.09 | 8.96 | 9.02 | 10.01 | native_c_nn |
| 1048576 | fp16 | 8.47 | 8.37 | 9.15 | 9.33 | 10.23 | native_c_nn |
| 1048576 | bf16 | 8.45 | 8.39 | 9.15 | 9.28 | 10.24 | native_c_nn |
| 1048576 | fp32 | 8.66 | 8.42 | 9.09 | 9.28 | 10.16 | native_c_nn |
| 4096×4096 | fp16 | 12.61 | 12.60 | 12.64 | 12.65 | 12.69 | native_c_nn (0.01 us margin) |
| 4096×4096 | bf16 | 12.60 | 12.61 | 12.66 | 12.67 | 12.69 | native_functional (0.01 us margin) |
| 4096×4096 | fp32 | 74.24 | 74.24 | 74.02 | 74.35 | 74.30 | native_aten (0.2 us margin) |

Observations:

- 1024-1M elements are host-dispatch bound: ~8.1-8.7 us per full call. `torch._C._nn.hardswish` (the C binding that
  `F.hardswish` calls) is consistently the (slightly) fastest native entry; `torch.ops.aten.hardswish` carries
  ~0.7-0.9 us extra Python/OpOverload overhead; the two controls (`nn.Hardswish`, `aten.hardswish.out` + `empty_like`)
  are 0.9-1.9 us slower and never enter the baseline pool.
- 4096×4096 fp16/bf16: ~12.6 us event time (mostly device; host loop is ~8.0-8.9 us). The three pool entries are within
  ~0.05 us and the median winner flips between `native_c_nn` and `native_functional` — ordering at this margin is noise.
- 4096×4096 fp32: ~74 us event time (device bound; 64 MB in + 64 MB out). Pool entries are within ~0.2 us; `native_aten`
  was the median winner here, while `native_c_nn` won all 9 smaller cases — native winner varies with shape and noise.
- Secondary host-loop medians (us) agree with the event numbers for GPU-bound cases: 1024: 8.23/8.12/8.95/9.08/10.03;
  4096² fp32: 8.13/8.00/8.93/8.99/10.12 (`functional/_C._nn/aten/nn_module/aten_out`).
- **These are probe measurements only.** Final per-case baseline minima come from the trusted evaluator
  (`eval.py::interleaved_timing` interleaving candidate + all pool baselines + controls), not from this probe.

---

## (e) NCU triage readiness on RTX 5090

Versions and chip support (`probes/ncu_versions.txt`):

```
$ /usr/local/NVIDIA-Nsight-Compute-2026.3/ncu --version
Version 2026.3.1.0 (build 38829034) (public-release)
$ /usr/local/NVIDIA-Nsight-Compute-2026.3/ncu --list-chips
ad102, ad103, ad104, ad106, ad107, ga100, ga102, ga103, ga104, ga106, ga107, ga10b,
gb100, gb102, gb10b, gb110, gb112, gb202, gb203, gb205, gb206, gb207, gb20b, gb20c,
gh100, gr100, tu102, tu104, tu106, tu116, tu117       # gb202 and gb20b present

$ /usr/local/cuda-12.4/bin/ncu --version
Version 2024.1.0.0 (build 33681293) (public-release)
$ /usr/local/cuda-12.4/bin/ncu --list-chips           # no gb202/gb20b (ends at gh100, gv100...)
```

The stale `/usr/local/cuda-12.4/bin/ncu` actually fails on this GPU (`probes/ncu_stale_attempt.log`):
`==ERROR== Profiling is not supported on device 0. To find out supported GPUs refer --list-chips option.`
Use `/usr/local/NVIDIA-Nsight-Compute-2026.3/ncu`.

### How the skill's `ncu_triage.py` / run probes are invoked

Skill script (read-only helper, 16-metric ComputeTriage set, writes `facts.json`, optional routing through
`python -m hgkda triage`):

```bash
<device_python> <skill>/scripts/ncu_triage.py \
  --driver /tmp/profile_rms.py \
  --kernel regex:_scale_kernel \
  --python <device_python> \
  --ncu /usr/local/NVIDIA-Nsight-Compute-2026.3/ncu \
  --out <run>/workspace/probes/ncu-r2 \
  --distribution <distribution root from kda_doctor>
```

Defaults: `--clock-control none --cache-control none --launch-count 1`, `--target-processes all`, metric list
`METRICS` (gpu duration, waves, block/grid size, occupancy, SM/compute-memory/DRAM throughput, issue active,
global load/store sectors+requests, L2 sectors/hit rate, bytes/sector), `--nsys-ms` optional for Decision 0.
A driver must launch the kernel and must not wrap it in a benchmark loop; ncu replays the selected launch.
`ncu_triage.py` was invoked here for the actual capture (below); the driver was `provenance/probes/ncu_driver.py`
(4096×4096 fp16, 2 warmups + 1 target `F.hardswish` call).

### One-launch capture verification (actual run)

```bash
cd /tmp/hardswish_probe && <device_python> <skill>/scripts/ncu_triage.py \
  --driver /tmp/hardswish_probe/ncu_driver.py \
  --kernel 'regex:vectorized_elementwise_kernel' \
  --python .../.venv/bin/python \
  --ncu /usr/local/NVIDIA-Nsight-Compute-2026.3/ncu \
  --out /home/songpl/orca/projects/kda/tasks/hardswish_rtx5090/provenance/ncu-probe
```

Note on the filter: ncu's kernel-name list shows only the base symbol `vectorized_elementwise_kernel`
(no `hardswish` template arguments), so an initial `--kernel regex:hardswish` matched no kernels and wrote
"No kernels were profiled"; `regex:vectorized_elementwise_kernel` matches the ATen hardswish launch.
Result (`provenance/ncu-probe/facts.json`, `ncu.csv`, `ncu.log`):

- captured kernel: `void vectorized_elementwise_kernel<4, unnamed>::hardswish_kernel(TensorIterator &)...` (ATen
  hardswish, fp16; 4096×4096)
- `gpu__time_duration.sum` = **0.0198 ms** (19.8 us under ncu replay; not operator latency)
- metrics: `dram__throughput` 82.8%, `gpu__compute_memory_throughput` 82.8%, `sm__throughput` 19.55%,
  `sm__warps_active` 82.44%, `smsp__issue_active` 29.87%, `launch__block_size` 128, `launch__grid_size` 16384,
  `launch__waves_per_multiprocessor` 8.03, `lts__t_sector_hit_rate` 73.87%, bytes/sector 100%.
- This is a kernel-level diagnostic capture; kernel duration under ncu is not full-call latency, and formal latency
  still comes from the trusted evaluator. No run directory was touched (`--out` is under `provenance/`).

---

## (f) Baseline fairness summary

- Contract (`definition.json`, `reference.py`, `starter.py`, `baseline.py`): `hardswish` is **out-of-place** (`mutates: []`,
  `returns_alias_of: {}`); returns a fresh dense tensor (`torch.empty_like`, preserve-format), input untouched,
  output does not alias input. Outputs are validated for out-of-place values, fresh tensor, layout and aliasing.
- 12 frozen timing cases (`timing.jsonl`): 4 shapes `[1024]`, `[65536]`, `[1048576]`, `[4096, 4096]` × dtypes
  float16/bfloat16/float32, all `strided: false` (contiguous), seeds 1729-1740.
- Frozen tolerances: fp16/bf16 `atol=rtol=0.015`; fp32 `atol=rtol=0.0001`; `equal_nan: true`,
  `required_matched_ratio: 1.0`. Correctness suite adds strided/special cases.
- Pinned performance baseline (`task.json`, `baseline.py`): `reference_kind =
  rtx5090_best_of_native_hardswish_entries_and_flag_gems_hardswish`; per-case `baseline_ms = min(native_functional,
  native_c_nn, native_aten, flag_gems)` full-calls on RTX 5090. `torch.nn.Hardswish()(x)` and `aten.hardswish.out`
  are timed controls only; `torch.compile` is informational and not pinned.
- Buyer/counterpart fairness: cuDNN 9.24 has no hardswish activation/pointwise primitive and no PyTorch graph/frontend
  binding, so the CUDA/cuDNN-class vendor counterpart for this memory-bound elementwise op is the native ATen CUDA
  kernel `hardswish_kernel_cuda` (`vectorized_elementwise_kernel<4, hardswish_kernel...>`). All three native entries
  launch this identical kernel; the only differences are Python binding overhead (~0.8-0.9 us for `aten`,
  ~0.9-1.9 us for controls). FlagGems 28edd388 `hardswish` (flat masked 1024-block Triton kernel, fp32-staged) is pinned
  alongside the native entries; its full-call timings come from the evaluator, not this probe.

---

## Evidence index

All paths relative to `provenance/`. sha256 values are listed in the final report / verified with `sha256sum`.

- `native_entries_probe.json` — combined machine-readable probe (versions, dispatch kernel names, bit-identity cases,
  per-shape/dtype per-entry timings, torch.compile 3-run results, ncu/cuDNN/FlagGems facts, notes, artifact hashes).
- `ncu-probe/{facts.json,ncu.csv,ncu.log}` — actual `ncu_triage.py` one-launch capture output.
- `probes/` — reproduction scripts (`probe_native.py`, `probe_compile.py`, `ncu_driver.py`, `build_probe_json.py`),
  logs (`probe_native.log`, `compile_probe_run{1,2,3}.log`), raw compile JSONs, `ncu_triage_stdout.txt`,
  `ncu_versions.txt`, `ncu_stale_attempt.log`, `aten_dispatch_dump.txt`, `torch_c_cudnn_bindings.txt`,
  `cudnn_evidence.txt`, `flag_gems_import_stdout/stderr.txt`.
- `flag_gems_ops_hardswish.py`, `flag_gems_ops_hardswish_.py`, `flag_gems_test_hardswish.py`,
  `flag_gems_commit.txt`, `upstream_import_failure.txt` — pinned FlagGems 28edd388 provenance.

Flags/scoping notes: `torch.compile` timings are informational (three interleaved runs; the fp32 4096×4096 delta is
~2.3-3.0%, smaller than the ~4% seen in an earlier exploratory probe, and within noise); ncu's kernel regex must match
the base kernel name; cuDNN internal engine string tags are explicitly not public API; the "no hardswish" claim is
about public cuDNN API / PyTorch binding availability, which is what makes a cuDNN baseline unavailable.
