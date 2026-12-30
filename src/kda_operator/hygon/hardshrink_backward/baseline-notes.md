# Performance baseline notes — `hardshrink_backward` on Hygon BW1000

## Task / series

| Field | Value |
| --- | --- |
| Task | `tasks/hardshrink_backward_bw1000` (`hgkda.task/v1`, backend `dcu`, `gate=none`, trusted task) |
| Target | BAAI Hygon BW1000 DCU (`BW`, gfx936, 80 CUs, 64 GiB HBM), container `kda-torchprof-bw1000` on `baai-bw1000` |
| Stack | `/flagos/bin/python3` 3.10.20, torch `2.9.0+das.opt1.dtk2604`, HIP `6.3.26045`, FlagTree Triton `3.6.0`, FlagGems `5.4.0` (installed; no `hardshrink_backward` op) |
| Contract source | frozen delivery `operators/hardshrink_backward/` from distribution `0.9.1` hash `894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f`; `definition.json` sha `658e991d…`, `correctness.jsonl` sha `f18a4b54…`, `timing.jsonl` sha `db82d463…` |
| Oracle kind | `dcu_hardshrink_backward__pytorch_v1` (correctness only) |
| Baseline series | `dcu_hardshrink_backward__best_of_native_torch_flag_gems_5.4.0` (Hygon BW1000 only; never compare with CANN/Ascend, NVIDIA `native_pytorch`, or other reference kinds) |
| Baseline pool | `baseline_ms = min(native_ms, flag_gems_ms)` per timing case; score = geomean over the 12 official timing cases |

## Operator contract (frozen)

`definition.json` (`api_version v6.2`): callable
`hardshrink_backward(grad_out, self_t, lambd=0.5) -> out`, output `out`,
`effects.mutates=[]`, `effects.returns_alias_of={}` — out-of-place.

Semantics (verified bit-exactly against the target ATen HIP kernel):
`out = grad_out` where `|self_t| > lambd` (strict; `|self_t| == lambd` -> 0.0),
`0.0` where `|self_t| <= lambd`; NaN / +inf / -inf in `self_t` pass the gradient
through (comparison false); output is a freshly allocated dense contiguous
tensor with `grad_out.shape`; neither input is mutated, output aliases neither
input. Probe on DCU: `grad_input` overload returns the caller buffer; empty and
0-d shapes supported; `lambd` scalar accepts 0.0 / negative / arbitrary floats.

Frozen cases: 18 correctness cases = 3 dtypes (float16/bfloat16/float32) x shapes
`[1]`, `[1025]`, `[7, 9]` x `strided` false/true, all `special: true` (the seven
`numel < 7` rows keep finite randn `self_t`). 12 timing cases = 3 dtypes x shapes
`[1024]`, `[65536]`, `[1048576]`, `[4096, 4096]`, no special values. The frozen
generator returns `grad_out=random(shape)` (contiguous), `self_t=x` (strided view
`base[..., 0]` when `strided`), `lambd=0.5`. Per-dtype tolerances: fp16/bf16
`atol=rtol=0.015`, fp32 `atol=rtol=0.0001`, `required_matched_ratio=1.0`,
`equal_nan=true`; candidate supplementary/contract checks additionally require
bit-exact non-NaN output vs the reference and exact boundary behavior.

## Baseline 1 — native ATen HIP kernel (in pool)

Entry: `torch.ops.aten.hardshrink_backward(grad_out, self_t, lambd)` — exactly the
entry the delivered oracle calls. Dispatch probe (`torch.profiler`, DCU device 3):
a single ATen native kernel
`void at::native::vectorized_elementwise_kernel<4, hardshrink_backward_kernel_cuda…>`
with `hipLaunchKernel` (no extra kernels, no copies), ~2.9 us device time on
65536 fp32 elements. Measured full-call latency (interleaved CUDA events, same
protocol as the evaluator; ~10-20 us host per call):

| dtype | 1024 | 65536 | 1048576 | 4096x4096 |
| --- | ---: | ---: | ---: | ---: |
| float16 | 12.45 us | 12.67 us | 12.59 us | 79.21 us |
| bfloat16 | 12.27 us | 12.31 us | 12.51 us | 81.46 us |
| float32 | 12.65 us | 12.61 us | 12.85 us | 158.76 us |

The `.grad_input` overload (caller-allocated buffer) measures ~9.7-9.9 us
small/medium (fp16/bf16/fp32) and ~81-160 us large; it is timed as a control
(`native_aten_run`) and **never** enters `min(...)` because the candidate must
allocate its own output (the native out-of-place entry does).

cuDNN 2018000: no `hardshrink_backward` API/symbols — it is the CUDA-class
counterpart on the Hygon DCU backend, so native ATen HIP is the vendor baseline.

## Baseline 2 — FlagGems `hardshrink_backward` (in pool)

The container's installed FlagGems `5.4.0` (`commit 6ed2f3907`) does **not**
expose `hardshrink_backward`/`hardshrink_backward_grad_input` (only
`hardshrink`/`hardshrink_out`). The pinned FlagGems reference is the upstream
`ops/hardshrink_backward.py` from the FlagGems master checkout at
`/home/songpl/orca/projects/kda/Ascend-Optimization/development/dependencies/third_party/FlagGems`,
commit `28edd388faff9e982e7fbb3a196e54a2eda30e59` (2026-12-25, "support profiling
with other kernel"), copied byte-identically to
`provenance/flag_gems_ops_hardshrink_backward.py` (sha256
`76b98e253b7a22bf76fd0739c96ec317389170499205b24bcafea11486096aeb`). It is loaded
as a module with the installed `flag_gems.runtime.torch_device_fn`; no dispatch
table is monkeypatched and `flag_gems.enable` is never called.

Mechanism: `grad_out.contiguous()` / `self_t.contiguous()` (identity for the
contiguous timing inputs), `torch.empty_like`, then the 1-D masked
`hardshrink_backward_kernel` (`BLOCK_SIZE=1024`, `num_warps=4`, fp32-staged
`tl.abs(x32) <= lambd` -> `0.0` else `grad_out`) through the ordinary Triton
metacall inside `with torch_device_fn.device(out.device)`. Probe: bit-equal to
ATen on `(7, 9)` fp32; full-call ~92 us small/medium, ~94 us 16-bit 4096x4096,
~157 us fp32 4096x4096 (ordinary Triton metacall host overhead ~64-68 us plus
bw-bound large kernel), so native wins `min` on every timing case. Semantics are
correct on all frozen cases (both baselines pass official 18/18 in the
evaluator's baseline sanity check).

## What is not a baseline

`starter.py` (round-0 strict Triton), foreign snippets, the delivered CANN
selected kernel, and the `native_aten` `grad_input` control (pre-allocated
buffer) are not performance baselines.

## Evaluator timing protocol

Full Python call per implementation (`candidate(grad_out, self_t, lambd)` /
`native_run(...)` / `flag_gems_run(...)` / `native_aten_run(...)`), CUDA events
around `iters` back-to-back calls, 5 warmup rounds, 11 trials, alternating
order, median of 11 trials; iters 400/200/60/20 by numel; every implementation
is checked on fresh inputs before timing; independent mutable input tensors per
implementation; `baseline_ms = min(native_ms, flag_gems_ms)`; score = geomean of
`baseline_ms / candidate_ms` over the 12 timing cases.
