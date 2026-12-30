# Performance baseline notes — `native_group_norm` on RTX 5090

## Task / series

| Field | Value |
| --- | --- |
| Task | `tasks/native_group_norm_rtx5090` (`hgkda.task/v1`, backend `nvidia`, `gate=strict_triton`, trusted task) |
| Target | NVIDIA GeForce RTX 5090 (`sm_120`, 32 GiB), driver 580.173.02, CUDA 13.0 |
| Stack | device python `/home/songpl/profiling-survey-experiments/NVIDIA-SOFTMAX-NSYS-NCU-20261106/.venv/bin/python` (3.10.12), torch `2.14.1+cu130`, cuDNN `9.24` (`92400`), Triton `3.8.0` |
| Contract source | frozen delivery `operators/native_group_norm/` from distribution `0.9.1` hash `894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f`; `definition.json` sha `e6e918dc…`, `correctness.jsonl` sha `01bc8501…`, `timing.jsonl` sha `2b627bdd…` (copied byte-identically) |
| Oracle kind | `rtx5090_native_group_norm__pytorch_v1` (correctness only; `reference.py` = delivered `references/pytorch/oracle.py`) |
| Baseline series | `rtx5090_native_group_norm_best_of_native_torch_cudnn_flag_gems_28edd388` (RTX 5090 only; never compare with CANN/Ascend, Hygon DCU, or other reference kinds) |
| Baseline pool | `baseline_ms = min(native_torch_ms, native_api_ms, cudnn_class_ms, flag_gems_ms)` per timing case; score = geomean over the 9 official timing cases |

## Operator contract (frozen)

`definition.json` (`api_version v6.2`): callable
`native_group_norm(input, weight, bias, N, C, HxW, group, eps) -> (out, mean, rstd)`;
outputs `out` (shape/dtype of `input`), `mean` `(N, group)`, `rstd` `(N, group)`,
all with the input dtype; `effects.mutates=[]`, `effects.returns_alias_of={}` —
out-of-place, new dense tensors.

Semantics (verified against the ATen CUDA oracle): per `(n, g)` row of
`C // group` channels x `HxW` elements, `mean = sum(x)/count`,
`var = E[x^2] - mean^2` (biased) or centered `E[(x-mean)^2]`, `rstd =
1/sqrt(var + eps)`, `out = (x - mean) * rstd * weight[c] + bias[c]` for
`weight`/`bias` of length `C`. `weight`/`bias` may be `None` (identity / zero).
Non-contiguous inputs (strided views with storage gaps, transposed spatial dims,
storage offsets) must read only their logical elements; the output is always
dense contiguous.

Frozen cases: 18 correctness cases = 3 dtypes (float16/bfloat16/float32) x
3 shapes (`[1, 8, 3, 5]` groups 4 affine true/false, `[2, 16, 7, 9]` groups 4,
`[2, 32, 1, 1]` groups 4). 9 timing cases = 3 dtypes x shapes `[4, 32, 32, 32]`,
`[8, 64, 64, 64]`, `[16, 128, 32, 32]`, all `groups=8, affine=true`.
Per-dtype tolerances: fp16/bf16 `atol=rtol=0.015`, fp32 `atol=rtol=0.0001`,
`required_matched_ratio=1.0`, `equal_nan=true`.  The delivered supplementary
ledger has 42 cases per checker; this task's evaluator mirrors it with 42
supplementary rows (18 official-mirror + 12 layout/stream + 12 parameter rows)
plus 9 contract checks.

## Baseline 1 — native ATen CUDA kernels (in pool)

Entry: `torch.native_group_norm(input, weight, bias, N, C, HxW, group, eps)` —
exactly the entry the delivered oracle calls. Dispatch probe
(`torch.profiler`, RTX 5090): three CUDA kernels per call, no copies:
`at::native::RowwiseMomentsCUDAKernel<T, float>` (per-row mean/rstd),
`at::native::ComputeFusedParamsCUDAKernel<T, float>` (fused affine `a`,`b`),
`at::native::elementwise_kernel<128, 4, ... GroupNormKernelImplInternal ...>`
(affine apply).  This is the CUDA/ATen-class high-performance vendor
counterpart on this backend and the fair full-call boundary: one Python call
that allocates the outputs, launches the compiled ATen kernels on the current
stream and returns the tuple.

## Baseline 2 — native public API (in pool)

`torch.group_norm(input, group, weight, bias, eps)` (== `torch.nn.functional.
group_norm`, and `nn.GroupNorm.forward` on CUDA) dispatches to the same ATen
CUDA path as baseline 1.  It is a distinct full-call entry so the pool cannot
be criticized for an unfair boundary, but it measures the same kernels.

## Baseline 3 — "(cuda, cudnn)" high-performance class (in pool)

cuDNN 9.24 on this installation has **no callable/PyTorch group_norm API**:
no `cudnnGroupNorm*` symbols in the bundled `libcudnn*.so` and no
`cudnn_group_norm`/`CUDNN_GROUP_NORM` path in torch 2.14.1 (`aten::
native_group_norm` never dispatches to cuDNN).  The CUDA-ecosystem vendor class
for this operator is therefore represented by the ATen CUDA three-kernel path
(`cudnn_class_run` next to `native_run`); the absence is recorded in the
evaluator result (`cudnn_class_label`, `cudnn_unavailable`).  This mirrors the
"(cuda, cudnn)" requirement: on this backend the best callable vendor
implementation is the ATen CUDA path.

## Baseline 4 — FlagGems `native_group_norm` (in pool)

FlagGems master commit `28edd388faff9e982e7fbb3a196e54a2eda30e59` (2026-12-25,
"support profiling with other kernel"), `src/flag_gems/ops/native_group_norm.py`
(dispatches to `ops/groupnorm.py::group_norm`), copied byte-identically to
`provenance/flag_gems_ops_native_group_norm.py` (sha `fcf0ca29…`) and
`provenance/flag_gems_ops_groupnorm.py` (sha `7829d1ea…`).  The FlagGems package
cannot be imported standalone in the evaluation venv (its runtime registry needs
optional dependencies), so `flag_gems_baseline.py` is a self-contained inline of
the exact pinned kernel and orchestration; `flag_gems.enable` is never called
and no dispatch table is monkeypatched.

Mechanism: `input/weight/bias .contiguous()` (identity for the contiguous
timing inputs), `torch.empty_like`, `mean`/`rstd` `(N, group)` in the input
dtype, then `group_norm_kernel[(N * group,)]` with
`BLOCK_GROUP_SIZE=next_power_of_2(C // group)`, `BLOCK_HW_SIZE=
next_power_of_2(HxW)` through the ordinary Triton metacall inside the CUDA
device guard.  One program per `(n, g)` pair loads the whole group in one 2-D
tile, fp32 mean/var/rsqrt, applies `x_hat * weight + bias`, stores once.

## What is not a baseline

`starter.py` (round-0 strict Triton), foreign snippets, the delivered CANN
selected kernel (Ascend only), `native_aten_run` (alias control) and
`cuda_class_control` (control) are not performance baselines.

## Evaluator timing protocol

Full Python call per implementation (`candidate(...)`, `baseline.native_run`,
`baseline.native_api_run`, `baseline.cudnn_class_run`, `baseline.flag_gems_run`),
CUDA events around `iters` back-to-back calls, 5 warmup rounds, 11 trials,
alternating order, median of 11 trials; iters 200/100/50/30/15 by numel; every
implementation is checked on fresh inputs before timing; independent mutable
input tensors per implementation; `baseline_ms = min(native, native_api,
cudnn_class, flag_gems)`; score = geomean of `baseline_ms / candidate_ms` over
the 9 timing cases.

All device work in the candidate must be Triton (`gate=strict_triton`);
`starter.py` and every candidate are reviewed for strict-Triton compliance.
