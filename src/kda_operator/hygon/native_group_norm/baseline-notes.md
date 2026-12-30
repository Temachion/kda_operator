# Performance baseline notes — `native_group_norm` on Hygon BW1000

## Task / series

| Field | Value |
| --- | --- |
| Task | `tasks/native_group_norm_bw1000` (`hgkda.task/v1`, backend `dcu`, `gate=strict_triton`, trusted task) |
| Target | Hygon BW1000 DCU (gfx936, 80 CUs, 64 GiB HBM), ssh host `baai-bw1000`, container `kda-torchprof-bw1000` |
| Stack | `/flagos/bin/python3`: torch `2.9.0+das.opt1.dtk2604`, HIP `6.3.26045`, FlagTree Triton `3.6.0`, FlagGems `5.4.0`, cuDNN backend `2018000` (available) |
| Contract source | frozen delivery `operators/native_group_norm/` from distribution `0.9.1` hash `894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f`; `definition.json` sha `e6e918dc…`, `correctness.jsonl` sha `01bc8501…`, `timing.jsonl` sha `2b627bdd…` (copied byte-identically) |
| Oracle kind | `dcu_native_group_norm__pytorch_v1` (correctness only; `reference.py` = delivered `references/pytorch/oracle.py`) |
| Baseline series | `dcu_native_group_norm_best_of_native_torch_cudnn_flag_gems_5.4.0` (Hygon BW1000 only; never compare with CANN/Ascend, NVIDIA `native_pytorch`, or other reference kinds) |
| Baseline pool | `baseline_ms = min(native_ms, cudnn_class_ms, flag_gems_ms)` per timing case; score = geomean over the 9 official timing cases |

## Operator contract (frozen)

`definition.json` (`api_version v6.2`): callable
`native_group_norm(input, weight, bias, N, C, HxW, group, eps) -> (out, mean, rstd)`;
outputs `out` (shape/dtype of `input`), `mean` `(N, group)`, `rstd` `(N, group)`,
all with the input dtype; `effects.mutates=[]`, `effects.returns_alias_of={}` —
out-of-place, new dense tensors.

Semantics: per `(n, g)` row of `C // group` channels x `HxW` elements,
`mean = sum(x)/count`, biased variance, `rstd = 1/sqrt(var + eps)`,
`out = (x - mean) * rstd * weight[c] + bias[c]` for `weight`/`bias` of length `C`
(`None` means identity / zero).  Non-contiguous inputs (strided views with
storage gaps, transposed spatial dims, storage offsets, channels_last) must
read only their logical elements; the output is always dense contiguous.

DCU stack differences handled by `eval.py` (both are properties of
torch 2.9.0+das on this device, not of the contract):

- `torch.native_group_norm` requires a contiguous input here (raises
  `RuntimeError: Expected X.is_contiguous(memory_format) to be true` for
  strided / channels_last inputs).  The correctness oracle is therefore called
  on `input.contiguous()` for strided-view checks; the candidate still receives
  the original strided view and must leave its storage gaps bit-identical.
- `HxW == 0` is accepted by this stack: returns empty `out` plus `mean = 0`,
  `rstd = NaN` for the `(N, group)` rows.  The contract check compares that
  behavior directly instead of requiring rejection (the CUDA 2.14 stack
  rejected `HxW == 0`).

Frozen cases: 18 correctness cases = 3 dtypes (float16/bfloat16/float32) x
3 shapes (`[1, 8, 3, 5]` groups 4 affine true/false, `[2, 16, 7, 9]` groups 4,
`[2, 32, 1, 1]` groups 4). 9 timing cases = 3 dtypes x shapes `[4, 32, 32, 32]`,
`[8, 64, 64, 64]`, `[16, 128, 32, 32]`, all `groups=8, affine=true`.
Per-dtype tolerances: fp16/bf16 `atol=rtol=0.015`, fp32 `atol=rtol=0.0001`,
`required_matched_ratio=1.0`, `equal_nan=true`.  The evaluator mirrors the
retained supplementary ledger with 42 rows (18 official-mirror + 12 layout/stream
+ 12 parameter rows) plus 9 contract checks.

## Baseline 1 — native ATen HIP kernels (in pool)

Entry: `torch.native_group_norm(input, weight, bias, N, C, HxW, group, eps)` —
exactly the entry the delivered oracle calls.  Full-call boundary: one Python
call that allocates the outputs, launches the compiled ATen HIP kernels on the
current stream and returns the tuple.  Probe (device 3, 2026-12-30):

| timing case | native ms |
| --- | --- |
| fp16 `[4,32,32,32]` g8 | ~0.035 |
| fp16 `[8,64,64,64]` g8 | ~0.052 |
| fp16 `[16,128,32,32]` g8 | ~0.042 |
| bf16 `[4,32,32,32]` g8 | ~0.036 |
| bf16 `[8,64,64,64]` g8 | ~0.054 |
| bf16 `[16,128,32,32]` g8 | ~0.043 |
| fp32 `[4,32,32,32]` g8 | ~0.035 |
| fp32 `[8,64,64,64]` g8 | ~0.055 |
| fp32 `[16,128,32,32]` g8 | ~0.045 |

## Baseline 2 — "(cuda, cudnn)" high-performance class (in pool)

On this DTK/PyTorch stack cuDNN/hipDNN exposes **no callable/PyTorch
`group_norm` entry** returning `(out, mean, rstd)` (PyTorch's
`torch.native_group_norm` never dispatches to cuDNN; `torch.backends.cudnn`
reports version 2018000, and `torch.group_norm` / `F.group_norm` return only
`out`).  The vendor CUDA/cuDNN-class representative for this operator is
therefore the ATen HIP kernel path, recorded as a distinct `cudnn_class_run`
entry next to `native_run` so the pool and result carry both labels explicitly.
The public `torch.group_norm` was probed at ~0.035 ms (same ATen HIP kernels,
output-only boundary) and is not pooled because it cannot satisfy the
`(out, mean, rstd)` contract boundary.

## Baseline 3 — FlagGems `native_group_norm` (in pool)

Installed FlagGems 5.4.0 (`/flagos/lib/python3.10/site-packages/flag_gems/`),
`ops/native_group_norm.py` dispatches to `ops/groupnorm.py::group_norm`:
one Triton program per `(N*group)` row, 2-D tile
`[next_pow2(C/group), next_pow2(HxW)]`, fp32 mean/var/rsqrt, outputs `y`, `mean`,
`rstd` in the input dtype.  Full call: same Python boundary and semantics as
`native_run`; measured ~0.156–0.167 ms on all 9 timing cases (slower than
native on every case; min(native, flag_gems) is always native).  Official
correctness: 18/18 cases pass within the frozen tolerances (probe max abs diff
fp16 0.0078, bf16 0.0625, fp32 1.9e-6, mean/rstd 0 / 1.2e-7).  `flag_gems.enable`
is never called and no dispatch table is monkeypatched.

## Why this is the fair full-call counterpart

Every pooled member allocates outputs, launches device kernels on the current
stream and returns the full `(out, mean, rstd)` tuple from one Python call.
Scores are `dcu_native_group_norm_best_of_native_torch_cudnn_flag_gems_5.4.0`-
series only.  Starter round-0 evaluation: score `0.3594`
(candidate ~0.120 ms vs native ~0.035–0.055 ms), geomeans native 0.3599 /
cudnn_class 0.3604 / flag_gems 1.327.
