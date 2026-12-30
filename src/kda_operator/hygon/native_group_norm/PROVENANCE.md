# Provenance — `native_group_norm` Hygon BW1000 trusted task

- Frozen delivery: `operators/native_group_norm` from HG-KDA distribution
  `0.9.1`, digest `894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f`.
  `definition.json`, `correctness.jsonl`, `timing.jsonl` are byte-identical
  copies of the delivery contract (hashes below).  `reference.py` is the
  delivery `references/pytorch/oracle.py` (the correctness oracle only; kind
  `dcu_native_group_norm__pytorch_v1`).
- Delivered Ascend selected source (`versions/independent_strict/retained/kernel.py`,
  sha `d3fe5725…`) is archived under `provenance/delivered_cann_strict_kernel.py`
  for lineage only; it is Ascend-targeted source and is NOT a BW1000 baseline.
- FlagGems pinned reference: the **installed FlagGems 5.4.0** inside the remote
  container `kda-torchprof-bw1000` on ssh host `baai-bw1000`
  (`/flagos/lib/python3.10/site-packages/flag_gems/ops/native_group_norm.py` and
  `ops/groupnorm.py`), copied byte-identically into `provenance/`.
  `baseline.py` imports `flag_gems.ops.native_group_norm.native_group_norm`
  directly; `flag_gems.enable` is never called.
- Device/stack: Hygon BW1000 DCU (gfx936), container `kda-torchprof-bw1000` on
  ssh host `baai-bw1000`, interpreter `/flagos/bin/python3`, torch
  `2.9.0+das.opt1.dtk2604`, HIP `6.3.26045`, FlagTree Triton `3.6.0`,
  FlagGems `5.4.0`, cuDNN backend reported `2018000` (available) but with no
  callable/PyTorch group_norm entry (see `baseline-notes.md`).
- Mode: generic trusted task (`hgkda.task/v1`), `backend: "dcu"`,
  `gate: "strict_triton"`, remote execution via `remote_eval.py` (pushes the
  frozen task files + candidate to `/work/kda-ngn/task-runs/...` inside the
  container, runs under `/work/kda-ngn/gpu.lock`, pulls back JSON evidence).
- Correctness oracle: `reference.py` — the delivered oracle's `gen_inputs`
  (CPU generator seed -> `torch.randn` -> `.to(device, dtype)` -> optional
  strided view) plus `torch.native_group_norm(...)` on the target.  It is used
  for values/shape/dtype/alias/gap/stream/offset checks and is NOT the
  performance denominator.  DCU-specific oracle adaptation in `eval.py`:
  torch 2.9.0+das requires a contiguous input for `torch.native_group_norm`, so
  the oracle is evaluated on `input.contiguous()` for strided-view checks
  (candidate still receives the original strided view and must not touch gaps);
  HxW == 0 is accepted by this stack (mean 0, rstd NaN) and compared directly.
- Performance baseline: `baseline.py` — per-case faster of (a) native torch
  `torch.native_group_norm` (ATen HIP composite kernel, the CUDA/cuDNN-class
  vendor counterpart on this backend; cuDNN/hipDNN has no callable group_norm
  API), (b) the same ATen HIP path recorded as `cudnn_class_run`, and
  (c) installed FlagGems 5.4.0 `native_group_norm` -> `group_norm`.  Series key
  `dcu_native_group_norm_best_of_native_torch_cudnn_flag_gems_5.4.0`.  Scores
  are comparable only within this `reference_kind` on this device series; never
  compare with CANN (Ascend), NVIDIA `native_pytorch`, or other reference kinds.

## Contract files (byte-identical to the frozen delivery)

| file | sha256 |
| --- | --- |
| `definition.json` | `e6e918dc701a4e13d2673435dbb39b3b57be2d997a9518d76b0bfb1e003cd643` |
| `correctness.jsonl` | `01bc85017ecdb00cebd752702040853aa986dd27f1cb13b37f4aa38be8d7ef84` |
| `timing.jsonl` | `2b627bdd37f9bf01cea23522410d6b8b65a72703f57c9106cc5a221e08066761` |
| `reference.py` (`pytorch/oracle.py`) | `25e647fce38d34c6e10a1da1c8adaec4447f20c43f80832c130c0ef04ccd2387` |

## Delivered / provenance material (read-only)

| file | sha256 |
| --- | --- |
| `provenance/delivered_cann_strict_kernel.py` | `d3fe5725c97805090f88b1c81705d1c3545c3d98017f3de780f95f0660545fa7` |
| `provenance/flag_gems_5.4.0_ops_native_group_norm.py` | `fcf0ca2922f751b38ea46ba9387717e4e171aac524aab699569e7f259809f2ef` |
| `provenance/flag_gems_5.4.0_ops_groupnorm.py` | `684167bb8a6ae8c2c532a459e1fb912d0eba78a0132e766d0eefd8f59b67df06` |
| `provenance/pytorch_oracle.py` | `25e647fce38d34c6e10a1da1c8adaec4447f20c43f80832c130c0ef04ccd2387` |
| `provenance/contract_oracle.py` | `14599e7632c77acad6ab4e69d51063a862396bc9c61e4ff5a9544ca08b2fcc26` |

## Semantics implemented/checked

`run(input, weight, bias, N, C, HxW, group, eps) -> (out, mean, rstd)`,
out-of-place; per `(n, g)` row of `C // group` channels x `HxW` elements:
`mean = sum(x)/count`, biased variance, `rstd = 1/sqrt(var + eps)`,
`out = (x - mean) * rstd * weight[c] + bias[c]` (`weight`/`bias` optional).
NaN/Inf follow IEEE arithmetic like the ATen oracle; non-contiguous strided
views must read only logical elements and leave storage gaps bit-identical;
outputs are new dense contiguous tensors; empty `N == 0` returns empty outputs;
`HxW == 0` (zero-count rows) returns empty `out` plus `mean = 0`, `rstd = NaN`
matching this stack's ATen oracle.

Evaluator ledger: 18 official correctness cases, 42 supplementary rows
(18 official-mirror + 12 layout/stream + 12 parameter rows), 9 contract checks
(`outplace_alias_and_inputs_untouched`, `repeated_calls_no_cache`,
`strided_gap_protection`, `special_values_nan_inf`, `empty_hw1_rows`,
`optional_affine_and_storage_offset`, `non_default_stream`,
`baseline_sanity`, `rejected_invalid_inputs`).  9 timing cases =
3 dtypes x shapes `[4,32,32,32]`, `[8,64,64,64]`, `[16,128,32,32]`, all
`groups=8, affine=true`.
