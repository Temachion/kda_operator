# Provenance — `fix` Hygon BW1000 trusted task

- Frozen delivery: `operators/fix` from HG-KDA distribution `0.9.1`, digest
  `894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f`.
  `definition.json`, `correctness.jsonl`, `timing.jsonl` are byte-identical
  copies of the delivery contract (hashes below; verified with `cmp`).
  `reference.py` is the delivery `references/pytorch/oracle.py` (byte-identical;
  the correctness oracle only; kind `dcu_fix__pytorch_v1`).
- Delivered Ascend selected source (`versions/independent_strict/retained/kernel.py`,
  sha `b8fe66ad…`) is archived under `provenance/delivered_cann_strict_kernel.py`
  for lineage only; it is Ascend-targeted source and is NOT a BW1000 baseline.
- FlagGems pinned reference: the **installed FlagGems 5.4.0** inside the remote
  container `kda-torchprof-bw1000` on ssh host `baai-bw1000`
  (`/flagos/lib/python3.10/site-packages/flag_gems/ops/fix.py`,
  `ops/fix_.py`, `ops/trunc_.py`), copied byte-identically into `provenance/`.
  `baseline.py` imports `flag_gems.ops.fix.fix` directly; `flag_gems.enable` is
  never called.
- Device/stack: Hygon BW1000 DCU (gfx936), container `kda-torchprof-bw1000` on
  ssh host `baai-bw1000`, interpreter `/flagos/bin/python3`, torch
  `2.9.0+das.opt1.dtk2604`, HIP `6.3.26045`, FlagTree Triton `3.6.0`,
  FlagGems `5.4.0`, cuDNN backend reported `2018000` (available) but with no
  callable/PyTorch `fix`/`trunc` pointwise entry (see `baseline-notes.md`).
- Mode: generic trusted task (`hgkda.task/v1`), `backend: "dcu"`,
  `gate: "strict_triton"`, remote execution via `remote_eval.py` (pushes the
  frozen task files + candidate to `/work/kda-fix/task-runs/...` inside the
  container, runs under `/work/kda-fix/gpu.lock`, pulls back JSON evidence).
  Device override: `KDA_FIX_DEVICE` (default `3`).
- Correctness oracle: `reference.py` — the delivered oracle's `gen_inputs`
  (CPU generator seed -> `torch.randn` -> `.to(device, dtype)` -> special
  first 7 when `numel >= 7` -> optional `base[..., 0]` strided view) plus
  `torch.fix(self)` on the target.  It is used for values/shape/dtype/alias/
  gap/stream/offset checks and is NOT the performance denominator.
- Performance baseline: `baseline.py` — per-case faster of (a) native torch
  `torch.fix(self)` (ATen HIP/CUDA `trunc_kernel_cuda`; the CUDA/cuDNN-class
  vendor counterpart on this backend; cuDNN 9.24/hipDNN has no `fix`/`trunc`
  API) and (b) installed FlagGems 5.4.0 `flag_gems.ops.fix.fix(self)`.
  Series key `dcu_fix__best_of_native_torch_flag_gems_5.4.0`.  Scores are
  comparable only within this `reference_kind` on this device series; never
  compare with CANN (Ascend), NVIDIA `native_pytorch`, or other reference
  kinds.  `torch.ops.aten.fix` and `torch.trunc` are timed as controls only.
  FlagGems 5.4.0 `fix` asserts contiguous input: baseline sanity covers the 12
  official cases it supports (9 contiguous + 3 size-1 strided) and records the
  6 multi-element strided official cases as unsupported (all 12 timing cases
  are contiguous).

## Contract files (byte-identical to the frozen delivery)

| file | sha256 |
| --- | --- |
| `definition.json` | `f6c9bfcbe261eac623e47e84daf07ba5e16c3469d02a93c81415407d18d1aab1` |
| `correctness.jsonl` | `ff47b935eab3f23f07f7dcd7a78013b6e435f73764b8126ef2e9cf1ed5333c60` |
| `timing.jsonl` | `68f848b0ae2e76df0ac50487b80dbda68b3395ce626d1ff212e3939d49bdb6f9` |
| `reference.py` (`pytorch/oracle.py`) | `4b2c7a1a73462040b473b3f084fd316b3b6d9ab9604ca409832e7c6d0535d0b5` |

## Task artifacts

| file | sha256 |
| --- | --- |
| `starter.py` | `9f77798f3685ff87a56ec14f1308f6eeffb74767e48ece8b3fdb5ca536574cfe` |
| `baseline.py` | `f143286433881048ec0224c821b6d10413aa216bc304df516c91f6f8c08f5cd8` |
| `eval.py` | `55ec7b7fbd62ceea6fd438693cee633593221849451e5a6e7eb78da6019fc864` |
| `remote_eval.py` | `62ef860cd4a7bbd67b0c85fc1306571718a48c1de4d33e61ba3b73cb0603857a` |
| `task.json` | `e0057a72615199f6fb40a4e69e858854cd5adc6ee10b42e799b5ce2e13639fda` |
| `baseline-notes.md` | `a7529a2714387da78db9f14e854718aef23d0de29125dce61728cec9102c1405` |

## Delivered / provenance material (read-only)

| file | sha256 |
| --- | --- |
| `provenance/delivered_cann_strict_kernel.py` | `b8fe66ad0725e7e8920d07a8b44f87b1241d0032d46325e4bfeec54fa199230d` |
| `provenance/flag_gems_5.4.0_ops_fix.py` | `d6a5f630499bb6b916a02063edae1e916743232ee4a56541944835200ee6602a` |
| `provenance/flag_gems_5.4.0_ops_fix_.py` | `d6060ad2b59e264a70202de462efd6d96233df4134b14cacd29d6094306c0d71` |
| `provenance/flag_gems_5.4.0_ops_trunc_.py` | `346363bc3668e7bc269d9be72a4123551d4acf0bb5a493a8ca0cbb696a3a5613` |
| `provenance/pytorch_oracle.py` | `4b2c7a1a73462040b473b3f084fd316b3b6d9ab9604ca409832e7c6d0535d0b5` |
| `provenance/contract_oracle.py` | `a8ea68d22341b3d87917f7f097f7625cc826a3f8954a0e8670f8a65c61159d24` |

## Semantics implemented/checked

`run(self) -> out`, out-of-place truncation toward zero (`torch.fix`).  `out` is
a NEW dense **contiguous** tensor with `self.shape` / dtype / device; `self` is
not mutated (logical elements and storage gaps stay bit-identical); `out`
aliases neither `self` nor its storage.  Exact truncation for every non-NaN
value: `fix(+0)=+0`, `fix(-0)=-0`, `fix(+-inf)=+-inf`, `(0,1)->+0.0`,
`(-1,0)->-0.0`, finite `|x| >= 1` -> integer part with original sign; NaN
positions stay NaN (NaN payload/sign bits are not part of the frozen contract;
the evaluator records whether they match native).  Contiguous and strided
inputs (including `base[..., 0]`, gappy slices, transposes, permuted tensors,
storage offsets and unaligned offsets), empty tensors, 0-d scalars, current and
non-default streams are supported.

Evaluator ledger: 18 official correctness cases, 63 supplementary rows
(18 official-mirror + 18 fresh-stream + 27 additional = 3 dtypes x
(empty, scalar, offset, transpose, slice2d, permuted3d, tail,
alignment-sequence offsets 0/1/3/7/8, signed-zero/extremes)), 8 contract checks
(`outplace_new_contiguous_and_input_unchanged`, `repeated_calls_no_cache`,
`strided_gap_protection`, `special_values_and_signed_zero`, `empty_and_scalar`,
`storage_offset_and_alignment`, `non_default_stream`, `baseline_sanity`).
12 timing cases = 3 dtypes x shapes `[1024]`, `[65536]`, `[1048576]`,
`[4096,4096]`, all contiguous.

## Validation evidence (starter round-0)

- Static gate: `PYTHONPATH=<distribution>/hgkda/src python3 -m hgkda gate
  --source starter.py --backend dcu` -> `static_passed: true`, `issues: []`,
  `bridge_candidates: []`, `triton_kernels: ["_trunc", "_fix_flat",
  "_fix_strided"]`, `portability.required: false`.
- Preflight (device 3, under `/work/kda-fix/gpu.lock`, scratch output under
  `/tmp`): `status=passed`, `passed=89/89`, `official=18/18`,
  `supplementary=63/63` (18 official-mirror + 18 fresh-stream + 27 additional),
  `contract=8/8`, `baseline=30/30` (native 18/18; FlagGems 12/12 supported, 6
  multi-element strided official cases documented unsupported).
  `source_sha256 = 9f77798f3685ff87a56ec14f1308f6eeffb74767e48ece8b3fdb5ca536574cfe`.
- Evaluate (starter round-0, same device/lock, scratch output under `/tmp`):
  `status=passed`, `full_passed=true`, `score=0.2368` (`raw_score=0.236806`),
  `timed_cases=12`, `official=18/18`, `supplementary=63/63`, `contract=8/8`,
  `baseline=30/30`, `failed_cases=[]`.  Timing geomeans: native
  `0.2368` (the `baseline_ms` denominator on all 12 cases), FlagGems `1.0214`,
  `torch.ops.aten.fix` control `0.2877`, `torch.trunc` control `0.2355`.
  Starter latency ~62–65 us for small/medium shapes (Triton metacall overhead)
  and ~68.7 us (fp16/bf16) / ~108.3 us (fp32) for 4096x4096; native is
  ~9–11 us small/medium and ~54 us (fp16/bf16) / ~103 us (fp32) large.
- NaN bit behavior of the starter (recorded, not required by the contract):
  NaN positions always match; NaN payload/sign bits match native for fp16 and
  fp32, and differ for bf16 (native canonicalizes bf16 NaN to `0x7fc0`), same
  as the FlagGems bf16 deviation.  `nan_bits_match_native` is recorded per row.
- Note: the starter's round-0 `score=0.2368` is below the `1.0` acceptance
  threshold by design; it is a correct, strict-Triton starting point, not a
  tuned candidate.
