# Provenance — `special_xlogy_` Hygon BW1000 trusted task

## Frozen delivery

- Frozen delivery: `operators/special_xlogy_` from HG-KDA distribution `0.9.1`,
  digest `894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f`.
  `definition.json`, `correctness.jsonl`, `timing.jsonl` are byte-identical
  copies of the delivery contract (`cmp` verified; hashes below).
- `reference.py` mirrors the delivery's
  `references/pytorch/oracle.py` for `OPERATOR = 'special_xlogy_'`:
  `A = abs(randn)+0.05` (first 7 logical elements overwritten with
  `[0., -0., nan, inf, -inf, -1., 1.]` when `special` and `numel >= 7`),
  strided `A = base[..., 0]` when `spec.strided`, `B = abs(randn)+0.05`
  contiguous (the delivered oracle only strides `A`), and `run(A, B) =
  A.xlogy_(B)`.  `gen_inputs` was verified bitwise-identical to the delivered
  `pytorch_oracle.py` for all 18 correctness + 12 timing cases on CPU.
- Delivered Ascend selected source
  (`versions/independent_strict/retained/kernel.py`, sha
  `d93e11e9…`) is archived under
  `provenance/delivered_cann_strict_kernel.py` for lineage only; it is
  Ascend-targeted source and is NOT a BW1000 baseline.
- Delivered semantics checker is archived under
  `provenance/delivered_check_semantics_pytorch.py` (for reference; the trusted
  evaluator implements the same and broader checks on DCU).

## FlagGems pinned reference

Installed FlagGems `5.4.0` inside the remote container
`kda-torchprof-bw1000` on ssh host `baai-bw1000`
(`/flagos/lib/python3.10/site-packages/flag_gems/`), copied byte-identically
into `provenance/`:

- `ops/special_xlogy.py` (sha `205a06cd…`) — `special_xlogy_` / `special_xlogy`
  (pooled `flag_gems_run = flag_gems.ops.special_xlogy.special_xlogy_`).
- `ops/xlogy.py` (sha `e28f19aa…`) and `ops/xlogy_.py` (sha `dcede37d…`) —
  `xlogy` / `xlogy_` (equivalent in-place alternative; not pooled separately).
- `experimental_ops/xlogy.py` (sha `4cde776f…`) and
  `experimental_ops/xlogy_.py` (sha `cd3abdcf…`) — **excluded** from the pool:
  they violate the oracle's B-NaN precedence (`A == 0` with `B` NaN returns `0`
  instead of NaN) and the in-place variant rejects non-contiguous input.
- `flag_gems.enable()` is never called; no dispatch table is monkeypatched.
  Importing FlagGems changes only the unrelated `aten::cudnn_convolution`
  registration; all `aten::xlogy*` / `aten::special_xlogy*` dispatch dumps are
  byte-identical before/after import.

## Device / stack

Hygon BW1000 DCU (`BW`, gfx936, 80 CUs, 64 GiB HBM), container
`kda-torchprof-bw1000` on ssh host `baai-bw1000`, interpreter
`/flagos/bin/python3`, torch `2.9.0+das.opt1.dtk2604`, HIP `6.3.26045`,
FlagTree Triton `3.6.0`, FlagGems `5.4.0`.  Device index 3 selected with
`DTK_VISIBLE_DEVICES=3 HIP_VISIBLE_DEVICES=3` and `ROCR_VISIBLE_DEVICES`
unset.  cuDNN/hipDNN version `2018000` is enabled but exposes no xlogy API.

## Mode and evaluator

- Mode: generic trusted task (`hgkda.task/v1`), `backend: "dcu"`,
  `gate: "strict_triton"`, remote execution via `remote_eval.py` (pushes the
  frozen task files + candidate to `/work/kda-xlogy/task-runs/...` inside the
  container, runs under `/work/kda-xlogy/gpu.lock`, pulls back JSON evidence).
  Device override: `KDA_XLOGY_DEVICE` (default `3`).
- Correctness oracle: `reference.py` — the delivered oracle's `gen_inputs` plus
  `A.xlogy_(B)` on the target.  It is used for values/shape/dtype/alias/gap/
  stream/offset checks and is NOT the performance denominator.
- Performance baseline: `baseline.py` — per-case faster of (a) native torch
  `A.xlogy_(B)` (ATen HIP/CUDA `xlogy_kernel_cuda`; the CUDA/cuDNN-class vendor
  counterpart on this backend; cuDNN/hipDNN has no xlogy API) and (b) installed
  FlagGems 5.4.0 `flag_gems.ops.special_xlogy.special_xlogy_(A, B)`.
  `FLAG_GEMS_UNSUPPORTED_CASES = ()` (both FlagGems in-place ops pass all 18
  official cases).  Series key
  `dcu_special_xlogy__best_of_native_torch_flag_gems_5.4.0`.  `torch.ops.aten.xlogy_`
  is timed as a control only (`native_aten_run`).  Scores are comparable only
  within this `reference_kind` on this device series; never compare with CANN
  (Ascend), NVIDIA `native_pytorch`, or other reference kinds.
- Timing protocol (all four entries): full-call `torch.cuda.Event` timing
  around a batch of calls, 5 warmup rounds, 11 trials, odd trials reversed,
  iters 400/200/60/20 by numel, median of 11 trials.  Because
  `special_xlogy_` is in-place and non-idempotent, each entry's mutable `A` is
  restored from a pristine copy before every warmup round and trial (outside
  the timed event window); the protocol is recorded in `result.json` under
  `timing_protocol`.
- Semantics checked: `B` NaN -> NaN (even if `A == 0`); `A == 0` (including
  `-0`) -> zero; else `A * log(B)` in fp32 opmath then cast.  Official cases
  use the frozen per-case tolerances (fp16/bf16 `atol=rtol=0.015`, fp32
  `atol=rtol=0.0001`, `equal_nan=True`).  Supplementary/contract checks enforce
  exact NaN/inf masks and signed infinities, storage-gap preservation for both
  operands, in-place alias/metadata, mutation (no-op rejection), strided A/B,
  broadcast B, empty/0-d, storage offsets, alignment and non-default streams.
  Signed zeros (`+0` vs `-0`) are NOT constrained: the frozen tolerance treats
  them as equal and the target itself is dtype-inconsistent for `B == 1`
  (native fp16 returns `+0` for every finite `A`; bfloat16/float32 return
  `sign(A)*0`).

## Contract files (byte-identical to the frozen delivery)

| file | sha256 |
| --- | --- |
| `definition.json` | `44161f6c5c9d6ea3106d092a35564e26e324eff07de003758809af46b2984be9` |
| `correctness.jsonl` | `5bd319a9bee13d804cd504550c4d6c5afd8ba4afd22e4f105bf26c5ce782ddf2` |
| `timing.jsonl` | `a1e6ba7e53090b6ded9d5fdb157f84126e5604cb654284a5153b1b2f3e48ea47` |

## Task artifacts

| file | sha256 |
| --- | --- |
| `starter.py` | `367de0d1ec9185621120645860049302c3745dabb9dbff47c02a9704e4af1019` |
| `reference.py` | `e9caf8d86aa9943fb6675035c149dc9707b5b29ced15f0b5700b3b30412cf896` |
| `baseline.py` | `a6904fa9dfffa6f70dd79b228cbf4f5b10d251f7f6244b6130748237ad5ce38e` |
| `eval.py` | `6fa3685a317fe7ce801230a8e37d507a19135d63a53d3c8d177dd4e29bba062d` |
| `remote_eval.py` | `4e8ac0437fb92845a2b4026501b1af30fe5e62bc53cdae4f6ad9df6df7cc196b` |
| `task.json` | `d66d4eaa0317fa558cf2b2637bfa7c1abd3fb2fffbad21f54db4174c5c83b153` |
| `baseline-notes.md` | `279c450ed941dc91661ce34543a746cb7a7f2c7139910b3e3df934681f6dae34` |
| `PROVENANCE.md` | (this file; hash in the run's task snapshot) |

## Delivered / provenance material (read-only)

| file | sha256 |
| --- | --- |
| `provenance/contract_oracle.py` | `d99f208276581416fd6d33ec8e1221d47d6a0cc1829d1d0803908f874223aea5` |
| `provenance/pytorch_oracle.py` | `ba1f90489b871a65ee1ae12a2b65f333f7d60316f512d1a0cc81be1642b65cad` |
| `provenance/delivered_cann_strict_kernel.py` | `d93e11e96221fb94c081ef3d3b17b80b0c6a6ce7bc1647cc3eb70e9f0411d51a` |
| `provenance/delivered_check_semantics_pytorch.py` | `e80eb5ee9c5d9bfe7f2f9c88f9b116d5eb958f47034c68f224d418e025068e91` |
| `provenance/flag_gems_5.4.0_ops_special_xlogy.py` | `205a06cd51e9f7580c203365d573d0332a39bb35892851ace5db07ee735e3fb7` |
| `provenance/flag_gems_5.4.0_ops_xlogy.py` | `e28f19aa2d1e1db9531cf61eec6dddecda16547f00aacd52d09d85fa424325ef` |
| `provenance/flag_gems_5.4.0_ops_xlogy_.py` | `dcede37d950a236e65f1bbb438e99b4750a9d1013161e3fe62e134574e714764` |
| `provenance/flag_gems_5.4.0_experimental_xlogy.py` | `4cde776fc65d8e8b9702d91767357fc1e985739e4fbd93b4f40e82c50823d8e5` |
| `provenance/flag_gems_5.4.0_experimental_xlogy_.py` | `cd3abdcf2c8ef3da6498a7be4c465e9a73b4e90b609d1182d6e460485705f22b` |

## Semantics implemented/checked

`run(A, B) -> out` is in-place `xlogy`: computes `A <- xlogy(A, B)` for every
logical element of `A`, returns a tensor aliasing `A` (same data pointer), keeps
`A` shape/dtype/device/strides/storage_offset unchanged, and leaves `B`
read-only (logical values and storage gaps bit-identical).  Special cases:
`B` NaN -> NaN even when `A == 0`; `A == 0` (including `-0`) -> zero even when
`B` is 0/-0/±inf/negative; else `A * log(B)` in fp32 opmath then cast to
`A.dtype`.  Supports contiguous and arbitrary strided `A`/`B` (including
`base[..., 0]`, transpose, gappy slices, storage offsets, unaligned offsets),
broadcast `B`, empty tensors (no-op returning `A`), 0-d scalars, and current /
non-default streams.  Only logical elements of `A` may be written.

Evaluator ledger: 18 official correctness cases; 63 supplementary rows
(18 official-mirror + 18 fresh-stream + 27 additional = 3 dtypes × (7 layout
kinds + alignment sequence + special-values edge matrix)); 8 contract checks
(`inplace_alias_and_input_mutation`, `repeated_calls_no_cache`,
`strided_gap_protection`, `special_values_and_signbits`, `empty_and_scalar`,
`storage_offset_and_alignment`, `non_default_stream`, `baseline_sanity`);
12 timing cases = 3 dtypes × shapes `[1024]`, `[65536]`, `[1048576]`,
`[4096, 4096]`, all contiguous.  Preflight total = 18 + 63 + 8 = 89 checks
plus baseline sanity (native 18/18, FlagGems 18/18, total 36/36).

## Probe evidence (pre-formal)

- `experiments/special-xlogy-bw1000/probe/report.md` (local; remote
  `/work/kda-xlogy/probe/report.md`) and its `scripts/` + `results/` JSONs:
  API/dispatch surface, semantics matrix, 18-case support matrix, 12-case
  timing, A/A drift, import effect, host overhead, bandwidth envelope,
  cuDNN/hipDNN and torch.compile survey.
- `experiments/special-xlogy-bw1000/lead/micro_log_accuracy.json`,
  `micro_log_timing.json`, `micro_sweep_all.json`, `micro_cache.json`: log
  method accuracy (all methods within frozen tolerance; `tl.log` exact vs
  native; `log2*ln2`/inline `v_log_f32*ln2` max rel err ~2.2e-7 fp32), and
  kernel/config sweeps used to select the candidate plan.

## Validation evidence (filled by the run; see run `workspace/REPORT.md`)

- Static gate: `PYTHONPATH=<distribution>/hgkda/src python3 -m hgkda gate
  --source <candidate.py> --backend dcu` -> `static_passed: true`,
  `bridge_candidates: []`.
- Diagnostic (pre-formal) evaluations and formal SHA-bound evidence are recorded
  in the run directory `runs-bw1000/special_xlogy_-…` and summarized in its
  `workspace/REPORT.md`.
