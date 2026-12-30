# `negative_` trusted task provenance (`tasks/negative__bw1000`)

## Identity

- Operator: `negative_` (in-place negation), delivered contract
  `operators/negative_` (CANN scope `main_30`, manifest `status: accepted`,
  delivered `reference_kind` `CANN_Copy_Neg_storage_composition`, retained
  source sha256 `a3c2c0641053bd2da97f548b8124d5e550a0a418dae3fa3512e14cc18007a0ad`).
- Target: Hygon BW1000 DCU (`gfx936`, 80 CUs, 64 GiB HBM, HIP `6.3.26045`,
  torch `2.9.0+das.opt1.dtk2604`, FlagTree Triton `3.6.0`, FlagGems `5.4.0`)
  inside container `kda-torchprof-bw1000` on ssh host `baai-bw1000`, interpreter
  `/flagos/bin/python3`, container device name `BW`.
- Mode: generic trusted task (`hgkda.task/v1`), `gate: "none"`, trusted
  evaluator with remote execution via `remote_eval.py`.  A path review is still
  required before every evaluation.
- Correctness oracle: `reference.py` — the delivered oracle's `negative_`
  input generation (`gen_inputs`: CPU generator seed -> `torch.randn` ->
  `.to(device, dtype)` -> special-value overwrite -> optional `base[..., 0]`
  strided view) plus `torch.ops.aten.neg_(A)` on the target (`A.neg_()`
  semantics).  It is used for values/shape/dtype/alias/gap/stream/offset checks
  and is NOT the performance denominator.
- Performance baseline: `baseline.py` — per-case faster of
  (a) native torch `Tensor.neg_()` (`A.neg_()`, the same entry point as the
  delivered oracle; ATen native CUDA/HIP kernel, the CUDA/cuDNN-class vendor
  counterpart — cuDNN itself has no `negative_`/`neg_` API), and
  (b) FlagGems 5.4.0 `flag_gems.ops.negative_.negative_` (in-place
  `pointwise_dynamic` `neg_` kernel).  Series key
  `dcu_negative__best_of_native_torch_flag_gems_5.4.0`.  See
  `baseline-notes.md`.  Scores are comparable only within this `reference_kind`
  on this device series; never compare with CANN (Ascend), NVIDIA
  `native_pytorch`, or other reference kinds.

## Contract copied from the delivery

`definition.json`, `correctness.jsonl` (18 cases) and `timing.jsonl` (12 cases)
are byte-identical copies of the frozen delivered contract
(`operators/negative_/contracts/`):

| file | sha256 |
| --- | --- |
| `definition.json` | `22960304add7c4a937e6c780ae1ee51c277c3b71e583f6d994ca7c167460f294` |
| `correctness.jsonl` | `8429d98ae12dae40443349aac551656d942daedc3269b725594397e51e63a3e8` |
| `timing.jsonl` | `059f29c4ef35de5557b05002367e9f1b1e1b79cc34eafa1168b1a16c0540aa81` |

Delivered source material used as contract/oracle reference (read-only):

| delivery file | sha256 |
| --- | --- |
| `contracts/oracle.py` | `cbc5df563b9950be4dec9ec3fa43e18e2cd922cead05c4fb6e07a0bd6ca9003f` |
| `references/pytorch/oracle.py` | `e453ccaec30418f9ea6a06837f5c0847758baf5946dfbee570c90948e4e7cf42` |
| `versions/independent_strict/retained/kernel.py` | `a3c2c0641053bd2da97f548b8124d5e550a0a418dae3fa3512e14cc18007a0ad` |
| `evidence/retained/supplementary.json` (63/63 passed) | not copied into task; referenced as coverage target |

The semantics implemented/checked (derived from the delivered contract, oracle
and native ATen operator):

- `run(A) -> out` is **in-place**: it negates every *logical* element of `A` and
  returns a tensor aliasing the mutated input (same data pointer; PyTorch
  returns `A` itself).  Shape, dtype, device, strides, storage_offset and
  storage remain unchanged; no new tensor is allocated.
- Negation is the exact IEEE sign-bit flip: `+0.0 <-> -0.0`,
  `+inf <-> -inf`, finite values exact.  NaN positions stay NaN.  NaN *sign
  bits* are intentionally not compared with the native reference (torch
  2.9.0's bf16 `aten.neg_` keeps the NaN sign bit while fp16/fp32 flip it);
  the contract only requires NaN positions to stay NaN.
- Non-contiguous views (`base[..., 0]`, transpose/permute, gappy slices,
  storage_offset slices) only write logical elements; the storage gaps between
  them are sentinel-filled (`37`) and must remain bit-identical.
- Empty tensors are a no-op that still returns `A`; 0-d scalars are supported
  (including a 0-d view inside a larger storage); any storage_offset (including
  non-16-byte-aligned element offsets 1/3/7/8) works; the current stream
  (including a non-default caller stream) must be honoured.
- Official tolerance per case: fp16/bf16 `atol=rtol=0.015`, fp32
  `atol=rtol=0.0001`, `equal_nan=true`; supplementary/contract checks
  additionally enforce exact non-NaN negation, signed-zero and signed-inf
  sign bits.

## Evaluator (`eval.py`, `remote_eval.py`)

- Official correctness (`official`, 18): the frozen cases (`correctness.jsonl`:
  float16/bfloat16/float32 x `[1]`/`[1025]`/`[7,9]` x strided/contiguous with
  `special=true`).  For each case two independent fresh inputs are generated
  with the delivered `gen_inputs`; reference and implementation each mutate
  their own input.  Checks: returned tensor aliases the mutated input (identity
  or equivalent alias); shape/dtype/device/stride/storage_offset/data_ptr/
  storage pointer unchanged; gap sentinels bit-identical; `assert_close` with
  the frozen tolerance + `equal_nan`; NaN/inf masks; signed-zero and signed-inf
  sign bits equal to the target reference; every non-NaN element is the exact
  negation (sign bit flipped) of the original snapshot; input storage actually
  changed (not a no-op).
- Supplementary ledger (`supplementary`, 63 = retained-equivalent coverage):
  - 18 official-mirror rows (the same frozen official case results, labelled
    `official_mirror`; the 18 official cases are counted both in `official` and
    in the retained-equivalent 63-item `supplementary` ledger);
  - 18 fresh-stream rows: 9 representative cases (one per dtype x strided from
    official + the 3 large 4096x4096 timing cases) x 2 streams (current default
    stream + a new non-default stream), with fresh seeds `seed + 100003 + idx`;
    inputs/reference/candidate/snapshots are queued on the caller stream and
    only that stream is synchronized, so stale tensors/values or a kernel
    launched on the wrong stream are caught; alias, metadata, gap guards and
    exact-flip checks included;
  - 27 additional rows: 3 dtypes x 9 kinds — `empty`, `scalar`, `offset`,
    `transpose`, `slice2d`, `permuted3d`, `tail`, `alignment-sequence`
    (offsets `[0,1,3,7,8]` over 1024 elements with prefix/suffix gap checks) and
    `signed-zero` (exact `[+0,-0,nan,+inf,-inf,1,-1]` semantics, NaN sign
    excluded from native-reference match).
- Contract checks (8): (1) in-place alias + metadata preservation + input
  mutation; (2) repeated calls / no stale caching (double call restores the
  input; interleaved different tensors; strided view repeated calls keep gap);
  (3) strided gap protection (interleaved last-dim gap, 1-D stride-2 gap, 2-D
  gappy slice, dense transpose, unaligned offset+stride view); (4) special
  values (+-0, +-inf, NaN, +-1) and exact sign bits; (5) empty tensors and 0-d
  scalars (incl. 0-d storage view); (6) storage offsets / non-16-byte-aligned
  offsets across dtypes; (7) non-default stream; (8) baseline sanity — both
  baselines pass the official 18 cases (official-contract tolerance level; see
  the FlagGems signed-zero note below).
- Timing: 12 official timing cases (fp16/bf16/fp32 x `[1024]`, `[65536]`,
  `[1048576]`, `[4096,4096]`, contiguous).  Before timing, a fresh input is
  validated for candidate, native, FlagGems and the `native_aten` control.
  Each timing case uses **independent mutable tensors** for candidate, native,
  FlagGems and the control, and a 4-way interleaved event-timed loop (5 warmup
  rounds, 11 trials, order reversed on odd trials, `iters` = 400/200/60/20 by
  numel; full-call boundary).  `baseline_ms = min(native_ms, flag_gems_ms)`,
  `speedup = baseline_ms / candidate_ms`; `score` = geometric mean of the 12
  speedups; `native_geo_mean` / `flag_gems_geo_mean` are reported separately.
  `native_aten_ms` is a control only and never enters `baseline_ms`.
- Baselines: native `Tensor.neg_()` is validated on the official 18 cases with
  the official-contract checks; FlagGems 5.4.0 passes the official contract
  (tolerance + NaN/inf masks + alias + mutation + gap).  FlagGems 5.4.0's `-x`
  kernel returns `+0.0` for both `+0.0` and `-0.0` (signed-zero deviation within
  the frozen tolerance, never wins `min(native, flag_gems)`); see
  `baseline-notes.md`.  Candidate checks keep the strict signed-zero gate.
- Both baselines and the candidate are validated on every timed input before
  timing; any failure aborts timing with `status="failed"`, `score=0.0`.

## Measured smoke results (starter, 2026-12-28, device index 3)

- `preflight`: `status=passed, passed=89/89` — official 18/18, supplementary
  63/63 (official-mirror 18, fresh-stream 18, additional 27), contract 8/8,
  baseline 36/36 (native 18/18, flag_gems 18/18).  Candidate sha256
  `2a6c126cbcf9719d0282857d18c6f8bbe205448aa7e068944059802e89bf4edf`.
- `evaluate`: `status=passed, full_passed=true`, `score=0.2536`
  (`raw_score=0.253641`), `native_geo_mean=0.2536`,
  `flag_gems_geo_mean=3.0273`, `timed_cases=12`.  Per-case starter latency is
  dominated by the standard Triton metacall host cost (~39-41 us/call for
  small/medium shapes); large 4096x4096 shapes reach 0.90-0.97x of native.
  Full per-case table in `baseline-notes.md`.
- Evidence scratch: `/home/songpl/orca/projects/kda/experiments/negative-bw1000/builder/`
  (`preflight-smoke/`, `evaluate-smoke/`, logs).  Not inside this task tree.

## Source material

- Delivered contract bundle: `operators/negative_/` (contracts, oracle,
  `versions/independent_strict/retained/kernel.py`, sha256 `a3c2c064...`,
  `evidence/retained/supplementary.json` 63/63) — used as semantics/contract
  reference only; its Ascend/NPU host code is not carried into the DCU
  candidate or the reference.
- FlagGems reference implementation and installed package:
  local checkout `Ascend-Optimization/development/dependencies/third_party/FlagGems`
  commit `28edd388faff9e982e7fbb3a196e54a2eda30e59`; container
  `/flagos/lib/python3.10/site-packages/flag_gems/` version `5.4.0` (installed
  `ops/{negative_,neg,negative}.py` are byte-identical to the local checkout at
  that commit).  Pinned copies under `provenance/` (excluded from the run
  snapshot via `task.json` `snapshot.exclude`):
  - `flag_gems_ops_negative_.py` (sha256 `b05ec46c...`) — public
    `negative_(A)` alias dispatching to `neg_`;
  - `flag_gems_ops_neg.py` (sha256 `4e03497e...`) — `pointwise_dynamic`
    `neg_func` / `neg_`;
  - `flag_gems_ops_negative.py` (sha256 `06b21e2f...`) — out-of-place
    `negative` kernel (not used by the baseline);
  - no Hygon backend override exists for `neg`/`negative_` in the installed
    5.4.0 package.
- Performance baseline details, probe measurements and pinned hashes:
  `baseline-notes.md` (probe raw evidence under
  `/home/songpl/orca/projects/kda/experiments/negative-bw1000/probe/`).

## Task tree files (sha256)

| file | sha256 |
| --- | --- |
| `task.json` | `a4a91a4818592b30333d88ef2307aeafd538f6d09d9ceb886bd9f5f45595c2a3` |
| `remote_eval.py` | `d500f9d39f66ac897748daaeffb91fae8b9bbe642ccdacd7a9fbbbd2a1e25d20` |
| `eval.py` | `51a5342b0adafd7d8e369ffc9e8bb9b6ec2a373688ada60c267c975e4618bcf1` |
| `baseline.py` | `a671cea30af35f36be9317cc234aa3ba63894d69797de122e74564610ca037f9` |
| `reference.py` | `4151402dba83a1d3328a14b91d57058d50642db21c68aefdb6ce7290bebf48a9` |
| `starter.py` | `2a6c126cbcf9719d0282857d18c6f8bbe205448aa7e068944059802e89bf4edf` |
| `definition.json` | `22960304add7c4a937e6c780ae1ee51c277c3b71e583f6d994ca7c167460f294` |
| `correctness.jsonl` | `8429d98ae12dae40443349aac551656d942daedc3269b725594397e51e63a3e8` |
| `timing.jsonl` | `059f29c4ef35de5557b05002367e9f1b1e1b79cc34eafa1168b1a16c0540aa81` |
| `provenance/flag_gems_ops_negative_.py` | `b05ec46cb0d95ec9491863132d6630715557767ccd5367be82153edd424339d9` |
| `provenance/flag_gems_ops_neg.py` | `4e03497e4dbcc8bf479eda69f6338a4f89308b7a4ef27ce4404333fbe478e689` |
| `provenance/flag_gems_ops_negative.py` | `06b21e2fbe7d5f1ed807e899fa6630fb1570b3c2d3008f0a1ffbcddf6bec1505` |

## Notes

- `remote_eval.py` pushes the frozen task snapshot files plus the candidate to
  a fresh directory under `/work/kda-negative/task-runs/work/<tag>` inside the
  container, executes under `/work/kda-negative/gpu.lock` with
  `HIP_VISIBLE_DEVICES` / `DTK_VISIBLE_DEVICES` (default 3, override
  `KDA_NEG_DEVICE`, 0..7) and the shared Triton cache
  `/work/kda-negative/triton-cache`, and pulls back only the JSON evidence.
  Remote stdout/stderr is forwarded for diagnosis; timeout is controlled by
  `task.json` (`preflight` 3600 s, `evaluate` 7200 s).
- Every produced result binds its `source_sha256` to the exact candidate bytes;
  `remote_eval.py` rejects a mismatched `source_sha256`, a missing result or a
  non-finite evaluate score and writes a failure JSON.
- `provenance/` is excluded from the run snapshot (`snapshot.exclude`), so it
  never enters the formal task snapshot or the remote tarball.
- This is a new task directory (`tasks/negative__bw1000`); delivered operator
  evidence, the `conj_physical_bw1000` task and all existing runs were left
  untouched.  No `kda_*` tool was called and no run was created by the builder.
- The starter is deliberately the simple strict-Triton round-0 candidate:
  flat masked kernel for contiguous inputs, rank-generic strided kernel for
  non-contiguous views (int64 offsets, merged dimensions), exact XOR sign-bit
  flip (`uint32 ^ 0x80000000` / `uint16 ^ 0x8000`), block 1024 / 4 warps, no
  host-side launcher caching.  It is not expected to beat native at small
  shapes; optimization headroom is the standard Triton metacall host overhead
  (probe evidence in `baseline-notes.md`).
