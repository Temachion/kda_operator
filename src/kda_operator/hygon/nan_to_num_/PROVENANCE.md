# `nan_to_num_` trusted task provenance (`tasks/nan_to_num__bw1000`)

## Identity

| Field | Value |
| --- | --- |
| Operator | `nan_to_num_` — in-place NaN / +inf / -inf replacement (`A.nan_to_num_(nan, posinf, neginf)`) |
| Task id | `nan_to_num__bw1000` (`tasks/nan_to_num__bw1000`) |
| Target | BAAI Hygon BW1000 DCU (`torch` device name `BW`, `gfx936:sramecc+:xnack-`, 80 CUs, 64 GiB HBM, 8 MiB L2) |
| Container / host | `kda-torchprof-bw1000` on ssh host `baai-bw1000`; device index 3 (`HIP_VISIBLE_DEVICES=3`, `DTK_VISIBLE_DEVICES=3`, `ROCR_VISIBLE_DEVICES` unset) |
| Toolchain | `/flagos/bin/python3` (3.10.20), torch `2.9.0` (`2.9.0+das.opt1.dtk2604`), HIP `6.3.26045`, FlagTree Triton `3.6.0`, FlagGems `5.4.0`, cuDNN `2018000` |
| Delivery | `hgkda-kernel-design-web` distribution `0.9.1`, hash `894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f`, `operators/nan_to_num_/` |
| Delivered selected source | `versions/independent_strict/retained/kernel.py`, sha256 `8db3017f41401d6eaa16584fca0ae77b27022244ceeea14e3afbf0e40c4000c3` (manifest `status=accepted`, `reference_kind=CANN_native_single_api`, `formal_cases=30`) |
| Task backend / gate | `backend=dcu`, `gate=none`, threshold `1.0`, formal cases `12` |
| Baseline series | `dcu_nan_to_num__best_of_native_torch_flag_gems_5.4.0` (Hygon BW1000 only; never compare with CANN/Ascend or NVIDIA records) |
| Oracle kind | `dcu_nan_to_num__pytorch_v1` |
| Retrospective baseline | `experiments/nan-to-num-bw1000/probe/results/*` and `builder/probe-evidence/*`; smoke evidence under `experiments/nan-to-num-bw1000/builder/` |

## Contract copied from the delivery

The three contract files were copied **byte-identically** from
`operators/nan_to_num_/contracts/`:

| file | sha256 |
| --- | --- |
| `definition.json` | `0f70431707838658b5c1a9de4186316b7897e43e1828dc1afbee84d93c2af9c9` |
| `correctness.jsonl` | `c9afbe9c437bde28b629a12861dbe625f534c6453248d94baff9c922323c0aaa` |
| `timing.jsonl` | `524c405b75deedd90d51e792f93a9474bd8e9fab4243cdd4e97ed8e089a6ec3d` |

`definition.json` (`api_version v6.2`) declares the callable
`nan_to_num_(A, nan=None, posinf=None, neginf=None)` with `A` required and the
three parameters optional, output `out`, `effects.mutates=["A"]` and
`effects.returns_alias_of={"out": "A"}`.  `correctness.jsonl` has 18 cases
(3 dtypes x shapes `[1]`, `[1025]`, `[7, 9]` x `strided` false/true, all
`special: true`); `timing.jsonl` has 12 cases (3 dtypes x shapes `[1024]`,
`[65536]`, `[1048576]`, `[4096, 4096]`, no special values).  Per-dtype frozen
tolerances: fp16/bf16 `atol=rtol=0.015`, fp32 `atol=rtol=0.0001`,
`required_matched_ratio=1.0`, `equal_nan=true`.

**Frozen-oracle subtlety:** the delivered `gen_inputs` applies the special-value
overwrite only when `x.numel() >= 7`.  Consequently the six official
`shape == [1]` cases (cases 0, 1, 6, 7, 12, 13) contain finite randn values and
no NaN/±inf, so the reference leaves them unchanged; the other 12 official cases
contain `[0., -0., nan, inf, -inf, -1., 1.]` in their first 7 logical elements
and require in-place mutation.  The evaluator handles this conditionally (see
below), and it matches the delivery reference/checker semantics.

## Delivery material referenced

| delivery file | sha256 |
| --- | --- |
| `contracts/oracle.py` (copied to `provenance/delivery_contracts_oracle.py`) | `ffdc1f14e5cd6781c3f42e44e65f074451b201a21cf5426a102d6df9b8b54ef3` |
| `contracts/relocation.json` (native-library path relocation only) | `f6480c526a513164b6421645fe9a4019892f50f2e5564925d7c01153219703a3` |
| `checks/check_semantics_pytorch.py` (independent supplementary checker) | `e80eb5ee9c5d9bfe7f2f9c88f9b116d5eb958f47034c68f224d418e025068e91` |
| `evidence/retained/supplementary.json` (54/54 passed at retained source `8db3017f...`) | `d410a2504b3f6ddc49f9250ec4220539f40cb1897d931631d4b6785618143cda` |
| `versions/independent_strict/retained/kernel.py` | `8db3017f41401d6eaa16584fca0ae77b27022244ceeea14e3afbf0e40c4000c3` |
| `manifest.json` | `d61c223b2c3ce65b366c7306d89093df3445fccd7b1a995b6c7f6d6b45b53804` |

The delivered checker's supplementary ledger for `nan_to_num_` is **54 cases =
18 official-mirror + 18 fresh-stream + 18 nan-parameter rows** (`if
a.operator=='nan_to_num_':` branch): 3 dtypes x 2 strided x 3 parameter sets
(`defaults`, `finite`, `nonfinite`) with storage reused across the parameter
sequence.  The task evaluator reproduces that 54-row ledger (see below).  The
delivery `references/pytorch/oracle.py` (sha256 `2b255039...`) is the original
PyTorch-contract oracle; `contracts/oracle.py` is the relocated copy with the
CANN native path, and `reference.py` mirrors the PyTorch input/run semantics
of the frozen contract.

## Independent correctness oracle (`reference.py`)

`reference.py` is the **correctness oracle only**, never the performance
denominator:

- `gen_inputs(ctx, device)` mirrors delivered `contracts/oracle.py` for
  `nan_to_num_`: `torch.randn(shape, generator=Generator().manual_seed(seed)).to(device, dtype)`;
  if `special` and `numel >= 7` overwrite the first 7 logical elements with
  `[0., -0., nan, inf, -inf, -1., 1.]`; if `strided` rebuild the logical view as
  `base[..., 0]` of a fresh `(*shape, 2)` backing storage; return
  `dict(A=x, nan=0., posinf=None, neginf=None)` — the same keys/values as the
  delivered oracle, so `run(**inputs)` works for reference, baselines and the
  candidate.
- `run(A, nan=None, posinf=None, neginf=None)` = `A.nan_to_num_(nan, posinf, neginf)`;
  `OPERATOR="nan_to_num_"`.  Returns the mutated input alias.
- Defaults and semantics: `nan=None -> 0.0`, `posinf=None -> finfo(dtype).max`,
  `neginf=None -> finfo(dtype).min`; explicit targets are applied literally
  (including `neginf=-0.0` keeping the negative-zero sign); all other values
  (finite values and `±0`) pass through bit-exactly.

## Evaluator (`eval.py`, `remote_eval.py`)

`eval.py` implements two modes: `preflight` (correctness + contract checks +
baseline sanity; writes `preflight.json`) and `evaluate` (same checks, then the
12-case timing and score; writes `result.json`).  Candidate loading accepts a
callable named `run`, `nan_to_num_` or `nan_to_num`.

### Call boundaries

- **Official / supplementary / contract checks** call the reference, baselines
  and candidate through the frozen-oracle keyword boundary
  `fn(A=..., nan=0., posinf=None, neginf=None)` (candidate keyword call; the
  delivered oracle calls `A.nan_to_num_(nan, posinf, neginf)`).  Baselines also
  accept these keyword arguments.
- **Timing** calls candidate, native, FlagGems and the `native_aten` control
  through one uniform default full call `fn(t)` (`eval.py:TIMING_EXPLICIT_ORACLE_BOUNDARY = False`),
  which pins native's canonical no-argument `A.nan_to_num_()` as the fastest
  fair full-call entry (probe `call_form_probe.json`: default is 0.088–2.32 us
  faster than `(0., None, None)` on all 12 cases; same ATen kernel for every
  form).  Flipping that single constant switches all four implementations
  together to the explicit oracle call `fn(t, 0.0, None, None)`.  `evaluate`
  records `"timing_boundary": "defaults"`.  Correctness checks always use the
  explicit keyword boundary.  See `baseline-notes.md` for the measured
  call-form table and rationale.

### Candidate strictness and checks

Every candidate check verifies:

1. **Alias/identity**: `out is A` or `torch._C._is_alias_of(out, A)`, same
   `data_ptr()`, same shape/dtype/device.
2. **Metadata unchanged**: shape, dtype, device, stride, storage_offset,
   data_ptr, storage_ptr, numel.
3. **Storage-gap protection**: for small non-contiguous views, every non-logical
   storage slot is filled with sentinel `37` and must be bit-identical after
   the call (`storage_guards` mirrors the delivered checker).
4. **Values**: `torch.testing.assert_close` at the per-case frozen tolerance
   plus NaN-mask and inf-mask equality against the reference.
5. **Strict candidate bits**: every non-NaN output element bit-exact vs the
   target reference; every originally finite element (including `-0.0`)
   bit-exact vs the original input; output-zero sign bits vs the reference.
6. **Conditional in-place mutation**: when (and only when) the reference output
   differs bitwise from the original input, candidate output must also differ
   (a no-op is rejected).  The six finite shape-[1] official cases are accepted
   as `output == input`; the 12 cases with NaN/±inf must mutate.

Baseline sanity rows use `strict=False`: frozen official tolerance + NaN/inf
masks + alias + metadata + gap guards + conditional mutation (no bit-exact
requirement), mirroring the official-contract gate.  Candidate checks are never
weakened.

### Official correctness (18 cases)

Per case two fresh independent inputs (reference and candidate) from
`reference.gen_inputs`; reference and candidate run; alias/metadata/gaps/values
checked as above; row records `case_id`, `suite`, `label`, `tolerance`,
`storage_guards`, `returned_identity`, `reference_changed`, `input_changed`.
Parseable fresh inputs mean a candidate cannot reuse a stale tensor from the
previous case.

### Supplementary ledger (54 = 18 + 18 + 18)

- **18 official-mirror rows** (`check="official_mirror"`): copies of the
  official results.
- **18 fresh-stream rows** (`check="fresh_input_and_stream"`): **9
  representatives x 2 streams** (default stream + a newly created non-default
  stream).  For each dtype and each of `strided` false/true the largest special
  official case with `numel >= 7` is chosen — the shape-`[1025]` cases
  (`nan_to_num_-correctness-2, -3, -8, -9, -14, -15`), which contain NaN/±inf
  and for the strided layout carry one storage gap per element — so fresh seeds
  actually exercise replacement (the shape-`[1]` cases would be finite no-ops;
  fixed after lead review).  The three large 4096x4096 timing cases
  (`timing-11, -7, -3`) are added as before.  Fresh seeds are
  `seed + 100003 + index`.  Input construction, reference run, candidate run,
  and snapshots are all queued inside `torch.cuda.stream(stream)`; only that
  stream is synchronized (a wrong-stream launch is not hidden by a global
  sync).  Checks: alias, metadata, gaps, strict values, conditional mutation.
  Measured in the smoke: 12/18 rows have `reference_changed=True` and mutation
  is asserted (6 special reps x 2 streams); 6 strided special rows carry
  `storage_guards=1`; the 6 large rows are finite (`reference_changed=False`).
- **18 nan-parameter rows** (`check="nan_to_num_parameters"`): exactly mirror
  the delivered checker — 3 dtypes x 2 layouts (contiguous, strided) x 3
  parameter sets (`defaults`: `nan=0., posinf=None, neginf=None`; `finite`:
  `nan=2.5, posinf=3., neginf=-4.`; `nonfinite`: `nan=inf, posinf=0.,
  neginf=-0.`).  Input is `torch.tensor([0., -0., nan, inf, -inf, -2., 3.],
  dtype=dtype).repeat(2, 1)`; for strided, `base = torch.full((2,7,2), 37.,
  dtype, device); tensor = base[..., 0]`; for contiguous,
  `torch.empty_like(cpu, device)`.  For each parameter set the logical elements
  are refilled from `cpu` and the same storage is reused across the sequence
  (catching host caching of wrong parameters/pointers).  Checks: alias,
  metadata, exact match (`atol=0, rtol=0, equal_nan=True`), bit-exact output vs
  reference, finite/±0 pass-through, output-zero sign bits, gaps untouched.

### Contract checks (8)

1. `inplace_alias_and_metadata` — 3 dtypes x 3 layouts (contiguous, transpose,
   `base[..., 0]` strided) with special values; alias, metadata, gaps, strict
   values, input changed.
2. `repeated_calls_and_parameter_sequence_no_cache` — defaults twice are
   idempotent on an already-sanitized tensor; interleaved distinct tensors of
   the same shape; parameter sequence on one storage (contiguous + strided) with
   the three parameter sets; repeated calls on a strided view keep gaps.
3. `strided_gap_protection` — 3 dtypes x 5 layouts (`base[..., 0]`,
   `base[1::2]`, 2-D gappy slice, dense transpose, unaligned offset+stride-2)
   with sentinel gaps and strict values (15 subcases).
4. `special_values_and_parameters` — 3 dtypes x 2 layouts x 3 parameter sets
   over `[0., -0., nan, inf, -inf, -1., 1., finfo.max, finfo.min, finfo.tiny,
   -finfo.tiny, ±2, ±0.5, ±3, ±7, ±1e-4]` (21 values): finite/±0 bit-exact
   pass-through, NaN/+inf/-inf replaced with the requested targets, output-zero
   sign bits, and explicit `nan=inf`, `posinf=0.`, `neginf=-0.` sign checks
   (negative zero preserved for `neginf=-0.0`).
5. `empty_and_scalar` — 3 dtypes x empty shapes `(0,)`, `(0,5)`, `(2,0,3)`;
   contiguous 0-d scalars (`nan`, `inf`, `-inf`, `-0.0`, `2.5`); 0-d views
   inside a larger storage with prefix/suffix sentinel checks.
6. `storage_offset_and_alignment` — 3 dtypes x offsets `[0, 1, 3, 7, 8]` on
   1024 elements with prefix/suffix gap checks, 2-D storage_offset + slice,
   unaligned offset + stride-2 (1024 elements).
7. `non_default_stream` — 3 dtypes: defaults on contiguous special values,
   finite explicit params on a strided view with gaps, non-finite explicit
   params on a contiguous tensor; all queued/snapshotted on a new stream and
   synchronized only on that stream.
8. `baseline_sanity` — native and FlagGems pass all 18 official cases at the
   official-contract gate (alias, metadata, gaps, tolerance + masks, conditional
   mutation) and report pass counts (`native 18/18`, `flag_gems 18/18`).

### Timing (12 cases)

Before timing, candidate, native, FlagGems and the `native_aten` control are
validated on fresh inputs for every timing case: alias, metadata, values vs
reference (candidate strict bit-exact finite pass-through; baselines at the
case tolerance); the timing inputs are finite, so the reference output equals
the input and **mutation is not required** there.  Timing uses independent
mutable tensors per implementation and a 4-way interleaved event-timed loop:
5 warmup rounds over the pool, 11 trials, odd trials in reverse order,
`iters` = 400 for `numel <= 1024`, 200 for `<= 65536`, 60 for `<= 1048576`,
20 otherwise; each sample is CUDA events around `for _ in range(iters): fn()` /
`iters`; per-implementation latency is the median of the 11 samples.
`baseline_ms = min(native_ms, flag_gems_ms)`,
`speedup = baseline_ms / candidate_ms`, `score = geomean` over the 12 cases.
Per-case rows include `baseline_ms`, `candidate_ms`, `speedup`, `native_ms`,
`native_speedup`, `flag_gems_ms`, `flag_gems_speedup`, `baseline_source`,
`samples`, and `native_aten_ms` / `native_aten_speedup` (control only).  The
result also reports `native_geo_mean` and `flag_gems_geo_mean`.

### Output JSON and failure behaviour

`preflight.json` contains `mode`, `status`, `passed`, `total` (=80),
`reference_kind`, `official`, `supplementary` (passed/total + breakdown:
`official_mirror`, `fresh_stream`, `nan_parameters`, `additional`),
`contract_checks`, `baseline` (kind/labels/passed/total + native/flag_gems
counts), `checks` (official, supplementary, contract, baseline_native,
baseline_flag_gems), `failed_cases`, `source_sha256`, `device`, `device_index`,
`device_count`, `torch`, `hip`, `triton`, `flag_gems`, `visible_env`.

`result.json` contains `mode`, `status`, `full_passed`, `score` (rounded 4,
finite), `raw_score` (rounded 6), `cases`, `supplementary_cases`,
`contract_rows`, `checks` (official, supplementary, contract, baseline_native,
baseline_flag_gems, task_evaluate), `timed_cases`, `timing`, `timing_boundary`,
`reference_kind`, `baseline`, `native_geo_mean`, `flag_gems_geo_mean`,
`source_sha256`, `failed_cases`, the summary fields and device info.  All JSON
is written with `allow_nan=False`.  Correctness/contract failures fail fast
with exit code 1 and a failure JSON (`status="failed"`, `full_passed=false`,
`score=0.0`, `error`, `reason`, `failed_cases`); candidate-load failures and
timing-validation failures do the same.

### Remote transport (`remote_eval.py`)

Constants: `SSH_HOST="baai-bw1000"`, `CONTAINER="kda-torchprof-bw1000"`,
`REMOTE_ROOT="/work/kda-nan-to-num/task-runs"`,
`GPU_LOCK="/work/kda-nan-to-num/gpu.lock"`,
`TRITON_CACHE="/work/kda-nan-to-num/triton-cache"`,
`DEVICE_PYTHON="/flagos/bin/python3"`, `DEFAULT_DEVICE="3"`,
`KDA_NTN_DEVICE` override (0..7); `TASK_FILES=("eval.py", "baseline.py",
"reference.py", "correctness.jsonl", "timing.jsonl")`; `OFFICIAL=18`,
`SUPPLEMENTARY=54`, `CONTRACT=8`.  The wrapper tars the task files +
`candidate.py` and pushes them via `docker exec -i ... bash -lc` into a fresh
`{REMOTE_ROOT}/work/{timestamp}-{sha12}-{mode}-{pid}` directory, runs
`flock {GPU_LOCK} /flagos/bin/python3 eval.py <mode> --source candidate.py
--output out` with `PYTHONDONTWRITEBYTECODE=1`,
`DTK_VISIBLE_DEVICES=3`, `HIP_VISIBLE_DEVICES=3`, `ROCR_VISIBLE_DEVICES` unset,
`TRITON_CACHE_DIR={TRITON_CACHE}`, `OMP_NUM_THREADS=1`, pulls the produced JSON,
verifies `source_sha256` equals the local candidate sha256, verifies the
evaluate score is finite, and writes the pulled JSON locally.  On any failure it
writes a failure JSON (`preflight.json` / `result.json`) with the expected
summary fields and returns non-zero.  Every remote GPU run (including probe and
builder scratch work) serializes on `/work/kda-nan-to-num/gpu.lock`.

## Remote transport / device / lock notes

- Device selection uses `HIP_VISIBLE_DEVICES` / `DTK_VISIBLE_DEVICES` = `3`
  (physical HCU 3, the device assigned to this task); `ROCR_VISIBLE_DEVICES` is
  explicitly unset because it breaks torch initialisation on this stack.
- `remote_eval.py` leaves all scratch work under
  `/work/kda-nan-to-num/task-runs/work/...` inside the container; the host
  `/data/zhanghanle25z-kda` scratch directory is bind-mounted to `/work`.
- Shared GPU lock: `/work/kda-nan-to-num/gpu.lock` (probe, builder scratch, and
  every formal run serialize through `flock`); shared Triton cache:
  `/work/kda-nan-to-num/triton-cache`.
- Probe evidence was collected on the same device under the same lock; its
  baseline matrix and A/A noise are recorded in `baseline-notes.md`.

## Measured smoke results

All smoke artifacts are under
`/home/songpl/orca/projects/kda/experiments/nan-to-num-bw1000/builder/`.

| run | result | evidence |
| --- | --- | --- |
| preflight on `starter.py` | exit 0, `status=passed`, **80/80** (official 18/18, supplementary 54/54 = mirror 18 + fresh-stream 18 + nan-parameter 18, contract 8/8), baseline **36/36** (native 18/18, flag_gems 18/18) | `preflight-smoke/preflight.json` (sha256 `ab3825f3821e7578e37e26b10786db6f8ad212f166dbf8ed5276ac3a85e585ee`), `preflight-smoke.log` |
| evaluate on `starter.py` | exit 0, `status=passed`, `full_passed=true`, `score=0.2347`, `raw_score=0.234672`, `native_geo_mean=0.2347`, `flag_gems_geo_mean=2.992`, `timed_cases=12`; 80/80 candidate checks, 36/36 baseline | `evaluate-smoke/result.json` (sha256 `bb7bcf21ae2b2eedd9e5ff73ad397f398d2b566c31c3cd21da2c6f10af223b35`), `evaluate-smoke.log` |
| preflight on broken no-op candidate | exit 1, `status=failed`, 19/80 (official 6/18, supplementary 12/54, contract 1/8, baseline 36/36), 61 failures, first `AssertionError: Tensor-likes are not close!` on `nan_to_num_-correctness-2` | `broken-preflight/preflight.json` (sha256 `54f90d429f3248c57dcbbf055a35eff3f161a94f7eb1fb2681462757bb14e379`), `broken-preflight.log`; candidate `broken_candidate.py` (sha256 `157d6560e16066df472be66727cecf6e530901d10d1d1f4bfceda5d13a52813c`) |

Starter source sha256: `226ea7f7cedb237c177565807a0f30dc4ab74a204b2f4806be73cfe684645f5d`.
Starter edge test `builder/test_starter.py` (log `builder/test_starter.log`): 104/104 checks passed (official
18, explicit/default params contiguous+strided, transpose, permuted3d, empties,
0-d scalars/views, offsets, unaligned stride-2, rank-10 non-contiguous,
non-default stream, int no-op, baseline explicit params).  The per-case timing
table and interpretation are in `baseline-notes.md`; starter is host-dispatch
bound at ~42–44 us/call on small/medium shapes (native ~6–7 us) and reaches
0.92–0.97x of native at 4096x4096, leaving clear headroom above the round-0
score.

## Source material

- Frozen delivery: `/home/songpl/.local/share/hgkda-kernel-design-web/distributions/0.9.1/894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f/operators/nan_to_num_/`
  (`contracts/`, `checks/check_semantics_pytorch.py`,
  `versions/independent_strict/retained/kernel.py`,
  `evidence/retained/supplementary.json`, `manifest.json`).
- Blueprint task: `/home/songpl/orca/projects/kda/tasks/negative__bw1000/`
  (completed verified trusted task on the same device; structure and checker
  patterns adapted for `nan_to_num_`).
- Container FlagGems 5.4.0:
  `/flagos/lib/python3.10/site-packages/flag_gems/ops/{nan_to_num_,nan_to_num}.py`
  (copied to `provenance/`).
- Probe evidence: `/work/kda-nan-to-num/probe/{results,raw}/` on the device
  (copied to `experiments/nan-to-num-bw1000/builder/probe-evidence/`):
  `baseline.json`, `baseline_matrix.csv`, `baseline_correctness.json`,
  `call_form_probe.json`, `env_check.json`, `kern_probe.json`, and raw logs.

## Task tree files (sha256)

| file | sha256 |
| --- | --- |
| `task.json` | `cd70fd6ccfc87f8000fb392170611bc18aa0d332fd6e620622123c2b5077e873` |
| `remote_eval.py` | `59521ee7f2e8121409836705c440debe513e843f1f2c4dd705dca1482d4570f1` |
| `eval.py` | `658badb36f5367fe2b9abd8ec8beb06b0cd40c85e2aed67c6c7c83baa7354ce5` |
| `baseline.py` | `87f91794d2e20370bb077291e57bd47106fd91ebf5c423e2acefb0c2e9fa5380` |
| `reference.py` | `822ebd2a3080177f9808b8199197367d81a283caa2954659c68657d710a8eb84` |
| `starter.py` | `226ea7f7cedb237c177565807a0f30dc4ab74a204b2f4806be73cfe684645f5d` |
| `definition.json` | `0f70431707838658b5c1a9de4186316b7897e43e1828dc1afbee84d93c2af9c9` |
| `correctness.jsonl` | `c9afbe9c437bde28b629a12861dbe625f534c6453248d94baff9c922323c0aaa` |
| `timing.jsonl` | `524c405b75deedd90d51e792f93a9474bd8e9fab4243cdd4e97ed8e089a6ec3d` |
| `provenance/delivery_contracts_oracle.py` | `ffdc1f14e5cd6781c3f42e44e65f074451b201a21cf5426a102d6df9b8b54ef3` |
| `provenance/flag_gems_ops_nan_to_num_.py` | `7f1caadc9745c8404d01f6b7c445f66689f69304a7dbe9c5995e1072ce32bad8` |
| `provenance/flag_gems_ops_nan_to_num.py` | `98aa6e1d1296e15343e349e03948d4427849b5a5777ec9d7de464416c16eb27e` |

`PROVENANCE.md` and `baseline-notes.md` are documentation and are not listed in
the code/provenance table above; `provenance/` is excluded from the run snapshot
by `task.json:snapshot.exclude`.

## Notes

- **Fresh-stream companion (2026-12-29, lead review):** the first draft of
  `run_fresh_stream` selected the first official case per `(dtype, strided)`,
  which are the shape-`[1]` finite cases; it was changed to select the largest
  special official case with `numel >= 7` (shape `[1025]`) per `(dtype,
  strided)` plus the 3 large timing cases, so 12 of the 18 fresh-stream rows
  assert mutation and 6 carry storage-gap guards while keeping
  `SUPPLEMENTARY=54` and the delivery 18+18+18 composition.  Preflight and
  evaluate were re-run after the change (results above).
- **Conditional mutation:** the "input actually changed" requirement applies
  only when the reference output differs bitwise from the original input.  This
  is required because the frozen oracle's `special` overwrite is skipped for
  the six shape-`[1]` official cases; baseline sanity uses the same rule.
- **Timing boundary:** `TIMING_EXPLICIT_ORACLE_BOUNDARY = False` (default
  no-arg full calls for candidate and all baselines) is pinned per lead
  decision from the probe call-form evidence; `eval.py` is the single switch,
  and `native_run` supports both forms.  The correctness keyword boundary
  (`fn(A=..., nan=0., ...)`) is unaffected.
- **No FlagGems deviation** was found for `nan_to_num_` 5.4.0 (bit-exact on
  official, explicit-parameter, edge-layout and stream probes, including
  `neginf=-0.0`); baseline sanity is nevertheless evaluated at the frozen
  official tolerance, and candidate strictness is never weakened.
- `__pycache__` directories are removed from the task tree; `remote_eval.py`
  runs with `PYTHONDONTWRITEBYTECODE=1` and `eval.py` sets
  `sys.dont_write_bytecode = True`.
- Scores are `dcu_nan_to_num__best_of_native_torch_flag_gems_5.4.0`-series only;
  the delivery's CANN score (`0.8632075997255874`) is a different
  `reference_kind` and is never compared.
