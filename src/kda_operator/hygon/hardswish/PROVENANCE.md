# Provenance — `hardswish` Hygon BW1000 trusted task

- Frozen delivery: `operators/hardswish` from HG-KDA distribution `0.9.1`, digest
  `894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f`.
  The delivered contract lives under `contracts/` (`definition.json`,
  `correctness.jsonl`, `timing.jsonl`, `oracle.py`); these are copied
  byte-identically to the task root (`definition.json`, `correctness.jsonl`,
  `timing.jsonl`) and archived under `provenance/contracts_*`.  `reference.py` is
  the delivery `references/pytorch/oracle.py` (byte-identical; the correctness
  oracle only; kind `dcu_hardswish__pytorch_v1`) and already exposes
  `run(x) -> F.hardswish(x)`.
- Delivered Ascend selected source (`versions/independent_strict/retained/kernel.py`,
  sha `581ad44a…`) and the delivered checker (`checks/check_semantics_pytorch.py`,
  sha `e80eb5ee…`, including its hardswish edge vector / signed-zero checks at
  lines 151–180) are archived under `provenance/` for lineage only; they are
  Ascend-targeted material and are **not** BW1000 baselines or evaluators.
  `provenance/contract_oracle.py` is the delivered CANN-native contract wrapper
  (`contracts/oracle.py`), also lineage only.
- FlagGems pinned reference: the **installed FlagGems 5.4.0** inside the remote
  container `kda-torchprof-bw1000` on ssh host `baai-bw1000`
  (`/flagos/lib/python3.10/site-packages/flag_gems/ops/hardswish.py`,
  `hardswish_.py`, `hardswish_backward.py`), copied byte-identically into
  `provenance/` (hashes below; verified against remote `sha256sum`).
  `baseline.py` imports `flag_gems.ops.hardswish.hardswish` directly;
  `flag_gems.enable` is never called.
- Device/stack: Hygon BW1000 DCU (`BW`, gfx936 `sramecc+:xnack-`, 80 CUs,
  64 GiB HBM, 8 visible HCUs), container `kda-torchprof-bw1000` on ssh host
  `baai-bw1000`, interpreter `/flagos/bin/python3`; `torch.__version__ == 2.9.0`
  (pip metadata `torch 2.9.0+das.opt1.dtk2604`), HIP `6.3.26045`, FlagTree
  Triton `3.6.0`, FlagGems `5.4.0`, `torch.backends.cudnn.version() == 2018000`
  (a MIOpen/hipDNN shim on this DTK stack — not a real cuDNN 9.24 — with no
  hardswish API; see `baseline-notes.md`).
- Mode: generic trusted task (`hgkda.task/v1`), `backend: "dcu"`,
  `gate: "strict_triton"`, remote execution via `remote_eval.py` (pushes the
  frozen task files + candidate to `/work/kda-hardswish/task-runs/work/<tag>`
  inside the container, runs under `flock /work/kda-hardswish/gpu.lock`, pulls
  back JSON evidence).  Device selection: `HIP_VISIBLE_DEVICES=3
  DTK_VISIBLE_DEVICES=3`, `ROCR_VISIBLE_DEVICES` unset,
  `TRITON_CACHE_DIR=/work/kda-hardswish/triton-cache`, `OMP_NUM_THREADS=1`;
  override `KDA_HARDSWISH_DEVICE` (default `3`).  The prober's initial idle
  check (device message, 17:0x local / 09:0x container) found all 8 HCUs idle
  and selected physical device 3; the builder's own `hy-smi` check immediately
  before the final runs also showed all 8 HCUs idle (0% HCU, 0–1% VRAM).  The
  shared host can be busy — always re-check `hy-smi` and keep runs under the
  lock.
- Correctness oracle: `reference.py` — the delivered oracle's `gen_inputs`
  (CPU generator seed -> `torch.randn` -> `.to(device, dtype)` -> special first
  7 when `numel >= 7` -> optional `base[..., 0]` strided view) plus
  `torch.nn.functional.hardswish(x)` on the target.  Used for
  values/shape/dtype/alias/gap/stream/offset checks; it is NOT the performance
  denominator.  hardswish is not bit-exact: values are checked with the frozen
  per-dtype tolerance + `equal_nan`, an exact NaN mask and an exact
  infinity mask/sign; signed-zero sign bits and NaN payload/sign bits are
  recorded observations only (target: `-inf -> NaN` all dtypes; fp16 returns
  `+0.0` for `-0.0`/`x <= -3`, bf16/fp32 preserve `-0.0`; NaN bits differ for
  bf16 across implementations).
- Performance baseline: `baseline.py` — per-case faster of (a) pinned native
  ATen HIP/CUDA hardswish `torch._C._nn.hardswish(x)` (the fastest fair
  full-call native binding per probe `timing.json`; builtin C binding that
  `F.hardswish` wraps; same `vectorized_elementwise_kernel<8, hardswish_kernel...>`
  as all native entries) and (b) installed FlagGems 5.4.0
  `flag_gems.ops.hardswish.hardswish(x)`.  Series key
  `dcu_hardswish__best_of_native_torch_flag_gems_5.4.0`.  Scores are
  comparable only within this `reference_kind` on this device series; never
  compare with CANN (Ascend), NVIDIA `native_pytorch`, or other reference
  kinds.  Controls (timed, not pooled): `F.hardswish(x)` (the delivered oracle
  entry), `torch.ops.aten.hardswish(x)`, `torch.ops.aten.hardswish.default(x)`,
  `torch.ops.aten.hardswish.out(x, out=torch.empty_like(x))`.  `torch.compile`
  is probe-only evidence and deliberately not in evaluator `CONTROLS`: it is a
  JIT compiler wrapper (not a pinned vendor full call; default-mode medians
  16.16–17.37 µs small/medium vs native 9.7–10.7 µs, bit-equal to eager, only
  breaking even on the largest kernel-bound case) and per-shape compile/guard
  behaviour must not be able to fail a candidate evaluation; `baseline.py`
  keeps a lazy `torch_compile_run` helper that is never called by the
  evaluator.  cuDNN /
  hipDNN exposes no hardswish activation or binding (recorded in
  `baseline.py::CUDNN_UNAVAILABLE`, `cudnn_unavailable: true`).
- FlagGems 5.4.0 hardswish supports all 18 official cases (it materialises
  non-contiguous inputs via `x.contiguous()` and returns a dense contiguous
  output; probe `semantics.json`: `fg_ops_hardswish` 18/18 official, 6/6 edge
  checks, no layout errors), so `FLAG_GEMS_UNSUPPORTED_CASES = ()` and baseline
  sanity is native 18/18 + FlagGems 18/18 = 36/36.  All 12 timing cases are
  contiguous, where `x.contiguous()` is a no-op.

## Contract files (byte-identical to the frozen delivery)

| file | sha256 |
| --- | --- |
| `definition.json` (`contracts/definition.json`) | `83fe53c294db62b8f6cce55b76843b20c9ca0918d5f7a1e90ae7a78515ad7134` |
| `correctness.jsonl` (`contracts/correctness.jsonl`) | `0cf7078936179b0eed6339fd2cbc354364b971c82f2c7639b9cbba8c72bda94c` |
| `timing.jsonl` (`contracts/timing.jsonl`) | `24b10b382caa557d32f1a0bef2ad0b25369ba1f0fe1795b876a0a5ab32a5aea4` |
| `reference.py` (`references/pytorch/oracle.py`) | `4f08e36c34f0325034c9b00bea8fe22f864de595b780955c7b2b9dcab02ee6d8` |

## Task artifacts

| file | sha256 |
| --- | --- |
| `starter.py` | `5d980a7ce0e2e2ab473f24486db0e92b1aeddafaa0c4d79c50e013c4c7e4b238` |
| `baseline.py` | `46fbb2a553f16b7add785474710debaeb6dfea6f0d692bbc11b132826c093392` |
| `eval.py` | `c2aa93b5ccf4eab688e3ebdbf4cac80ef5d78909e004c11a290853188f2d6e6e` |
| `remote_eval.py` | `1e36da4802e342b1c6f56e134385ee330e445b24340b33e5e621af7801afbf58` |
| `task.json` | `dd1b4fc00ef9fd462fd41f6c3b12013ca007d8bc5e8fef288fa635a58f211e13` |
| `baseline-notes.md` | `3ce0fd68e9a556098c20de10923ee8159a65ac0972ee0765d548bae284f2b507` |
| `validation/gate-starter.json` | `3c9141466b298626fc1d488608019b90586c7e25cf351c03269890c55794e21c` |
| `validation/preflight-starter.json` | `d5abe93cbb11f2ca73a1f64b76fa12418c974825d883a865bd1cc698a5c92af8` |
| `validation/evaluate-starter-result.json` | `ea78bc2c38bc347067c5c3958ac8cba799c950461f6a6a585d8641ea6d4ad508` |

## Delivered / provenance material (read-only)

| file | sha256 |
| --- | --- |
| `provenance/delivered_cann_strict_kernel.py` | `581ad44a1694f4311efaa907e84874a5b33e9df5e8a751cd2859513a72ac1101` |
| `provenance/delivered_check_semantics_pytorch.py` | `e80eb5ee9c5d9bfe7f2f9c88f9b116d5eb958f47034c68f224d418e025068e91` |
| `provenance/contract_oracle.py` | `93fd9d962677fc514f1fd79478f9ed5a8c34d7ef548cf9d4810b67363925979f` |
| `provenance/contracts_definition.json` | `83fe53c294db62b8f6cce55b76843b20c9ca0918d5f7a1e90ae7a78515ad7134` |
| `provenance/contracts_correctness.jsonl` | `0cf7078936179b0eed6339fd2cbc354364b971c82f2c7639b9cbba8c72bda94c` |
| `provenance/contracts_timing.jsonl` | `24b10b382caa557d32f1a0bef2ad0b25369ba1f0fe1795b876a0a5ab32a5aea4` |
| `provenance/pytorch_oracle.py` | `4f08e36c34f0325034c9b00bea8fe22f864de595b780955c7b2b9dcab02ee6d8` |
| `provenance/flag_gems_5.4.0_ops_hardswish.py` | `180657de6cf100f6a1b6ada4570ef2c584512c0afbaf350d1fd6a608d390d636` |
| `provenance/flag_gems_5.4.0_ops_hardswish_.py` | `d60c59a48644d3383d7e0b33c394b51226bb3802c62609f2df750137ceb3ca44` |
| `provenance/flag_gems_5.4.0_ops_hardswish_backward.py` | `ab980a1c7e6ec0444557e808dbb721a6fd3de8be2076dbf4248b93bf215b6740` |

## Semantics implemented / checked

`run(x) -> out` is out-of-place hardswish (`x * clamp(x + 3, 0, 6) / 6`,
fp32 opmath with `one_sixth = 1/6`, cast to `x.dtype`).  `out` is a NEW dense
**contiguous** tensor with `x.shape` / dtype / device; `x` is not mutated
(logical elements and storage gaps stay bit-identical); `out` aliases neither
`x` nor its storage.  Contiguous and arbitrary strided inputs (`base[..., 0]`,
gappy slices, transposes, permuted tensors, storage offsets and unaligned
offsets), empty tensors, 0-d scalars and 0-d views inside larger storage,
current and non-default streams are supported.  No special-value expectation is
hard-coded: the target `F.hardswish` output is the sole expectation, compared
with the frozen dtype tolerance + `equal_nan=True`, an exact NaN mask and an
exact infinity mask/sign.  Target observations (from probe `semantics.json` /
`fg_surface.json` and the evaluator's boundary vector):

- `-inf -> NaN` in all dtypes (fp16 `0xfe00`, bf16 `0x7fc0`, fp32 `0xffc00000`);
  `+inf -> +inf`; `+65504` unchanged; `-65504 -> 0`.
- fp16 target returns `+0.0` (`0x0000`) for `-0.0` and finite `x <= -3`; bf16 and
  fp32 preserve `-0.0` (`0x8000` / `0x80000000`) for `-0.0` / `x <= -3`.  CPU
  PyTorch keeps fp16 `-0.0`; the oracle is the target DCU operator.  Signed-zero
  sign bits are recorded observations only and never gate pass/fail.
- NaN payload bits: native bf16 `0x7fc0`; FlagGems bf16 `0x7fff`; starter bf16
  `0x7fff`; fp16/fp32 NaN bits match native for both.  Payload/sign bits are
  outside the contract; NaN positions are compared.
- Boundary `±3` and dtype `nextafter` neighbours are checked; fp32
  `nextafter(3,+inf)` values differ by ≤1 ulp across entries (within tolerance).

Evaluator ledger: 18 official correctness cases, 63 supplementary rows
(18 official-mirror + 18 fresh-stream + 27 additional = 3 dtypes × (empty,
scalar, offset, transpose, slice2d, permuted3d, tail, alignment-sequence
offsets 0/1/3/7/8, special-value boundary vector flat+strided)), 8 contract
checks (`outplace_new_contiguous_and_input_unchanged`, `repeated_calls_no_cache`,
`strided_gap_protection`, `special_values_and_signed_zero`, `empty_and_scalar`,
`storage_offset_and_alignment`, `non_default_stream`, `baseline_sanity`).
Baseline sanity: native 18/18, FlagGems 18/18 → 36/36.  12 timing cases = 3
dtypes × shapes `[1024]`, `[65536]`, `[1048576]`, `[4096,4096]`, all
contiguous; interleaved full-call timing of candidate, pinned native, FlagGems
and the four native controls (warmup 5 / 11 trials / odd reversed / iters
400/200/60/20 / event median), independent inputs per entry, no reset needed
(out-of-place), `baseline_ms = min(native_ms, flag_gems_ms)`, geometric-mean
score over the 12 cases.  Optional controls are validated tolerantly (a control
failure is recorded in `control_errors` and skipped; candidate/pool failures
remain fatal).

## Validation evidence (starter round-0)

All device work ran on physical device 3 (`HIP_VISIBLE_DEVICES=3
DTK_VISIBLE_DEVICES=3`, container `cuda:0`) under
`flock /work/kda-hardswish/gpu.lock`, container `kda-torchprof-bw1000` on
`baai-bw1000`, interpreter `/flagos/bin/python3`, `TRITON_CACHE_DIR=/work/kda-hardswish/triton-cache`,
`OMP_NUM_THREADS=1`.  Evidence JSON copies are under `validation/`.

- **Static gate** (local, `PYTHONPATH=<distribution>/hgkda/src python3 -m hgkda
  gate --source starter.py --backend dcu`; `validation/gate-starter.json`):
  `status=completed`, `static_passed: true`, `issues: []`,
  `bridge_candidates: []`, `triton_kernels: ["_hardswish_value",
  "_hardswish_flat", "_hardswish_strided"]`, `portability.required: false`,
  `admission: "review_required"` (no host bridges needed),
  `source_sha256 = 5d980a7ce0e2e2ab473f24486db0e92b1aeddafaa0c4d79c50e013c4c7e4b238`.
- **Remote preflight** (`python3 remote_eval.py preflight --source starter.py
  --output <dir>`; `validation/preflight-starter.json`, workdir
  `/work/kda-hardswish/task-runs/work/20261230T172420-5d980a7ce0e2-preflight-1947693`,
  elapsed 54.3 s): `status=passed`, `passed=89/89`, `official=18/18`,
  `supplementary=63/63` (official_mirror 18, fresh_stream 18, additional 27),
  `contract=8/8`, `baseline=36/36` (native 18/18; FlagGems 18/18, unsupported
  0), device `BW` (index 0, count 1), `torch=2.9.0`, `hip=6.3.26045`,
  `triton=3.6.0`, `flag_gems=5.4.0`, `cudnn=2018000`,
  `visible_env={HIP_VISIBLE_DEVICES: "3", DTK_VISIBLE_DEVICES: "3", ROCR_VISIBLE_DEVICES: null}`,
  `source_sha256 = 5d980a7ce0e2e2ab473f24486db0e92b1aeddafaa0c4d79c50e013c4c7e4b238`.
- **Remote evaluate** (`python3 remote_eval.py evaluate --source starter.py
  --output <dir>`; `validation/evaluate-starter-result.json`, workdir
  `/work/kda-hardswish/task-runs/work/20261230T172518-5d980a7ce0e2-evaluate-1948386`,
  elapsed 61.3 s): `status=passed`, `full_passed=true`, `score=0.255`
  (`raw_score=0.254963`), `passed=89/89`, `official=18/18`,
  `supplementary=63/63`, `contract=8/8`, `baseline=36/36`, `timed_cases=12`,
  `control_errors=[]`, same device/stack/`source_sha256` as preflight.
  Geomeans: native (denominator) `0.255`, FlagGems `1.1437`; controls
  `native_f 0.2622`, `native_aten 0.2959`, `native_aten_default 0.2914`,
  `native_out 0.3511`; `min_speedup=0.1651`; native wins the pool 12/12
  (`baseline_source=native`).  Starter latency ~63.6–65.5 µs small/medium,
  68.4 / 69.7 µs 16-bit 4096², 105.9 µs fp32 4096²; pinned native ~10.7–11.9 µs
  small/medium and 52.8 / 53.7 / 104.2 µs at 4096²; FlagGems ~74–76 µs
  small/medium, 79.0–80.0 µs 16-bit 4096², 106.7 µs fp32 4096².
- An earlier evaluate run on the same `starter.py` (before the wording-only
  cuDNN/label cleanup that produced the current `baseline.py`/`eval.py`/
  `task.json` hashes) also passed with `score=0.2679` (`raw_score=0.267936`);
  the 0.255–0.2679 spread is host-bound A/A drift on the ~11 µs native
  denominator.  The final-file run recorded above is authoritative.
- **Starter bit/semantics evidence** (preflight): bit-identical to native on all
  18 non-NaN boundary elements and official cases (`bit_match_ratio = 1.0`;
  fp32 `nextafter(3,+inf)` matches `3.00000048`); NaN positions match
  everywhere; NaN payload bits match native for fp16/fp32 and differ for bf16
  (starter `0x7fff` vs native `0x7fc0`, outside the contract); signed-zero sign
  bits match the target on the boundary vector for all 3 dtypes (fp16 both
  `+0.0`; bf16/fp32 both `-0.0`), observation-only.  The round-0
  `score=0.255` is below the `1.0` threshold by design; it is a correct
  strict-Triton starting point, not a tuned candidate.
- No `kda_*` tools were invoked by the builder; formal run registration is left
  to the lead.

## Probe evidence reconciled

Local copies under `experiments/hardswish-bw1000/probe/results/` (read-only):
`timing.json` sha `f11174f6…`, `semantics.json` sha `88d35686…`,
`host_overhead.json` sha `ee630de8…`, `import_effect.json` sha `d82aeeeacfc6…`,
`fg_surface.json` sha `2c3f959b…`, `cudnn_surface.json` sha `6b8a7aad…`;
`alt_impl.json` (framework/cuDNN search + torch.compile default/dynamic modes)
was also reconciled from the container; `report.md` was still being finalized
by the prober at task finalization (it only consolidates the same evidence).
Reconciled facts:

- Native entry surface: `F.hardswish` is a Python wrapper (`F.hardswish is
  torch._C._nn.hardswish` is False); callable native entries are
  `F.hardswish`, `torch._C._nn.hardswish`, `torch.ops.aten.hardswish` /
  `.default` / `.out` and `aten::hardswish_`; no `Tensor.hardswish`,
  `torch.hardswish`; all out-of-place entries dispatch to the same
  `vectorized_elementwise_kernel<8, hardswish_kernel...>`.
- `timing.json`: `_C._nn.hardswish` is the fastest fair native full-call entry
  (12-case geo 18.45 µs vs `F.hardswish` 18.82 µs, `aten` packet/default 21.76 /
  21.75 µs, `aten.out`+`empty_like` 25.97 µs; FlagGems `ops.hardswish` 81.27 µs;
  preallocated out 17.18 µs and in-place 16.03 µs are faster floor references
  but not fair full call).  Probe `baseline_pool` picks native 12/12; pinned
  `_C._nn` also beats FlagGems 12/12 in our evaluate.  A/A drift: `_C._nn`
  0.65% mean / 2.19% max; `F` 1.05% / 3.08%; FlagGems 0.32% / 1.19%.
- `semantics.json`: all 9 probed entries pass the 18 official cases; FlagGems
  `ops.hardswish` passes 6/6 edge checks and all 45 layout cases (including
  expanded zero-stride; unlike `hardswish_` which fails expanded zero-stride);
  `-inf -> NaN` bits and signed-zero observations as above.
- `host_overhead.json`: native `F.hardswish` host enqueue 9.32 µs (wall 9.66 µs)
  vs FlagGems host enqueue 73.19 µs (wall 73.60 µs) at fp32 `[1024]`; bare
  `empty_like` ~3.6 µs host / ~4.0 µs event; random vs zeros within noise.
- `import_effect.json`: FlagGems import ~5.3 s; dispatch hashes identical for
  `aten::hardswish*`/`hardsigmoid`; only `aten::cudnn_convolution` changed.
- `cudnn_surface.json`: `torch.backends.cudnn.version() == 2018000`,
  enabled/available, but a MIOpen/hipDNN shim with no hardswish attribute,
  symbol, CUDNN dispatch key, MIOpen activation or `CUDNN_ACTIVATION_HARDSWISH`
  enum; hipDNN headers/libs have no hardswish symbol → cuDNN unavailable for
  hardswish.
- `alt_impl.json`: no hardswish implementation exists in installed `vllm`,
  `apex`, `flash_attn`, `triton`, `transformer_engine`, `deep_gemm`, `sglang`
  or `xformers`; torch and FlagGems are the only installed implementations
  (`torch._inductor/cpp_utils.py` mentions hardswish only for CPU C++ codegen).
  `torch.compile(F.hardswish)` lowers to a Triton elementwise kernel and
  matches eager bit-for-bit (`matches_eager=true`, `bits_equal_eager_ratio=1.0`,
  0 failures) on all 12 timing cases, but default-mode medians are
  16.16–17.37 µs on small/medium vs native 9.7–10.7 µs (+60–65%), 54.0–56.1 µs
  vs 53.2–55.6 µs on 16-bit 4096², and 103.35 vs 102.81 µs on fp32 4096²
  (break-even only on the largest kernel-bound case); dynamic mode is
  19.6–22.2 µs small/medium.  `other_impl_conclusion.torch_compile_inductor`
  classifies it as a JIT compiler wrapper, not a vendor library/baseline.
  `report.md` was still being written at finalization; torch.compile is
  probe-only and intentionally not part of the evaluator, so this does not
  affect the task evidence.

## Deviations / open items

- `torch.compile` is **not** timed by the evaluator (per lead review).  It is
  probe-only: `alt_impl.json` measured it (default mode 16.16–17.37 µs
  small/medium vs native 9.7–10.7 µs; dynamic mode 19.6–22.2 µs; bit-equal to
  eager; break-even only on the largest kernel-bound case), confirming it is a
  JIT wrapper rather than a fair vendor full-call baseline.  It is kept as a
  lazy probe-only helper in `baseline.py`, excluded from `CONTROLS`, and never
  enters `baseline_ms`.  `report.md` was still being finalized when this task
  was closed.
- The delivered Ascend evidence has fp16 `-0.0 -> -0.0`; the target DCU operator
  returns fp16 `-0.0 -> +0.0` (measured by the probe and by this evaluator's
  target-reference observations).  Signed zeros are observation-only in the
  evaluator, so both the target and any candidate sign convention pass the
  frozen tolerance; the notes state the measured target behaviour explicitly.
- Expanded zero-stride views were probed for native/FlagGems (supported by
  `ops.hardswish`) but are not a separate ledger row in the task contract (the
  required layout list is contiguous, `base[...,0]`, gappy slices, transpose,
  permuted, storage offset, empty, 0-d, streams); the starter's rank-generic
  strided path reads zero-stride coordinates correctly without writing gaps, but
  this is not claimed as a separately gated row.
- FlagGems `hardswish_out` (out-variant) passes only 3/6 edge checks in the
  probe and is not used; the pooled FlagGems entry is `ops.hardswish.hardswish`
  (out-of-place), which passes 18/18 official and 6/6 edge checks.
- No unresolved correctness, contract, or baseline-sanity failures: preflight
  and evaluate both passed 89/89 with baseline 36/36.

## How to reproduce

```bash
cd /home/songpl/orca/projects/kda/tasks/hardswish_bw1000
D=/home/songpl/.local/share/hgkda-kernel-design-web/distributions/0.9.1/894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f
PYTHONPATH=$D/hgkda/src python3 -m hgkda gate --source starter.py --backend dcu
python3 remote_eval.py preflight --source starter.py --output /tmp/hs-preflight
python3 remote_eval.py evaluate  --source starter.py --output /tmp/hs-evaluate
```

(Device override `KDA_HARDSWISH_DEVICE=<0..7>`, default `3`; runs serialise on
`/work/kda-hardswish/gpu.lock`.  Formal runs must go through `kda_start` /
`kda_advance` so results stay SHA-bound.)
