# uniform trusted task provenance (`tasks/uniform_bw1000`)

## Identity
- Operator: `uniform` (delivered contract `operators/uniform`, CANN scope main_30,
  reference_kind `CANN_Uniform_Clamp_range_compatibility`).
- Target: Hygon BW1000 DCU (`gfx936`, HIP 6.3.26045, torch 2.9.0, FlagTree
  Triton 3.6.0, 80 CUs) inside container `kda-torchprof-bw1000` on ssh host
  `baai-bw1000`.
- Mode: generic trusted task (`hgkda.task/v1`); `gate: "none"`, path review
  still required by the skill.
- Correctness oracle: `reference.py` (the frozen uniform statistical contract:
  range `[from_, to)`, mean/variance/coverage, alias/layout/stream semantics).
  It is not the performance denominator.
- Performance baseline: `baseline.py` — pinned FlagGems uniform
  (`flag_gems/ops/uniform.py` + Hygon heuristics, full-call inlining), series
  key `flag_gems_hygon_uniform`.  See `baseline-notes.md`.
- Scores are comparable only within `flag_gems_hygon_uniform` on this device
  series; never compare with CANN (Ascend), NVIDIA `native_pytorch`, or
  `dcu_native_pytorch` records.

## Contract copied from the delivery
- `correctness.jsonl` (9 cases) and `timing.jsonl` (9 cases) are byte-identical
  copies of the frozen delivery contract (`operators/uniform/contracts/`,
  same sha256: correctness `47f06b6b...`, timing `1f6ca8b0...`).
- `definition.json` is a byte-identical copy of the delivered definition.
- `reference.py` is a copy of the delivery oracle's uniform path (`gen_inputs`
  uniform spec + `valid` statistical model), sha256 `5197405a...`.

## Evaluator (`eval.py`, `remote_eval.py`)
- Official: 9 timing/correctness cases from `correctness.jsonl`, evaluated with
  the statistical uniform contract (range, finite, mean/var/coverage for
  numel >= 4096; exact constant for from_ == to).
- Supplementary: 30 cases over float16/bfloat16/float32, shapes from 1 to
  129x257 incl. empty, short, non-power-of-two, multi-dim.
- Contract checks (6): fresh output + non-alias + no input mutation; endpoint
  contracts (from_ == to constant, from_ > to raises); non-default stream
  correctness; generator advancement and replay determinism; strided view
  input; baseline sanity.
- Timing: interleaved full-call CUDA-event timing (5 warmup, 11 trials,
  alternating order), geometric-mean speedup over the 9 timing cases.

## Source material
- Available reference implementation: FlagGems uniform
  (`src/flag_gems/ops/uniform.py`), copied under `provenance/`.
- RDMA/delivery context: delivered `operators/uniform` (independent_strict,
  sha256 506b8cb0...) — used as design guidance for the optimizer, not as a
  source of scores on this backend.
