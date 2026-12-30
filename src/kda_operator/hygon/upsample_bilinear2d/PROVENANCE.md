# upsample_bilinear2d trusted task provenance (`tasks/upsample_bw1000`)

## Identity
- Operator: `upsample_bilinear2d` (delivered contract `operators/upsample_bilinear2d`,
  CANN scope main_30, reference_kind `CANN_Upsample_Bilinear2d_v2`).
- Target: Hygon BW1000 DCU (`gfx936`, HIP 6.3.26045, torch 2.9.0, FlagTree
  Triton 3.6.0, 80 CUs) inside container `kda-torchprof-bw1000` on ssh host
  `baai-bw1000`.
- Mode: generic trusted task (`hgkda.task/v1`); `gate: "none"`, path review
  still required by the skill.
- Correctness oracle: `reference.py` (`torch.ops.aten.upsample_bilinear2d`),
  matching the frozen delivery contract semantics.  It is not the performance
  denominator.
- Performance baseline: `baseline.py` — pinned FlagGems 5.4.0
  `upsample_bilinear2d` (`flag_gems/ops/upsample_bilinear2d.py`), full-call
  inlining with the exact autotune config space FlagGems resolves on Hygon
  (falls back to the NVIDIA default table: BLOCK_X {512,256,128,64}, BLOCK_Y
  {2,1}, warps {4,8}, num_stages 2).  Series key
  `flag_gems_hygon_upsample_bilinear2d`.  See `baseline-notes.md`.
- Scores are comparable only within `flag_gems_hygon_upsample_bilinear2d` on
  this device series; never compare with CANN (Ascend), NVIDIA
  `native_pytorch`, or `dcu_native_pytorch` records.

## Contract copied from the delivery
- `correctness.jsonl` (18 cases) and `timing.jsonl` (6 cases) are byte-identical
  copies of the frozen delivery contract (`operators/upsample_bilinear2d/contracts/`).
- `definition.json` is a byte-identical copy of the delivered definition.
- `reference.py` is the delivery oracle's `upsample_bilinear2d` path
  (`aten.upsample_bilinear2d`, `gen_inputs` with the frozen seed/spec).

## Evaluator (`eval.py`, `remote_eval.py`)
- Official: 18 correctness + 6 timing cases from the frozen contract.
- Supplementary: 24 extra cases over float16/bfloat16/float32, shapes from
  1x1 to 128x128, up/down scale, align_corners True/False, 1x1 and downscale
  outputs.
- Contract checks (8): fresh output + non-alias + no input mutation; identity
  ratio; align_corners distinction; explicit positive scales; non-default
  stream correctness; strided-view input; special values; baseline sanity.
- Timing: interleaved full-call CUDA-event timing (5 warmup, 11 trials,
  alternating order) on the 6 timing cases; geometric-mean speedup over the
  timing cases.

## Source material
- Reference implementation: FlagGems `upsample_bilinear2d`
  (`provenance/flag_gems_upsample_bilinear2d.py`), identical to the container
  install `/flagos/lib/python3.10/site-packages/flag_gems/ops/upsample_bilinear2d.py`.
- Previous bw1000 probe candidates/exploration live in the container at
  `/work/hgkda/upsample_probe/` and `/work/hgkda/runs/upsample_bilinear2d-*`;
  they are historical evidence only and do not enter this task's frozen files.
