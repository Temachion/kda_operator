# Performance baseline: FlagGems `upsample_bilinear2d` on Hygon BW1000

## Choice

The user pointed at FlagGems as the implementation to reference, so the pinned
community baseline is the FlagGems `upsample_bilinear2d` operator as installed
in the Hygon FlagOS container image `kda-torchprof-bw1000` on `baai-bw1000`.

## Provenance (pinned)

- Installed package: `/flagos/lib/python3.10/site-packages/flag_gems/`
  (version 5.4.0).
- Defining file (bytes recorded in provenance/):
  - `ops/upsample_bilinear2d.py` — `upsample_bilinear2d_kernel` with
    `BLOCK_X`/`BLOCK_Y` autotune, clamping, fp32 accumulation, and
    `upsample_bilinear2d(input, output_size, align_corners, scales_h, scales_w)`.
- Autotune resolution on Hygon: the Hygon backend's `tune_configs.yaml` has no
  `upsample_bilinear2d` entry, so `configs_loader._get_op_configs` falls
  through to the default table (`get_default_tune_config()` returns the NVIDIA
  tune config): generated configs with `BLOCK_X in {512,256,128,64}`,
  `BLOCK_Y in {2,1}`, `num_warps in {4,8}`, `num_stages=2`
  (`num_ldmatrixes=0` for hygon).  `baseline.py` passes this exact literal
  config list to `triton.autotune` so the adapter does not import `flag_gems`.
- Entry timed: FlagGems `ops/upsample_bilinear2d.py` full call: allocates
  `torch.empty((N, C, OH, OW))` and launches the Triton kernel.

## How the baseline is run

`baseline.py` is a faithful inlining of the installed kernel and host prologue.
Only the FlagGems runtime plumbing is replaced:

- `runtime.get_tuned_config("upsample_bilinear2d")` → the literal equivalent
  config list (above);
- `torch_device_fn.device(input.device)` → no-op (evaluator already runs on the
  target device);
- `tle.program_id` → `tl.program_id`.

Kernel arithmetic, coordinate mapping, clamping (`h0`/`h1`, `w0`/`w1` and
weight clamp to [0,1]), fp32 accumulation and the per-(n,c) loops are
unchanged.  The call boundary matches the candidate's scope (`eval.py` times
`candidate(x, output_size, align_corners)` and `baseline.run(x, output_size,
align_corners)` interleaved with the same event protocol).

## Why this is a fair full-call counterpart

- `upsample_bilinear2d` returns a new tensor; both baseline and candidate do
  exactly that on the same inputs, device and clock state, back to back.
- The baseline is not the round-0 candidate: `starter.py` is a self-written
  strict-triton starter used as the starting point; the baseline stays frozen.
- `reference_kind` for scores is `flag_gems_hygon_upsample_bilinear2d`, distinct
  from CANN/Ascend and NVIDIA records; history never mixes series.

## Hardware assumptions

- Device: Hygon BW1000 (gfx936), 80 CUs, torch 2.9.0 / HIP 6.3.26045, DTK
  26.04, FlagTree Triton 3.6.0, inside container `kda-torchprof-bw1000` on ssh
  alias `baai-bw1000` (`HIP_VISIBLE_DEVICES=3`, `DTK_VISIBLE_DEVICES=3` by
  default).
- `remote_eval.py` exports both selectors and unsets `ROCR_VISIBLE_DEVICES`.
