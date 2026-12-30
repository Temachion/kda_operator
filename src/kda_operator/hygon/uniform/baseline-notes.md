# Performance baseline: FlagGems `uniform` on Hygon BW1000

## Choice

The user pointed at FlagGems as the implementation to reference, so the pinned
community baseline is the FlagGems `uniform` operator as installed in the
Hygon FlagOS container image `kda-torchprof-bw1000` on `baai-bw1000`.

## Provenance (pinned)

- Installed package: `/flagos/lib/python3.10/site-packages/flag_gems/`
  (version printed by `flag_gems.__init__` at snapshot time).
- Defining files (bytes recorded in provenance/):
  - `ops/uniform.py` — `uniform_kernel`, `_next_below`, `UNROLL = 4`,
    `uniform(self, from_=0.0, to=1.0, *, generator=None)`.
  - `utils/random_utils.py` — `uint_to_uniform_float`,
    `philox_backend_seed_offset` (the `(seed, offset)` generator-state read,
    `increment = (increment + 3) // 4 * 4`, write-back).
  - `runtime/backend/_hygon/heuristics_config_utils.py` —
    `uniform_heur_block` (512/1024), `uniform_heur_num_warps` (4/8/16).
- Local checkout copy: `Ascend-Optimization/development/dependencies/third_party/FlagGems`
  (`src/flag_gems/ops/uniform.py`); the container install is the runtime truth.
- Entry timed: `flag_gems.ops.uniform.uniform(self, from_, to)` full call:
  allocates `torch.empty_like(self)`, reads and advances the CUDA/HIP default
  generator `(seed, offset)` by `cdiv(N, 4)` rounded up to a multiple of 4, and
  launches the Triton kernel with 4 Philox words per lane and 4 stores.

## How the baseline is run

`baseline.py` is a verbatim inlining of the installed kernel, its host
prologue and the Hygon `BLOCK`/`num_warps` heuristics, with `torch_device_fn`
replaced by `torch.cuda` and the logger/registrar removed.  It does **not**
import `flag_gems` (the package overrides aten dispatch when imported), so the
baseline is self-contained and pinned by the task snapshot.  Kernel arithmetic,
Philox counter layout (`c0 += i4`, `c1` high word), four-stream store layout
and the output-dtype predecessor clamp are unchanged.

The call boundary is a full call from Python that allocates and launches,
matching the candidate's scope (`eval.py` times `candidate(x, from_, to)` and
`baseline.run(x, from_, to)` interleaved with the same event protocol).

## Why this is a fair full-call counterpart

- `uniform` returns a new tensor and advances the device generator; both
  baseline and candidate do exactly that on the same inputs, device and clock
  state, back to back.
- The baseline is not the round-0 candidate: `starter.py` is a self-written
  strict-triton starter used as the starting point; the baseline stays frozen.
- `reference_kind` for scores is `flag_gems_hygon_uniform`, distinct from
  CANN/Ascend and NVIDIA records; history never mixes series.

## Hardware assumptions

- Device: Hygon BW1000 (gfx936), 80 CUs, torch 2.9.0 / HIP 6.3.26045, DTK
  26.04, FlagTree Triton 3.6.0, inside container `kda-torchprof-bw1000` on ssh
  alias `baai-bw1000` (`HIP_VISIBLE_DEVICES=3`, `DTK_VISIBLE_DEVICES=3`).
- `remote_eval.py` exports both selectors and unsets `ROCR_VISIBLE_DEVICES`.
