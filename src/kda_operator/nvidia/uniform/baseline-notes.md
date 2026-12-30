# Performance baseline: FlagGems `uniform` on RTX 5090

## Choice

The user pointed at FlagGems as the implementation to reference, so the pinned
community SOTA baseline is FlagGems' `uniform` operator on CUDA.

## Provenance (pinned)

- Repo: https://github.com/FlagOpen/FlagGems
- Local checkout used to build this task:
  `/home/songpl/orca/projects/kda/Ascend-Optimization/development/dependencies/third_party/FlagGems`
  (part of the HG-KDA distribution tree on this host).
- Files that define the baseline behaviour:
  - `src/flag_gems/ops/uniform.py` — `uniform_kernel`, `_next_below`,
    `UNROLL = 4`, `uniform(self, from_=0.0, to=1.0, *, generator=None)`.
  - `src/flag_gems/utils/random_utils.py` — `uint_to_uniform_float`,
    `philox_backend_seed_offset` (the `(seed, offset)` generator-state read,
    `increment = (increment + 3) // 4 * 4`, and write-back).
  - `src/flag_gems/runtime/backend/_nvidia/heuristics_config_utils.py` —
    `uniform_heur_block` (512/1024), `uniform_heur_num_warps` (4/8/16).
- Entry timed: `flag_gems.ops.uniform.uniform(self, from_, to)` full call:
  allocates `torch.empty_like(self)`, reads and advances the CUDA default
  generator `(seed, offset)` by `cdiv(N, 4)` rounded up to a multiple of 4,
  and launches the Triton kernel with 4 Philox words per lane and 4 stores.

## How the baseline is run

`baseline.py` is a verbatim inlining of the kernel, the `_next_below` helper,
the `uint_to_uniform_float` fallback copy and the NVIDIA `BLOCK`/`num_warps`
heuristic, with `torch_device_fn` replaced by `torch.cuda` and the
`flag_gems` logger/registrar removed.  It does **not** import `flag_gems`
(the package is not installed in the evaluation venv), so the baseline is
self-contained and pinned by the task snapshot.  The kernel arithmetic, the
Philox counter layout (`c0 += i4`, `c1` = high offset word), the 4-stream
store layout (`off_0 + k*BLOCK`) and the output-dtype predecessor clamp are
unchanged.

The call boundary is a full call from Python that allocates and launches,
matching the candidate's scope (`eval.py` times `candidate_run(inputs)` and
`baseline_run(inputs)` with the same CUDA-event protocol).

## Why this is a fair full-call counterpart

- `aten::uniform` returns a new tensor and advances the device generator; both
  baseline and candidate do exactly that on the same inputs, device, stream and
  clock state, back to back.
- The baseline is not the round-0 candidate: `starter.py` is a self-written
  strict-Triton candidate (also based on the FlagGems design) used as the
  starting point for the optimisation rounds; the baseline stays frozen.
- `reference_kind` for scores is `flag_gems_uniform_rtx5090`, distinct from
  `native_pytorch` and from CANN records; history never mixes series.

## Hardware assumptions

- Device: NVIDIA GeForce RTX 5090 (sm_120), driver 580.196.07, CUDA 13.0,
  torch 2.14.1+cu130, Triton 3.8.0.
- No container; native CUDA path (see
  `/home/songpl/orca/projects/kda/runs-rtx5090/nvidia-native-env.json`).
