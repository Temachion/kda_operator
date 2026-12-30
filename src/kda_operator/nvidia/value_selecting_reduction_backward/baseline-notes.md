# Performance baseline: FlagGems `value_selecting_reduction_backward` on RTX 5090

## Choice

The user pointed at FlagGems as the implementation to reference, so the pinned
community baseline is FlagGems' `value_selecting_reduction_backward` operator on
CUDA.  The contract's native CUDA oracle is `torch.ops.aten.value_selecting_reduction_backward`
(PyTorch's own CUDA kernel); cuDNN exposes no API for this operation, so the
"high-performance CUDA/cuDNN" side of the baseline is represented by the aten
CUDA kernel: it is the correctness oracle and is also timed for reporting only.

## Provenance (pinned)

- Repo: https://github.com/FlagOpen/FlagGems
- Local checkout used to build this task:
  `/home/songpl/orca/projects/kda/Ascend-Optimization/development/dependencies/third_party/FlagGems`
  (part of the HG-KDA distribution tree on this host).
- Files that define the baseline behaviour:
  - `src/flag_gems/ops/value_selecting_reduction_backward.py` —
    `value_selecting_reduction_backward(grad, dim, indices, sizes, keepdim)`:
    assert dtype != bool; normalise negative `dim`; `result = grad.new_zeros(sizes)`;
    if not `keepdim`: `grad = grad.unsqueeze(dim); indices = indices.unsqueeze(dim)`;
    `scatter_(result, dim, indices, grad)`; return `result`.
- Entry timed: the full FlagGems Python call (allocation + one scatter launch).

## How the baseline is run

`baseline.py` is a verbatim inline of the FlagGems entry function.  The FlagGems
package cannot be imported standalone in the evaluation venv (its runtime
registry pulls optional dependencies such as `sqlalchemy`), so the baseline is
self-contained and pinned by the task snapshot.  The `new_zeros` allocation, the
`unsqueeze` handling of `keepdim=False`, and the single `scatter_` call are
unchanged.

The call boundary is a full call from Python that allocates the zero-filled
output and launches the scatter, the same scope as the candidate.

## Why this is a fair full-call counterpart

- Both candidate and baseline receive the same inputs from
  `reference.gen_inputs(case, 'cuda:0')` (fresh copies), both return a new tensor,
  and both are timed with the same CUDA-event full-call protocol, back to back
  (C-B-C-B) in one process/stream/clock state.
- The baseline is not the round-0 candidate: `starter.py` is the delivered
  Ascend design (single-pass persistent Triton kernel) used as the starting
  point of the optimisation rounds; the baseline stays frozen.
- `reference_kind` for scores is
  `flag_gems_value_selecting_reduction_backward_rtx5090`, distinct from
  `native_pytorch` and from CANN records; history never mixes series.

## Hardware assumptions

- Device: NVIDIA GeForce RTX 5090 (sm_120), driver 580.196.07, CUDA 13.0,
  torch 2.14.1+cu130, Triton 3.8.0.
- No container; native CUDA path
  (`/home/songpl/orca/projects/kda/runs-rtx5090/nvidia-native-env.json`).
