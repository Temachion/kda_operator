# Performance baseline: `_conj_physical` on RTX 5090

## Choice (user-specified pool)

The user asked for the performance baseline to include the high-performance
CUDA/cuDNN-class implementation **and** the FlagGems implementation.  The
evaluator therefore times a **pool** and uses the per-case minimum as the
speedup denominator:

1. **Native ATen CUDA** — `torch.ops.aten._conj_physical(input)` from
   `torch 2.14.1+cu130` (CUDA 13.0).  The launch is
   `at::native::vectorized_elementwise_kernel<4>` for real dtypes and
   `vectorized_elementwise_kernel<2>` for complex dtypes.  This is the
   high-performance vendor CUDA implementation and the CUDA/cuDNN-class
   counterpart for this operator.
2. **FlagGems `_conj_physical`** — FlagGems at commit
   `28edd388faff9e982e7fbb3a196e54a2eda30e59` (2026-12-25,
   `/home/songpl/orca/projects/kda/Ascend-Optimization/development/dependencies/third_party/FlagGems`):
   - `src/flag_gems/ops/_conj_physical.py` (`_resolved`, `_materialize`,
     `_conj_physical` orchestration);
   - `src/flag_gems/ops/conj_physical.py` (`launch_conj_physical`,
     `conj_physical_kernel`, interleaved `(real, imag)` pair loads/stores);
   - `src/flag_gems/ops/copy.py` (`copy_` used by `_materialize` for real inputs
     and by layout fallbacks);
   - `src/flag_gems/runtime/backend/_nvidia/tune_configs.yaml` for the NVIDIA
     `conj_physical` tuned configs (`BLOCK_SIZE=64..2048`, `num_warps=8`).

   The pinned adapter uses `BLOCK_SIZE=2048, num_warps=8` for the complex pair
   kernel (best measured among the NVIDIA tuned configs across the six timing
   cases) and a flat copy kernel with `BLOCK_SIZE=1024, num_warps=8` for the
   real `_materialize` path.

## cuDNN

`torch.backends.cudnn.version() == 92400` (cuDNN 9.24) is installed and
available, but cuDNN exposes **no** conjugate or `_conj_physical` primitive.
`_conj_physical` is a memory-bound elementwise ATen operation, so there is no
cuDNN implementation to time.  This absence is recorded in the evaluator
result (`baseline_candidates` entry `cudnn`, `available: false`) and is not
silently replaced by any other op.

## Provenance of the pinned FlagGems source

Source files copied into `provenance/` for audit, from FlagGems commit
`28edd388faff9e982e7fbb3a196e54a2eda30e59`:

- `provenance/flag_gems_ops__conj_physical.py`
- `provenance/flag_gems_ops_conj_physical.py`
- `provenance/flag_gems_ops_copy.py`
- `provenance/flag_gems_nvidia_tune_configs.yaml`

The FlagGems package cannot be imported standalone in the evaluation venv (its
runtime registry imports optional dependencies such as `sqlalchemy`), so
`baseline.py` is a self-contained inline of the pinned orchestration and
kernels.  `flag_gems.enable` is never called.

## How the baseline is run

`baseline.py` exposes `native_run` and `flag_gems_run` in `BASELINES`.  It does
not import FlagGems, and it never aliases or returns the input.  The call
boundary is the full Python call that allocates a fresh preserve-format output
and launches the kernel on the live current stream, exactly the candidate's
scope.

Both baselines and the candidate receive independently generated copies of the
same case inputs (`reference.gen_inputs`) and are timed **interleaved**
(C-native-flag_gems, repeated) in one process, stream and clock state, with the
same warmup/benchmark CUDA-event protocol.  `baseline_ms` is the per-case
minimum over the timed pool; `speedup = baseline_ms / candidate_ms`.
The native ATen oracle is also the correctness oracle; it is included in the
baseline pool because the user explicitly requested the high-performance CUDA
implementation as a baseline.  The score series is distinct
(`rtx5090_best_of_native_aten_cuda_and_flag_gems_conj_physical`) and must never
be mixed with CANN scores, DCU `dcu_native_pytorch` records, or a golden-only
series.

## Why this is a fair full-call counterpart

- Candidate and both baselines return a fresh tensor, clear the lazy conjugate
  bit, preserve dense layouts, and produce contiguous output for non-dense
  views; all timed outputs are checked against the CUDA ATen oracle before
  timing.
- The baseline is not the round-0 candidate: `starter.py` is a self-written
  strict-Triton candidate (pair-kernel design based on FlagGems), while the
  baseline pool stays frozen.
- The candidate must perform all device work in Triton (gate
  `strict_triton`); the flaggems baseline is allowed to use its own Triton
  kernels and ordinary dispatch.

## Hardware assumptions

- Device: NVIDIA GeForce RTX 5090 (sm_120), driver 580.196.07, CUDA 13.0,
  torch 2.14.1+cu130, Triton 3.8.0, cuDNN 9.24.
- No container; native CUDA path
  (`/home/songpl/orca/projects/kda/runs-rtx5090/nvidia-native-env.json`).
- Evaluator settings: warmup 1000 ms, benchmark 100 ms, 3 trials, CUDA-event
  full-call median per trial, 2 interleaved blocks.
