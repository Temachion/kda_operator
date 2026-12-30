# `subtract_` baseline notes (Hygon BW1000, DCU)

## Pinned baseline pool: `dcu_subtract__best_of_native_torch_flag_gems_5.4.0`

The speedup denominator is `baseline_ms = min(native_ms, flag_gems_ms)` on each
of the 12 frozen timing cases.  Both implementations are timed in the same
process, interleaved, with the same event protocol on independent mutable
tensor pairs (`A`, `B`).

### 1. `native_run` = `A.sub_(B, alpha=alpha)` (torch 2.9.0+das.opt1.dtk2604)

`Tensor.sub_` dispatches straight to the ATen native HIP in-place kernel
(SIMT elementwise subtraction with fp32 accumulation for fp16/bf16 operands).
It is the same entry point as the delivered oracle
(`kwargs['A'].sub_(kwargs['B'], alpha=kwargs['alpha'])`) and the vendor
CUDA/cuDNN-class counterpart available on this backend: cuDNN ships no
`subtract_` / `sub_` API, so ATen's native kernel is the high-performance
reference implementation.

Probed full-call timings on an idle BW1000 (`HIP_VISIBLE_DEVICES=0`):

| dtype | shape | native ms | FlagGems 5.4.0 ms |
| --- | --- | --- | --- |
| float16 | [1024] | 0.0073 | 0.1650 |
| float16 | [65536] | 0.0076 | 0.1642 |
| float16 | [1048576] | 0.0084 | 0.1650 |
| float16 | [4096,4096] | 0.0822 | 0.1691 |
| bfloat16 | [1024] | 0.0073 | 0.1661 |
| bfloat16 | [65536] | 0.0078 | 0.1640 |
| bfloat16 | [1048576] | 0.0084 | 0.1651 |
| bfloat16 | [4096,4096] | 0.0803 | 0.1687 |
| float32 | [1024] | 0.0071 | 0.1657 |
| float32 | [65536] | 0.0077 | 0.1642 |
| float32 | [1048576] | 0.0087 | 0.1642 |
| float32 | [4096,4096] | 0.1594 | 0.1717 |

The small/medium cases are **host-launch dominated** (~7-9 us flat).  The
4096x4096 cases are device bandwidth bound (~82 us fp16/bf16 for 3x32 MiB of
traffic, ~160 us fp32 for 3x64 MiB).

### 2. `flag_gems_run` = `flag_gems.ops.subtract_.subtract_(A, B, alpha=alpha)`

Installed FlagGems 5.4.0.  `ops/subtract_.py` is an API alias that dispatches to
`ops/sub.sub_(A, B, alpha=alpha)`, which runs the `pointwise_dynamic`-wrapped
`sub_func(x, y, alpha)` (`x - y * alpha`) Triton kernel with `out0=A`
(in-place).  Its full-call time is dominated by the generic `pointwise_dynamic`
host path (~164-172 us flat, shape independent), so native always wins the
`min(native, flag_gems)` pool on this device.  FlagGems is retained in the pool
because it is the user-specified reference implementation, and as a negative
control for the dynamic host path.

`flag_gems.enable` is never called; only the op function is imported.

### 3. Control (not in the pool)

`torch.ops.aten.sub_(A, B, alpha=alpha)` (OpOverload entry) is timed and
reported as `native_aten_control` but never used for `baseline_ms`.

## Timing protocol

* Full-call boundary: one Python call per iteration; no synchronization inside
  the batch.
* CUDA/HIP events around a batch of `iters` calls
  (1024 -> 400 iters, 65536 -> 200, 1048576 -> 60, 4096x4096 -> 20).
* 5 warmup calls, 11 trials, odd trials run the pool in reverse order; the
  median across trials is reported.
* Candidate, native, FlagGems and the native_aten control each get their own
  independent mutable `(A, B)` pair built by the frozen oracle input
  generator (so repeated in-place calls never contaminate another
  implementation's data).
* Score = geometric mean over the 12 timing cases of `baseline_ms / cand_ms`.

## Known deviations

* FlagGems 5.4.0 computes `x - y * alpha` in the pointwise_dynamic path.  For
  the frozen special values (`[0, -0, nan, inf, -inf, -1, 1]`) the evaluator
  validates both baselines only with the frozen official tolerance, and the
  baseline sanity gate does not require signed-zero/NaN-sign exactness from
  `flag_gems` (only from the candidate).  Native ATen matches the oracle
  exactly.
* Scores are comparable only within this `reference_kind` on this device
  series; never compare with CANN/Ascend, NVIDIA `native_pytorch`, or other
  reference kinds.
