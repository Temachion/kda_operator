# Provenance: `hardswish` RTX 5090 trusted task

## Delivered operator material (frozen distribution 0.9.1)

Distribution root: `/home/songpl/.local/share/hgkda-kernel-design-web/distributions/0.9.1/894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f/operators/hardswish`

| artifact | sha256 | bytes |
| --- | --- | ---: |
| `contracts/definition.json` | `83fe53c294db62b8f6cce55b76843b20c9ca0918d5f7a1e90ae7a78515ad7134` | 281 |
| `contracts/correctness.jsonl` | `0cf7078936179b0eed6339fd2cbc354364b971c82f2c7639b9cbba8c72bda94c` | 4319 |
| `contracts/timing.jsonl` | `24b10b382caa557d32f1a0bef2ad0b25369ba1f0fe1795b876a0a5ab32a5aea4` | 2444 |
| `contracts/oracle.py` | `93fd9d962677fc514f1fd79478f9ed5a8c34d7ef548cf9d4810b67363925979f` | 3000 |
| `references/pytorch/oracle.py` | `4f08e36c34f0325034c9b00bea8fe22f864de595b780955c7b2b9dcab02ee6d8` | 3000 |
| `versions/independent_strict/retained/kernel.py` | `581ad44a1694f4311efaa907e84874a5b33e9df5e8a751cd2859513a72ac1101` | — |
| `checks/check_semantics_pytorch.py` | `e80eb5ee9c5d9bfe7f2f9c88f9b116d5eb958f47034c68f224d418e025068e91` | — |

The task's `definition.json`, `correctness.jsonl` and `timing.jsonl` are
byte-identical copies of the delivered contract files above (verified with
`sha256sum`).  `contracts/oracle.py` is the multi-op oracle with an appended
Ascend/native CANN block (`torch_npu`, `_hgkda_cann_priority_v1.so`); it is
**not** copied.  `reference.py` mirrors the delivered oracle's hardswish branch:
`gen_inputs(ctx, device)` draws `torch.randn(shape, generator=gen).to(device,
dtype)` (no positive `abs()+0.05` branch for hardswish), overwrites the first 7
logical elements with `[0., -0., nan, inf, -inf, -1., 1.]` when `special` and
`numel >= 7`, rebuilds `base[..., 0]` of a fresh `(*shape, 2)` backing storage
when `strided`, and `run(x)` returns `F.hardswish(x)`.

## Task contract notes

- **Out-of-place, fresh output.** `hardswish(x) -> out` returns a newly
  allocated dense tensor with the same shape/dtype/device as `x`; `x` is not
  mutated (bit-identical before/after; metadata and storage gaps unchanged) and
  `out` neither aliases nor shares storage/data pointer with `x`.  Native
  `F.hardswish` output layout follows PyTorch's TensorIterator: contiguous for
  contiguous and gappy-strided inputs; dense strides preserved for dense
  non-contiguous inputs (transpose, channels-last); size-1 dimensions may be
  canonicalized.  The evaluator requires dense output and requires contiguous
  output where native output is contiguous; dense non-contiguous or contiguous
  output is accepted where native output is dense non-contiguous.
- **Semantics/tolerance.** `hardswish(x) = x * clamp(x + 3, 0, 6) / 6`
  evaluated in fp32 by the target ATen CUDA kernel (also for fp16/bf16 inputs).
  Frozen tolerances from `correctness.jsonl` / `timing.jsonl`: fp16/bf16
  `atol = rtol = 0.015`, fp32 `atol = rtol = 0.0001`,
  `required_matched_ratio = 1.0`, `equal_nan = True`.  The evaluator uses
  tolerance `assert_close` plus NaN-mask, infinity-mask and signed-infinity
  equality; it does **not** require bit-exact non-NaN values or exact signed
  zeros (matching the delivered checker policy; native returns `-0` for `x in
  [-3, 0)` and `x = -3`).
- **Special values / boundaries.** `hardswish(nan)=nan`,
  `hardswish(+inf)=+inf`, `hardswish(-inf)=nan` (`-inf * 0`), `x <= -3 -> 0`
  (sign not enforced), `x >= 3 -> x`, `-3 < x < 3 -> x*(x+3)/6`; nextafter
  neighbours of `-3`/`+3` and `finfo.max` overflow behaviour are included.
  Note: for finite `x > finfo(float32).max / 6` (including bf16 and fp32
  `finfo.max`) the target fp32 `x * 6` intermediate overflows to `+inf`, so the
  native result is `+inf` (fp16 `finfo.max=65504` does not overflow fp32 and
  returns `65504`).
- **Dtype scope / edges.** float16, bfloat16, float32; empty tensors no-op
  returning a fresh empty tensor; 0-d scalars and 0-d views inside larger
  storage; storage offsets (including non-16-byte-aligned) and strided views
  only touch logical elements; non-default streams honoured; repeated calls and
  allocator pointer reuse must not serve stale results.

## FlagGems material (pinned commit)

Repository: `/home/songpl/orca/projects/kda/Ascend-Optimization/development/dependencies/third_party/FlagGems`
Commit: `28edd388faff9e982e7fbb3a196e54a2eda30e59` (2026-12-25 15:15:23 +0800,
author songpenglei, subject "support profiling with other kernel"; working tree
clean).  Files copied verbatim into `provenance/` (hashes equal upstream):

| file | sha256 |
| --- | --- |
| `provenance/flag_gems_commit.txt` | `b4830f85dfb7e65fe2345255dcd2d3ae9a7fd3f1047ebf3834a361b0ee20a603` |
| `provenance/flag_gems_ops_hardswish.py` (`src/flag_gems/ops/hardswish.py`) | `180657de6cf100f6a1b6ada4570ef2c584512c0afbaf350d1fd6a608d390d636` |
| `provenance/flag_gems_ops_hardswish_.py` (`src/flag_gems/ops/hardswish_.py`) | `d60c59a48644d3383d7e0b33c394b51226bb3802c62609f2df750137ceb3ca44` |
| `provenance/flag_gems_test_hardswish.py` (`tests/test_hardswish.py`) | `e7aa7ea622ff8a21bc220881666dc38c5012039164b7d14ced037f42bfa0808e` |
| `provenance/upstream_import_failure.txt` | `6d9e7eac7b5b98072bf89457f0a976c0107858275fe65da89c75f0950e9f751b` |

Upstream `flag_gems` cannot be imported standalone in the evaluation venv:
`PYTHONPATH=FlagGems/src <device_python> -c "import flag_gems"` logs
`[INFO] : FlagGems Unsupported GPU arch NVIDIA GeForce RTX 5090 specialization`
and fails with `ModuleNotFoundError: No module named 'sqlalchemy'` at
`flag_gems/utils/models/sql.py:32`; sqlalchemy was intentionally not installed
(no installations were made).  `flag_gems_baseline.py` is a self-contained
transcription of the pinned `ops/hardswish.py` source and kernel, with the
NVIDIA device context manager transcribed as `torch.cuda`; this simple
`@triton.jit` kernel needed **no** Triton-3.8 compatibility fix (unlike the
`pointwise_dynamic`/`libentry` campaigns).  The FlagGems package is never
imported and `flag_gems.enable` is never called.  The pinned kernel computes in
fp32 (`xf = x.to(tl.float32)`, `inner = min(max(xf+3,0),6)`,
`y = (xf*inner*(1/6)).to(x.dtype)`), `BLOCK_SIZE=1024`, grid
`cdiv(numel,1024)`, and normalises non-contiguous input via `x.contiguous()`
(so all layouts are supported; all 12 timing cases are contiguous).

## Baseline pool and cuDNN

`baseline.py` pins the performance baseline pool (`BASELINES`):

1. `native_functional` — `torch.nn.functional.hardswish(x)` (the delivered
   oracle entry; `torch 2.14.1+cu130`, CUDA 13.0);
2. `native_c_nn` — `torch._C._nn.hardswish(x)` (ATen C binding entry);
3. `native_aten` — `torch.ops.aten.hardswish(x)` (OpOverload entry);
4. `flag_gems` — pinned FlagGems 28edd388 `hardswish` full-call adapter.

All three native entries dispatch to the same ATen CUDA out-of-place kernel
`at::native::vectorized_elementwise_kernel<4, at::native::(anonymous
namespace)::hardswish_kernel(at::TensorIterator&)::{lambda()#1}::operator()()
const::{lambda()#3}::operator()() const::{lambda(c10::Half)#1}, ...>` (fp32 uses
`lambda(float)`); they are bit-identical over 48 probe cases.  `CONTROLS`
(never in `baseline_ms`): `native_nn_module` (`nn.Hardswish()(x)`) and
`native_aten_out` (`aten.hardswish.out(x, out=empty_like(x))`).

cuDNN 9.24 (`torch.backends.cudnn.version() == 92400`, loaded
`nvidia-cudnn-cu13==9.24.0.43`) is **unavailable** for hardswish: no hardswish
mention in any of the 18 headers (`cudnn_graph.h` activation enum has only
SIGMOID/RELU/TANH/CLIPPED_RELU/ELU/IDENTITY/SWISH; pointwise mode enum has no
HARD_SWISH), no exported `hardswish` symbol (`nm -D`), no `cudnn` /
`cudnn_frontend` Python modules, no cuDNN graph/frontend binding in `torch._C`,
and `aten::hardswish` registers on CUDA with no cuDNN dispatch key.  Honest
caveat: internal engine libraries contain CUTLASS-epilogue tag strings
(`kHardSwish`, `hard_swish`, `ScaledHardSwish`), but these are internal strings
only — no public API can request a standalone hardswish op.  A 5-node
`add -> max -> min -> mul -> mul` composition is not a cuDNN single primitive
and needs an unavailable graph binding.  Full evidence:
`provenance/cudnn-ncu-analysis.md` and `provenance/*` probe outputs.

`torch.compile(F.hardswish)` (Inductor `triton_poi_fused_hardswish_0`) was
probed informationally and excluded from the pool: ~2.6-3.5x slower than native
on small/medium shapes (26.9-33.5 us vs 8.1-12.8 us) and ~2.4% faster only on
fp32 4096x4096 in the 3-run probe (within noise); it is a shape-specialized
compiler artifact, not a vendor CUDA/cuDNN primitive.  See
`provenance/cudnn-ncu-analysis.md` section (c).

Baseline label (identical in `baseline.py`, `task.json` and `eval.py` result):

> min(native torch 2.14.1+cu130 F.hardswish(x), torch._C._nn.hardswish(x), torch.ops.aten.hardswish(x) ATen CUDA hardswish_kernel_cuda full-calls, FlagGems 28edd388 hardswish full-call) on RTX 5090 (cuDNN 9.24 has no hardswish primitive or PyTorch binding)

Reference kind: `rtx5090_best_of_native_hardswish_entries_and_flag_gems_hardswish`.

## Evaluator ledger and contract checks

`eval.py` (schema `hardswish_rtx5090.eval/v1`; preflight schema
`hardswish_rtx5090.eval.preflight/v1`):

- **18 official** frozen `correctness.jsonl` cases against `reference.py`
  (`F.hardswish`), with out-of-place alias/metadata/value tolerance and input
  bit-identity checks.
- **63 supplementary** = 18 official-mirror + 18 fresh-stream (9 representative
  cases x 2 streams, fresh seeds, snapshots queued on the caller stream) + 27
  additional (3 dtypes x 9 groups: 7 layout kinds — empty, scalar, offset,
  transpose, slice2d, permuted3d + rank-9 variant, tail; the alignment sequence
  `(0,1,2,3,4,7,8,15,16,31,32)`; and the hardswish special-values/boundaries
  group with flat + gapped-view layouts).
- **8 contract rows**: (1) out-of-place alias / metadata / input untouched /
  storage gaps across 3 dtypes x 4 layouts; (2) repeated calls, no stale cache,
  pointer reuse, cross-dtype reuse, refill (`1.5 -> 1.125`); (3) strided gap
  protection across 3 dtypes x 6 layouts; (4) special values and the delivered
  boundary ladder (`[-inf, -finfo.max, -3.5, -3, -2.5, -0., 0., 0.5, 2.5, 3.,
  3.5, finfo.max, +inf, nan]` + nextafter around `-3`/`+3`) flat and through a
  gapped view, with explicit hardswish-semantics assertions; (5) empty tensors,
  0-d scalars and 0-d views inside larger storage; (6) storage offsets /
  non-16-byte-aligned offsets, 2-D gapped slices and unaligned stride-2 views;
  (7) non-default streams (alternating streams, ordering trap, fresh stream per
  call, default stream afterwards); (8) baseline sanity — all four pool
  baselines pass all 18 official cases with the full contract checks.
- **Timing**: interleaved full-call timing of candidate, 4 pool baselines and
  2 controls; each implementation gets its own input copy and is validated
  before timing; 9 order-rotated rounds of batched CUDA-event samples; median
  per implementation; per-case `baseline_ms = min` over the 4 pool baselines;
  score = geometric mean of `baseline_ms / cand_ms` over the 12 frozen
  `timing.jsonl` cases.

## Verification evidence

Device python:
`/home/songpl/profiling-survey-experiments/NVIDIA-SOFTMAX-NSYS-NCU-20261106/.venv/bin/python`
(torch 2.14.1+cu130, CUDA 13.0, cuDNN 92400, Triton 3.8.0, NVIDIA GeForce RTX
5090).

- `eval.py preflight --source starter.py --output /tmp/hs_preflight_final`
  -> `status=PASSED`, **89/89** (official 18/18, supplementary 63/63 =
  18 mirror + 18 fresh-stream + 27 additional, contract 8/8), baseline sanity
  **72/72** (18/18 for each of `native_functional`, `native_c_nn`,
  `native_aten`, `flag_gems`), 0 unsupported, 0 failed.
- `eval.py evaluate --source starter.py --output /tmp/hs_eval_starter`
  -> `status=PASSED`, 89/89 correctness, 12/12 timing, `full_passed=true`,
  `score = 0.513380`, `min_speedup = 0.417852`; baseline winners
  `native_c_nn` on 11 cases and `flag_gems` on `timing-11` (fp32 4096x4096,
  where all entries are bandwidth-bound at ~73.4-74.1 us).
- Baseline smoke (independent interleaved protocol, all 12 timing cases):
  `provenance/baseline_smoke.json`; summary table in `baseline-notes.md`.
- NCU triage readiness and native/cuDNN probes:
  `provenance/cudnn-ncu-analysis.md`, `provenance/native_entries_probe.json`,
  `provenance/ncu-probe/`.

## Task tree hashes (final frozen snapshot)

This table is the final task-file snapshot before `kda_start`; `eval.py`'s
`contract_identity` records the listed files at run time, and the task snapshot
(`task-manifest.json`) created by `kda_start` records the same hashes (plus all
provenance artifacts).  `__pycache__/` is excluded by `task.json`
`snapshot.exclude`.  `PROVENANCE.md` is self-referential and its own hash is
omitted here (the task snapshot records it).

| file | sha256 | bytes |
| --- | --- | ---: |
| `baseline.py` | `21cc2c5cf522bcff419eb46320bbd7a9f17e90cb40c9c816d519b6584626497f` | 10142 |
| `baseline-notes.md` | `c1e00a95c8ed2aaaecaab97f598e0c34c7add7d0413bd05c540905b3ed15122b` | 14426 |
| `correctness.jsonl` | `0cf7078936179b0eed6339fd2cbc354364b971c82f2c7639b9cbba8c72bda94c` | 4319 |
| `definition.json` | `83fe53c294db62b8f6cce55b76843b20c9ca0918d5f7a1e90ae7a78515ad7134` | 281 |
| `eval.py` | `e021fd060684acf4139652bdcd165303fd8071a8f934fa6924fd1fd3cd9ea7c4` | 93875 |
| `flag_gems_baseline.py` | `cd832be0858457dcebb9bc984a852e1ee71b84e40fc29dd66058813525af8ba7` | 4721 |
| `reference.py` | `33f08ef4d7039f300da4e3852f832d7228dbce8698a3588b4618b1dc513c9b56` | 2441 |
| `starter.py` | `b36937cbf89f5cfd9c2b323759bf275ad49481e09c9eabf5ec5e730b4fb2f27f` | 4850 |
| `task.json` | `a5762b376d8ebf8159a437437b057e18e9ee86faf52b5bf4b6fc22c960621066` | 1364 |
| `timing.jsonl` | `24b10b382caa557d32f1a0bef2ad0b25369ba1f0fe1795b876a0a5ab32a5aea4` | 2444 |
| `provenance/baseline_smoke.json` | `fe2a96940ff1db077546dcd85f4d933dbfbb6df44dbba9dacd773d86f4d483b2` | — |
| `provenance/cudnn-ncu-analysis.md` | `b21ff107b100d1a3e31786a7c07637e6b22bc88ca266b19f6dc803e63f13ea50` | — |
| `provenance/flag_gems_commit.txt` | `b4830f85dfb7e65fe2345255dcd2d3ae9a7fd3f1047ebf3834a361b0ee20a603` | — |
| `provenance/flag_gems_ops_hardswish.py` | `180657de6cf100f6a1b6ada4570ef2c584512c0afbaf350d1fd6a608d390d636` | — |
| `provenance/flag_gems_ops_hardswish_.py` | `d60c59a48644d3383d7e0b33c394b51226bb3802c62609f2df750137ceb3ca44` | — |
| `provenance/flag_gems_test_hardswish.py` | `e7aa7ea622ff8a21bc220881666dc38c5012039164b7d14ced037f42bfa0808e` | — |
| `provenance/native_entries_probe.json` | `c7f4092afb2fc88a419d511ca64e6ec4b6c9a02c640f6e89c0b8b22e5cb75452` | — |
| `provenance/upstream_import_failure.txt` | `6d9e7eac7b5b98072bf89457f0a976c0107858275fe65da89c75f0950e9f751b` | — |

`provenance/ncu-probe/` and `provenance/probes/` contain the raw reproduction
scripts/logs (hashes are recorded by `provenance/native_entries_probe.json`'s
internal artifact list and by the `task-manifest.json` task snapshot).

## Notes

- The trusted task snapshot is created by `kda_start`; `task-manifest.json` in each run records the same hashes.
- Scores are comparable only within reference kind
  `rtx5090_best_of_native_hardswish_entries_and_flag_gems_hardswish` and the
  same RTX 5090 device/harness snapshot; never mix with CANN/Ascend, Hygon DCU
  or a golden-only series.
- `eval.py` does not import `flag_gems`; the FlagGems baseline is the
  self-contained transcription in `flag_gems_baseline.py`, and torch dispatch
  is untouched.
