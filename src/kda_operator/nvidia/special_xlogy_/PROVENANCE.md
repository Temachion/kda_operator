# Provenance: `special_xlogy_` RTX 5090 trusted task

## Delivered operator material (frozen distribution 0.9.1)

Distribution root: `/home/songpl/.local/share/hgkda-kernel-design-web/distributions/0.9.1/894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f/operators/special_xlogy_`

| artifact | sha256 | bytes |
| --- | --- | ---: |
| `contracts/definition.json` | `44161f6c5c9d6ea3106d092a35564e26e324eff07de003758809af46b2984be9` | 426 |
| `contracts/correctness.jsonl` | `5bd319a9bee13d804cd504550c4d6c5afd8ba4afd22e4f105bf26c5ce782ddf2` | 4409 |
| `contracts/timing.jsonl` | `a1e6ba7e53090b6ded9d5fdb157f84126e5604cb654284a5153b1b2f3e48ea47` | 2504 |
| `contracts/oracle.py` | `d99f208276581416fd6d33ec8e1221d47d6a0cc1829d1d0803908f874223aea5` | 5512 |
| `contracts/relocation.json` | `8c0fd34a6eb7475ad15f48d83d923529a1d02eb32eb389d6e23ab6c173cc1b70` | 922 |
| `references/pytorch/oracle.py` | `ba1f90489b871a65ee1ae12a2b65f333f7d60316f512d1a0cc81be1642b65cad` | 5088 |
| `checks/check_semantics_pytorch.py` | `e80eb5ee9c5d9bfe7f2f9c88f9b116d5eb958f47034c68f224d418e025068e91` | 49323 |

The task's `definition.json`, `correctness.jsonl` and `timing.jsonl` are
byte-identical copies of the delivered contract files above (verified with
`cmp` and sha256).  `contracts/oracle.py` is the multi-op oracle with an
appended Ascend/native CANN block (`torch_npu`,
`_hgkda_cann_priority_extra_v1.so`); it is **not** copied.  The pure PyTorch
oracle `references/pytorch/oracle.py` carries the same `gen_inputs`/`run`
`special_xlogy_` branch, and `reference.py` mirrors it exactly:

* `gen_inputs(ctx, device)` returns `dict(A=..., B=...)`; `A` is drawn through
  the oracle's positive branch — the delivered oracle includes
  `special_xlogy_` in
  `x = random(s['shape'], OPERATOR in {'log2_', 'log10_', 'xlogy_scalar_tensor', 'special_xlogy_'})`,
  so `A = (torch.randn(shape, generator=gen).abs() + 0.05).to(device, dtype)`;
  when `spec.special` and `numel >= 7` the first seven logical elements of
  `A` are overwritten with `[0., -0., nan, inf, -inf, -1., 1.]`; when
  `spec.strided`, `A` is rebuilt as `base[..., 0]` of a fresh
  `empty((*shape, 2))` backing storage; `B` is a contiguous
  `random(shape, positive=True)` tensor from the **same** generator after
  `A`'s `torch.randn` draw (the `abs() + 0.05` is applied after the draw, so
  the generator state seen by `B` is unchanged).
* `run(A, B)` uses the delivered oracle entry `kwargs['A'].xlogy_(kwargs['B'])`
  and returns the mutated `A` alias; `B` is read-only.

The positive branch for `A` was confirmed against the delivered oracle on CPU:
`special_xlogy_-correctness-0` (`shape [1]`, fp16, seed 1729) yields
`A = 1.17578125`, and `special_xlogy_-correctness-1` yields
`A = 0.0701904296875` (both positive).  The lead confirmed that the delivered
oracle semantics (positive `A`, not raw `randn`) is the intended contract.

## Task contract notes

* **In-place, alias-returning.** `special_xlogy_(A, B)` mutates the logical
  elements of `A` to `special_xlogy(A, B)` and returns an alias of `A`; `A`'s
  shape, dtype, device, strides, storage_offset, `data_ptr` and
  `storage_ptr` are unchanged.
* **`B` read-only.** `B`'s metadata, logical values and storage gaps are never
  modified.  `B` may broadcast to `A`'s shape: `A` is the output shape and
  `B` may be 0-d, per-row, middle-axis or same-shape; like PyTorch in-place
  broadcasting, `B` may not have more dimensions than `A` and every `B`
  dimension must equal the task dimension or be 1.
* **Independent layouts.** `A` and `B` may be independent non-contiguous views
  (gapped `base[..., 0]`, 1-D `base[1::2]`, transpose, slices, permuted
  rank-9 views); only logical elements are touched and storage gaps are
  preserved bitwise for both operands.
* **Special-value precedence (PyTorch `xlogy`).** `y` NaN -> NaN (even when
  `x == 0`); else `x == 0` -> `+0.0` (even when `y` is 0, +/-inf or negative);
  else `x * log(y)`.  Verified pairs: `(0, nan) -> nan`, `(0, 0) -> 0`,
  `(0, inf) -> 0`, `(0, -inf) -> 0`, `(0, negative) -> 0`, `(2, 0) -> -inf`,
  `(-2, 0) -> +inf`, `(3, nan) -> nan`, `(nan, 5) -> nan`, `(2, -1) -> nan`,
  `(inf, 5) -> inf`, `(-inf, 5) -> -inf`, `(1, 5) -> log(5)`,
  `(0.5, 0) -> -inf`.
* **Dtype scope / tolerance.** float16, bfloat16, float32; frozen tolerances
  from `correctness.jsonl` / `timing.jsonl`: fp16/bf16 `atol = rtol = 0.015`,
  fp32 `atol = rtol = 0.0001`, `required_matched_ratio = 1.0`,
  `equal_nan = True`.
* **Edges.** Empty `A` (including with broadcast `B`) is a no-op returning
  `A`; 0-d scalars and 0-d views inside a larger storage are supported;
  current and non-default streams are honoured (ordinary Triton metacall on
  the current stream); repeated calls and allocator pointer reuse must not
  serve stale results.

## FlagGems material (pinned commit)

Repository: `/home/songpl/orca/projects/kda/Ascend-Optimization/development/dependencies/third_party/FlagGems`  
Commit: `28edd388faff9e982e7fbb3a196e54a2eda30e59`  
Pinned op file: `src/flag_gems/ops/special_xlogy.py` (byte-identical to
`provenance/flag_gems_ops_special_xlogy.py`).

| file | sha256 | bytes |
| --- | --- | ---: |
| `provenance/flag_gems_ops_special_xlogy.py` | `205a06cd51e9f7580c203365d573d0332a39bb35892851ace5db07ee735e3fb7` | 1833 |
| `provenance/flag_gems_commit.txt` | `a2caedfe0a96b5c52ecdef957eea154206bfb711a10336877faa35a7d7e20484` | 830 |
| `provenance/upstream_compat.py` | `f5bb15dae3d5ba36fffc1a5f9354cd62695d6a23392beaa7c70208f3f1391847` | 5131 |
| `provenance/flag_gems_baseline_smoke.json` | `6ea271f7213a8cafa8a9d7c5376ffdc4b02b13ae00ea8d5839cba7571b53215f` | 85555 |
| `provenance/flag_gems_src/ops/special_xlogy.py` | `205a06cd51e9f7580c203365d573d0332a39bb35892851ace5db07ee735e3fb7` | 1833 |
| `provenance/flag_gems_src/runtime/backend/__init__.py` | `46c68ebf66b4c58cfa526de10b6830843bcf410933147943c5dab1654ab28f29` | 15296 |
| `provenance/flag_gems_src/runtime/backend/_nvidia/__init__.py` | `171a3d4138305ce1a14295000994460c8a6c6114577da8483765ac643d144c73` | 1153 |
| `provenance/flag_gems_src/utils/pointwise_dynamic.py` | `d2781b6646453cfaa36050a1e7e274ac7cb050780e126e4f893b46b1fdf53f7a` | 77210 |
| `provenance/flag_gems_src/utils/triton_lang_helper.py` | `0618b8f858dc66f20af4f181750525f35d3e04fd394eeefa2cab6a3f64353e65` | 44610 |
| `provenance/flag_gems_src/utils/shape_utils.py` | `57879cc3ac1b4cd2a448089b99a62e46130de318e44caaff7368f1776f203209` | 12901 |
| `provenance/flag_gems_src/utils/codegen_config_utils.py` | `fd470569ef3d87a5ef6ba5044227be8443925316a4c0937a7eae5cd15a63adf1` | 5621 |
| `provenance/flag_gems_src/utils/libentry.py` | `5ab5397d48d9c1a07f39f538644138348e8f61cee03e6feb9b8e0a7ae714e1b4` | 67215 |
| `provenance/flag_gems_src/utils/tensor_wrapper.py` | `ea4a0dbe2493ed9e52e062dc5da41cd94db043fc6ab4b53455626c6f446afdca` | 4439 |
| `provenance/generated_special_xlogy_rank1_bptr_t512.patched.py` | `57df70b8e279f295c2be4a44ab9d5275107fb7147e0acf67b87487e9fe2c7c41` | 6484 |
| `provenance/generated_special_xlogy_rank1_bptr_t512.upstream_unpatched.py` | `19f379016994ed25a46208ade3581099711d123c4fac08bd6a3adeca6b90d9c5` | 6486 |
| `provenance/generated_special_xlogy_rank2_bptr_t512.patched.py` | `05ecfe075ee98583e49cab1f38810eb1d8e26d12f6c2d24d699e7a1ff1c62df5` | 7652 |
| `provenance/generated_special_xlogy_rank2_bptr_t512.upstream_unpatched.py` | `3ea8df2b7ef7fd56f7e67df97132e896eff82f2c9e719e62a5223698bb749265` | 7654 |
| `provenance/generated_special_xlogy_rank3_bptr_t512.patched.py` | `bf18bfbbee92dac9b7690d82088cc61599eeaa96e90e1205cc57bcf442b8cdad` | 8792 |
| `provenance/generated_special_xlogy_rank3_bptr_t512.upstream_unpatched.py` | `c98b86b0de326629b00c396ef03ea7bd1033f6d3d4ddc36d4a2879aba0b5d57f` | 8794 |
| `provenance/cache_snapshot/code_cache/pointwise_dynamic_314e74f1abc74b773214ce0f9b65d54d8a0ad34a3f1464620071e1b4376692e0_special_xlogy_func_kernel_rank_1_bptr_t512.py` | `57df70b8e279f295c2be4a44ab9d5275107fb7147e0acf67b87487e9fe2c7c41` | 6484 |
| `provenance/cache_snapshot/code_cache/pointwise_dynamic_314e74f1abc74b773214ce0f9b65d54d8a0ad34a3f1464620071e1b4376692e0_special_xlogy_func_kernel_rank_2_bptr_t512.py` | `05ecfe075ee98583e49cab1f38810eb1d8e26d12f6c2d24d699e7a1ff1c62df5` | 7652 |
| `provenance/cache_snapshot/code_cache/pointwise_dynamic_314e74f1abc74b773214ce0f9b65d54d8a0ad34a3f1464620071e1b4376692e0_special_xlogy_func_kernel_rank_3_bptr_t512.py` | `bf18bfbbee92dac9b7690d82088cc61599eeaa96e90e1205cc57bcf442b8cdad` | 8792 |

Upstream `flag_gems` cannot be imported standalone in the device venv
(optional `sqlalchemy` missing); with the cached sqlalchemy on `PYTHONPATH`
its `pointwise_dynamic` generated kernel fails to compile under Triton 3.8
(`out0_bptr.type.element_ty`) and its `LibEntry` cache-hit branch is
incompatible with the Triton 3.8 launcher.  `flag_gems_baseline.py` is a
self-contained transcription of the pinned orchestration/generated
kernels/host path with only those two minimal compatibility fixes.
`provenance/upstream_compat.py`, the `generated_*` snapshots and
`provenance/flag_gems_src/` record the exact upstream bytes and the minimal
patch used for diagnostics.  The generated rank-1/2/3 block-pointer kernels
(`special_xlogy_func_kernel_rank_N`, wrapper `special_xlogy_func_wrapper_rank_N`)
were produced on this stack by running the real pinned FlagGems package with
`provenance/upstream_compat.py` applied; the `.patched.py` /
`.upstream_unpatched.py` copies differ only in the store-side
`out0_ptr.type.element_ty` / `out0_bptr.type.element_ty` line (Triton 3.8
compatibility fix).  The NVIDIA extra backend maps to
`triton.language.extra.cuda.libdevice.log` (`_nvidia/__init__.py` +
`runtime/backend/__init__.py`), matching the FlagGems `tl_extra_shim.log`
compute path.

## Baseline pool and cuDNN

`baseline.py` pins the performance baseline pool (`BASELINES`):

1. `native_tensor` — `A.xlogy_(B)` (torch 2.14.1+cu130 Tensor method entry);
2. `native_torch` — `torch.xlogy_(A, B)` (top-level in-place entry);
3. `native_xlogy_out` — `torch.xlogy(A, B, out=A)` (functional entry with
   in-place `out=A`);
4. `native_special_xlogy_out` — `torch.special.xlogy(A, B, out=A)`
   (`torch.special` functional entry with `out=A`);
5. `flag_gems` — pinned FlagGems 28edd388 `special_xlogy_` ->
   `pointwise_dynamic` `special_xlogy_func` full-call adapter.

All four native entries dispatch to the same compiled ATen CUDA in-place kernel
(`at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<...,
at::native::xlogy_kernel_cuda(...)>>`) on the current stream; their Python
call overhead differs on small shapes, so the per-case minimum is used.
`CONTROLS = (native_aten_control,)` times `torch.ops.aten.xlogy_.Tensor` for
transparency but never enters `baseline_ms`.

cuDNN 9.24 is installed but **unavailable** for this operator
(`CUDNN_UNAVAILABLE`): `cudnn_graph.h` defines only
`CUDNN_POINTWISE_LOG = 15`, `CUDNN_POINTWISE_MUL = 1`,
`CUDNN_POINTWISE_CMP_EQ = 300`, `CUDNN_POINTWISE_CMP_NEQ = 301` and
`CUDNN_POINTWISE_BINARY_SELECT = 601` as C/C++ graph pointwise modes; there is
no `CUDNN_POINTWISE_XLOGY` mode and no `cudnnXlogy` API, the
`cudnn`/`cudnn_frontend` Python packages are not installed in the evaluation
venv, and `aten::xlogy_` never dispatches to cuDNN.  A multi-node
`log -> mul -> compare/select` composition is not a cuDNN xlogy primitive and
would need intermediate tensors plus an out-of-place output/copy-back, so it
is not a fair single-primitive baseline.  The CUDA ATen kernel is the
CUDA/cuDNN-class vendor counterpart.  Details are in
`provenance/cudnn-ncu-analysis.md` and `baseline-notes.md`.

Baseline label (identical in `baseline.py`, `task.json` and `eval.py`
`result.json`):

> min(native torch 2.14.1+cu130 A.xlogy_(B), torch.xlogy_(A,B), torch.xlogy(A,B,out=A), torch.special.xlogy(A,B,out=A) ATen CUDA kernel full-calls, FlagGems 28edd388 special_xlogy_ full-call) on RTX 5090 (cuDNN 9.24 has no xlogy pointwise primitive or PyTorch binding)

Reference kind: `rtx5090_best_of_native_xlogy_entries_and_flag_gems_special_xlogy_`.

## Evaluator ledger and contract checks

`eval.py` (schema `special_xlogy__rtx5090.eval/v1`; preflight schema
`special_xlogy__rtx5090.eval.preflight/v1`):

* **18 official** frozen `correctness.jsonl` cases against `reference.py`
  (`A.xlogy_(B)`), with in-place alias/meta, `B` read-only and gap checks.
* **66 supplementary** = 18 official-mirror + 18 fresh-stream (9 representative
  cases x 2 streams, fresh seeds, snapshots queued on the caller stream) + 30
  additional (3 dtypes x 10 groups: 7 layout kinds — empty, scalar, offset,
  transpose, slice2d, permuted3d + rank-9 variant, tail; the B-broadcast /
  strided-B / mixed-layout group with 11 kinds; the alignment sequence
  `(0,1,2,3,4,7,8,15,16,31,32)`; and the special-values/precedence group with
  12 subcases per dtype).
* **8 contract rows**: (1) in-place alias / metadata / A mutation / B
  read-only across 3 dtypes x 3 layouts; (2) repeated calls, no stale cache,
  pointer reuse and cross-dtype pointer reuse, refill + `x==0` precedence after
  refill; (3) strided gap protection for A and B across 3 dtypes x 9 layouts;
  (4) special values and xlogy precedence (required precedence table verified
  analytically against both the device PyTorch reference and the candidate;
  delivered 14-value checker tables through flat / A-strided / B-strided /
  broadcast-B; broadcast-B precedence matrices for per-row and 0-d `B`;
  NaN/inf/signed-inf masks; `+0.0` for the `x == 0` branch); (5) empty tensors
  (including broadcast B) and 0-d scalars / 0-d views inside larger storage;
  (6) storage offsets / non-16-byte-aligned offsets across dtypes; (7)
  non-default streams (alternating streams, ordering trap, fresh stream per
  call, default stream afterwards); (8) baseline sanity — every pool baseline
  passes all 18 official cases with the same checks.
* **Timing**: interleaved full-call timing of candidate, 5 pool baselines and
  1 control; each implementation gets its own mutable `(A, B)` copy and is
  validated before timing; 9 order-rotated rounds of batched CUDA-event
  samples; per-implementation median; per-case `baseline_ms = min` over the
  pool (controls excluded); score = geometric mean of `baseline_ms / cand_ms`
  over the 12 frozen `timing.jsonl` cases.

## Verification evidence

Device python:
`/home/songpl/profiling-survey-experiments/NVIDIA-SOFTMAX-NSYS-NCU-20261106/.venv/bin/python`
(torch 2.14.1+cu130, CUDA 13.0, cuDNN 92400, Triton 3.8.0, NVIDIA GeForce
RTX 5090).

* `eval.py preflight --source starter.py --output /tmp/preflight_special_xlogy_final`
  (re-run after `baseline-notes.md` and the final smoke JSON landed)
  -> `status=PASSED`, **92/92** (official 18/18, supplementary 66/66 =
  18 mirror + 18 fresh-stream + 30 additional, contract 8/8), baseline sanity
  **90/90** (18/18 for each of `native_tensor`, `native_torch`,
  `native_xlogy_out`, `native_special_xlogy_out`, `flag_gems`); the recorded
  `contract_identity` includes `baseline-notes.md` and all provenance files.
  An earlier identical preflight run at `/tmp/preflight_special_xlogy` (before
  `baseline-notes.md` landed) also passed 92/92 + 90/90.
* `eval.py evaluate --source starter.py --output /tmp/eval_special_xlogy`
  (run before `baseline-notes.md`/final smoke JSON landed; `eval.py`,
  `baseline.py` and `flag_gems_baseline.py` were already final, and
  `baseline-notes.md` cites this run) -> `status=PASSED`, correctness 92/92,
  timing 12/12, `full_passed=true`, starter `score = 0.4539` (geo mean;
  starter is deliberately simple and slower than the native baselines on
  small/medium shapes, ~1.0x on the 4096x4096 case).
* Starter smoke (independent of `eval.py`): special precedence table
  (14 required pairs, all dtypes, analytic + reference), delivered 14-value
  tables through flat / A-strided / B-strided / broadcast-B, broadcast/mixed
  layouts (row, 1-element, 3-D last, rows-2d, 0-d, 3-D mid, strided A/B,
  transpose A/B, strided broadcast B), rank-9 strided and rank-9 broadcast B,
  alignment offsets, empty/broadcast-empty/0-d/0-d view, all 18 official
  cases — all passed.

## Task tree hashes (final frozen snapshot)

This table is the final task-file snapshot before `kda_start`; `eval.py`'s
`contract_identity` records `PROVENANCE.md` itself at run time, and the task
snapshot (`task-manifest.json`) created by `kda_start` records the same hashes
(plus the `provenance/` audit copies).

| file | sha256 | bytes |
| --- | --- | ---: |
| `baseline.py` | `fede5fb9c8420f76f3069d8a67887c8c1557a797e2d51e94d7c44709a060757f` | 10233 |
| `correctness.jsonl` | `5bd319a9bee13d804cd504550c4d6c5afd8ba4afd22e4f105bf26c5ce782ddf2` | 4409 |
| `definition.json` | `44161f6c5c9d6ea3106d092a35564e26e324eff07de003758809af46b2984be9` | 426 |
| `eval.py` | `f5493fa8d53fafa063de36f906599e46eb37319ac70939dadc194809db9e2c4c` | 89568 |
| `flag_gems_baseline.py` | `cd301d64575275f6aaa7964d6add225b4e5d3b60ee9992b7376ae472bad4d040` | 42074 |
| `reference.py` | `4eaca0c294b965bada26a7e032f37ec6d4b5d2184e167cfa26ef243978db188d` | 3180 |
| `starter.py` | `68ae2ca718f8bbeb78950c0dc949f4e177276814df0a506e42475502bcc5f431` | 9243 |
| `task.json` | `87a89dae354879f6abee343cc9ebba1f70922c018a02be841e2f9f91261a7ca2` | 1382 |
| `timing.jsonl` | `a1e6ba7e53090b6ded9d5fdb157f84126e5604cb654284a5153b1b2f3e48ea47` | 2504 |
| `baseline-notes.md` | `050913d3cd9f7cdb0cb28b57899a4cfb6b38c2dcc26826f1b98a785c74e26700` | 21793 |
| `PROVENANCE.md` | (self; hash omitted because it records this table) | — |

`provenance/` artifacts are hashed in the tables above;
`provenance/__pycache__/` is excluded by `task.json` `snapshot.exclude`.
`eval.py`'s `contract_identity` records `definition.json`, `reference.py`,
`correctness.jsonl`, `timing.jsonl`, `baseline.py`, `flag_gems_baseline.py`,
`eval.py`, `task.json`, `starter.py`, `baseline-notes.md`, `PROVENANCE.md`,
`provenance/flag_gems_ops_special_xlogy.py`, `provenance/upstream_compat.py`,
`provenance/generated_special_xlogy_rank{1,2,3}_bptr_t512.patched.py`,
`provenance/flag_gems_commit.txt`, `provenance/flag_gems_baseline_smoke.json`
and `provenance/cudnn-ncu-analysis.md` (only files that exist at run time).

## Notes

- The trusted task snapshot is created by `kda_start`; `task-manifest.json` in each run records the same hashes.
- Scores are comparable only within reference kind
  `rtx5090_best_of_native_xlogy_entries_and_flag_gems_special_xlogy_` and the
  same RTX 5090 device/harness snapshot.
- `eval.py` does not import `flag_gems`; the FlagGems baseline is the
  self-contained transcription in `flag_gems_baseline.py`, and torch dispatch
  is untouched.
