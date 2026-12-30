# Provenance: `log2_` RTX 5090 trusted task

## Delivered operator material (frozen distribution 0.9.1)

Distribution root: `/home/songpl/.local/share/hgkda-kernel-design-web/distributions/0.9.1/894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f/operators/log2_`

| artifact | sha256 |
| --- | --- |
| `contracts/definition.json` | `cb9ae529126dad3176292d7302d024ae77ee7b4e3d2f40ac2f903dbb5900e061` |
| `contracts/correctness.jsonl` | `c82673a347d67a01fad3492e65c0088abb8911c17a691b6be9b7ae33f5ba2074` |
| `contracts/timing.jsonl` | `c69457839d9d658c0d330da64a13a4a6c681bb8fbb1c4364fbbc577dd081ef23` |
| `contracts/oracle.py` | `14e7e47a7430df3bd2ce7c00705a6e41507ad448291ef220bd0684275e3cf7f6` |
| `versions/independent_strict/retained/kernel.py` | `d5d57abf6a2cf5d7f7918de636177653a50f90a1d508e60a6f4b0381203542cb` |
| `checks/check_semantics_pytorch.py` | `e80eb5ee9c5d9bfe7f2f9c88f9b116d5eb958f47034c68f224d418e025068e91` |

The task's `definition.json`, `correctness.jsonl` and `timing.jsonl` are byte-identical copies of the delivered contract files above. `reference.py` reproduces the delivered oracle's `gen_inputs` (positive `abs(randn)+0.05` bulk, `numel >= 7` special-value guard `[0., -0., nan, inf, -inf, -1., 1.]`, strided view `base[..., 0]` of a `(*shape, 2)` backing storage) and uses the delivered oracle entry `A.log2_()`; it is the correctness oracle only, never the performance denominator.

## FlagGems material (pinned commit)

Repository: `/home/songpl/orca/projects/kda/Ascend-Optimization/development/dependencies/third_party/FlagGems`  
Commit: `28edd388faff9e982e7fbb3a196e54a2eda30e59` (working tree clean at copy time)

| file | sha256 |
| --- | --- |
| `src/flag_gems/ops/log2.py` (`provenance/flag_gems_ops_log2.py`) | `39edc048a19c4dcc7e77c1d67edbb7fcc41e3da6d52bf86cf6b1a78cc53daf0f` |
| `src/flag_gems/utils/pointwise_dynamic.py` | `d2781b6646453cfaa36050a1e7e274ac7cb050780e126e4f893b46b1fdf53f7a` |
| `src/flag_gems/utils/shape_utils.py` | `57879cc3ac1b4cd2a448089b99a62e46130de318e44caaff7368f1776f203209` |
| `src/flag_gems/utils/codegen_config_utils.py` | `fd470569ef3d87a5ef6ba5044227be8443925316a4c0937a7eae5cd15a63adf1` |
| `src/flag_gems/utils/tensor_wrapper.py` | `ea4a0dbe2493ed9e52e062dc5da41cd94db043fc6ab4b53455626c6f446afdca` |
| `src/flag_gems/utils/libentry.py` | `5ab5397d48d9c1a07f39f538644138348e8f61cee03e6feb9b8e0a7ae714e1b4` |
| `src/flag_gems/runtime/backend/__init__.py` | `46c68ebf66b4c58cfa526de10b6830843bcf410933147943c5dab1654ab28f29` |

Upstream `flag_gems` cannot be imported standalone in the device venv (missing optional `sqlalchemy`); with a cached sqlalchemy on `PYTHONPATH` its `pointwise_dynamic` generated kernel fails to compile under Triton 3.8 (`out0_bptr.type.element_ty`) and its `LibEntry` cache-hit branch is incompatible with the Triton 3.8 launcher. `flag_gems_baseline.py` is a self-contained transcription of the pinned orchestration/generated kernels/host path with only those two minimal compatibility fixes. `provenance/generated_log2_rank{1,2,3}_bptr_t512.patched.py` record the exact generated source materialized by the adapter (the store-side `out0_ptr.type.element_ty` line is the Triton-3.8 fix).

## Task tree hashes

| file | sha256 | bytes |
| --- | --- | ---: |
| `baseline-notes.md` | (see final task snapshot) | |
| `baseline.py` | `eb1ac487ee25b108631c4328793dd5fa6bfc5fffd360b2478b9a452ec0299a1f` | 7886 |
| `correctness.jsonl` | `c82673a347d67a01fad3492e65c0088abb8911c17a691b6be9b7ae33f5ba2074` | 4319 |
| `definition.json` | `cb9ae529126dad3176292d7302d024ae77ee7b4e3d2f40ac2f903dbb5900e061` | 322 |
| `eval.py` | `56f818aa73e32c8d86da82455ab7a1b54c630a93eed720565ff9eb78028b7272` | 69228 |
| `flag_gems_baseline.py` | `12ee2dd16dc2513dbddc0cb6eb53729fc72762252682fb76478bf5f5d3df0541` | 36688 |
| `reference.py` | `2caf457a73bba99a50cd71225f32ca04a7e450097b285e6fa06f5f9912bce2a5` | 1956 |
| `starter.py` | `da41bc0f58a3b2ae3e740d22b2b487c3905b433d4a13719ff8a7873a680e1ac4` | 5517 |
| `task.json` | `74862b6029861fb281d8413be0d20c3404c1683f70f6fa7cf97ce057b831083e` | 1308 |
| `timing.jsonl` | `c69457839d9d658c0d330da64a13a4a6c681bb8fbb1c4364fbbc577dd081ef23` | 2444 |
| `provenance/flag_gems_ops_log2.py` | `39edc048a19c4dcc7e77c1d67edbb7fcc41e3da6d52bf86cf6b1a78cc53daf0f` | 1080 |
| `provenance/upstream_compat.py` | `f29a768198bebc7ef0af74b34da73aafcb28da7af65be3a0577eb4104df47af4` | 4840 |
| `provenance/generated_log2_rank1_bptr_t512.patched.py` | `4794f97cfbd56929b39e4cc47bf0bf77771c44b30863d487cd1a6e1da8f2cdf7` | 2898 |
| `provenance/generated_log2_rank2_bptr_t512.patched.py` | `4ea8b5a245aa911f8d5133df750cfe7eb52bae35d74c010cf5fef3fce8021b65` | 3641 |
| `provenance/generated_log2_rank3_bptr_t512.patched.py` | `92bbd0e5ebe49c4175772312fecf3cbe5149ad8cffe9c7e4eb08aa0e1bdc3288` | 4408 |

## Notes

- The trusted task snapshot is created by `kda_start`; `task-manifest.json` in each run records the same hashes.
- `baseline.py` pins the performance baseline pool: native `A.log2_()` and `torch.log2_(A)` (same ATen CUDA kernel, Python entry variants) and the FlagGems 28edd388 adapter. cuDNN 9.24 exposes no callable/PyTorch `log2_` API (only C/C++ graph pointwise mode enums); it is recorded as unavailable in `baseline.py`, `baseline-notes.md` and every `result.json`.
- The diagnostic control `torch.ops.aten.log2_` is timed but never enters `baseline_ms`.
- Scores are comparable only within reference kind `rtx5090_best_of_native_tensor_log2_torch_log2_and_flag_gems_log2_` and the same RTX 5090 device/harness snapshot.
