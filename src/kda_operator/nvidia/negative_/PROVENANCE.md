# Provenance: `negative_` RTX 5090 trusted task

## Delivered operator material (frozen distribution 0.9.1)

Distribution root: `/home/songpl/.local/share/hgkda-kernel-design-web/distributions/0.9.1/894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f/operators/negative_`

| artifact | sha256 |
| --- | --- |
| `contracts/definition.json` | `22960304add7c4a937e6c780ae1ee51c277c3b71e583f6d994ca7c167460f294` |
| `contracts/correctness.jsonl` | `8429d98ae12dae40443349aac551656d942daedc3269b725594397e51e63a3e8` |
| `contracts/timing.jsonl` | `059f29c4ef35de5557b05002367e9f1b1e1b79cc34eafa1168b1a16c0540aa81` |
| `contracts/oracle.py` | `cbc5df563b9950be4dec9ec3fa43e18e2cd922cead05c4fb6e07a0bd6ca9003f` |
| `versions/independent_strict/retained/kernel.py` | `a3c2c0641053bd2da97f548b8124d5e550a0a418dae3fa3512e14cc18007a0ad` |

The task's `definition.json`, `correctness.jsonl` and `timing.jsonl` are byte-identical copies of the delivered contract files above. `reference.py` reproduces the delivered oracle's `gen_inputs` (including the `numel >= 7` special-value guard and `base[..., 0]` strided layout) and uses the delivered oracle entry `A.neg_()`.

## FlagGems material (pinned commit)

Repository: `/home/songpl/orca/projects/kda/Ascend-Optimization/development/dependencies/third_party/FlagGems`  
Commit: `28edd388faff9e982e7fbb3a196e54a2eda30e59`

| file | sha256 |
| --- | --- |
| `src/flag_gems/ops/negative_.py` | `b05ec46cb0d95ec9491863132d6630715557767ccd5367be82153edd424339d9` |
| `src/flag_gems/ops/neg.py` | `4e03497e4dbcc8bf479eda69f6338a4f89308b7a4ef27ce4404333fbe478e689` |
| `src/flag_gems/ops/negative.py` | `06b21e2fbe7d5f1ed807e899fa6630fb1570b3c2d3008f0a1ffbcddf6bec1505` |
| `src/flag_gems/utils/pointwise_dynamic.py` | `d2781b6646453cfaa36050a1e7e274ac7cb050780e126e4f893b46b1fdf53f7a` |
| `src/flag_gems/utils/shape_utils.py` | `57879cc3ac1b4cd2a448089b99a62e46130de318e44caaff7368f1776f203209` |
| `src/flag_gems/utils/codegen_config_utils.py` | `fd470569ef3d87a5ef6ba5044227be8443925316a4c0937a7eae5cd15a63adf1` |
| `src/flag_gems/utils/libentry.py` | `5ab5397d48d9c1a07f39f538644138348e8f61cee03e6feb9b8e0a7ae714e1b4` |
| `src/flag_gems/utils/tensor_wrapper.py` | `ea4a0dbe2493ed9e52e062dc5da41cd94db043fc6ab4b53455626c6f446afdca` |
| `src/flag_gems/runtime/backend/__init__.py` | `46c68ebf66b4c58cfa526de10b6830843bcf410933147943c5dab1654ab28f29` |

Upstream `flag_gems` cannot be imported standalone in the device venv (optional `sqlalchemy` missing); with the cached sqlalchemy on `PYTHONPATH` its `pointwise_dynamic` generated kernel fails to compile under Triton 3.8 (`out0_bptr.type.element_ty`) and its `LibEntry` cache-hit branch is incompatible with the Triton 3.8 launcher. `flag_gems_baseline.py` is a self-contained transcription of the pinned orchestration/generated kernels/host path with only those two minimal compatibility fixes. `provenance/upstream_compat.py`, `provenance/generated_*` and `provenance/flag_gems_src/` record the exact upstream bytes and the minimal patch used for diagnostics.

## Task tree hashes

| file | sha256 | bytes |
| --- | --- | ---: |
| `baseline-notes.md` | `6dd53692fbcc1e9b7be4ec1ca80e1101ed37f1d1d4841bc991276276a10a8b70` | 10914 |
| `baseline.py` | `f20208a759dae28f4314e8f8cdfe39da8c33cca053fd7021a522693e3f2a91b8` | 7077 |
| `correctness.jsonl` | `8429d98ae12dae40443349aac551656d942daedc3269b725594397e51e63a3e8` | 4319 |
| `definition.json` | `22960304add7c4a937e6c780ae1ee51c277c3b71e583f6d994ca7c167460f294` | 322 |
| `eval.py` | `5c4c0c42864cf3aec0c1b3dc47ccbc44357fd615c7c57c3cb03e6aee52f0eb27` | 69827 |
| `flag_gems_baseline.py` | `49a429e0f1f35d7346ad0a8f3005515fabcd20342b40ee8768b7c2abe1f1a7bd` | 36833 |
| `provenance/cache_snapshot/code_cache/pointwise_dynamic_25c4efd69bf84343fc143c370796651f04882990cc3f7ff57ad467c1378e432c_neg_func_kernel_rank_1_bptr_t512.py` | `7add09b239b32d34d11f0fdfe468bcf022463425e126ca678ee765ba060243af` | 4683 |
| `provenance/flag_gems_generated_neg_rank1.py` | `4bd536a6162fd4010c223a765b0a0e5908d70847f2e41fe429c83a14cda1e2a6` | 4685 |
| `provenance/flag_gems_ops_neg.py` | `4e03497e4dbcc8bf479eda69f6338a4f89308b7a4ef27ce4404333fbe478e689` | 941 |
| `provenance/flag_gems_ops_negative.py` | `06b21e2fbe7d5f1ed807e899fa6630fb1570b3c2d3008f0a1ffbcddf6bec1505` | 1993 |
| `provenance/flag_gems_ops_negative_.py` | `b05ec46cb0d95ec9491863132d6630715557767ccd5367be82153edd424339d9` | 1042 |
| `provenance/flag_gems_src/ops/neg.py` | `4e03497e4dbcc8bf479eda69f6338a4f89308b7a4ef27ce4404333fbe478e689` | 941 |
| `provenance/flag_gems_src/ops/negative_.py` | `b05ec46cb0d95ec9491863132d6630715557767ccd5367be82153edd424339d9` | 1042 |
| `provenance/flag_gems_src/runtime/backend_init.py` | `46c68ebf66b4c58cfa526de10b6830843bcf410933147943c5dab1654ab28f29` | 15296 |
| `provenance/flag_gems_src/utils/codegen_config_utils.py` | `fd470569ef3d87a5ef6ba5044227be8443925316a4c0937a7eae5cd15a63adf1` | 5621 |
| `provenance/flag_gems_src/utils/libentry.py` | `5ab5397d48d9c1a07f39f538644138348e8f61cee03e6feb9b8e0a7ae714e1b4` | 67215 |
| `provenance/flag_gems_src/utils/pointwise_dynamic.py` | `d2781b6646453cfaa36050a1e7e274ac7cb050780e126e4f893b46b1fdf53f7a` | 77210 |
| `provenance/flag_gems_src/utils/shape_utils.py` | `57879cc3ac1b4cd2a448089b99a62e46130de318e44caaff7368f1776f203209` | 12901 |
| `provenance/flag_gems_src/utils/tensor_wrapper.py` | `ea4a0dbe2493ed9e52e062dc5da41cd94db043fc6ab4b53455626c6f446afdca` | 4439 |
| `provenance/generated_neg_rank1_bptr_t512.patched.py` | `7add09b239b32d34d11f0fdfe468bcf022463425e126ca678ee765ba060243af` | 4683 |
| `provenance/generated_neg_rank1_bptr_t512.upstream_unpatched.py` | `4bd536a6162fd4010c223a765b0a0e5908d70847f2e41fe429c83a14cda1e2a6` | 4685 |
| `provenance/generated_neg_rank2_bptr_t512.patched.py` | `33e42d9012e89704fc5fab2ab5db9b13254771984b173ecb1fe6e19537d8bbfb` | 5593 |
| `provenance/generated_neg_rank2_bptr_t512.upstream_unpatched.py` | `22b6cb7af5a98d5471e95fdff0c75ab2c8770f54f61d30d5aadc55dc24dd4174` | 5595 |
| `provenance/generated_neg_rank3_bptr_t512.patched.py` | `ad5eb5f3948b2fb1473a23e2cc4ca5dbeefbefdcee2cc0de3bace95d07e668c7` | 6484 |
| `provenance/generated_neg_rank3_bptr_t512.upstream_unpatched.py` | `3efe3a9af879b39c7630a973ea2858635c340c16c048a78dfeac806980a0b9a6` | 6486 |
| `provenance/upstream_compat.py` | `f29a768198bebc7ef0af74b34da73aafcb28da7af65be3a0577eb4104df47af4` | 4840 |
| `reference.py` | `0eafb1f9a4f8ca4ecf53c1f4ea2b3996a4f7a8e9d5c15c02630f8f2f35b35de7` | 1952 |
| `starter.py` | `2eac4b4c1fb04a987993be025a760108c16ed1f30b29a46db8a828f94096c4df` | 5306 |
| `task.json` | `a0442ee2bb49dccd9dc405b0c7b232c1916b26870e4b09b2f51a5b17c78d0ce6` | 1295 |
| `timing.jsonl` | `059f29c4ef35de5557b05002367e9f1b1e1b79cc34eafa1168b1a16c0540aa81` | 2444 |

## Notes

- The trusted task snapshot is created by `kda_start`; `task-manifest.json` in each run records the same hashes.
- `baseline.py` pins the performance baseline pool: native `A.neg_()`, native `torch.neg_(A)` (same ATen CUDA kernel, different Python entry) and the FlagGems 28edd388 adapter. cuDNN 9.24 exposes only the C/C++ graph `CUDNN_POINTWISE_NEG` mode, no callable/PyTorch `negative_`/`neg_` API; it is recorded as unavailable.
- Scores are comparable only within reference kind `rtx5090_best_of_native_tensor_neg_torch_neg_and_flag_gems_negative_` and the same RTX 5090 device/harness snapshot.
