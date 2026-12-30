# Provenance: `subtract_` RTX 5090 trusted task

## Delivered operator material (frozen distribution 0.9.1)

Distribution root: `/home/songpl/.local/share/hgkda-kernel-design-web/distributions/0.9.1/894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f/operators/subtract_`

| artifact | sha256 |
| --- | --- |
| `contracts/definition.json` | `5eb112cf822fd1faeac69854dabce68e58e780d06d3e722e7bdfae5121a4a694` |
| `contracts/correctness.jsonl` | `32bfb2bf3c1e372a1c5a2c268ba4e2d6e0fd5886746e749f0b2ab76985f7035a` |
| `contracts/timing.jsonl` | `86e1bf2349551f29a9c97b2d77f00dc064c98455685542f68b21f3cde42a3a1c` |
| `contracts/oracle.py` | `cc544c1bec61a1270da88d9d422f59625759a8095e7cd332cbb91fa74bc6ff90` |

The task's `definition.json`, `correctness.jsonl` and `timing.jsonl` are
byte-identical copies of the delivered contract files above (verified with
`cmp` and sha256).  `reference.py` reproduces the delivered oracle's
`gen_inputs` `subtract_` branch exactly: `x = torch.randn(shape)` cast to the
case dtype with a seeded CPU generator, special 7-value edge overwrite
(`[0., -0., nan, inf, -inf, -1., 1.]`) when `numel >= 7`, `base[..., 0]`
strided rebuild of a `(*shape, 2)` backing storage, `B = random(s['shape'])`
from the same generator, and `alpha = 0.5`; its `run(A, B, *, alpha=1)` uses
the delivered oracle entry `kwargs['A'].sub_(kwargs['B'], alpha=kwargs['alpha'])`.
The delivered `oracle.py` is a multi-op file that also carries Ascend/native
CANN code (`torch_npu`, `_hgkda_cann_priority_v1.so`) and is **not** copied.

## FlagGems material (pinned commit)

Repository: `/home/songpl/orca/projects/kda/Ascend-Optimization/development/dependencies/third_party/FlagGems`  
Commit: `28edd388faff9e982e7fbb3a196e54a2eda30e59`

| file | sha256 |
| --- | --- |
| `src/flag_gems/ops/subtract_.py` | `a1f7cad4179e9ac58e6a53f3a8f3faf94380ac0f93acf2ba0c0c03c13c34cb56` |
| `src/flag_gems/ops/sub.py` | `22a5090a9639902eb3f692914b610c5f377610c65b92822ca31ae42b8741dc6e` |
| `src/flag_gems/utils/pointwise_dynamic.py` | `d2781b6646453cfaa36050a1e7e274ac7cb050780e126e4f893b46b1fdf53f7a` |
| `src/flag_gems/utils/shape_utils.py` | `57879cc3ac1b4cd2a448089b99a62e46130de318e44caaff7368f1776f203209` |
| `src/flag_gems/utils/codegen_config_utils.py` | `fd470569ef3d87a5ef6ba5044227be8443925316a4c0937a7eae5cd15a63adf1` |
| `src/flag_gems/utils/libentry.py` | `5ab5397d48d9c1a07f39f538644138348e8f61cee03e6feb9b8e0a7ae714e1b4` |
| `src/flag_gems/utils/tensor_wrapper.py` | `ea4a0dbe2493ed9e52e062dc5da41cd94db043fc6ab4b53455626c6f446afdca` |
| `src/flag_gems/runtime/backend/__init__.py` | `46c68ebf66b4c58cfa526de10b6830843bcf410933147943c5dab1654ab28f29` |

Upstream `flag_gems` cannot be imported standalone in the device venv
(optional `sqlalchemy` missing); with the cached sqlalchemy on `PYTHONPATH`
its `pointwise_dynamic` generated kernel fails to compile under Triton 3.8
(`out0_bptr.type.element_ty`) and its `LibEntry` cache-hit branch is
incompatible with the Triton 3.8 launcher.  `flag_gems_baseline.py` is a
self-contained transcription of the pinned orchestration/generated
kernels/host path with only those two minimal compatibility fixes.
`provenance/upstream_compat.py`, `provenance/generated_*` and
`provenance/flag_gems_src/` record the exact upstream bytes and the minimal
patch used for diagnostics.

The generated rank-1/2/3 block-pointer kernels (`sub_func_kernel_rank_N`,
wrapper `sub_func_wrapper_rank_N`) were produced on this stack by running the
real pinned FlagGems package with `provenance/upstream_compat.py` applied
(rank-1 via a contiguous `[64]` case, rank-2 and rank-3 via broadcast cases
`[8,16]<- [16]` and `[4,3,5] <- [5]`).  The raw on-disk generated files are
preserved under `provenance/cache_snapshot/code_cache/`; the
`.patched.py` / `.upstream_unpatched.py` copies differ only in the
store-side `out0_ptr.type.element_ty` / `out0_bptr.type.element_ty` line
(Triton 3.8 compatibility fix).  `flag_gems_baseline.py`'s generated kernel
source is byte-identical to the `.patched.py` kernel body (apart from the
`@libentry()` decorator replaced by the `_LibEntryLauncher` shim) and its
wrapper source matches the generated wrapper apart from the module import
header.

## Task tree hashes

| file | sha256 | bytes |
| --- | --- | ---: |
| `baseline-notes.md` | `d00b62d1287d69b70a84da02518d3b9c9795584633127141fcf8e7e82be5a651` | 13494 |
| `baseline.py` | `c9d5f7c7f9d4926323635c2e9cdc397317b7c9e3e4cb27302b5810e4ff265cf9` | 7812 |
| `correctness.jsonl` | `32bfb2bf3c1e372a1c5a2c268ba4e2d6e0fd5886746e749f0b2ab76985f7035a` | 4319 |
| `definition.json` | `5eb112cf822fd1faeac69854dabce68e58e780d06d3e722e7bdfae5121a4a694` | 537 |
| `eval.py` | `b3ee0612725886631165118097f044b85882e507eafb503679cf202107512146` | 79018 |
| `flag_gems_baseline.py` | `890f8fadb681a7af7eefd61e87d8ce4874c477eced7a9bac35e3112055761345` | 39995 |
| `provenance/cache_snapshot/code_cache/pointwise_dynamic_14d6166df582cc96a0b832e60cf1354933938e6d02779e6deff3b1aa9ec249dc_sub_func_kernel_rank_1_bptr_t512.py` | `a8717fffd251031769f6105ceaa80c9cf273e7c0e3e58539b289173b822e6ae7` | 5824 |
| `provenance/cache_snapshot/code_cache/pointwise_dynamic_14d6166df582cc96a0b832e60cf1354933938e6d02779e6deff3b1aa9ec249dc_sub_func_kernel_rank_2_bptr_t512.py` | `0d8add28aa9ec859ce2a390606c196398c791f790d7db312d628fe8a0872248a` | 6992 |
| `provenance/cache_snapshot/code_cache/pointwise_dynamic_14d6166df582cc96a0b832e60cf1354933938e6d02779e6deff3b1aa9ec249dc_sub_func_kernel_rank_3_bptr_t512.py` | `fcacaae8d90a87b0b9348499b4163c1e64f42154cfe4e5a991c9da7f8652516f` | 8132 |
| `provenance/flag_gems_ops_sub.py` | `22a5090a9639902eb3f692914b610c5f377610c65b92822ca31ae42b8741dc6e` | 4048 |
| `provenance/flag_gems_ops_subtract_.py` | `a1f7cad4179e9ac58e6a53f3a8f3faf94380ac0f93acf2ba0c0c03c13c34cb56` | 1111 |
| `provenance/flag_gems_src/ops/sub.py` | `22a5090a9639902eb3f692914b610c5f377610c65b92822ca31ae42b8741dc6e` | 4048 |
| `provenance/flag_gems_src/ops/subtract_.py` | `a1f7cad4179e9ac58e6a53f3a8f3faf94380ac0f93acf2ba0c0c03c13c34cb56` | 1111 |
| `provenance/flag_gems_src/runtime/backend_init.py` | `46c68ebf66b4c58cfa526de10b6830843bcf410933147943c5dab1654ab28f29` | 15296 |
| `provenance/flag_gems_src/utils/codegen_config_utils.py` | `fd470569ef3d87a5ef6ba5044227be8443925316a4c0937a7eae5cd15a63adf1` | 5621 |
| `provenance/flag_gems_src/utils/libentry.py` | `5ab5397d48d9c1a07f39f538644138348e8f61cee03e6feb9b8e0a7ae714e1b4` | 67215 |
| `provenance/flag_gems_src/utils/pointwise_dynamic.py` | `d2781b6646453cfaa36050a1e7e274ac7cb050780e126e4f893b46b1fdf53f7a` | 77210 |
| `provenance/flag_gems_src/utils/shape_utils.py` | `57879cc3ac1b4cd2a448089b99a62e46130de318e44caaff7368f1776f203209` | 12901 |
| `provenance/flag_gems_src/utils/tensor_wrapper.py` | `ea4a0dbe2493ed9e52e062dc5da41cd94db043fc6ab4b53455626c6f446afdca` | 4439 |
| `provenance/generated_sub_rank1_bptr_t512.patched.py` | `a8717fffd251031769f6105ceaa80c9cf273e7c0e3e58539b289173b822e6ae7` | 5824 |
| `provenance/generated_sub_rank1_bptr_t512.upstream_unpatched.py` | `5b83ea9dcf88b4af309df10bce4ea093377c4240aafefbeb9a3623dfccff49ff` | 5826 |
| `provenance/generated_sub_rank2_bptr_t512.patched.py` | `0d8add28aa9ec859ce2a390606c196398c791f790d7db312d628fe8a0872248a` | 6992 |
| `provenance/generated_sub_rank2_bptr_t512.upstream_unpatched.py` | `94d0f726dcbb009ac12b2fb923cf760aaf414c983559e09907a0441d748adca1` | 6994 |
| `provenance/generated_sub_rank3_bptr_t512.patched.py` | `fcacaae8d90a87b0b9348499b4163c1e64f42154cfe4e5a991c9da7f8652516f` | 8132 |
| `provenance/generated_sub_rank3_bptr_t512.upstream_unpatched.py` | `79f3e03986e39cdc3604ad377ecbc5d2162e7045246641b1062a9c2c6c8dbb58` | 8134 |
| `provenance/upstream_compat.py` | `f29a768198bebc7ef0af74b34da73aafcb28da7af65be3a0577eb4104df47af4` | 4840 |
| `reference.py` | `c57f4e1e8a817d70976133174598e6bf06b372ddaceb0c3f751b9a0b1c5d07c5` | 2411 |
| `starter.py` | `315b3478a6fa69e24d4e2fab15654cf3f8666360d65ac3d3e69078d9ba6f0e1d` | 8351 |
| `task.json` | `d8ffb9dc3b4dfe6122b943239b7dcab496a531f71c91bbe91a87d9cc45c2418b` | 1364 |
| `timing.jsonl` | `86e1bf2349551f29a9c97b2d77f00dc064c98455685542f68b21f3cde42a3a1c` | 2444 |

## Notes

- The trusted task snapshot is created by `kda_start`; `task-manifest.json` in each run records the same hashes.
- `baseline.py` pins the performance baseline pool: native `A.sub_(B, alpha=alpha)`,
  native `torch.subtract(A, B, alpha=alpha, out=A)` (functional in-place
  `out=A`; torch 2.14.1 has no `torch.subtract_` attribute) and the FlagGems
  28edd388 adapter. cuDNN 9.24 exposes only the C/C++ graph `CUDNN_POINTWISE_SUB`
  mode, no callable/PyTorch `subtract_`/`sub_` API; it is recorded as unavailable.
- `eval.py` supplementary ledger: 18 official-mirror + 18 fresh-stream + 30
  additional = 66 rows; contract checks 8 rows (adapted from `negative_` to
  also verify read-only `B`, B-broadcast shapes and mixed strided layouts);
  baseline sanity 3 baselines x 18 official cases = 54 rows.
- Scores are comparable only within reference kind `rtx5090_best_of_native_tensor_sub_torch_subtract_and_flag_gems_subtract_` and the same RTX 5090 device/harness snapshot.
