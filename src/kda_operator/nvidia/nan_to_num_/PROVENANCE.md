# Provenance: `nan_to_num_` RTX 5090 trusted task

## Delivered operator material (frozen distribution 0.9.1)

Distribution root: `/home/songpl/.local/share/hgkda-kernel-design-web/distributions/0.9.1/894f42df5a5d3497e12e123d0fbafe17581cc2724a59b9e09686647278e5615f/operators/nan_to_num_`

| artifact | sha256 |
| --- | --- |
| `contracts/definition.json` | `0f70431707838658b5c1a9de4186316b7897e43e1828dc1afbee84d93c2af9c9` |
| `contracts/correctness.jsonl` | `c9afbe9c437bde28b629a12861dbe625f534c6453248d94baff9c922323c0aaa` |
| `contracts/timing.jsonl` | `524c405b75deedd90d51e792f93a9474bd8e9fab4243cdd4e97ed8e089a6ec3d` |
| `contracts/oracle.py` | `ffdc1f14e5cd6781c3f42e44e65f074451b201a21cf5426a102d6df9b8b54ef3` |
| `contracts/relocation.json` | `f6480c526a513164b6421645fe9a4019892f50f2e5564925d7c01153219703a3` |
| `manifest.json` | `d61c223b2c3ce65b366c7306d89093df3445fccd7b1a995b6c7f6d6b45b53804` |
| `versions/independent_strict/retained/kernel.py` | `8db3017f41401d6eaa16584fca0ae77b27022244ceeea14e3afbf0e40c4000c3` |
| `evidence/retained/supplementary.json` | `d410a2504b3f6ddc49f9250ec4220539f40cb1897d931631d4b6785618143cda` |
| `checks/check_semantics_pytorch.py` | `e80eb5ee9c5d9bfe7f2f9c88f9b116d5eb958f47034c68f224d418e025068e91` |

The task's `definition.json`, `correctness.jsonl` and `timing.jsonl` are
byte-identical copies of the delivered contract files above.  `reference.py`
reproduces the delivered oracle's `gen_inputs` (randn + seed; the `numel >= 7`
special-value guard `[0., -0., nan, inf, -inf, -1., 1.]`; strided view
`base[..., 0]` of a `(*shape, 2)` backing storage) and uses the delivered
oracle entry `A.nan_to_num_(nan, posinf, neginf)`; it is the correctness oracle
only, never the performance denominator.

## FlagGems material (pinned commit)

Repository: `/home/songpl/orca/projects/kda/Ascend-Optimization/development/dependencies/third_party/FlagGems`
Commit: `28edd388faff9e982e7fbb3a196e54a2eda30e59` (working tree clean at copy time)

| file | sha256 |
| --- | --- |
| `src/flag_gems/ops/nan_to_num_.py` (`provenance/flag_gems_ops_nan_to_num_.py`) | `7f1caadc9745c8404d01f6b7c445f66689f69304a7dbe9c5995e1072ce32bad8` |
| `src/flag_gems/ops/nan_to_num.py` (`provenance/flag_gems_ops_nan_to_num.py`) | `3172f72fb0a68bcd095ae9309d63173570c783e7294e6c5012b860b8cda8a83c` |
| `src/flag_gems/utils/pointwise_dynamic.py` | `d2781b6646453cfaa36050a1e7e274ac7cb050780e126e4f893b46b1fdf53f7a` |
| `src/flag_gems/utils/shape_utils.py` | `57879cc3ac1b4cd2a448089b99a62e46130de318e44caaff7368f1776f203209` |
| `src/flag_gems/utils/codegen_config_utils.py` | `fd470569ef3d87a5ef6ba5044227be8443925316a4c0937a7eae5cd15a63adf1` |
| `src/flag_gems/utils/tensor_wrapper.py` | `ea4a0dbe2493ed9e52e062dc5da41cd94db043fc6ab4b53455626c6f446afdca` |
| `src/flag_gems/utils/libentry.py` | `5ab5397d48d9c1a07f39f538644138348e8f61cee03e6feb9b8e0a7ae714e1b4` |
| `src/flag_gems/utils/triton_lang_helper.py` | `0618b8f858dc66f20af4f181750525f35d3e04fd394eeefa2cab6a3f64353e65` |
| `src/flag_gems/runtime/backend/__init__.py` | `46c68ebf66b4c58cfa526de10b6830843bcf410933147943c5dab1654ab28f29` |

Upstream `flag_gems` cannot be imported standalone in the device venv (missing
optional `sqlalchemy`); with a cached sqlalchemy on `PYTHONPATH` its
`pointwise_dynamic` generated kernel fails to compile under Triton 3.8
(`out0_bptr.type.element_ty`) and its `LibEntry` cache-hit branch is
incompatible with the Triton 3.8 launcher.  `flag_gems_baseline.py` is a
self-contained transcription of the pinned orchestration/generated kernels/host
path with only those two minimal compatibility fixes.  `provenance/generated_nan_to_num_rank{1,2,3}.py`
record the exact wrapper/kernel source materialized by the adapter (the
generated wrapper source r1 is byte-identical to the upstream
`WrapperGenerator.gen_*` output for the `is_tensor=[True, False, False, False]`
pointwise op, with the store-side `element_ty` fix applied in the kernel).

## Task tree hashes

| file | sha256 | bytes |
| --- | --- | ---: |
| `baseline-notes.md` | `72921520aac514f859e748049c0159a15f80c75d23af4dc606c1013e07e37658` | 10318 |
| `baseline.py` | `12ef4827c87a0a6883033b71e546bfd710f1ae5fab6a608d084f09c040c2ade8` | 8195 |
| `flag_gems_baseline.py` | `acf5fa45169ebd69a0a65542bf5c58751244e507bd56ba87794f4d6ec2f73e4e` | 39819 |
| `eval.py` | `756811e544b08a1c88f9554f01dae313b9c2bd2d0b1b61e274f79b97ff8924c7` | 77032 |
| `reference.py` | `822ebd2a3080177f9808b8199197367d81a283caa2954659c68657d710a8eb84` | 2776 |
| `starter.py` | `efe55e3be3e6d039f093f843294cba11cb4170ff5c4571be57b2e4c1ea776586` | 6260 |
| `task.json` | `b3ab6343c99412fb135faadd7f1ee9f59be3b6a5aca6f48ffb1a5b01d221a715` | 1319 |
| `correctness.jsonl` | `c9afbe9c437bde28b629a12861dbe625f534c6453248d94baff9c922323c0aaa` | 4355 |
| `definition.json` | `0f70431707838658b5c1a9de4186316b7897e43e1828dc1afbee84d93c2af9c9` | 708 |
| `timing.jsonl` | `524c405b75deedd90d51e792f93a9474bd8e9fab4243cdd4e97ed8e089a6ec3d` | 2468 |
| `provenance/flag_gems_ops_nan_to_num.py` | `3172f72fb0a68bcd095ae9309d63173570c783e7294e6c5012b860b8cda8a83c` | 1582 |
| `provenance/flag_gems_ops_nan_to_num_.py` | `7f1caadc9745c8404d01f6b7c445f66689f69304a7dbe9c5995e1072ce32bad8` | 1027 |
| `provenance/flag_gems_src/runtime/backend_init.py` | `46c68ebf66b4c58cfa526de10b6830843bcf410933147943c5dab1654ab28f29` | 15296 |
| `provenance/flag_gems_src/utils/codegen_config_utils.py` | `fd470569ef3d87a5ef6ba5044227be8443925316a4c0937a7eae5cd15a63adf1` | 5621 |
| `provenance/flag_gems_src/utils/libentry.py` | `5ab5397d48d9c1a07f39f538644138348e8f61cee03e6feb9b8e0a7ae714e1b4` | 67215 |
| `provenance/flag_gems_src/utils/pointwise_dynamic.py` | `d2781b6646453cfaa36050a1e7e274ac7cb050780e126e4f893b46b1fdf53f7a` | 77210 |
| `provenance/flag_gems_src/utils/shape_utils.py` | `57879cc3ac1b4cd2a448089b99a62e46130de318e44caaff7368f1776f203209` | 12901 |
| `provenance/flag_gems_src/utils/tensor_wrapper.py` | `ea4a0dbe2493ed9e52e062dc5da41cd94db043fc6ab4b53455626c6f446afdca` | 4439 |
| `provenance/flag_gems_src/utils_triton_lang_helper.py` | `0618b8f858dc66f20af4f181750525f35d3e04fd394eeefa2cab6a3f64353e65` | 44610 |

## Notes

- The trusted task snapshot is created by `kda_start`; `task-manifest.json` in each run records the same hashes.
- `baseline.py` pins the performance baseline pool: native `A.nan_to_num_()` and `torch.nan_to_num_(A)` (same ATen CUDA `nan_to_num_kernel_cuda` kernel, Python entry variants) and the FlagGems 28edd388 adapter.  cuDNN 9.24 exposes no callable/PyTorch `nan_to_num_` API (only a C/C++ graph pointwise mode enum, no `cudnnNanToNum` symbol, no Python binding); it is recorded as unavailable in `baseline.py`, `baseline-notes.md` and every `result.json` (`baseline.cudnn`).
- The diagnostic control `torch.ops.aten.nan_to_num_` is timed but never enters `baseline_ms`.
- Scores are comparable only within reference kind `rtx5090_best_of_native_tensor_nan_to_num_and_flag_gems_nan_to_num_` and the same RTX 5090 device/harness snapshot.
