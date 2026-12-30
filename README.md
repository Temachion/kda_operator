# kda_operator

归档 Ascend、NVIDIA 和 Hygon 的算子源码、历史评测结果和复测用例。

## 快速开始

在仓库根目录使用 [uv](https://docs.astral.sh/uv/) 查看归档成绩、校验快照，无需加速卡：

```bash
uv run kda-operator --backend ascend  # 也可选 nvidia 或 hygon
uv run --group test pytest -q -k frozen_snapshot
```
安装后也可在任意目录运行 `python -m kda_operator --backend nvidia`。

`src/kda_operator/` 保存可安装的 Python 包和三个后端的快照；`tests/` 保存离线校验和设备复测。设备复测使用各平台已有的 Python 环境，见下文。

## 0. 测试环境

测试环境如下：

1. 华为：昇腾 910b
2. NVIDIA：RTX 5090
3. 海光：BW1000

## 1. 算子列表

`src/kda_operator/ascend/<operator>/` 保存昇腾源码与历史 CANN 正式分数。`src/kda_operator/nvidia/<operator>/` 和 `src/kda_operator/hygon/<operator>/` 分别保存 NVIDIA RTX 5090 和海光 BW1000 的优化源码、原计时基线、用例和历史结果。

| 算子 | FlagGems baseline | 优化源码 | KDA CANN score | FlagGems A/B pytest |
| --- | --- | --- | ---: | --- |
| `selu_` | `selu_.py` | `optimized.py` + `model_generated.py` | 1.0393× | 是 |
| `rad2deg_` | `rad2deg.py` | `optimized.py` | 0.8344× | 否 |
| `log10_` | `log10.py` 中的 `log10_` | `optimized.py` + `model_generated.py` | 0.9409× | 是 |
| `uniform` | `uniform.py` | `optimized.py` | 2.3985× | 否 |
| `value_selecting_reduction_backward` | 同名模块 | `optimized.py` | 1.3492× | 否 |
| `scatter_add` | `scatter_add.py` | `optimized.py` | 1.8919× | 否 |
| `upsample_bilinear2d` | 同名模块 | `optimized.py` | 1.1423× | 否 |
| `_conj_physical` | `_conj_physical.py` | `optimized.py` | 1.2344× | 否 |
| `negative_` | `negative_.py` | `optimized.py` | 0.8057× | 否 |
| `xlogy_scalar_tensor` | 无同名模块 | `optimized.py` | 1.5356× | 否 |
| `nan_to_num_` | `nan_to_num_.py` | `optimized.py` | 0.8632× | 否 |
| `cross_out` | 无同名模块 | `optimized.py` | 3.8684× | 否 |
| `hardshrink_backward` | 同名模块 | `optimized.py` | 0.9986× | 否 |
| `subtract_` | `subtract_.py` | `optimized.py` | 1.6586× | 否 |
| `native_group_norm` | `native_group_norm.py` | `optimized.py` | 1.0038× | 否 |
| `log2_` | `log2.py` | `optimized.py` | 0.8797× | 否 |
| `transform_bias_rescale_qkv` | 无同名模块 | `optimized.py` | 0.9413× | 否 |
| `fix` | `fix.py` | `optimized.py` | 0.9694× | 否 |
| `round_out` | 无同名模块 | `optimized.py` | 0.9165× | 否 |
| `hardswish_out` | 无同名模块 | `optimized.py` | 0.8668× | 否 |
| `fake_quantize_per_tensor_affine_cachemask_out` | 无同名模块 | `optimized.py` | 8.1549× | 否 |
| `special_round_out` | 无同名模块 | `optimized.py` | 0.9997× | 否 |
| `special_xlogy_` | `special_xlogy.py` | `optimized.py` | 1.0710× | 否 |
| `hardswish` | `hardswish.py` | `optimized.py` | 0.8492× | 否 |
| `fmod_tensor_` | 无同名模块 | `optimized.py` | 0.8407× | 否 |
| `batch_norm_with_update_functional` | 无同名模块 | `optimized.py` | 1.7739× | 否 |

Baseline files use vendored FlagGems revision `dfa256a13be7d029bc5adf87dcedaca9234897e6`.

NVIDIA 已归档 **23 个**算子，Hygon 已归档 **25 个**算子，见下方分设备列表。`baseline.py` 是冻结基线本身或其原计时入口，`score.json` 记录来源及文件 SHA-256，`result.json` 保存原始评测结果。新增任务快照同时保留原始审核记录和用例清单。未通过正式验收、或缺少可绑定源码和评测快照的结果不纳入下表。

## 2. 相对 baseline 的加速比

目标设备上 pytest 输出 `median(baseline_ms) / median(optimized_ms)`。目前没有同设备 A/B 结果，所以不预填 FlagGems speedup。这里保留的 model-generated candidate 的 KDA 分数也不能当作 FlagGems A/B：

| 算子 | Model-generated candidate / CANN | 最终交付 / CANN | FlagGems A/B |
| --- | ---: | ---: | --- |
| `selu_` | 0.8870× | 1.0393× | 运行 pytest 实测 |
| `log10_` | 0.8468× | 0.9409× | 运行 pytest 实测 |

两个生成候选与最终保留源码不同；这些数值都相对 CANN。

### NVIDIA：相对各算子的原计时基线

下表为 RTX 5090 历史正式结果，按原计时用例的加速比取几何平均。混合基线逐用例取原评测器纳入的最快完整调用；单独对照 FlagGems 的结果另标。不同基线不合并成整体平均。`mhc_post_grad` 采用 golden 对照，未将依赖原主机专用 TileLang 环境和旧候选代理的混合基线作为可移植结果。

| 算子 | 计时基线 | 计时用例 | 加速比 |
| --- | --- | ---: | ---: |
| `_conj_physical` | 原生 PyTorch CUDA / FlagGems（取最快） | 6 | 1.0997× |
| `apply_rotary_pos_emb` | CANNBench golden（PyTorch） | 20 | 9.0937× |
| `conv3d_backprop_filter` | CANNBench golden（PyTorch） | 20 | 1.6504× |
| `cross_entropy_loss` | QuACK 0.6.5 | 20 | 4.2874× |
| `engram_gate_fusion` | CANNBench golden（PyTorch） | 20 | 30.7979× |
| `fused_causal_conv1d` | CANNBench golden（PyTorch） | 20 | 135.5748× |
| `gcd` | FlagGems（固定源码） | 20 | 2.3196× |
| `image_resize_normalize` | CANNBench 等价 PyTorch | 20 | 4.9650× |
| `log10_` | 原生 PyTorch CUDA | 12 | 1.0790× |
| `log2_` | 原生 PyTorch CUDA / FlagGems（取最快） | 12 | 1.0359× |
| `mhc_post_grad` | CANNBench golden（PyTorch） | 20 | 48.6098× |
| `mla_prolog` | 此前最优 Triton（固定源码） | 20 | 1.0070× |
| `nan_to_num_` | 原生 PyTorch CUDA / FlagGems（取最快） | 12 | 1.0898× |
| `native_group_norm` | 原生 PyTorch / ATen CUDA / FlagGems（取最快） | 9 | 1.7103× |
| `negative_` | 原生 PyTorch CUDA / FlagGems（取最快） | 12 | 1.0465× |
| `rad2deg_` | 原生 PyTorch CUDA | 12 | 1.2635× |
| `scatter_block_update` | PyTorch 原地高级索引 | 20 | 3.4772× |
| `selective_scan` | Mamba 2.3.2.post1 | 20 | 4.5288× |
| `selu_` | 原生 PyTorch CUDA | 12 | 1.1702× |
| `special_xlogy_` | 原生 PyTorch CUDA / FlagGems（取最快） | 12 | 1.1144× |
| `subtract_` | 原生 PyTorch CUDA / FlagGems（取最快） | 12 | 1.0295× |
| `uniform` | FlagGems（固定源码） | 9 | 3.2951× |
| `value_selecting_reduction_backward` | FlagGems（固定源码） | 18 | 1.4871× |

### Hygon：相对各算子的原计时基线

下表为 BW1000（`gfx936`）历史正式结果。混合基线逐用例取原评测器纳入的最快完整调用；`native_group_norm` 的厂商路径是 ATen HIP，不是实际 cuDNN 调用。RoPE 的 20 个计时用例使用 FlashAttention，FlagGems 仅用于部分补充用例。CANNBench golden 是由 PyTorch 执行的算子定义，不是 CANN 或 FlagGems 性能基线。不同基线的成绩不合并。

| 算子 | 计时基线 | 计时用例 | 加速比 |
| --- | --- | ---: | ---: |
| `_conj_physical` | 原生 PyTorch HIP / FlagGems 5.4.0（取最快） | 6 | 1.2963× |
| `apply_rotary_pos_emb` | FlashAttention 2.8.3 DTK / FlagGems 5.4.0 | 20 | 3.8415× |
| `attention_residual` | CANNBench golden（PyTorch） | 20 | 25.1155× |
| `conv3d_backprop_filter` | CANNBench golden（PyTorch） | 20 | 1.6858× |
| `cross_entropy_loss` | CANNBench golden（PyTorch） | 20 | 7.0466× |
| `engram_gate_fusion` | CANNBench golden（PyTorch） | 20 | 24.8893× |
| `fix` | 原生 PyTorch HIP / FlagGems 5.4.0（取最快） | 12 | 1.0401× |
| `fused_causal_conv1d` | CANNBench golden（PyTorch） | 20 | 62.0879× |
| `gcd` | FlagGems 5.4.0（HIP ffs shim） | 20 | 4.9917× |
| `hardshrink_backward` | 原生 PyTorch HIP / FlagGems `28edd388`（取最快） | 12 | 1.1836× |
| `image_resize_normalize` | CANNBench 等价 PyTorch | 20 | 6.6735× |
| `log10_` | 原生 PyTorch HIP | 12 | 1.2790× |
| `log2_` | 原生 PyTorch HIP | 12 | 1.2913× |
| `mhc_post_grad` | CANNBench golden（PyTorch） | 20 | 14.7078× |
| `mla_prolog` | CANNBench golden（PyTorch） | 20 | 3.8844× |
| `nan_to_num_` | 原生 PyTorch HIP / FlagGems 5.4.0（取最快） | 12 | 1.1892× |
| `native_group_norm` | 原生 PyTorch / ATen HIP / FlagGems 5.4.0（取最快） | 9 | 1.6328× |
| `negative_` | 原生 PyTorch HIP / FlagGems 5.4.0（取最快） | 12 | 1.1764× |
| `rad2deg_` | 原生 PyTorch HIP | 12 | 1.4837× |
| `scatter_block_update` | PyTorch 原地高级索引 | 20 | 6.2891× |
| `selective_scan` | Mamba 2.3.2.post1 HIP | 20 | 12.9161× |
| `special_xlogy_` | 原生 PyTorch HIP / FlagGems 5.4.0（取最快） | 12 | 1.2234× |
| `subtract_` | 原生 PyTorch HIP / FlagGems 5.4.0（取最快） | 12 | 1.0807× |
| `uniform` | FlagGems 5.4.0（Hygon 启发式） | 9 | 8.5905× |
| `upsample_bilinear2d` | FlagGems 5.4.0（固定调参表） | 6 | 5.1039× |

## 3. 测试方法

Ascend A/B 需要在已有 PyTorch、`torch_npu`、Triton、CANN、FlagGems 和 pytest 的设备环境执行。用该环境的 Python 运行，不用项目虚拟环境替换设备栈：

```bash
python -m pytest -q -s tests/test_ascend_benchmarks.py
```

pytest 仅对 `selu_` 与 `log10_` 运行 Ascend baseline / optimized 对照。输入固定为 1M 元素和 seed `20261225`；计时各 warmup 5 次、测量 20 次并取中位数。另以 FP16、FP32 检查正确性和原地 alias。这是微基准，不是 KGS 的 36-case 正式评测。没有 Ascend / `torch_npu` 时跳过。

NVIDIA 源码与历史证据校验（无需 GPU）：

```bash
uv run kda-operator --backend nvidia
uv run --group test pytest -q tests/test_nvidia.py -k frozen_snapshot
```

在独占 NVIDIA GPU、使用已配置 pytest 的 CUDA Python 环境时，复测单个算子：

```bash
CUDA_VISIBLE_DEVICES=0 KDA_RUN_NVIDIA=1 python -m pytest -q -s \
  tests/test_nvidia.py -k 'test_replay and gcd'
```

去掉 `-k` 可以依次复测全部算子。不启用 `KDA_RUN_NVIDIA=1` 时只跑离线检查。原评测设备为 RTX 5090，主要运行环境为 PyTorch `2.14.1+cu130`、Triton `3.8.0`。除常规 CUDA / PyTorch / Triton 环境外，`cross_entropy_loss` 需要 QuACK 0.6.5 及其 CUDA/CuTe DSL 依赖；`selective_scan` 需要为 `sm_120` 构建的 `mamba-ssm==2.3.2.post1` CUDA 扩展。复测调用原评测器，先验正确性、再报告实测加速比；不要求跨设备逐字复现历史数值。

新增任务的 CUDA 基线适配器及运行依赖见各目录的 `baseline-notes.md`。pytest 直接调用归档的 `eval.py`，不会使用原 `task.json` 中的主机专用解释器路径。

Hygon 源码与历史证据校验（无需 DCU）：

```bash
uv run kda-operator --backend hygon
uv run --group test pytest -q tests/test_hygon.py -k frozen_snapshot
```

在独占 BW1000 上，用已有 pytest 的设备 Python 复测单个算子。以下示例选择设备 0；使用已分配的实际设备号：

```bash
HIP_VISIBLE_DEVICES=0 DTK_VISIBLE_DEVICES=0 KDA_RUN_HYGON=1 \
  python -m pytest -q -s tests/test_hygon.py -k 'test_replay and gcd'
```

常规环境为 PyTorch `2.9.0`、HIP `6.3.26045`、DTK 和 FlagTree Triton `3.6.0`，部分评测也使用 NumPy。`gcd` 需要固定源码的 FlagGems 5.4.0；`apply_rotary_pos_emb` 需要对应 DTK 构建的 FlashAttention 2.8.3 和 FlagGems 5.4.0；`selective_scan` 需要原固定哈希的 Mamba HIP 扩展，通过 `KDA_MAMBA_BASELINE_SITE` 指定其 `site-packages`。这三项的部署细节见各目录 `baseline-notes.md`；项目不安装或替换设备依赖。去掉 `-k` 可依次复测全部算子。没有 `KDA_RUN_HYGON=1` 时不执行设备任务。

新增混合基线算子使用对应 BW1000 FlagOS 环境中的 FlagGems 5.4.0；`hardshrink_backward` 使用快照内固定源码和该环境的 FlagGems runtime。pytest 在本机设备环境直接调用 `eval.py`，不运行快照中的 SSH 包装脚本。

