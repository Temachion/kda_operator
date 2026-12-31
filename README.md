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

| 算子 | FlagGems 基线源码 | 优化源码 | FlagGems A/B pytest |
| --- | --- | --- | --- |
| `selu_` | `selu_.py` | `optimized.py` + `model_generated.py` | 是 |
| `rad2deg_` | `rad2deg.py` | `optimized.py` | 否 |
| `log10_` | `log10.py` 中的 `log10_` | `optimized.py` + `model_generated.py` | 是 |
| `uniform` | `uniform.py` | `optimized.py` | 否 |
| `value_selecting_reduction_backward` | 同名模块 | `optimized.py` | 否 |
| `scatter_add` | `scatter_add.py` | `optimized.py` | 否 |
| `upsample_bilinear2d` | 同名模块 | `optimized.py` | 否 |
| `_conj_physical` | `_conj_physical.py` | `optimized.py` | 否 |
| `negative_` | `negative_.py` | `optimized.py` | 否 |
| `xlogy_scalar_tensor` | 无同名模块 | `optimized.py` | 否 |
| `nan_to_num_` | `nan_to_num_.py` | `optimized.py` | 否 |
| `cross_out` | 无同名模块 | `optimized.py` | 否 |
| `hardshrink_backward` | 同名模块 | `optimized.py` | 否 |
| `subtract_` | `subtract_.py` | `optimized.py` | 否 |
| `native_group_norm` | `native_group_norm.py` | `optimized.py` | 否 |
| `log2_` | `log2.py` | `optimized.py` | 否 |
| `transform_bias_rescale_qkv` | 无同名模块 | `optimized.py` | 否 |
| `fix` | `fix.py` | `optimized.py` | 否 |
| `round_out` | 无同名模块 | `optimized.py` | 否 |
| `hardswish_out` | 无同名模块 | `optimized.py` | 否 |
| `fake_quantize_per_tensor_affine_cachemask_out` | 无同名模块 | `optimized.py` | 否 |
| `special_round_out` | 无同名模块 | `optimized.py` | 否 |
| `special_xlogy_` | `special_xlogy.py` | `optimized.py` | 否 |
| `hardswish` | `hardswish.py` | `optimized.py` | 否 |
| `fmod_tensor_` | 无同名模块 | `optimized.py` | 否 |
| `batch_norm_with_update_functional` | 无同名模块 | `optimized.py` | 否 |

昇腾 FlagGems 基线源码固定在 `dfa256a13be7d029bc5adf87dcedaca9234897e6`。

NVIDIA 已归档 **24 个**算子，Hygon 已归档 **26 个**算子。`baseline.py` 是冻结基线或其计时入口，`score.json` 记录来源及文件 SHA-256，`result.json` 保存原始评测结果。未通过正式验收或缺少可绑定快照的结果不纳入主表。

## 2. 我们的实现相对各基线的加速比

每列独立计算：逐用例取 `基线耗时 / 我们的实现耗时`，再取几何平均。`—` 表示没有该基线的完整独立计时记录；「待复测」表示已有 pytest 入口但未归档实测值。混合基线的总分保留在 `score.json`，不填入任何单一基线列。

### 华为昇腾 910B

「vs CANN 实现」采用最终交付源码对应的正式分数，包括原评测采用的 CANN 单 API 或组合实现。`selu_`、`log10_` 的 FlagGems pytest 是独立微基准，不能用 CANN 正式分数替代。

| 算子 | CANN 用例数 | vs CANN 实现 | vs FlagGems 实现 |
| --- | ---: | ---: | ---: |
| `_conj_physical` | 14 | 1.2344× | — |
| `batch_norm_with_update_functional` | 27 | 1.7739× | — |
| `cross_out` | 21 | 3.8684× | — |
| `fake_quantize_per_tensor_affine_cachemask_out` | 30 | 8.1549× | — |
| `fix` | 30 | 0.9694× | — |
| `fmod_tensor_` | 30 | 0.8407× | — |
| `hardshrink_backward` | 30 | 0.9986× | — |
| `hardswish` | 30 | 0.8492× | — |
| `hardswish_out` | 30 | 0.8668× | — |
| `log10_` | 36 | 0.9409× | 待复测 |
| `log2_` | 30 | 0.8797× | — |
| `nan_to_num_` | 30 | 0.8632× | — |
| `native_group_norm` | 27 | 1.0038× | — |
| `negative_` | 30 | 0.8057× | — |
| `rad2deg_` | 36 | 0.8344× | — |
| `round_out` | 30 | 0.9165× | — |
| `scatter_add` | 18 | 1.8919× | — |
| `selu_` | 36 | 1.0393× | 待复测 |
| `special_round_out` | 30 | 0.9997× | — |
| `special_xlogy_` | 30 | 1.0710× | — |
| `subtract_` | 30 | 1.6586× | — |
| `transform_bias_rescale_qkv` | 21 | 0.9413× | — |
| `uniform` | 18 | 2.3985× | — |
| `upsample_bilinear2d` | 24 | 1.1423× | — |
| `value_selecting_reduction_backward` | 96 | 1.3492× | — |
| `xlogy_scalar_tensor` | 30 | 1.5356× | — |

### NVIDIA RTX 5090

「vs CUDA 实现」指归档的原生 PyTorch / ATen CUDA 路径，不代表调用了 cuDNN。同一算子有多种 CUDA 入口时，采用原生张量方法或对应的原生算子入口，不逐用例挑最快。CANNBench golden、QuACK、Mamba 和此前的 Triton 实现另列，不算作此处的 CUDA 或 FlagGems 对照。

本次补测的 FlagGems 源码来自 HG-KDA 随附快照（提交 `dabc11d5a2ee`，FlagGems 子树 `ce762befa322`），使用与归档候选相同的 RTX 5090 和冻结用例。已有 FlagGems 历史成绩保留原版本和计时口径。

| 算子 | 计时用例 | vs CUDA 实现 | vs FlagGems 实现 | 其他历史对照 |
| --- | ---: | ---: | ---: | --- |
| `_conj_physical` | 6 | 1.0997× | 2.3756× | — |
| `apply_rotary_pos_emb` | 20 | — | [1.8885×](src/kda_operator/nvidia/apply_rotary_pos_emb/flaggems-result.json) | CANNBench golden：9.0937×；TensorRT 待实测 |
| `conv3d_backprop_filter` | 20 | — | — | CANNBench golden：1.6504×；[cuDNN 子集](src/kda_operator/nvidia/conv3d_backprop_filter/cudnn-result.json)：1.5829×（13/20） |
| `cross_entropy_loss` | 20 | — | [0.6931×](src/kda_operator/nvidia/cross_entropy_loss/flaggems-result.json)（19/20，Triton 3.6） | QuACK 0.6.5：4.2874×；[Transformer Engine 硬标签](src/kda_operator/nvidia/cross_entropy_loss/transformer-engine-result.json)：8.6284×（20/20 正式计时，非全合同） |
| `engram_gate_fusion` | 20 | — | — | CANNBench golden：30.7979× |
| `fused_causal_conv1d` | 20 | — | — | CANNBench golden：135.5748× |
| `gcd` | 20 | — | 2.3196× | — |
| `hardswish` | 12 | 1.0072× | 2.2071× | 原混合基线：1.0053× |
| `image_resize_normalize` | 20 | — | [8.2625×](src/kda_operator/nvidia/image_resize_normalize/flaggems-result.json)（FlagGems 插值 + PyTorch 归一化） | CANNBench 等价 PyTorch：4.9650× |
| `log10_` | 12 | 1.0790× | [—（运行时不兼容）](src/kda_operator/nvidia/log10_/flaggems-result.json) | — |
| `log2_` | 12 | 1.0360× | 6.1968× | — |
| `mhc_post_grad` | 20 | — | — | CANNBench golden：48.6098× |
| `mla_prolog` | 20 | — | — | 此前最优 Triton：1.0070× |
| `nan_to_num_` | 12 | 1.0935× | 6.5084× | — |
| `native_group_norm` | 9 | 1.7118× | 1.9831× | — |
| `negative_` | 12 | 1.0467× | 6.1808× | — |
| `rad2deg_` | 12 | 1.2635× | [1.8087×](src/kda_operator/nvidia/rad2deg_/flaggems-result.json)（Triton 3.6） | — |
| `scatter_block_update` | 20 | 3.4772× | [8.1905×](src/kda_operator/nvidia/scatter_block_update/flaggems-result.json)（20/20 正式；补充 13/16） | — |
| `selective_scan` | 20 | — | — | Mamba 2.3.2.post1：4.5288× |
| `selu_` | 12 | 1.1702× | [2.0004×](src/kda_operator/nvidia/selu_/flaggems-result.json) | — |
| `special_xlogy_` | 12 | 1.1192× | 6.3550× | — |
| `subtract_` | 12 | 1.0296× | 5.7705× | — |
| `uniform` | 9 | — | 3.2951× | — |
| `value_selecting_reduction_backward` | 18 | 1.5431× | 1.4871× | — |

指定快照未找到覆盖原合同的 `conv3d_backprop_filter`、`engram_gate_fusion`、`fused_causal_conv1d`、`mhc_post_grad`、`mla_prolog` 和 `selective_scan` 的完整对照。FlagGems 的 Conv3D 前向、普通 Conv1D、mHC 前向和 MLA attention 等不替代权重梯度、状态更新、反向或 Prolog；上述 `—` 不代表性能为零。

### 海光 BW1000（`gfx936`）

「vs PyTorch HIP 实现」指归档的原生 PyTorch / ATen HIP 路径；CANNBench golden 和第三方实现仍列为其他对照。RoPE 的 20 个计时用例使用 FlashAttention DTK，FlagGems 只用于部分补充用例，不填入 FlagGems 列。

| 算子 | 计时用例 | vs PyTorch HIP 实现 | vs FlagGems 实现 | 其他历史对照 |
| --- | ---: | ---: | ---: | --- |
| `_conj_physical` | 6 | 1.2963× | 9.6110× | — |
| `apply_rotary_pos_emb` | 20 | — | — | FlashAttention 2.8.3 DTK：3.8415× |
| `attention_residual` | 20 | — | — | CANNBench golden：25.1155× |
| `conv3d_backprop_filter` | 20 | — | — | CANNBench golden：1.6858× |
| `cross_entropy_loss` | 20 | — | — | CANNBench golden：7.0466× |
| `engram_gate_fusion` | 20 | — | — | CANNBench golden：24.8893× |
| `fix` | 12 | 1.0401× | 4.3954× | — |
| `fused_causal_conv1d` | 20 | — | — | CANNBench golden：62.0879× |
| `gcd` | 20 | — | 4.9917× | — |
| `hardshrink_backward` | 12 | 1.1836× | 5.2224× | — |
| `hardswish` | 12 | 1.0686× | 4.7304× | — |
| `image_resize_normalize` | 20 | — | — | CANNBench 等价 PyTorch：6.6735× |
| `log10_` | 12 | 1.2790× | — | — |
| `log2_` | 12 | 1.2913× | — | — |
| `mhc_post_grad` | 20 | — | — | CANNBench golden：14.7078× |
| `mla_prolog` | 20 | — | — | CANNBench golden：3.8844× |
| `nan_to_num_` | 12 | 1.1892× | 15.5322× | — |
| `native_group_norm` | 9 | 1.6328× | 5.4592× | — |
| `negative_` | 12 | 1.1764× | 13.7644× | — |
| `rad2deg_` | 12 | 1.4837× | — | — |
| `scatter_block_update` | 20 | 6.2891×（原地高级索引） | — | — |
| `selective_scan` | 20 | — | — | Mamba 2.3.2.post1 HIP：12.9161× |
| `special_xlogy_` | 12 | 1.2234× | 11.5301× | — |
| `subtract_` | 12 | 1.0807× | 11.3055× | — |
| `uniform` | 9 | — | 8.5905× | — |
| `upsample_bilinear2d` | 6 | — | 5.1039× | — |

### `experiments/` 独立复测

下面的复测通过原评测要求，且候选源码 SHA 与归档一致。各次结果保留原计时基线，不覆盖主表或合并成新分数。逐次结果、来源及 SHA-256 见各目录的 `independent/index.json`。

| 设备 | 算子 | 原计时基线 | 独立复测加速比 |
| --- | --- | --- | --- |
| RTX 5090 | [`conv3d_backprop_filter`](src/kda_operator/nvidia/conv3d_backprop_filter/independent/index.json) | CANNBench golden | 1.6692×、1.6456× |
| RTX 5090 | [`engram_gate_fusion`](src/kda_operator/nvidia/engram_gate_fusion/independent/index.json) | CANNBench golden | 28.8874× |
| RTX 5090 | [`fused_causal_conv1d`](src/kda_operator/nvidia/fused_causal_conv1d/independent/index.json) | CANNBench golden | 137.1398× |
| BW1000 | [`apply_rotary_pos_emb`](src/kda_operator/hygon/apply_rotary_pos_emb/independent/index.json) | FlashAttention 2.8.3 DTK | 3.8838× |
| BW1000 | [`fused_causal_conv1d`](src/kda_operator/hygon/fused_causal_conv1d/independent/index.json) | CANNBench golden | 63.2030× |
| BW1000 | [`hardswish`](src/kda_operator/hygon/hardswish/independent/index.json) | PyTorch HIP / FlagGems 混合基线 | 1.0960×（冷启动复测） |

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

`conv3d_backprop_filter` 的 cuDNN 对照独立于原 CANNBench golden 归档。请在独占 RTX 5090 上，用 CUDA 13、cuDNN 9.24 的设备 Python 安装 `nvidia-cudnn-frontend==1.35.1`，从仓库根目录执行：

```bash
CUDA_VISIBLE_DEVICES=0 CUDNN_FRONTEND_CUDART_LIB_NAME=libcudart.so.13 OMP_NUM_THREADS=1 \
  PYTHONPATH=src python -m kda_operator.nvidia.conv3d_backprop_filter.benchmark_cudnn \
  --output /tmp/conv3d-cudnn-result.json
```

复用冻结的正确性用例与交错 CUDA Event 计时协议。cuDNN 图计划构建不计时；每次调用所需的输入布局转换、输出和工作区分配均包含在调用边界内。RTX 5090 实测 cuDNN 通过 13/20 个正式用例和 20/20 个补充用例；正式用例 1–5、18、19 未通过原数值检查。我们相对 cuDNN 的 **1.5829×** 只汇总双方均通过的 13 个正式用例，不是全量成绩。未通过全量验收时，命令保留逐用例 JSON 并以非零状态退出。

RoPE 和交叉熵的官方库对照也独立于原归档。在 RTX 5090 的设备 Python 环境运行：

```bash
# 安装支持 IRotaryEmbeddingLayer 的 NVIDIA TensorRT（例如 11.5，须包含运行库）。
PYTHONPATH=src OMP_NUM_THREADS=1 python -m kda_operator.nvidia.benchmark_official \
  apply_rotary_pos_emb --output /tmp/rope-tensorrt.json

# 安装 transformer-engine==2.22.0；此对照只加载官方 Triton forward，不需要编译 PyTorch 扩展。
NVTE_PROJECT_BUILDING=1 PYTHONPATH=src OMP_NUM_THREADS=1 python -m kda_operator.nvidia.benchmark_official \
  cross_entropy_loss --output /tmp/ce-transformer-engine.json
```

TensorRT 路径在同一引擎中调用两次 `IRotaryEmbeddingLayer`，同时返回 Q 和 K；计时包含布局和 dtype 转换，不含引擎构建。当前环境未装成 TensorRT 运行库，未测得分数。Transformer Engine 的 **8.6284×** 来自 20/20 个正式硬标签计时用例；16 个补充用例通过 12 个，其余 4 个为官方 forward 不支持的软标签。该路径包含必要的布局转换、dtype 转换和归约；不支持的用例保留在 JSON，未通过全合同验收时命令返回非零状态。

补测 `vs FlagGems` 时，在已有 CUDA PyTorch 和 Triton 的设备 Python 环境安装指定 FlagGems 快照 `pyproject.toml` 中的运行依赖。用未修改的源树运行，不覆盖任何既有成绩：

```bash
FG=/path/to/HG-KDA/development/dependencies/third_party/FlagGems
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 PYTHONPATH="$FG/src:src" \
  python -m kda_operator.nvidia.benchmark_flaggems --flaggems "$FG" \
  --output /tmp/kda-flaggems-5090 apply_rotary_pos_emb image_resize_normalize scatter_block_update selu_
```

RoPE 每次同时返回 Q 和 K，布局及逐批 cos/sin 适配包含在计时内。`image_resize_normalize` 的对照调用 FlagGems 的双线性插值，再用 PyTorch 完成归一化和输出转换；这是组合基线，不是 FlagGems 的同名融合算子。

`scatter_block_update` 调用 FlagGems `index_put_`，包括从索引矩阵取两列的开销。全部 20 个正式用例通过逐位比较并计时，补充用例 `S08`、`S09`、`S16` 未通过，不能视为全合同成绩。原地逐元素算子在 CUDA Event 区间外恢复输入，以免重复运算改变计时数据。

上面的命令使用 Triton 3.8.0。`cross_entropy_loss` 和 `rad2deg_` 的 FlagGems 路径在 3.8.0 上触发 CUDA 启动器崩溃；复测这两项请用 Triton 3.6.0，在同一版本下计时双方，并用单独的输出目录。交叉熵正式用例 12 触发 CUDA `invalid argument`，19 个有效用例上我们的实现慢于 FlagGems；补充用例 `supp_8` 触发非法内存访问，此后的补充检查受同一 CUDA 上下文错误影响，不能当作独立失败。`log10_` 的 FlagGems 路径在 3.8.0 上不兼容，而归档候选无法在 3.6.0 上编译，因此没有同环境加速比。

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

