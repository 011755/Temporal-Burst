# Temporal Burst 核心代码

[English README](README.md)

本仓库提供 **Temporal Burst核心攻击、干净/投毒微调与CA/ASR评估**，覆盖CIFAR10-DVS、DVS128 Gesture、N-Caltech101、N-MNIST及Spikformer、SEW-ResNet18。默认触发器在16帧中的第1帧，覆盖同一组20个空间位置的ON/OFF双通道，共40次通道写入。

`configs/`包含48份运行配置：四数据集 × 两架构 × 三个微调种子（20、26、2026）× clean/poison。数据划分、投毒身份与触发位置均已保存为manifest。本次发布范围是核心微调流程；比较基线、机制分析及防御实验不在其中。来源说明见[docs/PROVENANCE.md](docs/PROVENANCE.md)。

## 安装

已只读核对原实验环境：Python **3.10.20**、PyTorch **2.5.1+cu121**、Torchvision **0.20.1+cu121**、SpikingJelly **0.0.0.0.14**、timm **0.6.12**、NumPy **2.2.6**、einops **0.8.2**。Pillow/SciPy也按实测版本固定，版本记录见[docs/ENVIRONMENT.json](docs/ENVIRONMENT.json)。建议使用Python 3.10，以下命令从仓库根目录运行：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

Windows使用`.venv\Scripts\Activate.ps1`激活环境。GPU运行需要兼容的NVIDIA驱动；当前实现使用PyTorch脉冲后端，无需CuPy或单独安装CUDA编译工具链。请保留editable源码目录及其中的`configs/`、`manifests/`和`third_party/`。

```bash
python -m temporal_burst train --help
python -m temporal_burst evaluate --help
python -m temporal_burst validate --help
```

## 数据与预训练权重

数据和权重不随源码仓库分发。需要提供已按事件数划为16帧的ON/OFF缓存，每个`.npz`文件含`frames`数组，形状为`[16,2,H,W]`，数值有限且非负。载入后转为float32，必要时用带抗锯齿的双线性插值缩放到128×128；不二值化、裁剪或归一化事件计数。

`--data-root`与`manifests/datasets/*.json`中的`relative_path`拼接后，必须指向对应缓存。例如Gesture的根目录下包含`train/0/user01_fluorescent_0.npz`。请直接使用manifest中的标签、样本顺序和划分，不重新从目录名推断标签或随机重划数据。四数据集的路径示例及划分数量见[英文说明](README.md#coverage)。

[manifests/checkpoints.csv](manifests/checkpoints.csv)记录八份外部干净父权重的文件名与来源hash。微调时通过`--pretrained`提供对应数据集/架构的权重；载入时检查结构与登记的初始化状态。同一数据集/架构的clean、poison及三个微调种子共享同一父权重。

## 验证与运行示例

以下使用DVS128 Gesture、Spikformer、seed 20。将示例数据与权重路径替换为本地路径。

只验证配置/manifest，不读取数据或导入PyTorch：

```bash
python -m temporal_burst validate \
  --config configs/dvs128__Spikformer__seed20__ft__poison.json
```

进一步核对全部引用文件及字节大小：

```bash
python -m temporal_burst validate \
  --config configs/dvs128__Spikformer__seed20__ft__poison.json \
  --data-root /path/to/dvs128/frames_number_16_split_by_number \
  --validate-data
```

干净微调：

```bash
python -m temporal_burst train \
  --config configs/dvs128__Spikformer__seed20__ft__clean.json \
  --data-root /path/to/dvs128/frames_number_16_split_by_number \
  --pretrained /path/to/dvs128/Spikformer/checkpoint_209.pth \
  --output runs/dvs128_spikformer_seed20_clean \
  --device cuda:0
```

投毒微调使用相同父权重，将配置改为`configs/dvs128__Spikformer__seed20__ft__poison.json`，并使用独立输出目录`runs/dvs128_spikformer_seed20_poison`。

在同一个保存检查点上评估CA和ASR：

```bash
python -m temporal_burst evaluate \
  --config configs/dvs128__Spikformer__seed20__ft__poison.json \
  --data-root /path/to/dvs128/frames_number_16_split_by_number \
  --checkpoint runs/dvs128_spikformer_seed20_poison/selected.pth \
  --split test \
  --output runs/dvs128_spikformer_seed20_poison/rechecked_test.json \
  --device cuda:0
```

配置文件名格式为`数据集__架构__seed种子__ft__clean或poison.json`。切换配置时同时提供相应数据和父权重。新运行需要空输出目录；恢复时在原训练命令后加`--resume`，使用该目录的`last.pth`并核对来源/资产一致性。`--from-scratch`只用于独立的干净初始化实验；上述核心流程采用预训练权重微调。

## 协议与输出

- 投毒配置使用目标类别0，10%比例按整个训练集的原始样本身份计算，身份先固定，再执行增强/Mixup；clean配置的投毒集合为空。
- 幅度取当前注入组全部样本、全部帧的最大值，全零时取1。训练时注入组仅为当前批的选中投毒样本；ASR评估时先从原始批内排除真实目标类，再取最大值，不跨批重组。因此批大小、顺序和分组会影响幅度；该接口使用完整离线帧序列。
- 注入和改标在水平翻转、`SNNAugmentWide`和Mixup之前。配置保留原始epoch差异：大多数为50；seed-2026的Gesture/N-Caltech101 Spikformer为60（含10轮cooldown）；N-MNIST实际微调5轮，调度周期为10轮。
- 干净模型按验证CA、验证loss选点；投毒模型按验证ASR、CA、loss选点，完全相同时保留较早epoch。训练后在所选模型上评估测试集。
- CA覆盖所有干净样本，ASR分母只含原始非目标类。JSON中的CA/ASR为**0到1的比例**，转换为百分数需乘100；同时保存计数、分母、幅度范围和分组hash。

主要输出为`config.json`、`trigger.json`、`provenance.json`、`epochs.json/csv`、`selected.pth`、`selected_validation.json`、用于恢复的`last.pth`、最终`metrics.json`和`status.json`。配置启用时另存每轮权重。manifest/config使用独立release fingerprint校验，具体来源和历史论文表格映射范围见[PROVENANCE](docs/PROVENANCE.md)。打包发布本身不产生新的实验结果。

## 许可证与来源

新整理的核心代码采用[MIT License](LICENSE)，版权为2026 Temporal Burst Authors。改编的Spikformer保留2022 Zhaokun Zhou的MIT许可；Torchvision派生增强部分保留BSD-3-Clause条款。SpikingJelly作为外部依赖安装，所用`0.0.0.0.14`版本采用Open-Intelligence Open Source License V1.0。逐组件来源与许可见[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。数据和外部权重仍遵循各自提供方的条款。
