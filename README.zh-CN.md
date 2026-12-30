# Flash Slop

[![CPU CI](https://github.com/AA-zjr/flash-slop/actions/workflows/ci.yml/badge.svg)](https://github.com/AA-zjr/flash-slop/actions/workflows/ci.yml)

[English](README.md) | [简体中文](README.zh-CN.md)

## 声明

1. **仅针对 SM120 做优化**：核心加速路径围绕 RTX 5090 / RTX PRO 6000 Blackwell（`sm_120a`）调优，其他显卡与平台不保证性能效果，也不保证全部可用。
2. **不保证代码简洁、API 简洁或持续更新**：仓库里大量代码由 AI 辅助编写和堆叠出来，偏实用向；介意代码质量与可读性的请直接绕行。
3. **个人精力有限**：目前只会维护自己实际训练用得上的部分。
4. **多处思路来自借鉴**：很多架构设计与优化方案借鉴了开源社区和公开论文（第三方归属见 [NOTICE](NOTICE)），介意请嘴下留情。
5. **欢迎指错**：发现数值问题、Bug 或更好的优化思路，欢迎直接提 Issue / PR（人类或 AI 辅助提交请先阅 [AGENTS.md](AGENTS.md) 与 [CONTRIBUTING.zh-CN.md](CONTRIBUTING.zh-CN.md)）。

---

## 核心配置

| 项目 | 配置 |
|---|---|
| 注意力机制 | `GDN-2 + MLA`（3:1 比例交替混合） |
| 循环架构 | `U-MoLT-CT1` |
| 主训练精度 | `BF16 + FP8` |
| 优化器 | `Muon + Lion` |
| 算子实现 | `CUDA + Triton` 混合优化 |

---

## 实测成绩参考

模型：2B 循环模型（`2.01B` 参数，32 物理层 / 64 有效层，`128K` 上下文，`BF16 + FP8`），以下为单张与 4 张 RTX 5090 上的最近实测结果：

| 指标 | 单张 RTX 5090 | 4 x RTX 5090（DDP） |
|---|---:|---:|
| 批量配置 | `B=1, GA=1`（`128K tok/step`） | `B=1, GA=4/卡`（`2M tok/step`） |
| 单步中位耗时 | `13.20 s` | `61.26 s` |
| 真实吞吐（`real tok/s`） | `9,776` | `33,698`（单卡均 `8,425`） |
| 有效算力（`Useful TFLOPS`） | `286.4` | `987.1`（单卡 `246.8`） |
| 含重算算力（`Executed TFLOPS`） | `313.6` | `1,131.6`（单卡 `282.9`） |
| 驱动峰值显存 / 剩余显存 | `27.51 GiB` / `3.85 GiB` | `29.66 GiB` / `1.70 GiB` |
| 梯度 AllReduce 耗时 / 占比 | — | `446.9 ms`（`0.73%`） |
| 实测平均功耗 / 频率 / 温度 | `564 W` / `2,416 MHz` / `68.9 C` | `571 W` / `2,158 MHz` / `86.9 C` |

> GPU 的功耗墙、实际频率和温度都会明显影响最终表现（例如 4 卡满载高温下频率会明显回落），且上述单卡与 4 卡测试的批量与提交版本并不完全一致，成绩仅作大致参考。
>
> **MFU 分母口径说明**：仓库内 `bench.py`（`compute_mixed_precision_roofline`）计算端到端 MFU 时，**不会**用纯 BF16 峰值去虚高 FP8 算力，而是按实际各精度 FLOPs 桶的时间加权调和平均作为 **FP8 (FP16-acc) / FP8 (FP32-acc) + BF16 混合分母**（`P_mixed = sum(F_p) / sum(F_p / P_p)`，RTX 5090 对应密集峰值分别为 `838.0` / `419.0` / `209.5` TFLOPS）；报告中也会同时列出纯 BF16 / 纯 FP8 参考口径。

### 训练收敛验证（1.03B Tokens 三阶段 `4K -> 128K` 实测）

![1B 混合架构在 4x RTX 5090 上的三阶段 Loss 与 PPL 收敛曲线](docs/assets/loss_ppl_1b_128k_4x5090.png)

基于 1B 混合架构（`0.84B` 参数，`32L: 24 GDN-2 + 8 MLA`，`d=1280, H=20`，`BF16 + TE FP8`，`Muon + Lion8bit`，配置文件见 [1b_1bval_128k.json](configs/models/1b_1bval_128k.json) 与 [wsd_smooth.json](configs/curriculum/wsd_smooth.json)）在 `4 x RTX 5090` DDP 上的端到端三阶段实测（`2,000` 步，累计 `1.03B` tokens，`516K tok/step`，总耗时 `3.14 小时`）：

- **数值稳定性**：全程 FP8 训练并依次完成 Stage 1 -> Stage 2（`U-MoLT-CT1` 双循环）与 Stage 2 -> Stage 3（`4K -> 128K` 上下文扩展）共 2,000 步，`0` 次 NaN、`0` 次发散。
- **Stage 1（`Step 1–1000`，`4K` 32L 线性）**：中位吞吐 `143.5K tok/s`（`3.60 s/step`，Peak `24.4 GiB`）；主 CE Loss 从 `11.36` 降至 `2.47`（15 步均线），固定 4K `EXTVAL1` 从 Step 100 的 `Macro BPB 2.293 (PPL 339.5)` 降至 Step 1000 的 `0.805 (PPL 8.73)`。
- **Stage 2（`Step 1001–1650`，`4K` `U-MoLT-CT1` 64 有效层）**：中位吞吐 `79.7K tok/s`（`6.47 s/step`，Peak `25.2 GiB`）；`[1450–1550]` WSD 余弦平滑数据过渡窗与结构切换隔离，全程无阶跃抖动，4K `EXTVAL1` 进一步降至 `Macro Loss 2.04` / `BPB 0.757` / `PPL 7.72`（`Code CLM 5.34`、`Code FIM 4.33`、`Math 4.58`、`NL 33.6`）。
- **Stage 3（`Step 1651–2000`，`128K` `16K x 8` HISA + Landmark + `U-MoLT-CT1` + 末 200 步余弦退火）**：中位吞吐 `62.6K tok/s`（`8.24 s/step`，Peak `25.6 GiB`）；末 20 步训练主 Loss 均值 `1.71`（`PPL 5.53`，Step 2000 落点 `1.56` / `PPL 4.74`）；128K `EXTVAL1`（5 轴，Step 1650 切换）从 Step 1700 的 `Macro Loss 2.02` / `BPB 0.676` / `PPL 7.52` 降至 Step 2000 的 `1.87` / `0.620` / `PPL 6.49`（`Code CLM 1.80`、`Code FIM 2.06`、`Math 3.79`、`LongCtx 23.5`、`NL 34.9`）。本轮 1.03B tokens 仍用于验证多阶段训练链路、平滑课程与数值稳定性，并非完整预训练基座模型。

---

## 快速开始

### 1. 安装依赖

要求 Linux + Python 3.10/3.12 + CUDA 12.8/12.9+（`nvcc` 可用）。仓库内的 CUDA 算子会在首次运行时自动 JIT 编译，无需单独打包安装。

```bash
git clone https://github.com/AA-zjr/flash-slop.git
cd flash-slop

# 安装对应 CUDA 版本的 PyTorch 后安装其余依赖
python3 -m pip install ninja packaging msgpack numpy pytest bitsandbytes transformers triton
```

开启完整 FP8 路径需要支持 `sm_120` 的 NVIDIA Transformer Engine（参考版本 `v2.10`，仓库附有源码编译脚本 [scripts/build_te_v210_openbayes.sh](scripts/build_te_v210_openbayes.sh)）。

### 2. 拉取测试样本

```bash
# 从 ModelScope 流式拉取一小份样本数据与配套 64K 分词器到 ./data/
python3 fetch_modelscope_sbstruct.py
```

### 3. 跑端到端基准（`bench.py`）

```bash
# 单卡 2B 128K
UMOLT_ENABLED=1 python3 bench.py \
  --suite e2e --mixer gdn2 --precision fp8 \
  --e2e-layers 32 --d-model 2048 --heads 32 \
  --seq-len 16384 --logical-chunks 8 --batch-size 1 --grad-accum 1 \
  --checkpoint-mode auto --real-data --e2e-warmup 1 --e2e-steps 3

# 单机 4 卡 DDP 2B 128K (2M tokens/step)
UMOLT_ENABLED=1 torchrun --standalone --nproc_per_node=4 bench.py \
  --suite e2e --mixer gdn2 --precision fp8 \
  --e2e-layers 32 --d-model 2048 --heads 32 \
  --seq-len 16384 --logical-chunks 8 --batch-size 1 --grad-accum 4 \
  --checkpoint-mode auto --real-data --e2e-warmup 1 --e2e-steps 3
```

无 GPU 环境下也可以跑纯 CPU 自检：

```bash
python3 bench.py --dry-run-check
python3 -m pytest -m "cpu or contract" -q
```

### 4. 跑训练（`train.py`）

```bash
# 单卡短测
python3 train.py --steps 10 --log-interval 1

# 使用内置预设进行单机 4 卡长训
torchrun --standalone --nproc_per_node=4 train.py \
  --preset 2b_s3_64k_umolt --long-train \
  --checkpoint checkpoints/run.pt --checkpoint-interval 100
```

全部命令行选项见 `python3 train.py --help` 与 `python3 bench.py --help`。

---

## 目录一览

```text
├── train.py                      # 训练入口（单卡 / torchrun 多卡）
├── bench.py                      # 端到端基准与硬件性能剖析入口
├── fetch_modelscope_sbstruct.py  # 拉取小体积测试样本与分词器
├── speed/                        # 模型、优化器、FP8 运行时及 CUDA/Triton 算子
├── scripts/                      # 基准模块、静态检查与辅助脚本
└── tests/                        # 单元测试与算子对齐测试
```

---

## 参与贡献

贡献分级（L1–L4）与提交流程见 [CONTRIBUTING.zh-CN.md](CONTRIBUTING.zh-CN.md)；使用 AI 编码工具贡献前请先让其阅读 [AGENTS.md](AGENTS.md)。

## 参考与致谢

- [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
- [NVIDIA Transformer Engine](https://github.com/NVIDIA/TransformerEngine) & [Megatron-Core](https://github.com/NVIDIA/Megatron-LM)
- DeepSeek MLA / MTP
- Landmark Attention
- U-MoLT（arXiv:2611.34923）
- Muon & Lion8bit（`bitsandbytes`）

## 许可证

采用 [Apache License 2.0](LICENSE) 开源；第三方覆盖与依赖保留其原始许可声明，见 [NOTICE](NOTICE)。
