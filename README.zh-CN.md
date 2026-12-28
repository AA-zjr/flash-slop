# Flash Slop

[![CPU CI](https://github.com/AA-zjr/flash-slop/actions/workflows/ci.yml/badge.svg)](https://github.com/AA-zjr/flash-slop/actions/workflows/ci.yml)

[English](README.md) | [简体中文](README.zh-CN.md)

面向 NVIDIA RTX 5090（`sm_120a`）的混合架构语言模型暴力训练仓库——AI 拼出来的烂代码，专榨 5090 算力，不包售后。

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

### 训练收敛验证（807M Tokens 实测）

![2B 混合架构在 4x RTX 5090 上的训练 Loss 与外部验证集 BPB 收敛曲线](docs/assets/loss_curve_2b_4x5090.png)

基于 2B 混合架构（`GDN-2 + MLA + U-MoLT-CT1`、`BF16 + TE FP8`、`Muon + Lion8bit`）在 `4 x RTX 5090` DDP 上的端到端长训稳定性与收敛验证（`391` 步，累计 `807M` tokens，`2.06M tok/step`）：

- **数值稳定性**：全程 FP8 训练与阶段切换共 391 步，`0` 次 NaN、`0` 次发散（`max grad_norm = 4.69`）。
- **训练 Loss**：Stage 1 线性阶段（Step 1–300，P0–P3 课程配比）主 Loss 由 `11.42` 降至 `2.87`；Step 301 切入 Stage 2 `U-MoLT-CT1` 双循环阶段后继续收敛，Step 391 在相同 P3 均衡配比下进一步降至 `2.70`（图中阶跃处为预定的课程配比切换点）。
- **外部验证集（`EXTVAL1`）**：四轴 Macro BPB 在 Step 300 由 `2.59` 降至 `1.00`；切入双循环后 Step 320 出现短暂适配回弹（`1.24`），Step 360 迅速回落至 `1.03`，其中数学（Math）BPB 降至 `0.67`（优于 Stage 1 的 `0.72`）。原本要跑 500 步（约 1B tokens）的，后面根本抢不到卡，一直停在 391 步到现在；本次仅作训练链路与数值稳定性验证，并非完整预训练模型。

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
