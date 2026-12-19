---
description: Temporary workspace rule enforcing unified repository testing and strict separation between implementation authoring and test authoring.
---

# Unified & Independent Testing Discipline (临时持久化规则)

> **状态**：用户要求临时持久化（位于 `.agents/rules/`，后续按需可随时修订、转正或删除）。

在开发任何新功能、算子或优化时，必须严格遵守以下测试纪律：

1. **测试体系必须统一，禁止为新功能另起炉灶**
   - 所有测试必须统一归入仓库标准 `tests/` 分层结构（`tests/contracts/`、`tests/unit/`、`tests/kernels/<subsystem>/`、`tests/integration/`），严格使用 `pyproject.toml` 注册的 pytest markers（`cpu`、`gpu`、`tilelang`、`fp8`、`integration`、`contract`），并通过统一入口（本地 `pytest` / 远端 `scripts/modal_pytest_l40s.py`）执行。
   - **优先扩展已有统一测试**（向既有模块级/集成级测试补充参数化场景与开关组合），而不是每做一个功能就复制一套平行测试脚本或专用 runner。

2. **严禁“自己写代码、自己写测试”的同源闭环（写测分离）**
   - 实现代码的人/上下文**不得**同时编写该功能的验收测试；测试必须由**独立的测试/对抗审查上下文**（独立 subagent 或独立审阅轮次）基于外部契约、数学定义与真实上游调用链来设计和验收，不得照搬实现者的注释或内部假设。
   - 测试断言必须具备**变异杀伤力**（故意破坏核心快路径、缓存复用或边界处理时，测试必须失败），杜绝把实现侧错误前提同时写进代码和断言的“自证闭环”。

3. **新功能覆盖率必须贯通四层（交付前显式核验缺口）**
   - **L0 静态契约层（`tests/contracts/`）**：镜像同步（`speed/overlays/fla` vs `fla/fla`）、`bootstrap.py` 环境变量注册、静态核纪律审计。
   - **L1 算子原语层（`tests/kernels/`）**：对照独立高精度参考实现的数值奇偶性、脏输入/非整除边界、allocator NaN 投毒、sanitizer 检查。
   - **L2 模块完整生命周期层（`tests/kernels/` + `tests/integration/`）**：必须覆盖完整 `nn.Module` / `autograd.Function` 的真实 `forward → recompute → backward` 闭环（包含中间张量丢弃、flag 跳变、cache 命中且 `misses == 0`、与现有开关如 `beta_guard`/`recompute_mode`/`FP8` 组合后的 `ON vs OFF` 输出与全参数梯度奇偶性），不得只测裸底层函数。
   - **L3 集成与性能门禁层（`tests/integration/`）**：多块/长序列（达到真实触发阈值与跨逻辑块状态传递）下的端到端数值一致与相对串行基线的真实加速比验证。

4. **交付前必须先评估“现有统一测试是否足够覆盖”**
   - 每次新增功能或改动关键路径时，先盘点现有 `tests/` 覆盖盲区并汇报用户，再由独立测试角色将缺口补入统一测试集，最后一次性触发远端 GPU 验证，避免带盲区上云烧钱。

5. **测试与性能评估必须基于真实训练（禁止仅靠随机初始化下结论）**
   - **禁止用 Step-0 纯随机权重 + 均匀随机 token（`randint(0, V)`）的单步跑分来决定优化取舍或校准代价模型**：冷启动随机分布会同时扭曲多项真实训练特征——例如 GDN-2 退化为 100% 弱衰减导致 true-skip 失效、CutCE 退化为近似均匀 softmax + 均匀 target 导致 `filter_eps`/`VocabOrdering` 失效、FP8/NVFP4 缺乏真实激活 outlier 与延迟缩放（`DelayedScaling`）稳态 amax 轨迹。
   - **统一基准与测试夹具必须贴近真实训练**：
     - **E2E A/B 与代价模型校准（AutoCP / 算子路由）**：优先基于真实训练语料流（`speed/data/` SBSTRUCT/真实语料）与真实训练态权重（加载已训练 checkpoint，或先跑真实语料温热步数进入稳态 loss/decay/amax 后再计时与采样 CUPTI）；如受环境限制无外部数据集，必须使用标定好的真实训练统计分布（混合强/中/弱衰减、Zipfian 词频与低熵 logits、真实 FIM `ignore_index` 掩码）并显式区分 `realistic-train` 与 `cold-init`。
     - **L1/L2 正确性与回归测试**：保留极端/脏输入边界测试以防数值漏洞，同时必测真实训练分布夹具（含多步真实训练状态演化、`DelayedScaling` 稳态、`beta_guard`/衰减混合态）。
     - **低精度扩展（FP8 / NVFP4）验收**：必须基于真实多步训练轨迹对比 BF16 基线（逐 step `loss`、`grad_norm`、GDN-2 状态范数、FP8 amax 稳定性），不得仅凭单步随机高斯张量 cosine 放行。
