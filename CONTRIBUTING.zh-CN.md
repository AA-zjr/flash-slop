# 贡献指南

[English](CONTRIBUTING.md) | [简体中文](CONTRIBUTING.zh-CN.md)

感谢对 **Flash Slop** 的关注。仓库围绕 NVIDIA Blackwell（`sm_120a`，如 RTX 5090 / RTX PRO 6000）的混合架构训练持续演进，个人维护精力有限，希望每一份 PR 都目标清晰、验证真实、易于合入。

欢迎使用 AI 编码工具（Codex、Claude Code、Cursor、Antigravity 等）辅助开发与提交 PR；如使用 AI，请先让其完整阅读根目录 [AGENTS.md](AGENTS.md)。

---

## 贡献分级

按改动风险与验证要求分为四个等级，提 PR 时请注明所属级别：

| 级别 | 涵盖范围 | 是否需先开 Issue | 最低验证要求 |
|---|---|---|---|
| **L1 文档与工具** | 文档纠错、注释清理、单测补充、CI/分析/基准脚本、日志与 CLI 体验改进 | 否 | 本地通过全部 CPU CI 检查 |
| **L2 运行时与修复** | `train.py`、`speed/runtime/`、`speed/data/`、`speed/checkpoint/`、`speed/model/` 非算子逻辑 Bug 修复、显存规划、DDP 与续训修复 | 否 | 通过全部 CPU CI + 新增/补充防回归单测（附 1 行 Mutation Self-Check 确认测试可捕获故障） |
| **L3 算子与精度** | `speed/src/`（CUDA）、`speed/overlays/fla/`（Triton）、`speed/{gdn2,mla,fp8,loss,optim,rmsnorm}/` 的 kernel 优化、融合、FP8 精度恢复与优化器改动 | 建议（大改动） | 通过全部 CPU CI（含 CUDA 静态安全与零硬编码审计）+ 真实脏输入前/反向数值对齐测试；声称提速须附 `bench.py` 前后对比（含显卡型号、功耗、频率、温度） |
| **L4 架构与配方** | 新注意力/循环架构、checkpoint schema 变更、核心训练默认配方调整 | **必须** | 先在 Issue 对齐目标与维护成本后再实现，避免无效投入 |

> 没有 `sm_120` 显卡同样可以提交 L2/L3 修复或优化，但**必须在 PR 中明确说明「仅完成 CPU CI，未在实卡验证，需维护者复测」**，严禁伪造或隐瞒未运行的 GPU 测试结果。

---

## 提交流程

1. **拉取分支**
   - 从最新 `main` 切出功能分支，每个 PR 只解决一个明确问题，避免夹带无关格式化或顺手重构。
   - 如属 **L4** 改动，请先提 Issue 确认方向。

2. **编写代码与测试**
   - 遵循 [AGENTS.md](AGENTS.md) 中的硬性约定：
     - 新增/改名环境变量必须在 `speed/runtime/bootstrap.py` 的 `fixed` 与 `caller_overrides` 双重注册；
     - 多卡信息日志统一使用 `speed.runtime.logging` 中的 `log_rank0` / `log_verbose`；
     - `REQUIRE_*=1` 契约必须 fail-closed，禁止静默降级；
     - 新增测试必须标注 `pyproject.toml` 中已登记的 pytest marker（如 `cpu`、`contract`、`gpu`）。

3. **运行本地必检项**
   以下 4 条命令与 GitHub Actions [`.github/workflows/ci.yml`](.github/workflows/ci.yml) 完全一致，提交前请确保全部通过：

   ```bash
   # 1. 协议、大文件/二进制拦截、密钥扫描、全量 CUDA 静态安全与 py_compile
   python3 scripts/ci_hygiene.py

   # 2. 零硬编码与算子反模式 AST 审计
   python3 .agents/skills/no-hardcode-kernel-discipline/scripts/audit_hardcode_and_antipatterns.py \
     speed/gdn2 speed/overlays speed/model speed/mla speed/fp8 speed/optim speed/loss speed/rmsnorm speed/runtime

   # 3. 零 GPU 基准脚本自检
   PYTHONPATH=.:speed/overlays/fla python3 bench.py --dry-run-check

   # 4. 全量测试收集（严格 marker 检查）与 CPU/契约测试集
   PYTHONPATH=.:speed/overlays/fla python3 -m pytest --collect-only -q
   PYTHONPATH=.:speed/overlays/fla python3 -m pytest -m "cpu or contract" -v
   ```

4. **发起 PR**
   - 检查 `git status`，确保未混入数据集、checkpoint、日志、本地云平台配置或密钥。
   - 按 [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) 填写变更说明、贡献级别（L1–L4）、实际执行的验证命令与输出、以及对环境变量或 checkpoint 契约的影响。
   - 确认 GitHub Actions `CPU CI` 全绿后等待维护者审查；涉及 GPU 热路径的 PR 由维护者在实卡回归后手动合入。

---

## 明确不接受的情况

- 通过放宽测试容差、删除失败断言或 Mock 掉被测实现来强行让测试通过；
- 编造未实际运行过的 GPU 数值对齐或吞吐/显存数据；
- 在 `main` 重新引入已归档至 `archive` 分支的旧 Sandwich Loop-2（`LOOP_STEPS > 1`）；
- 提交 `.pt` / `.safetensors` / `.so` / `.whl` / profiler trace / 超过 5 MiB 文件或任何密钥与私有主机信息。

---

## 许可证

向本仓库提交的代码默认按照根目录 [LICENSE](LICENSE)（Apache License 2.0）开源发布。
