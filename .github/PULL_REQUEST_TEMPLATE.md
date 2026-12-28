## 变更说明
<!-- 简述根因、改动内容及涉及的模块 -->

## 贡献分级（见 `CONTRIBUTING.md`）
- [ ] **L1** 文档、单测、CI / 工具脚本、日志或 CLI 改进
- [ ] **L2** 训练运行时、数据流、DDP / 续训或非算子 Bug 修复
- [ ] **L3** CUDA / Triton / FP8 / 优化器等算子或精度路径改动
- [ ] **L4** 架构、checkpoint schema 或默认配方变更（关联 Issue：`#`）

## 契约与兼容性影响
<!-- 无影响可填"无" -->
- 新增/变更环境变量（已在 `speed/runtime/bootstrap.py` `fixed` + `caller_overrides` 双重注册）：
- CLI / checkpoint schema / `metrics.jsonl` 变更：

## 本地与自动化验证
- [ ] `python3 scripts/ci_hygiene.py`
- [ ] `python3 .agents/skills/no-hardcode-kernel-discipline/scripts/audit_hardcode_and_antipatterns.py speed/gdn2 speed/overlays speed/model speed/mla speed/fp8 speed/optim speed/loss speed/rmsnorm speed/runtime`
- [ ] `PYTHONPATH=.:speed/overlays/fla python3 bench.py --dry-run-check`
- [ ] `PYTHONPATH=.:speed/overlays/fla python3 -m pytest -m "cpu or contract" -v`
- [ ] 若新增单测，已完成 1 行 Mutation Self-Check 确认测试可捕获故障

<!-- 贴出关键通过计数；L2/L3 请注明 Mutation Self-Check 注入点 -->

### GPU 回归状态（仅选一项）
- [ ] 不涉及 GPU 热路径（N/A）
- [ ] 已在 CUDA 实卡完成前/反向数值对齐回归（及 `bench.py` 前后对比，附 GPU 型号、功耗、频率、温度）：
- [ ] 仅完成 CPU CI（无 `sm_120` 显卡，需维护者实卡验证）

## 维护者合入检查
- [ ] GitHub Actions `CPU CI` 全绿且无静默降级 / 放宽阈值 / 夹带敏感或大文件
- [ ] 若涉及 GPU 热路径，已在实卡复测数值与性能无回退，确认合入 `main`
