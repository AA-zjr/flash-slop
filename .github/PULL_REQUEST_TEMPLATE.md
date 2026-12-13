## 变更说明
<!-- 简要说明本次 PR 修改了哪些模块、目标及影响范围 -->

## 自动化检查（CPU CI）
- [ ] GitHub Actions `CPU CI`（语法编译 + 全量测试收集 + `cpu` / `contract` 用例）已通过

## 维护者手动验证与合入检查（Manual CD）
- [ ] 代码审查通过（无死代码、无静默吞异常、环境变量 fail-closed）
- [ ] 若涉及 `speed/`、`tests/kernels/` 或 `tests/integration/`，已在 GPU 环境手动运行回归（例如 `modal run scripts/modal_pytest_l40s.py`）并确认数值/性能无回退（纯文档或纯 CPU 改动可勾选并注明 N/A）
- [ ] 维护者确认可手动合入 `main`
