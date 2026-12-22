# Archive（历史算法与旧版实现考古目录）

本目录保存已从主线 `speed/` 移出的历史实现与旧版实验代码，仅供考古与算法参考，**不参与运行时导入、预检与生产训练**。

| 目录 | 文件数 | 摘要 |
| :--- | :---: | :--- |
| `archive/landmark_mla_legacy/` | 19 | 细粒度 HISA token 剪枝（`triton_hisa.py` / `hisa_training.py` / `hisa.py`）、旧 `mla_unified/` (`torch.library.custom_op`)，以及被 `speed/mla/fused_pipeline.py` 取代的拆散 MLA/Landmark 实现（`triton_exact.py`、`triton_split.py`、`api.py`、`sparse_landmark.py`、`pack.py`、`rope.py`、`backends.py`）。活跃的小型配置/历史裁剪函数已抽入 `speed/mla/config.py`。 |
| `archive/kda/` | 16 | 旧版 KDA 线性注意力整包（`speed_kda/`，已被 GDN-2 替代）及 5 个与上游 FLA 0.6.0 分叉的旧版 FLA KDA overlay 文件（`fla_overlay_kda/`）。9 行层排布函数 `is_kimi_kda_layer` 已移入 `speed/common.py`，GDN-2 所需的 `fla/ops/kda/{replay_cache,chunk_bwd,gate}.py` 保留在 `speed/overlays/fla/`。 |
| `archive/nvfp4/` | 9 | R22–R29 期间锁死 32L KDA + TE 2.17.1 + 无源码 Python 3.12 `.so` 的 SM120 NVFP4 方案。 |
| `archive/gdn2_legacy/` | 5 | 已被 6 个纯 CUDA 内核全面取代的 GDN-2 TileLang 实现（`conv_norm_tilelang.py`、`wy_intra_gate_tilelang.py` 及对应 2 个 TileLang 测试）与被 `GDN2_FUSED_BW_IN_KERNEL=1` / CUDA M3a 旁路的 `fused_gates.py`。 |
| `archive/data_legacy/` | 1 | 硬编码本地私盘路径的旧版原生多源数据读取器（`raw.py`，生产统一走 `speed/data/sbstruct.py` 在线 FIM 流）。 |
| `archive/loop2_legacy/` | 7 | 旧版 Sandwich Core / Full-Stack Loop2 运行时整包（`__init__.py`、`context.py`、`checkpoint.py`、`execution.py`、`fp4_runtime.py` 及对应测试 `test_sandwich_loop_and_ddp.py`、`test_gpt_and_loop2_smoke.py`），已被主线单遍 `loop=1` 与 U-MoLT-CT1（`arXiv:2611.34923`）全面取代。活跃的 `activation_checkpoint` 封装已迁入主线 `speed/model/checkpoint.py`。 |
