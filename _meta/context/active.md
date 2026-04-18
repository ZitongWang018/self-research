# Active Work

---

## Current Task

**etd-understand-v1**：通过 3 个前置实验（A/B/C）建立对 ETD 循环机制的可解释理解。
在此之前，不提出任何改进方案（改进方案的选择依赖实验结论）。

## Progress

- [x] etd-layer-sweep-v1 完成，99 格数据已收集
- [x] 深度统计分析完成，发现 BoolQ U 形 / ARC 单调 / 双簇结构 / t_end=24 全局 valley
- [x] 方法论纠偏：放弃角距离框架，放弃过早引入不动点理论
- [x] 主分析文档写入 `hypotheses/etd-loop-layer-understanding.md`
- [ ] **下一步（必须）**：实验 A — 隐层轨迹分析（约 30min，需模型在线）
- [ ] 实验 B — 逐层步长分析（约 20min）
- [ ] 实验 C — 答案概率变化分析（约 20min）
- [ ] 根据实验结论选择改进方案（R1/R2/R3）

## Key Context（快速恢复用）

| 项目 | 值 |
|------|---|
| 模型 | Qwen3-8B，36 层，全 full_attention，`/root/autodl-tmp/model_qwen` |
| 最优配置（BoolQ） | t_start=10, t_end=21, k=2 → 0.870 |
| 最优配置（ARC） | t_start=12, t_end=20, k=2 → 0.530 |
| 全局 valley | t_end=24（对所有 t_start 均成立） |
| 崩溃边界 | t_start ≤ 6 → ETD 退化为吸引子 |
| 数据位置 | `/root/autodl-tmp/loop_layer/ETD_layer_sweep/artifacts/sweep_results.csv` |

## Blockers

需要 GPU 在线才能运行实验 A/B/C。

---

*Archive this file with date-slug when etd-understand-v1 complete.*
