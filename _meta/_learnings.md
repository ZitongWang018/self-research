# Learnings Log

Append-only record of discoveries. Each entry triggers a system update.

---

## 2026-04-06

**Context:** ETD Layer Sweep（etd-layer-sweep-v1，Qwen3-8B，99格网格搜索）
**Type:** pattern + gotcha + methodology

**What（发现的规律）：**
1. ETD 纯网格搜索（18.4h）揭示三个关键规律：
   - BoolQ 对 n_t（T 块深度）呈 U 形响应（小 T 和大 T 都可以，中等 T 最差）
   - ARC 对 n_t 呈单调响应，但从未超过 baseline
   - t_end=24 是全局 valley（与 t_start 无关）
2. Qwen3-8B 全部 36 层均为 full_attention（无 sliding window），角距离分层方法无效
3. |acc_k2 - acc_k3|（k 分歧量）与 acc_k3 有 -0.98 相关（稳定区），是极强代理指标
4. 崩溃区（t_start≤6）k3 BoolQ 固定在 0.630≈True 标签率，是退化吸引子
5. ARC 最优配置形成两个簇（大 D 小 T，或小 D 大 T），两种极端都可行

**What（方法论 gotcha）：**
- 角距离 → 静态几何量，不反映迭代动力学，跳过了这一步导致浪费时间
- 不动点/压缩映射框架 → 过早引入数学框架，没有先在数据中找到支持证据
- 正确做法：先统计发现 → 归纳抽象规律 → 用前置实验验证 → 再提改进方案

**Why（为什么重要）：**
- "理解先于改进"是核心方法论。直接做"自动检测"实验而跳过"理解为什么"会导致：
  即使 CR 或 KAR 作为代理有效，也不知道从哪里改进循环机制本身
- ETD 的核心问题不是"哪个 (t_start,t_end) 最优"而是"循环到底在做什么，什么时候有效"

**Applied to:**
- `memory-bank/hypotheses/etd-loop-layer-understanding.md`（主分析文档）
- `memory-bank/ideas.md`（分类：前置实验 vs 改进方案）
- `input/run.md`（campaign 更新为 etd-understand-v1）
- `memory-bank/reflection/latest.md`（修正了之前错误的方向）
