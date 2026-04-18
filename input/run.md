---
campaign_id: "etd-understand-v1"
family: "etd-qwen3-8b"
notes: "前置理解实验：在提出任何自动检测或改进方案之前，先通过实验A/B/C搞清楚ETD循环的内部机制"

auto_run: false
auto_evolve_rules: false

generated_signals_path: input/signals.generated.yaml

stop:
  max_rounds: 3
  max_seconds: 7200
  allow_infinite: false
  require_all_goals: false
  goals:
    - metric: "cr_rank_match"
      op: "gte"
      value: 0.8

param_space:
  mode: grid
  bounds:
    t_start: [7, 9, 10, 12, 14, 15]
    t_end: [20, 21, 24, 27, 28]

experiment:
  command: []
  env:
    MODEL_PATH: "/root/autodl-tmp/model_qwen"
    N_PROBE_SAMPLES: "64"

hypotheses:
  - id: H-A
    statement: "T 循环对 BoolQ 有效是因为迭代表征快速收敛（delta_norm 衰减，cos_sim 保持高）；对 ARC 无效是因为振荡"
    prediction: "BoolQ 在 (10,21) 配置下 delta_norm[2]/delta_norm[1] < 0.5；ARC 该比值 > 0.7"
    falsification: "BoolQ delta 也不衰减，或两任务行为相似"
  - id: H-B
    statement: "层 24 的单层步长（step_size）在全 36 层中是局部极大值，导致 t_end=24 的 T 块二次迭代过冲"
    prediction: "层 24 的 step_size 比相邻层 23/25 高 >20%"
    falsification: "层 24 的 step_size 与周围层无显著差异"
  - id: H-C
    statement: "T 循环对 BoolQ 的主要贡献是强化已经正确的预测（benefit>0 for baseline_correct=True），而不是纠错"
    prediction: "baseline_correct=True 组：mean(benefit) > 0.01；baseline_correct=False 组：mean(benefit) ≈ 0"
    falsification: "两组 benefit 均 ≈ 0，或 benefit 主要来自纠错而非强化"

evolve_rules:
  - "H-A 若成立 → 'T 循环有效性 = 表征迭代收敛速度'成为后续所有实验的核心测量指标"
  - "H-B 若成立 → 层级步长分析替代角距离成为检测工具；t_end=24 从候选集移除"
  - "H-C 若成立 → 改进重点应在'让 T 循环对错误样本也有纠正能力'，而不是'更好地强化正确信号'"
---

## Observe

**来源实验**：etd-layer-sweep-v1（99 格纯遍历，2026-04-06，耗时 18.4h）

**三大关键发现**：

1. **t_start=7 处硬性相变**：t_start ≤ 6 时 ETD 退化为退化吸引子（k3 BoolQ 固定 0.630 ≈ True标签率 62%；k2 在 0.37 附近，与 k3 预测相反）。t_start ≥ 7 后正常（k2 均在 0.83+）。角距离无法预测此边界。

2. **t_end=24 全局 valley**：所有 t_start ∈ [7,15] 的最差 t_end 均为 24（绝无例外）。此 valley 与 T 块大小无关（n_t 范围 10-18 均出现），是层 24 本身属性。

3. **k-协议率是高效代理**：div = |acc_k2 - acc_k3| 与 acc_k3 Pearson 相关 -0.981（稳定区 n=81）。最小 div 的配置 BoolQ k2 均 ≥ 0.852，接近全局最优 0.870。

**已否定方法**：角距离（angle_distance.py）——静态几何量，与 T 块迭代动力学无关；Qwen3-8B 全 full_attention，无层类型差异可利用。

## Plan

**本轮目标**：通过实验 A/B/C 建立对 ETD 机制的可解释理解，结论将驱动下一轮的改进实验。

**三个前置实验**（按优先级）：

**实验 A（约 30min）：隐层轨迹分析**
- 配置：(t_start=10, t_end=21)，k=1..8，50 条 BoolQ + 50 条 ARC
- 输出：delta_norm[k], cos_sim[k], agreement[k] 随 k 的曲线
- 判断：BoolQ 和 ARC 的迭代行为是否如假设 H-A 所预测的那样不同

**实验 B（约 20min）：逐层步长分析**
- 配置：标准前向传播（output_hidden_states=True），64 样本
- 输出：每层 step_size = ‖h_after - h_before‖ / ‖h_before‖ 的折线图（层 0-35）
- 判断：层 24 是否有异常高的 step_size（验证假设 H-B）

**实验 C（约 20min）：答案概率变化分析**
- 配置：(t_start=10, t_end=21)，对 500 条 BoolQ 分 baseline_correct/incorrect 两组
- 输出：benefit = p(correct | k=2) - p(correct | k=1) 的均值和分布
- 判断：T 循环主要是强化正确还是纠错（验证假设 H-C）

**停止条件**：三个实验均完成并记录结论，或发现明显异常需要重设计时停止当前路线。

**风险**：实验 A 需要运行 k 次前向，内存可能有压力（8B 模型），考虑用 batch_size=1 逐样本运行。
