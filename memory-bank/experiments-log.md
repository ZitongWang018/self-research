# 实验索引

| 日期 | campaign | id | 备注 | 产物路径 |
|------|----------|-----|------|----------|
| 2026-04-06 | etd-mechanism-v1 | exp-abc-r1 | 前置实验 A+B+C + R1，各100样本 | `/root/autodl-tmp/loop_layer/experiments/results/` |
| 2026-04-06 | etd-layer-sweep-v1 | sweep-qwen3-8b-99cells | ETD 层区间网格搜索，99组，BoolQ+ARC 各500样本 | `/root/autodl-tmp/loop_layer/ETD_layer_sweep/` |
| 2026-04-07 | etd-signal-profiling-r20 | r20-signal-profile | 层信号全剖面，N=200×5 | `results/round20_results.json` |
| 2026-04-07 | etd-causal-online-r21 | r21-causal-select | 因果在线选层（start/stop 独立），N=100→300×5 | `results/round21_results.json` |
| 2026-04-07 | etd-fixed-tstart-r22 | r22-dynamic-tstop | 固定 t_start=8 + 动态 t_stop，N=200×5 | `results/round22_results.json` |
| 2026-04-07 | etd-entropy-gate-r23 | r23-entropy-gate | 熵门控 V2_gate_5.4，N=500×5 | `results/round23_results.json` |
| 2026-04-08 | etd-slope-gate-r24 | r24-slope-gate | 熵斜率复合门控 + per-sample k，N=150→400×5 | `results/round24_results.json` |
| 2026-04-08 | etd-slope-gate-r25 | r25-final-validate | S1_slope0.05_e53 N=500大规模验证 | `results/round25_results.json` |
| 2026-04-09 | etd-r26-r27 | r26-broken-scoring | R26 评分/encode_bias 错误，结果废弃 | `exp_round26_main.py`（勿采信其结果） |
| 2026-04-09 | etd-r27-mmlu | r27-score-fix-mmlu | 正确 MC 评分 + MMLU HS/Col Math + S6–S8 | `results/round27_results.json` |

---

## Round 20: Layer Signal Profiling (COMPLETED — 2026-04-07)

**规模**: N=200 × 5 benchmarks

### 动机

R18 后研究方向重构。问题：哪些层信号能预测 ETD 是否对该样本有益？测试 6 种基于可解释性文献的信号。

### 关键结果

| 信号 | 最强相关 | r | p 值 |
|------|---------|---|------|
| final_entropy | BoolQ | +0.191 | 0.007** |
| ffn_gate_norm (peak layer) | — | 0.000 | 1.000 |
| mean_norm_delta | TruthfulQA | +0.066 | — |

Loop gain 极度稀疏（90%+ 样本 loop_gain=0）。FFN peak layer 恒定，无判别力。

**根本洞察**：放弃"预测 Champion 是否有益"，转向"为每样本找最优 (t_start, t_stop)"。

---

## Round 21: Causal Online Layer Selection (COMPLETED — 2026-04-07)

**规模**: N=100（Phase 1）→ N=300（Phase 2）× 5 benchmarks

### 关键结果

- C_start_norm 早停淘汰（0.22-0.47 准确率）
- 最佳因果策略 avg=0.628，低于 EBF=0.646
- TruthfulQA 有轻微增益（+0.010），但被 BoolQ/CSQA 损失抵消

**结论**：动态 t_start 有害，t_start=8 经验最优。固定 t_start，只动 t_stop。

---

## Round 22: Fixed t_start=8, Dynamic t_stop (COMPLETED — 2026-04-07)

**规模**: N=200 × 5 benchmarks

### 关键结果

- S4_ent_0.5 avg=0.643 = Champion
- ARC-Easy +0.015（早停有效），BoolQ -0.010（早停有害），CSQA 延伸至 25.2（越界）
- **entropy@8 区分任务**：BoolQ=5.64 > CSQA=5.55 > TQA=5.46 > ARC-C=5.39 > ARC-Easy=5.37

---

## Round 23: Entropy Gate V2_gate_5.4 (COMPLETED — 2026-04-07)

**规模**: N=500 × 5 benchmarks

### 关键结果

| 策略 | Avg | vs Baseline |
|------|-----|------------|
| Champion | 0.653 | +0.016 |
| EncBias-Filter | 0.653 | +0.016 |
| **V2_gate_5.4** | **0.652** | **+0.015** |

V2_gate_5.4 完全因果，avg=0.652，与 Champion/EBF（0.653）统计等价（差 0.001）。

---

## Round 24: Entropy-Slope Compound Gate (COMPLETED — 2026-04-08)

**规模**: N=150→400 × 5 benchmarks（Phase 1 筛选 + Phase 2 验证）

### 新信号

entropy_slope_8 = (entropy[8] - entropy[6]) / 2.0

实测：ARC-C/ARC-Easy slope > 0（熵上升，模型还在探索），BoolQ slope < 0（熵下降，模型收敛）

### 关键结果（Phase 2, N=400）

- S1_slope0.05_e53 avg=0.654 (+0.003 vs V2_gate_5.4)
- per-sample k=3 无效（BoolQ 30% 使用 k=3，无增益）

---

## Round 25: S1_slope0.05_e53 N=500 Final Validation (COMPLETED — 2026-04-08)

**规模**: N=500 × 5 benchmarks

### 最终结果

| 策略 | BoolQ | ARC-C | ARC-Easy | CSQA | TruthfulQA | Avg |
|------|-------|-------|----------|------|------------|-----|
| Baseline | 0.862 | 0.538 | 0.840 | 0.670 | 0.276 | 0.637 |
| Champion | 0.878 | 0.570 | 0.842 | 0.682 | 0.292 | 0.653 |
| EncBias-Filter | 0.872 | 0.568 | 0.848 | 0.682 | 0.296 | 0.653 |
| **S1_slope0.05_e53** | **0.878** | **0.574** | 0.846 | **0.682** | 0.292 | **0.654** |

**意义**：S1_slope0.05_e53 是迄今最佳因果策略，avg=0.654 略超 EBF/Champion（0.653），完全因果，无需额外前向传播。ARC-C 从 0.566 提升至 0.574（+0.008）。

---

## Round 26: 评分 Bug 与错误 encode_bias（ABORTED — 2026-04-09)

**结论**：结果**全部废弃**。多选题用「拼接串最后一 token logit」评分；EncBias 用 norm 比例冒充 encode_bias。S3–S5 与 S1 完全相同因 top1@8 阈值从未满足。

---

## Round 27: 正确评分 + MMLU 数学 + streak / 浅熵 skip（COMPLETED — 2026-04-09)

**规模**：Phase1 N=200×7 bench；Phase2 N=500（BoolQ/ARC/CSQA/TQA）、N=270（MMLU-HS-Math）、N=100（MMLU-Col-Math）

### 关键结果（Phase 2）

| 策略 | Avg（7 bench） | vs Baseline |
|------|----------------|------------|
| Baseline | 0.562 | — |
| Champion / S1 / S6–S8 | 0.578 | +0.016 |

- **S6_streak4 / S6_streak3 / S7_e6low05 / S8_compound** 与 **S1_slope0.05_e53** 数值逐点相同（skip 从未触发）。
- **MMLU-HS-Math**：Baseline 0.407 > Champion 0.396（ETD 略伤）。
- **MMLU-Col-Math**：Baseline 0.340 < Champion 0.370（ETD +0.030）。

**意义**：在可信评分下，S1 仍是最佳因果配置；新信号需与 `entropy@8`/slope **解耦** 才有价值（见报告 R28 草案）。
