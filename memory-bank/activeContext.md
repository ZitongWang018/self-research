## [R29] 信号驱动逐样本动态 ETD（SD-ETD）— 规划中，2026-04-09

**范式转变**：从所有历史策略（包括 S1）都使用固定 `[t_start=8, t_stop=22]`（样本集统计经验值），转向用推理时的中间信号为**每个样本独立决定** t_start 和 t_stop。

**核心信号（4 个）**：
- `attn_entropy[l]`：注意力权重熵（高=分散/探索，低=集中/收敛）
- `ffn_gate_norm[l]`：FFN SiLU gate 激活范数（高=大幅变换）
- `layer_similarity[l]`：相邻层余弦相似度（低=剧烈变化，是 T-block 核心区域）
- `rank_deficiency[l]`：有效秩比率（稳定秩/最大维度；低=高秩=表示复杂）

**算法系列**：
- A 系列（Phase 1）：单次前向，基于全局阈值在线检测（A1 熵阈值、A2 相似度谷值、A3 FFN 峰宽、A4 有效秩）
- B 系列（Phase 2）：无全局先验，纯个体相对信号——B1 全局分析后决定（双次前向），B2 EMA 在线相对检测（因果单次）
- C 系列（Phase 3）：多信号投票一致性 + N=500×7bench 大规模验证

**计划文件**：`/root/self-evolving-researcher/plan.md`

**状态：✅ R29 COMPLETED (N=50×5 bench)**

**关键结论**：
- H_核心 ✅：t_start 自发=8，t_stop 有方差（std=1.7~3.1）
- H_任务分化 ✅：BoolQ t_stop=19.7 << ARC-C t_stop=24.3（p<0.0001）
- B1_6sig：BoolQ +4%（t_stop 缩短有益），ARC-C 0%，宏观 -0.8%（短序列 t_stop 偏大导致）
- 主要 bug 待修：B1_6sig 在短序列 benchmark 上 t_stop 系统性偏大 2-3 层

**待办**：R30 — adaptive_l_max + logit_lens_entropy t_stop 收敛门控

---

## [R28] 早期熵动态 S9-S12（COMPLETED — 2026-04-09）

**结果**：S9/S10/S12 ≈ Champion avg=0.577；S11_vshape=0.570（略低）。`best_strategy="Champion"`。
**结论**：熵信号正交维度已耗尽（S9-S12 与 S1/Champion 无法区分），需要转向非熵类信号。
**脚本**：`exp_round28_main.py`；结果：`results/round28_results.json`

---

## [R27] 评分修复 + MMLU 数学 + streak/浅熵 skip（COMPLETED — 2026-04-09）

**脚本**：`/root/autodl-tmp/loop_layer/experiments/exp_round27_main.py`  
**结果**：`experiments/results/round27_results.json`，图 `figures/r27_phase{1,2}_*.png`  
**总耗时**：约 65 min（Phase1 N=200×7 + Phase2 N=500/270/100×7）

### 环境与数据

- 无网/代理干扰时：`unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY`，并设 `HF_ENDPOINT=https://hf-mirror.com` 下载 `cais/mmlu` 子集；运行评估可设 `HF_DATASETS_OFFLINE=1` 走本地缓存。
- 新增 benchmark：**MMLU High School Mathematics**（Phase2 全量 270）、**MMLU College Mathematics**（100）。

### 评分修复（相对 R26）

- 多选题改为 `ETD/etd_forward.py` 的 `predict_mc_choice` / `loglikelihood_continuation`（续写对数似然之和），**不再**用拼接串末 token 的 logit。
- **校验**：Phase2 BoolQ Baseline **0.862**，与 R25 一致，确认评分可信。

### Phase 2 主表（N=500×5 原 bench + MMLU 全量）

| 策略 | BoolQ | ARC-C | ARC-Easy | CSQA | TruthfulQA | MMLU-HS | MMLU-Col | **Avg** |
|------|-------|-------|----------|------|------------|---------|----------|---------|
| Baseline | 0.862 | 0.532 | 0.840 | 0.674 | 0.280 | 0.407 | 0.340 | **0.562** |
| Champion / **S1** / S6–S8 | 0.880 | 0.574 | 0.840 | 0.688 | 0.298 | 0.396 | 0.370 | **0.578** |

（Champion 与 `S1_slope0.05_e53` 及 S6_streak4、S6_streak3、S7_e6low05、S8_compound **完全相同**。）

### 结论

1. **S6/S7/S8 未带来新行为**：各 bench `streak_8_skip_rate = 0`；在 S1 已开 ETD 的样本上，`rank_flip_streak_8` 与 `entropy@6` 条件与 `entropy@8`/slope 高度同向，**无正交增益**。
2. **数学任务分化**：MMLU-HS-Math 上 ETD 略差（0.407→0.396）；MMLU-Col-Math 上 ETD 更好（0.340→0.370，+0.030）。
3. **Avg 0.578 vs R25 的 0.654**：因 R27 **多两个数学子集**且整体更难，**不可与 5-bench 平均直接比数值**；在同套 5 bench 上趋势与 R25 一致（BoolQ/ARC-C/CSQA/TruthfulQA 等仍领先 Baseline）。

**当前最优因果策略（不变）**：`S1_slope0.05_e53`（R27 中新提出的 S6–S8 未超越）。

**Status**: ✅ R27 COMPLETED

---

## [R25] S1_slope0.05_e53：熵斜率复合门控最终验证 (COMPLETED — 2026-04-08)

**5-bench 大规模验证**：`S1_slope0.05_e53`，N=500×5，avg=0.654（vs Baseline 0.637，+0.017）。与 R27 的 7-bench 表分开解读。

### 算法定义（完全因果，单次前向传播）

```python
# 在层 6 和 8 测量 logit-lens 熵（仅用 h[0..8]，因果保证）
entropy_6 = logit_lens_entropy(h[6])
entropy_8 = logit_lens_entropy(h[8])
entropy_slope_8 = (entropy_8 - entropy_6) / 2.0

# 复合门控决策
if entropy_8 > 5.3 OR entropy_slope_8 > 0.05:
    t_stop = 22       # 高不确定性 / 熵仍在上升 → 完整 T-block
else:
    # 早停：搜索 [12, 22]，entropy[l] < 0.5 × entropy_8 时停止
    t_stop = 22 (fallback)

t_start=8, k=2, alpha=min(1.0, 6.0/n_t)
```

### R25 最终结果（N=500×5）

| 策略 | BoolQ | ARC-C | ARC-Easy | CSQA | TruthfulQA | **Avg** |
|------|-------|-------|----------|------|------------|--------|
| Baseline | 0.862 | 0.538 | 0.840 | 0.670 | 0.276 | 0.637 |
| Champion | 0.878 | 0.570 | 0.842 | 0.682 | 0.292 | 0.653 |
| EncBias-Filter | 0.872 | 0.568 | 0.848 | 0.682 | 0.296 | 0.653 |
| V2_gate_5.4（R23） | 0.878 | 0.566 | 0.840 | 0.682 | 0.292 | 0.652 |
| **S1_slope0.05_e53（R25）** | **0.878** | **0.574** | 0.846 | **0.682** | 0.292 | **0.654** |

### 信号特征（N=500 实测）

| Benchmark | entropy@8 均值 | slope@8 均值 | 全T-block保护率 |
|-----------|--------------|-------------|----------------|
| BoolQ | 5.639 | -0.068（下降） | 99.2% |
| ARC-C | 5.382 | +0.060（上升）| 78.6% |
| ARC-Easy | 5.384 | +0.071（上升）| 77.4% |
| CSQA | 5.552 | +0.075（上升）| 97.4% |
| TruthfulQA | 5.486 | -0.001（平坦）| 91.2% |

### 研究演进路径（R20→R25）

- **R20**：信号全剖面发现 loop_gain 极度稀疏，转向"每样本最优窗口"思路
- **R21**：因果在线选层，动态 t_start 有害，固定 t_start=8 是最优
- **R22**：固定 t_start=8，S4_ent_0.5 早停有效但 BoolQ 受损、CSQA 越界
- **R23**：entropy@8 门控（5.4）修复问题，avg=0.652 ≈ Champion/EBF
- **R24**：引入 entropy_slope@8，ARC-C 改善（slope>0 → 还在探索 → 保护）
- **R25**：N=500 大规模确认，avg=0.654 略超 Champion/EBF（0.653）

**Status**: ✅ COMPLETED

---

## 待办事项

- **R19**（conf_delta 信号）：TODO，已实现代码，待运行
- **R28**（见 `ETD_Research_Report.md`）：早期熵动态（如 entropy@4→8、V 形轨迹）以缓解 MMLU-HS-Math 上 ETD 轻微负迁移
- **TruthfulQA**：R27 Phase2 上 S1 为 0.298 vs BL 0.280（+0.018），仍弱于部分非因果基线历史值，可继续挖

---

## 历史记录（COMPLETED 轮次）

### [R17] EncBias-Adaptive: 路由策略 (COMPLETED)

EncBias-Adaptive 三向路由在所有阈值下均不如 EncBias-Filter（avg 0.643 vs 0.656）。PAW22-Only-Early 在 TruthfulQA 达 0.454（+0.178）但其他 benchmark 崩溃。

### [R18] 输入长度信号 (COMPLETED)

BoolQ 长度(147.2) >> 其他(16-32)，但 TruthfulQA(16.3) ≈ CSQA(19.1) ≈ ARC(26-32)，无法精确区分。LGP-EBF 策略整体低于 EBF。

### [R16] EncBias-Filter Champion (COMPLETED)

最佳非因果策略：EncBias-Filter avg=0.653-0.656（不同测量下），超过 Champion avg=0.653。encode_bias = mean(delta_gap[0:7]) / mean(delta_gap[7:22])，若 > 1.0 则跳过 ETD。
