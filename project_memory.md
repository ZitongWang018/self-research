# 项目备忘

## 2026-04-09（loop_layer / Hugging Face）

- 中国大陆或代理异常时：先 `unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY`，再 `export HF_ENDPOINT=https://hf-mirror.com` 拉取 `cais/mmlu` 等；`datasets` 若在进程启动前已初始化，**仅在脚本内**设 `HF_DATASETS_OFFLINE` 可能无效，应在 shell 里 export 后再启动 Python。
- R27：`exp_round27_main.py` 使用 `predict_mc_choice` / `loglikelihood_continuation` 做多选题评分；BoolQ Baseline 0.862 与 R25 对齐可作为健全性检查。

## 2026-04-06

- 已移除占位实验与示例 signals；默认 `core run` 依赖 `signals.generated.yaml`（先 bootstrap）。  
- 新增 `docs/using-bank-and-kernel.md`、`docs/guidelines.md`、`docs/record-keeping.md`。  
- 停止逻辑：时间 → 轮次 → goals（metrics 齐全时）；相对 baseline 需脚本写入差值字段。
- 新增 `core/debug`：失败写 `_meta/debug/HANDOFF.md`；`invoke` 包装子进程；不自动 pip，由 LLM 读交接后决定。  
- `./scripts/setup_env.sh`：依赖 + pytest + bootstrap。
