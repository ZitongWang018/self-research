# RESEARCH — 一轮科研迭代

## 先读

- `input/run.md`
- `docs/GUIDE.md`
- `memory-bank/activeContext.md`

## 你要做的

1. 若只在聊天里达成共识：把可执行部分写回 `input/run.md`（YAML + Observe/Plan）。
2. 需要落盘并走工具链：`PYTHONPATH=<仓库根> python -m core loop`；长时间无人值守用 `python -m core watch`（见 `docs/GUIDE.md`）。
3. 把可固化教训写进 `run.md` 的 `evolve_rules` 并设 `auto_evolve_rules: true`，或写 `input/evolve_rules.yaml` 后执行 `python -m core evolve`。
4. 在 `memory-bank/reflection/latest.md` 或 `progress.md` 补充语义层反思（科研结论由你或用户把关）。

## 不要

- 不要虚构指标；`metrics.json` / `result.json` 是唯一依据。
