# RESEARCH — O-PAT-RE 一轮

## 先读

- `input/run.md`（主配置与观察）
- `docs/opatre.md`
- `memory-bank/activeContext.md`

## 你要做的

1. 若用户只改了聊天：把共识写回 `input/run.md`（YAML + Observe/Plan）。
2. 需要落盘并走工具链时：建议用户或你执行 `PYTHONPATH=<仓库根> python -m core loop`；长时间跑用 `python -m core watch`（见 `docs/long-running.md`）。
3. 把教训写成可执行短句：放进 `evolve_rules` 并设 `auto_evolve_rules: true`，或写入 `input/evolve_rules.yaml` 后运行 `python -m core evolve`。
4. 在 `memory-bank/reflection/latest.md` 或 `progress.md` 补充语义层反思（机器不会替你写科研结论）。

## 不要

- 不要虚构指标；`metrics.json` / `result.json` 是唯一依据。
