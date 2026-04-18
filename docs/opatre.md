# Observe → Plan → Act → Test → Reflect → Evolve

与仓库内文件的对应关系（便于跨会话衔接）：

| 阶段 | 含义 | 主要落点 |
|------|------|----------|
| Observe | 现象、日志、与 baseline 差异 | `input/run.md` 正文 `## Observe`，`memory-bank/progress.md` |
| Plan | 变量、对照、资源、停止条件 | `input/run.md` YAML `stop` / `param_space`，正文 `## Plan` |
| Act | 执行训练或脚本 | `experiment.command`；工作目录内 **metrics.json**；或 Cursor 本地执行 |
| Test | 结果是否支持/否定假设 | `experiments/.../result.json`，`python -m core analyze` |
| Reflect | 教训与下一假设 | `memory-bank/reflection/latest.md`，`memory-bank/progress.md` |
| Evolve | 固化规则与知识 | `evolve_rules` + `auto_evolve_rules`，或 `input/evolve_rules.yaml` → `rules/learned.mdc` |

一键管线：`python -m core loop` 会读 `input/run.md`，生成 `input/signals.generated.yaml`，在 `auto_run: true` 且校验通过时调用批量实验，再写 `memory-bank/reflection/latest.md`，并按配置合并规则。

状态机在 `_meta/loop_state.json`。实验设计、合并分析与停止条件见 **`docs/guidelines.md`**。
