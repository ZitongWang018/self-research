# input

- **`run.md`**：主入口。填好 YAML 后 `python -m core bootstrap` 生成 `signals.generated.yaml`。
- **`signals.template.yaml`**：仅作结构参考；日常以 `run.md` 或生成的 `signals.generated.yaml` 为准。
- **`evolve_rules.yaml`**：`python -m core evolve` 读取，合并到 `rules/learned.mdc`（可为空列表）。
