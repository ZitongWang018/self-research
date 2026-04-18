# 科研迭代助手 — 使用说明（单页）

本仓库是**辅助工具**：用 `input/run.md` 驱动配置，用 `memory-bank/` 与 `_meta/` 持久化记忆与错误，用 `python -m core` 做批量实验、分析与长时间轮询。智能体（或你本人）负责科研判断；代码只做记录、汇总与停条件判断。

## 能力一览

| 需求 | 落点 |
|------|------|
| 长记忆 | `memory-bank/*.md`、`memory-bank/index.json`（可手改） |
| 错误总结 / 反思 | `_meta/debug/`、`python -m core debug`；每轮 `loop` 会写 `memory-bank/reflection/latest.md` |
| 实验记录 | `experiments/<campaign>/<id>/result.json`；`python -m core record init` 生成骨架 |
| 假设与正文观察 | `input/run.md` 的 YAML：`hypotheses` + 正文 Observe/Plan |
| 指令遵循 | Cursor 启用 `rules/ser-workflow.mdc`；助手以 `run.md` 与真实 `metrics.json` 为准 |
| 长时间循环 | `python -m core watch`（轮询 `run.md` 变更后重复 `loop`） |

## 最短工作流

1. 编辑 **`input/run.md`**：填 `campaign_id`、`stop`、`param_space`、`experiment.command`（若需机器跑批）、`hypotheses`；正文写观察与计划。
2. **`python -m core bootstrap`** → 生成 `input/signals.generated.yaml`（该文件默认 `.gitignore`，勿手抄进仓库）。
3. 仅协作、不跑命令：`auto_run: false`，在 Cursor 里跑你自己的脚本，把指标写入各实验目录的 **`metrics.json`** / **`result.json`**。
4. 自动网格：`auto_run: true` 且 `experiment.command` 非空，命令需在实验工作目录写出 **`metrics.json`**。然后 **`python -m core run`** 或先 **`loop`**（会按需调用 run）。
5. 攒一批结果后：**`python -m core analyze`** → `_meta/reports/`。
6. 可固化短规则：写 `input/evolve_rules.yaml` 后 **`python -m core evolve`**（合并进 `rules/learned.mdc`）。

## 实验与停止（约定）

- 同一轮尽量把**可复现**的统计量写进同一 `metrics.json`，避免无意义拆轮。
- 跑完后在 `memory-bank/reflection/latest.md` 或 `progress.md` 写：假设被支持/否定、下一轮**最小**改动。
- **停止条件**在 `run.md` 的 `stop`：`goals`（指标门槛）、`max_rounds`、`max_seconds`。仅配 `goals` 且长期达不到时，会跑到轮次/时间上限。
- **禁止编造**：数值必须来自 `metrics.json` / `result.json`。

## 长时间运行

```bash
export PYTHONPATH="$(pwd)"
python -m core watch --interval 30
```

`watch` 在 `run.md` 内容变化时执行一轮 `loop`；结束方式：停进程或改配置。

## 调试与错误

- 失败时查看 **`_meta/debug/HANDOFF.md`**（若存在）、**`python -m core debug show`**。
- 清理：`python -m core debug clear`。
- 可选 LLM 辅助修复：`python -m core debug repair`（需配置 `OPENAI_API_KEY` 等，见 `.env.example`）。

## 与 Cursor 配合

- 将 `rules/ser-workflow.mdc` 复制或链到你工作区 `.cursor/rules/` 并启用。
- 命令片段见 `.cursor/commands/research.md`。
