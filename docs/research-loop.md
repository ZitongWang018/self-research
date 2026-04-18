# Cursor 驱动的研究循环

主入口推荐 **`input/run.md`**：顶部 YAML 描述活动、停止条件、参数空间与可选命令；正文写 Observe/Plan。保存后可用 `python -m core loop` 一键生成 `signals.generated.yaml`、更新反思草稿、在 `auto_run: true` 时进入真实批量实验；长时间无人值守见 `docs/long-running.md`。O-PAT-RE 各阶段与文件对应见 `docs/opatre.md`。

本仓库不把「编指标」交给脚本：Python 只做汇总、格式与可选自动化，**不生成实验数值**。

## 与 Memory Bank 的对应关系

与 `bank-temp` 一致，持久状态放在 `memory-bank/`：

| 文件 | 用途 |
|------|------|
| `projectbrief.md` | 研究题目、成功判据、非目标 |
| `activeContext.md` | 当前会话焦点、正在推进的一条线 |
| `tasks.md` | 研究任务与优先级（可比作 backlog） |
| `progress.md` | 已完成 / 阻塞 |
| `ideas.md` | 候选想法与简短依据（未承诺执行） |
| `experiments-log.md` | 人类可读实验流水（链到 `experiments/` 目录） |

需要结构化设计选项时，可沿用 `bank-temp` 的 `/creative`；需要落实代码或脚本时，用 `/build`。本仓库额外强调：**任何写入 `result.json` 的 metrics 须来自真实运行或你明确粘贴的结果**。

## 一轮循环（建议顺序）

1. **对齐目标**：读 `projectbrief.md`、`progress.md`，在 `activeContext.md` 写清本轮要回答的一个问题。
2. **提出或选取想法**：在 `ideas.md` 列出可检验陈述；选 1～2 条进入 `tasks.md`。
3. **设计实验**：写清自变量、因变量、对照、停止条件、资源上限。可引用 `kernel/banks/RESEARCH-BANK.md`、`DISCOVERY-BANK.md` 里的提示语，不必抄全文。
4. **执行**：在终端跑你的训练/评测脚本，或让 Cursor 改代码后由你本地执行。**禁止**让 Cursor 在没有日志/文件依据时填写指标。
5. **记录**：在 `experiments/<campaign>/<id>/` 下放 `result.json`（可由 `python -m core record init` 生成骨架后再编辑），并追加一行到 `experiments-log.md`。
6. **分析**：同类实验攒一批后运行 `python -m core analyze`，读 `_meta/reports/summary.md`；由 Cursor 在 `progress.md` 或专门小节写「结论与下一假设」。
7. **更新记忆**：把可复用的结论写进 `memory-bank/` 或 `kernel/project-notes/`，把过时的假设标掉。

## 何时用 `core run`

使用 **`input/signals.generated.yaml`**（由 `run.md` 经 `bootstrap` 生成），或自行从 **`input/signals.template.yaml`** 复制改名。命令：`python -m core run --signals <路径>`。自动运行前须配置会在实验目录写出 **`metrics.json`** 的命令，否则校验会失败。

## 指标从哪来

若使用 `experiment.command`，约定：子进程的工作目录为本次实验目录，成功结束后该目录下应有 **`metrics.json`**（UTF-8 JSON，值为数字）。解析逻辑见 `core/executor/experiment.py`。没有该文件则 `metrics` 为空，**不会用随机数填补**。

## 你可以配置什么

- 实验命令、环境变量、活动名：见 `input/signals.example.yaml`。
- Cursor：把本仓库的 `rules/ser-workflow.mdc` 放进项目的 `.cursor/rules/`，并可选安装 `bank-temp/.cursor/commands` 里的命令。
- 方法论片段：编辑 `kernel/banks/*.md` 或 `kernel/project-notes/*.md`，使之贴合你的领域。
