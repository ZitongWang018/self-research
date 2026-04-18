# 如何用好 `bank-temp` 与 `kernel`

## 目前是否「充分利用」

默认情况下，它们只是**放在仓库里的资源**，不会自动生效。要发挥长记忆与协作优势，需要你在 **Cursor 项目根** 做最小接线：

1. **Memory Bank 命令（bank-temp）**  
   - 将 `bank-temp/.cursor/commands/` 下的 `van.md`、`plan.md`、`build.md` 等复制或软链到你项目的 `.cursor/commands/`。  
   - 将 `bank-temp/.cursor/rules/` 中你需要的规则子集合并到 `.cursor/rules/`（可只选 `main.mdc` 与 `Core/memory-bank-paths.mdc` 一类核心文件，避免一次加载过多）。  
   - 这样 `/van`、`/plan` 等会读写 **`memory-bank/`** 里的 `tasks.md`、`activeContext.md` 等，与本仓库根目录的 `memory-bank/` 一致。

2. **本仓库专用**  
   - 把 `rules/ser-workflow.mdc`、`rules/learned.mdc`（可选）放进项目 `.cursor/rules/`。  
   - 把 `.cursor/commands/research.md` 一并放入，便于输入 `/research`。

3. **kernel（方法论片段）**  
   - `kernel/banks/*.md` 是提示模板，研究时在聊天里让 Cursor **按需打开**某一两个文件即可，不必全读。  
   - `kernel/project-notes/` 可放领域笔记；与 `memory-bank/progress.md` 分工：前者偏事实与决策，后者偏进展。

## 和 `input/run.md` 的分工

- **bank-temp**：任务复杂度、阶段命令、任务级记忆。  
- **本仓库**：`run.md` 驱动实验配置与可选自动化；`docs/opatre.md` 描述 O-PAT-RE 与文件对应。  
两者并行不冲突：大任务用 `/plan`，具体一轮实验用 `run.md` + `core loop`。

## 常见遗漏

- 只克隆仓库、不接 `.cursor`，则 **没有** Memory Bank 命令效果。  
- 规则与命令路径必须是 **当前 Cursor 打开的项目根** 下的 `.cursor/`，不是只放在 `self-evolving-researcher` 子目录却不链到工作区根。
