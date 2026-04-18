# self-evolving-researcher

一体闭环（Observe–Plan–Act–Test–Reflect–Evolve）的**雏形**：`input/run.md` + `memory-bank/` + 可选 `core` 命令；易扩展，不绑死领域逻辑。实验准则与停止约定见 **`docs/guidelines.md`**；`bank-temp` / `kernel` 如何接入 Cursor 见 **`docs/using-bank-and-kernel.md`**。

## 我是否已充分利用 bank-temp 与 kernel

- **未接线前**：两者只是仓库内资源，**不会自动**变成长记忆或命令。  
- **充分利用**：需把 `bank-temp/.cursor/commands`（及所需 rules）合并到你 **Cursor 工作区根** 的 `.cursor/`，并启用本仓库的 `rules/ser-workflow.mdc`。详见 `docs/using-bank-and-kernel.md`。

## 目录速览

| 路径 | 作用 |
|------|------|
| `input/run.md` | 主配置与 Observe/Plan 正文 |
| `input/signals.generated.yaml` | `bootstrap` / `loop` 生成，给 `core run` 用 |
| `memory-bank/` | 跨会话笔记（与 bank-temp 约定一致） |
| `docs/guidelines.md` | 实验、合并分析、停止条件 |
| `docs/opatre.md` | O-PAT-RE 与文件对应 |
| `docs/long-running.md` | `watch` 长时间运行 |
| `docs/record-keeping.md` | 建议保留的最简记录 |
| `kernel/` | 方法论片段，按需打开 |
| `bank-temp/` | Memory Bank 命令与规则模板 |

## 使用方式（详细）

### 1. 环境

```bash
cd /path/to/self-evolving-researcher
pip install -r requirements.txt
# 可选作图：pip install -r requirements-optional.txt
export PYTHONPATH="$(pwd)"
```

### 2. 日常（以 Cursor 为主）

1. 编辑 **`input/run.md`**：填 `campaign_id`、`family`、`stop`（成果 `goals` 和/或 `max_seconds` / `max_rounds`）、`param_space`、`experiment.command`（若需自动跑）。正文写 Observe / Plan。  
2. 执行 **`python -m core bootstrap`** → 生成 **`input/signals.generated.yaml`**（默认已加入 `.gitignore`，克隆后需本地生成）。  
3. 若只需生成配置、不跑命令：保持 **`auto_run: false`**，在聊天里让 Cursor 按该配置协助你本地跑实验，再补 **`experiments/.../result.json`** 或确保命令写出 **`metrics.json`**。  
4. 若要自动批量调参：**`auto_run: true`**，且 `experiment.command` 非空，且命令在实验工作目录写出 **`metrics.json`**。然后 **`python -m core loop`**（或长时间 **`python -m core watch`**）。  
5. 同类结果攒一批后：**`python -m core analyze`**，看 `_meta/reports/`。  
6. 把可执行短教训写入 **`run.md` 的 `evolve_rules`** 并设 **`auto_evolve_rules: true`**，或编辑 **`input/evolve_rules.yaml`** 后 **`python -m core evolve`**。  
7. 在 Cursor 中合并 **bank-temp** 命令后，可用 **`/plan`**、**`/build`** 等配合 **`memory-bank/tasks.md`**；研究向可用 **`/research`**（若已安装本仓库 `.cursor/commands`）。

### 3. 仅跑 YAML（不经 run.md）

```bash
python -m core run --signals input/signals.generated.yaml
```

若文件不存在，程序会提示先 `bootstrap` 或复制 `signals.template.yaml`。

### 4. 停止条件怎么配

- **成果**：在 `stop.goals` 里写 `metric` / `op` / `value`。相对 baseline 的差请在你的脚本里算成字段（如 `delta_acc`）再写进 `metrics.json`。  
- **时间或轮次**：`max_seconds`、`max_rounds`。  
- 仅配置了 `goals` 但指标长期缺字段：不会因 goals 而停，直到时间/轮次用尽；见 **`docs/guidelines.md`**。

### 5. Debug 与「LLM 自我修复」

- 失败会写入 **`_meta/debug/HANDOFF.md`**（及 JSON），**不会自动 pip**。你在 Cursor 里读交接、决定装包或改代码，再重试。详见 **`docs/debug-handoff.md`**，命令 **`/fix-debug`**（若已安装 `.cursor/commands`）。  
- 包装任意命令：`python -m core invoke -- python -m core bootstrap`。  
- 清理交接：`python -m core debug clear`。

### 6. 一键环境（本地已可运行）

仓库内执行：`./scripts/setup_env.sh`（安装依赖、跑测试、尝试 `bootstrap`）。

### 7. 已知注意点（避免误用）

- **不会编造指标**；无 `metrics.json` 则 `metrics` 为空。  
- **`core run` / `loop` 中 auto_run** 需同时满足有限 `stop` 或 `allow_infinite: true`（见代码校验）。  
- **`watch`** 在文件内容变化时触发 `loop`；与聊天对话无直接耦合，除非你把结论保存进 `run.md`。环节上的判断、写什么分析，默认由 **LLM + 你**完成，Python 只记录与汇总。

## 测试

```bash
PYTHONPATH="$(pwd)" pytest -q
```
