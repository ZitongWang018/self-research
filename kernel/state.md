# 仓库状态（self-evolving-researcher）

## 入口

- 意图与配置：`input/run.md` → 生成 `input/signals.generated.yaml`
- 闭环命令：`python -m core loop`、`python -m core watch`
- 实验产物：`experiments/<campaign>/<id>/result.json`，指标来自 `metrics.json` 或人工补全

## 目录

- `core/intent/`：解析 `run.md`
- `core/opatre/`：状态与 `run_loop_once`
- `core/evolver/rules_merge.py`：合并 `rules/learned.mdc`
- `memory-bank/`：跨会话笔记；`reflection/latest.md` 为机器草稿
- `bank-temp/`：可选 Memory Bank 命令与规则模板

## 工具

| 工具 | 命令 |
|------|------|
| Python | 3.10+ |
| 依赖 | `pip install -r requirements.txt` |
| 测试 | `PYTHONPATH=. pytest` |

## 最近约定

- 2026-04：引入 `run.md` 驱动 O-PAT-RE；规则去重追加到 `rules/learned.mdc`。
