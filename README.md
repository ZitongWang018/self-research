# 科研迭代助手

轻量**辅助**骨架：记忆（`memory-bank/`）、错误与交接（`_meta/debug/`）、实验配置与批跑（`input/run.md` + `core run`/`loop`）、汇总分析（`core analyze`）、可选长时间轮询（`core watch`）。不包含领域模型或数据集。

**唯一详细说明：** [`docs/GUIDE.md`](docs/GUIDE.md)

## 安装与自检

```bash
cd /path/to/repo
pip install -r requirements.txt
# 可选：pip install -r requirements-optional.txt  # analyze 出图
export PYTHONPATH="$(pwd)"
pytest -q
```

## 常用命令

```bash
python -m core bootstrap    # run.md → signals.generated.yaml
python -m core loop         # 一轮：解析、可选 auto_run、反思草稿
python -m core watch        # 长时间：run.md 变更则再 loop
python -m core run          # 按 signals 批量实验
python -m core analyze      # 汇总 experiments/**/result.json
python -m core debug show   # 查看错误交接
```

交互式自然语言入口（需 LLM 配置）：`python -m core chat`。
