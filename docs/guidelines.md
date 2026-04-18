# 实验与停止：协作准则（雏形）

以下为**约定**，代码只做汇总与停条件判断；具体测哪些量、怎么画图由你的脚本与 Cursor 执行。

## 一次测验多记几个量

在同一轮实验里，尽量把**同一条件下可复现**的统计量写进 **`metrics.json`**（或事后写入同一 `result.json`），例如：主指标、方差、校准误差等。避免为每个标量单独开一轮只改一个开关，除非对照设计本来就需要隔离变量。

## 跑完后：猜想 → 结论 → 下一轮

在 `memory-bank/reflection/latest.md` 或 `progress.md` 用简短条目写清：哪些假设被支持/否定、下一步**最小**要改什么。下一轮把新假设写进 `input/run.md` 的 `hypotheses` 或 `ideas.md`。

## 同类合并分析

同一 `campaign_id` 或 `family` 的多次运行，攒一批后用 `python -m core analyze` 做表和摘要；避免「每调一个参写一篇孤立分析」，除非该参数本身就是唯一自变量。

## 可视化

安装可选依赖后可出散点图（`core analyze`）。准则：**横轴用明确语义**（如学习率），纵轴用 `metrics` 里的主指标；同类实验同图可比。更复杂的图在脚本里生成，路径记入 `result.json` 的 `artifacts` 或笔记。

## 停止条件（成果或时间，不无故中断）

在 `run.md` / `signals` 的 `stop` 中配置：

- **成果导向**：`goals` 列表，例如某 `metric` 相对门槛 `gte`/`lte`（门槛可以是脚本算好的 **相对 baseline 的差**，把差值写入 `metrics.json` 的一个字段即可）。`require_all_goals: true` 表示全部满足才因目标停下。  
- **时间/轮次**：`max_seconds`、`max_rounds`。  
- **仅配置了 goals 且长期达不到**：会一直跑到轮次/时间用尽；若不想卡死，请同时设 `max_rounds` 或 `max_seconds`，或设 `allow_infinite: true` 并自行在系统层结束进程。

引擎内的**优先级**为：先判时间上限，再判轮次上限，再判 goals（且当轮 metrics 齐全时）。不会在中间插入「等人按键」类逻辑；你停止的方式是改配置或结束 `watch` 进程。

## 与 baseline 的差距

若需「超过 baseline 多少」，在训练脚本里先算出差值（例如 `metric_delta`），写入 `metrics.json`，再在 `goals` 里对该字段设 `gte: 0.05`。本仓库不内置第二个 baseline 进程，以保持骨架简单。
