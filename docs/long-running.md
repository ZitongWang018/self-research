# 长时间运行

## 轮询 run.md（推荐简单场景）

在仓库根目录：

```bash
export PYTHONPATH="$(pwd)"
python -m core watch --interval 30
```

当 `input/run.md` 保存且内容变化时，会执行一轮 `loop`（解析 → 可选自动实验 → 反思 → 可选规则合并）。进程持续运行直到你 Ctrl+C 或进程被系统结束。

## 与 systemd/tmux

可把上条命令写进 systemd `ExecStart` 或 `tmux`/`screen` 会话，标准输出可重定向到 `_meta/watch.log`（自行 `tee`）。

## 注意

- `auto_run: true` 会真实调 `experiment.command`，请确认命令幂等、资源占用可接受。
- 指标仍须来自 **metrics.json** 或你事后补的 `result.json`，程序不会编造。
- 聊天里改 `run.md` 与本地编辑器保存效果相同，只要文件写入磁盘即可被 `watch` 检测。
