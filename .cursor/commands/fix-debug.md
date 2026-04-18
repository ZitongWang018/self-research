# FIX-DEBUG — 读取交接并修复

当命令失败且已生成 **`_meta/debug/HANDOFF.md`** 时：

1. 打开并阅读该文件与 `_meta/debug/last_error.json`（若存在）。
2. 根据 Traceback **自行判断**（缺包、路径、逻辑错误），不要机械执行文中的 pip 行；若确认缺依赖，再在终端运行合适的 `pip install` 或修改 `requirements.txt`。
3. 修复后重试用户原来的命令（例如 `python -m core bootstrap`）。
4. 成功后执行：`python -m core debug clear`。

本流程由 **LLM 决策**，仓库脚本只负责记录失败，不自动安装包。
