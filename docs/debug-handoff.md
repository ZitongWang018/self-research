# Debug 交接（LLM 驱动，非自动修复）

## 设计

- 脚本**只记录**异常与子进程输出，写入 **`_meta/debug/HANDOFF.md`** 与 **`last_failure.json`**。
- **不默认**执行 `pip install`，避免误装或破坏环境；是否安装由你在 Cursor 里与模型共同决定。
- 对 `No module named 'foo'` 类错误，交接里会给出**建议** pip 行（模块名→PyPI 名可能不准，需核对）。

## 命令

| 命令 | 作用 |
|------|------|
| `python -m core invoke -- <任意命令>` | 包装子进程；失败时写交接并保留退出码 |
| `python -m core debug show` | 打印 HANDOFF |
| `python -m core debug clear` | 删除交接文件 |

顶层 `python -m core …` 若抛出未捕获异常，也会写交接并退出码 1。

`watch` 内 `loop` 抛错时同样写交接，进程继续轮询（不因单次失败退出）。

## 与 Cursor

在 Cursor 中使用 **`/fix-debug`**（若已安装 `.cursor/commands/fix-debug.md`），或打开 `HANDOFF.md` 按其中步骤操作。
