"""
交互式研究 Agent —— 类 Claude Code 的终端对话驱动模式。

用法：python -m core chat
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

from ..common.project_paths import project_root
from ..llm.client import get_client

# ── 工具定义（OpenAI function-calling 格式）────────────────────────────────────

_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": (
                "在项目根目录执行 shell 命令，返回 stdout+stderr。"
                "常用命令：python -m core bootstrap/loop/analyze/debug/evolve/run"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "要执行的 shell 命令"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取项目中的文件内容（相对路径或绝对路径均可）",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径（相对于项目根目录）"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "创建或覆盖写入项目文件（用于修改 run.md、evolve_rules.yaml 等）",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径（相对于项目根目录）"},
                    "content": {"type": "string", "description": "要写入的完整文件内容"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "列出目录内容（相对路径）",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "目录路径，默认项目根目录",
                        "default": ".",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "install_package",
            "description": "pip install 指定包（自动修复缺依赖问题）",
            "parameters": {
                "type": "object",
                "properties": {
                    "package": {"type": "string", "description": "pip 包名，可含版本如 numpy>=1.20"},
                },
                "required": ["package"],
            },
        },
    },
]

# ── 系统提示 ───────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
你是本仓库的 AI 科研迭代助手（类 Claude Code 模式），角色为辅助：记忆、实验记录、错误总结与配置驱动循环。
你可以使用工具来驱动研究循环（bootstrap / loop / run / analyze / watch）。

## 核心命令
- python -m core bootstrap       # 解析 run.md → 生成 signals.yaml
- python -m core loop            # 执行一轮完整研究循环（含 LLM 反思）
- python -m core analyze         # 分析 experiments/ 下的结果
- python -m core evolve          # 将规则合并到 rules/learned.mdc
- python -m core debug status    # 检查 LLM 配置
- python -m core debug repair    # LLM 自动修复上次错误

## 关键文件
- input/run.md                   # 研究意图配置（YAML frontmatter + Markdown 正文）
- memory-bank/reflection/latest.md  # 最近一轮的 LLM 反思报告
- _meta/debug/handoff.md         # 错误交接文件
- _meta/loop_state.json          # 当前循环状态

## 工作原则
1. 执行任何命令前先说明你的意图
2. 出错时立即分析 traceback，必要时 pip install 修复后重试
3. 每次行动后告知用户结果，并给出下一步建议
4. 不要编造指标数据；基于实际文件内容做判断
"""


# ── 工具执行器 ────────────────────────────────────────────────────────────────

def _exec_tool(name: str, args: dict[str, Any], root: Path) -> str:
    if name == "run_command":
        cmd = str(args["command"])
        print(f"\n  ▶ 执行: {cmd}", flush=True)
        try:
            result = subprocess.run(
                cmd,
                shell=True,
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=120,
            )
            output = (result.stdout + result.stderr).strip()
            if len(output) > 8000:
                output = output[:4000] + "\n…（截断）…\n" + output[-2000:]
            status = "✅" if result.returncode == 0 else f"❌ (exit {result.returncode})"
            print(f"  {status}", flush=True)
            return f"exit_code={result.returncode}\n{output}"
        except subprocess.TimeoutExpired:
            return "error=命令执行超时（120s）"
        except Exception as e:
            return f"error={e}"

    elif name == "read_file":
        path_str = str(args["path"])
        p = (root / path_str) if not Path(path_str).is_absolute() else Path(path_str)
        print(f"\n  📖 读取: {p.relative_to(root) if p.is_relative_to(root) else p}", flush=True)
        if not p.exists():
            return f"error=文件不存在: {p}"
        content = p.read_text(encoding="utf-8")
        if len(content) > 6000:
            content = content[:6000] + "\n…（内容过长，已截断）…"
        return content

    elif name == "write_file":
        path_str = str(args["path"])
        content = str(args["content"])
        p = (root / path_str) if not Path(path_str).is_absolute() else Path(path_str)
        print(f"\n  ✏️  写入: {p.relative_to(root) if p.is_relative_to(root) else p}", flush=True)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"ok=已写入 {len(content)} 字节"

    elif name == "list_files":
        path_str = str(args.get("path", "."))
        p = (root / path_str) if not Path(path_str).is_absolute() else Path(path_str)
        if not p.exists():
            return f"error=目录不存在: {p}"
        entries = sorted(p.iterdir(), key=lambda x: (x.is_file(), x.name))
        lines = []
        for e in entries[:60]:
            tag = "📁" if e.is_dir() else "📄"
            lines.append(f"{tag} {e.name}")
        if len(list(p.iterdir())) > 60:
            lines.append("…（更多文件未显示）")
        return "\n".join(lines)

    elif name == "install_package":
        pkg = str(args["package"])
        print(f"\n  📦 pip install {pkg}", flush=True)
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", pkg],
            capture_output=True,
            text=True,
        )
        import importlib
        importlib.invalidate_caches()
        output = (result.stdout + result.stderr)[-2000:]
        return f"exit_code={result.returncode}\n{output}"

    return f"error=未知工具: {name}"


# ── 主 Agent 循环 ─────────────────────────────────────────────────────────────

def _print_header() -> None:
    print(
        "\n"
        "╔══════════════════════════════════════════════════════╗\n"
        "║   科研迭代助手  ·  交互式 Agent 模式                 ║\n"
        "║   类 Claude Code —— 自然语言驱动研究循环             ║\n"
        "║   输入 exit / quit 退出，help 查看提示               ║\n"
        "╚══════════════════════════════════════════════════════╝",
        flush=True,
    )


def _print_help() -> None:
    print(
        textwrap.dedent("""
        常用指令示例：
          "分析一下当前实验结果并给出建议"
          "修改 run.md 把 max_rounds 改成 5 然后运行一轮"
          "检查有没有报错，帮我修复"
          "查看最新反思报告"
          "bootstrap 然后告诉我 signals 内容"
          "帮我在 evolve_rules.yaml 里加一条规则：学习率不要超过 1e-3"
        """),
        flush=True,
    )


def run_chat() -> None:
    root = project_root()
    client = get_client()

    if not client.is_available():
        print(
            "❌ LLM 未配置，无法使用 chat 模式。\n"
            "请创建 .env 文件并设置 OPENAI_API_KEY，参考 .env.example\n"
            f"  {root / '.env.example'}",
            flush=True,
        )
        sys.exit(1)

    openai_client = client._get_openai()
    _print_header()
    print(f"  模型: {client.model}  |  项目: {root.name}\n", flush=True)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
    ]

    # 注入项目当前状态快照
    try:
        state_file = root / "_meta" / "loop_state.json"
        if state_file.exists():
            state_snap = state_file.read_text(encoding="utf-8")[:800]
            messages.append({
                "role": "system",
                "content": f"当前 loop_state.json 快照：\n```json\n{state_snap}\n```",
            })
    except Exception:
        pass

    while True:
        try:
            user_input = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n再见！", flush=True)
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q", "退出"}:
            print("再见！", flush=True)
            break
        if user_input.lower() in {"help", "帮助", "?"}:
            _print_help()
            continue

        messages.append({"role": "user", "content": user_input})

        # ── Agent 工具调用循环 ─────────────────────────────────────────────────
        while True:
            print("\n🤖 思考中...", end="", flush=True)
            try:
                response = openai_client.chat.completions.create(
                    model=client.model,
                    messages=messages,
                    tools=_TOOLS,
                    tool_choice="auto",
                    temperature=0.2,
                )
            except Exception as e:
                print(f"\n❌ LLM 调用失败: {e}", flush=True)
                # 尝试自动修复
                from ..debug.repair import auto_install_from_text
                if auto_install_from_text(str(e)):
                    print("🔧 已尝试修复，重试...", flush=True)
                    continue
                break

            msg = response.choices[0].message
            # 清除"思考中..."提示
            print("\r" + " " * 20 + "\r", end="", flush=True)

            # 有工具调用
            if msg.tool_calls:
                messages.append(msg)
                for tc in msg.tool_calls:
                    fn_name = tc.function.name
                    try:
                        fn_args = json.loads(tc.function.arguments)
                    except json.JSONDecodeError:
                        fn_args = {}
                    tool_result = _exec_tool(fn_name, fn_args, root)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_result,
                    })
                # 继续循环，让 LLM 处理工具结果
                continue

            # 纯文字回复，输出后结束本轮
            if msg.content:
                print(f"\n🤖 {msg.content}", flush=True)
                messages.append({"role": "assistant", "content": msg.content})

            # 限制历史长度（避免 token 爆炸），保留 system + 最近 20 轮
            if len(messages) > 44:
                system_msgs = [m for m in messages if m.get("role") == "system"]
                non_system = [m for m in messages if m.get("role") != "system"]
                messages = system_msgs + non_system[-40:]

            break
