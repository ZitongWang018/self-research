"""
LLM 驱动的运行时自动修复模块。

当程序抛出异常时（尤其是 ModuleNotFoundError、ImportError、FileNotFoundError），
此模块会：
  1. 将错误 + 上下文发送给 LLM
  2. LLM 诊断根因并给出 shell 修复命令列表（主要是 pip install）
  3. 逐条执行修复命令
  4. 返回 RepairResult（含 should_retry 标志供调用方重试原始操作）

即使 LLM 不可用，也支持纯规则回退（ModuleNotFoundError 时解析包名直接安装）。
"""
from __future__ import annotations

import importlib
import re
import subprocess
import sys
import traceback as tb_mod
from dataclasses import dataclass, field
from typing import Any

from ..llm.client import get_client

# ── 系统提示 ───────────────────────────────────────────────────────────────────

_REPAIR_SYSTEM = """\
你是一个 Python 项目运行时自动修复助手。当给你一段 Python 错误信息时，你需要：
1. 判断根因（缺少依赖、配置缺失、代码 bug 等）
2. 给出可在 shell 中直接执行的修复命令列表（主要是 pip install）
3. 判断修复后是否值得重试

仅返回合法 JSON，格式：
{
  "diagnosis": "错误根因简述（中文）",
  "fix_commands": ["pip install xxx", "pip install yyy==1.2.3"],
  "should_retry": true,
  "confidence": 0.9,
  "explanation": "详细说明（可选）"
}

规则：
- fix_commands 只能包含幂等 shell 命令（pip install 优先）
- 无法自动修复时返回 fix_commands: []，should_retry: false
- 代码 bug 类错误（IndexError、逻辑错误等）无法靠命令修复，直接返回空 fix_commands
"""

# 常见包名映射（import 名 → pip 包名）
_MODULE_TO_PACKAGE: dict[str, str] = {
    "yaml": "PyYAML",
    "cv2": "opencv-python",
    "PIL": "Pillow",
    "sklearn": "scikit-learn",
    "bs4": "beautifulsoup4",
    "dotenv": "python-dotenv",
    "openai": "openai",
    "httpx": "httpx",
    "aiohttp": "aiohttp",
    "requests": "requests",
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "scipy": "scipy",
    "torch": "torch",
    "tensorflow": "tensorflow",
    "transformers": "transformers",
    "tqdm": "tqdm",
    "rich": "rich",
    "click": "click",
    "typer": "typer",
    "pydantic": "pydantic",
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "sqlalchemy": "SQLAlchemy",
    "alembic": "alembic",
    "redis": "redis",
    "celery": "celery",
}


@dataclass
class RepairResult:
    success: bool
    diagnosis: str = ""
    fix_commands: list[str] = field(default_factory=list)
    executed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    should_retry: bool = False
    error: str = ""


# ── 内部工具 ───────────────────────────────────────────────────────────────────

def _format_error(exc: BaseException, context: dict[str, Any] | None = None) -> str:
    import json as _json

    tb = tb_mod.format_exc()
    lines = [
        f"错误类型: {type(exc).__name__}",
        f"错误信息: {exc!s}",
        "",
        "Traceback:",
        tb,
    ]
    if context:
        lines += ["", "上下文 (JSON):", _json.dumps(context, ensure_ascii=False, default=str, indent=2)]
    return "\n".join(lines)


def _fallback_module_name(exc: BaseException) -> str | None:
    """从 ModuleNotFoundError / ImportError 中提取顶层模块名。"""
    msg = str(exc)
    m = re.search(r"No module named '([^']+)'", msg)
    if not m:
        m = re.search(r"cannot import name .+ from '([^']+)'", msg)
    if not m:
        return None
    return m.group(1).split(".")[0]


def _execute_commands(commands: list[str]) -> tuple[list[str], list[str]]:
    """执行命令列表，返回 (成功列表, 失败列表)。"""
    executed: list[str] = []
    failed: list[str] = []
    for cmd in commands:
        print(f"[debug/repair] 🔧 执行: {cmd}", flush=True)
        try:
            ret = subprocess.run(cmd, shell=True, text=True, capture_output=False)
            if ret.returncode == 0:
                executed.append(cmd)
                print(f"[debug/repair] ✅ 成功: {cmd}", flush=True)
            else:
                failed.append(cmd)
                print(f"[debug/repair] ❌ 失败 (exit {ret.returncode}): {cmd}", flush=True)
        except Exception as e:
            failed.append(cmd)
            print(f"[debug/repair] ❌ 异常: {e}", flush=True)
    # 安装新包后刷新 importlib 缓存
    importlib.invalidate_caches()
    return executed, failed


# ── 公开 API ───────────────────────────────────────────────────────────────────

def auto_install_from_text(error_text: str) -> bool:
    """
    从错误文本提取缺失包名并 pip install。
    优先走 LLM；不可用时回退到正则规则。
    """
    client = get_client()
    if client.is_available():
        try:
            result = client.ask_json(
                f"以下 Python 错误需要安装哪个 pip 包？\n\n{error_text}",
                system="你是 Python 依赖解析器。仅返回 JSON：{\"pip_package\": \"包名\", \"explanation\": \"说明\"}",
            )
            pkg = str(result.get("pip_package", "")).strip()
            if pkg:
                ret = subprocess.run(
                    [sys.executable, "-m", "pip", "install", pkg],
                    capture_output=True,
                )
                importlib.invalidate_caches()
                return ret.returncode == 0
        except Exception:
            pass

    # LLM 不可用 —— 纯规则
    m = re.search(r"No module named '([^']+)'", error_text)
    if m:
        raw = m.group(1).split(".")[0]
        pkg = _MODULE_TO_PACKAGE.get(raw, raw)
        ret = subprocess.run(
            [sys.executable, "-m", "pip", "install", pkg],
            capture_output=True,
        )
        importlib.invalidate_caches()
        return ret.returncode == 0
    return False


def try_repair_module_not_found(
    exc: ModuleNotFoundError,
    context: dict[str, Any] | None = None,
) -> bool:
    """
    快速修复 ModuleNotFoundError：LLM 诊断 → 安装包 → 返回 should_retry。
    当 LLM 不可用时，回退到查 _MODULE_TO_PACKAGE 表。
    """
    result = llm_diagnose_and_repair(exc, context)
    return result.should_retry


def llm_diagnose_and_repair(
    exc: BaseException,
    context: dict[str, Any] | None = None,
    max_fix_commands: int = 5,
) -> RepairResult:
    """
    LLM 全自动诊断 + 执行修复命令。

    流程：
      格式化错误 → LLM 决策 → 执行 fix_commands → 返回 RepairResult

    当 LLM 不可用时，对 ModuleNotFoundError / ImportError 使用内置规则回退。
    """
    client = get_client()
    error_text = _format_error(exc, context)

    # ── LLM 路径 ──────────────────────────────────────────────────────────────
    if client.is_available():
        try:
            decision = client.ask_json(error_text, system=_REPAIR_SYSTEM)
            diagnosis = str(decision.get("diagnosis", ""))
            raw_cmds: list[str] = [
                str(c) for c in (decision.get("fix_commands") or []) if c
            ][:max_fix_commands]
            should_retry = bool(decision.get("should_retry", True))
            explanation = str(decision.get("explanation", ""))
            print(
                f"[debug/repair] 🧠 LLM 诊断: {diagnosis}",
                flush=True,
            )
            if explanation:
                print(f"[debug/repair] 💡 {explanation}", flush=True)

            if not raw_cmds:
                return RepairResult(
                    success=False,
                    diagnosis=diagnosis,
                    should_retry=False,
                    error="LLM 判断此错误无法通过命令自动修复",
                )

            executed, failed = _execute_commands(raw_cmds)
            return RepairResult(
                success=len(failed) == 0,
                diagnosis=diagnosis,
                fix_commands=raw_cmds,
                executed=executed,
                failed=failed,
                should_retry=should_retry and len(failed) == 0,
            )
        except Exception as llm_err:
            print(f"[debug/repair] ⚠️ LLM 调用失败，回退规则: {llm_err}", flush=True)

    # ── 规则回退：只处理缺包 ───────────────────────────────────────────────────
    if isinstance(exc, (ModuleNotFoundError, ImportError)):
        mod = _fallback_module_name(exc)
        if mod:
            pkg = _MODULE_TO_PACKAGE.get(mod, mod)
            cmd = f"{sys.executable} -m pip install {pkg}"
            executed, failed = _execute_commands([cmd])
            return RepairResult(
                success=len(failed) == 0,
                diagnosis=f"缺少包 {pkg}（规则回退，LLM 不可用）",
                fix_commands=[cmd],
                executed=executed,
                failed=failed,
                should_retry=len(failed) == 0,
            )

    return RepairResult(
        success=False,
        diagnosis="LLM 不可用且无匹配规则，无法自动修复",
        error="no_llm_no_rule",
        should_retry=False,
    )
