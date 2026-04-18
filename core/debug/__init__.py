from .handoff import clear_handoff, write_handoff
from .repair import (
    RepairResult,
    auto_install_from_text,
    llm_diagnose_and_repair,
    try_repair_module_not_found,
)
from .report import _suggest_pip_lines

__all__ = [
    # handoff.py —— 错误快照写入
    "write_handoff",
    "clear_handoff",
    # repair.py —— LLM 驱动的自动修复
    "RepairResult",
    "auto_install_from_text",
    "llm_diagnose_and_repair",
    "try_repair_module_not_found",
    # report.py —— 静态依赖建议（规则回退）
    "_suggest_pip_lines",
]
