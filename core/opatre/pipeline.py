from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..common.project_paths import project_root
from ..evolver.rules_merge import append_learned_rules
from ..intent.parse_run_md import (
    RunIntent,
    parse_run_md,
    sha256_text,
    validate_intent_for_auto_run,
    write_signals_yaml,
)
from ..orchestrator.loop import run_campaign_loop
from .state import LoopPhase, write_loop_state

# 最多尝试自动修复几次后重试
_MAX_REPAIR_ATTEMPTS = 2


# ── 反思生成 ──────────────────────────────────────────────────────────────────


def _write_reflection_stub(
    intent: RunIntent, summary: dict[str, Any] | None, err: str | None
) -> Path:
    """静态模板反思（LLM 不可用时的回退）。"""
    root = project_root()
    d = root / "memory-bank" / "reflection"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "latest.md"
    body = intent.body_markdown or ""
    if len(body) > 4000:
        body = body[:4000] + "\n\n…（截断）"
    lines = [
        "# 最近一轮 O-PAT-RE 摘要",
        "",
        f"- campaign: `{intent.campaign_id}`",
        f"- family: `{intent.family}`",
        "",
        "## Observe / Plan（run.md 正文）",
        "",
        body or "（空）",
        "",
        "## Test 结果（机器）",
        "",
        "```json",
        json.dumps(summary or {}, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Reflect（人工或 Cursor 补充教训）",
        "",
        "- ",
        "",
        "## Evolve",
        "",
        "- 将可固化规则写入 `run.md` 的 `evolve_rules` 并设 `auto_evolve_rules: true`，"
        "或编辑 `input/evolve_rules.yaml` 后运行 `python -m core evolve`",
        "",
    ]
    if err:
        lines.extend(["## 错误", "", f"`{err}`", ""])
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def _write_reflection_llm(
    intent: RunIntent,
    summary: dict[str, Any] | None,
    err: str | None,
) -> Path:
    """
    LLM 驱动的深度反思生成。
    让 LLM 基于实验结果撰写有洞察力的 Markdown 报告；
    若 LLM 不可用或调用失败，透明降级到静态模板。
    """
    from ..llm.client import get_client

    client = get_client()
    if not client.is_available():
        print("[pipeline] LLM 不可用，使用静态反思模板。", flush=True)
        return _write_reflection_stub(intent, summary, err)

    body = intent.body_markdown or ""
    if len(body) > 3000:
        body = body[:3000] + "\n\n…（截断）"

    prompt = f"""你是一个 AI 研究助手，请为以下实验循环撰写深度反思报告（Markdown 格式）。

## 实验信息
- campaign: {intent.campaign_id}
- family: {intent.family}
- notes: {intent.notes or "（无）"}

## run.md 研究意图
{body or "（空）"}

## 实验运行结果（JSON）
```json
{json.dumps(summary or {}, ensure_ascii=False, indent=2)}
```

{"## 错误信息\\n" + err if err else ""}

请撰写包含以下章节的 Markdown 反思报告：
1. **核心发现（Observe）** —— 实验揭示了什么？
2. **分析与解释（Analyze）** —— 结果背后的原因是什么？指标意味着什么？
3. **结论与教训（Conclude）** —— 关键收获，可操作的结论
4. **下一步建议（Next Steps）** —— 具体的下一步行动（参数调整/假设变更/停止条件等）

要求：语言简洁专业；基于实际数据，不编造指标；若有错误，给出修复建议。
"""
    try:
        content = client.ask(prompt, temperature=0.3)
        root = project_root()
        d = root / "memory-bank" / "reflection"
        d.mkdir(parents=True, exist_ok=True)
        p = d / "latest.md"
        p.write_text(content, encoding="utf-8")
        print("[pipeline] ✅ LLM 反思已写入 memory-bank/reflection/latest.md", flush=True)
        return p
    except Exception as e:
        print(f"[pipeline] ⚠️ LLM 反思生成失败 ({e})，回退静态模板。", flush=True)
        return _write_reflection_stub(intent, summary, err)


# ── 意图验证（LLM 增强）────────────────────────────────────────────────────────


def _llm_validate_intent(intent: RunIntent) -> list[str]:
    """
    在硬编码校验通过后，用 LLM 做额外的语义校验，
    返回建议性警告（不阻断执行）。
    """
    from ..llm.client import get_client

    client = get_client()
    if not client.is_available():
        return []

    try:
        snippet = json.dumps(intent.raw_frontmatter, ensure_ascii=False)
        if len(snippet) > 2000:
            snippet = snippet[:2000] + "…"
        result = client.ask_json(
            f"以下是研究实验配置（YAML frontmatter）：\n\n{snippet}\n\n"
            "请检查是否有潜在问题（逻辑矛盾、配置遗漏、不合理参数等），"
            "返回 JSON：{{\"warnings\": [\"警告1\", \"警告2\"]}}",
            system=(
                "你是研究实验配置审查员。"
                "只返回 JSON，warnings 为空数组表示无问题。"
            ),
        )
        warnings = [str(w) for w in (result.get("warnings") or []) if w]
        if warnings:
            print(f"[pipeline] 💡 LLM 配置建议: {'; '.join(warnings)}", flush=True)
        return warnings
    except Exception:
        return []


# ── 主循环 ────────────────────────────────────────────────────────────────────


def run_loop_once(run_md: Path | None = None) -> dict[str, Any]:
    """
    单次闭环：解析 run.md → 写 signals.generated.yaml
              →（可选）执行批量实验（含 LLM 自动修复重试）
              → LLM 撰写 reflection
              →（可选）合并规则。
    """
    root = project_root()
    path = run_md or (root / "input" / "run.md")
    text = path.read_text(encoding="utf-8")
    digest = sha256_text(text)

    # ── Observe ──────────────────────────────────────────────────────────────
    write_loop_state(LoopPhase.observe, last_run_md_sha256=digest, last_error=None)
    intent = parse_run_md(path)

    # ── Plan ─────────────────────────────────────────────────────────────────
    write_loop_state(LoopPhase.plan, last_run_md_sha256=digest, last_error=None)
    sig_path = write_signals_yaml(intent)

    # 硬编码校验
    errs = validate_intent_for_auto_run(intent)
    # LLM 语义校验（仅警告，不阻断）
    _llm_validate_intent(intent)

    summary: dict[str, Any] | None = None
    err: str | None = None

    if intent.auto_run and errs:
        err = "; ".join(errs)
        write_loop_state(LoopPhase.idle, last_run_md_sha256=digest, last_error=err)
        _write_reflection_llm(intent, None, err)
        return {
            "ok": False,
            "errors": errs,
            "signals_path": str(sig_path),
            "summary": None,
            "reflection": str(root / "memory-bank" / "reflection" / "latest.md"),
            "rules_appended": 0,
        }

    # ── Act（含修复重试）──────────────────────────────────────────────────────
    if intent.auto_run:
        write_loop_state(LoopPhase.act, last_run_md_sha256=digest, last_error=None)

        for attempt in range(_MAX_REPAIR_ATTEMPTS + 1):
            try:
                summary = dict(run_campaign_loop(sig_path))
                write_loop_state(
                    LoopPhase.test, last_run_md_sha256=digest, last_error=None
                )
                break  # 成功，跳出重试循环
            except Exception as exc:
                from ..debug.handoff import write_handoff
                from ..debug.repair import llm_diagnose_and_repair

                handoff_path = write_handoff(
                    exc, context={"phase": "run_campaign_loop", "attempt": attempt}
                )
                print(
                    f"[pipeline] ❌ 第 {attempt + 1} 次执行失败: {exc}",
                    flush=True,
                )
                print(
                    f"[pipeline] 📄 错误已写入: {handoff_path}",
                    flush=True,
                )

                if attempt < _MAX_REPAIR_ATTEMPTS:
                    print(
                        f"[pipeline] 🔍 交由 LLM 诊断并尝试修复...",
                        flush=True,
                    )
                    repair = llm_diagnose_and_repair(
                        exc,
                        context={
                            "phase": "run_campaign_loop",
                            "signals_path": str(sig_path),
                            "attempt": attempt,
                        },
                    )
                    if repair.should_retry:
                        print(
                            f"[pipeline] ♻️  修复成功，重试（第 {attempt + 2} 次）...",
                            flush=True,
                        )
                        continue  # 重试

                # 修复失败或超出重试次数
                err = str(exc)
                summary = None
                write_loop_state(
                    LoopPhase.test,
                    last_run_md_sha256=digest,
                    last_error=err,
                )
                break
    else:
        write_loop_state(
            LoopPhase.idle,
            last_run_md_sha256=digest,
            last_error=None,
            extra={"auto_run": False},
        )

    # ── Reflect（LLM 撰写）───────────────────────────────────────────────────
    write_loop_state(LoopPhase.reflect, last_run_md_sha256=digest, last_error=err)
    _write_reflection_llm(intent, summary, err)

    # ── Evolve ────────────────────────────────────────────────────────────────
    evolved = 0
    if intent.evolve_rules and intent.auto_evolve_rules:
        _, evolved = append_learned_rules(intent.evolve_rules)

    write_loop_state(
        LoopPhase.evolve,
        last_run_md_sha256=digest,
        last_error=err,
        extra={"rules_appended": evolved, "last_summary": summary or {}},
    )
    write_loop_state(
        LoopPhase.idle,
        last_run_md_sha256=digest,
        last_error=err,
        extra={"last_summary": summary or {}},
    )

    return {
        "ok": err is None,
        "signals_path": str(sig_path),
        "summary": summary,
        "error": err,
        "reflection": str(root / "memory-bank" / "reflection" / "latest.md"),
        "rules_appended": evolved,
    }
