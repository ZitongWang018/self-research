from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .analyzer.batch import load_records, write_campaign_table, write_markdown_summary
from .analyzer.visualize import try_plot_metrics
from .common.project_paths import project_root
from .evolver.rules_merge import append_from_evolve_yaml
from .intent.parse_run_md import parse_run_md, sha256_text, write_signals_yaml
from .opatre.pipeline import run_loop_once
from .orchestrator.loop import run_campaign_loop
from .record import init_result_skeleton


def main() -> None:
    parser = argparse.ArgumentParser(
        description="self-evolving-researcher：O-PAT-RE 辅助（run.md → signals、analyze、可选长运行）",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        metavar="KEY",
        help="覆盖 OPENAI_API_KEY（优先级最高）",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        metavar="URL",
        help="覆盖 OPENAI_BASE_URL（如 http://localhost:11434/v1 用于 Ollama）",
    )
    parser.add_argument(
        "--model",
        default=None,
        metavar="MODEL",
        help="覆盖 LLM_MODEL（如 gpt-4o、llama3）",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_boot = sub.add_parser("bootstrap", help="只根据 input/run.md 生成 signals.generated.yaml")
    p_boot.add_argument("--run-md", type=Path, default=None, help="默认 input/run.md")

    p_loop = sub.add_parser("loop", help="跑一轮 O-PAT-RE（解析 run.md → 可选 auto_run → reflection → 可选规则）")
    p_loop.add_argument("--run-md", type=Path, default=None, help="默认 input/run.md")

    p_watch = sub.add_parser("watch", help="轮询 run.md 变更并重复执行 loop（长时间运行）")
    p_watch.add_argument("--run-md", type=Path, default=None, help="默认 input/run.md")
    p_watch.add_argument("--interval", type=float, default=30.0, help="秒，默认 30")

    p_evo = sub.add_parser("evolve", help="将 input/evolve_rules.yaml 合并进 rules/learned.mdc")
    p_evo.add_argument("--file", type=Path, default=None, help="默认 input/evolve_rules.yaml")

    p_run = sub.add_parser("run", help="直接按 YAML 跑批量实验（须 command→metrics.json）")
    p_run.add_argument(
        "--signals",
        type=Path,
        default=None,
        help="signals 路径，默认 input/signals.generated.yaml（需先 bootstrap 或手写）",
    )

    p_ana = sub.add_parser("analyze", help="汇总 experiments/**/result.json")
    p_ana.add_argument("--out", type=Path, default=None, help="输出目录，默认 _meta/reports/")
    p_ana.add_argument("--x", type=str, default="lr", help="散点图横轴参数名")

    p_rec = sub.add_parser("record", help="生成 result.json 骨架")
    pr_init = p_rec.add_subparsers(dest="record_cmd", required=True)
    p_init = pr_init.add_parser("init", help="创建 experiments/<campaign>/<id>/result.json")
    p_init.add_argument("--campaign", required=True, help="campaign_id")
    p_init.add_argument("--family", default="default", help="family 标签")
    p_init.add_argument("--notes", default="", help="备注")

    # ── debug 子命令 ──────────────────────────────────────────────────────────
    sub.add_parser(
        "chat",
        help="交互式 Agent 模式（类 Claude Code）：自然语言驱动研究循环",
    )

    p_dbg = sub.add_parser("debug", help="调试辅助工具（查看/清理错误 handoff，LLM 自动修复）")
    dbg_sub = p_dbg.add_subparsers(dest="debug_cmd", required=True)

    dbg_sub.add_parser("show", help="打印 _meta/debug/handoff.md 内容")
    dbg_sub.add_parser("clear", help="删除 _meta/debug/ 下的 handoff.md 和 last_error.json")

    p_repair = dbg_sub.add_parser("repair", help="读取 last_error.json 并请 LLM 自动修复")
    p_repair.add_argument(
        "--error-file",
        type=Path,
        default=None,
        help="指定错误 JSON 文件路径，默认 _meta/debug/last_error.json",
    )

    dbg_sub.add_parser("status", help="打印 LLM 客户端配置状态")

    args = parser.parse_args()
    root = project_root()

    # 命令行参数覆盖环境变量（最高优先级）
    if args.api_key:
        os.environ["OPENAI_API_KEY"] = args.api_key
    if args.base_url:
        os.environ["OPENAI_BASE_URL"] = args.base_url
    if args.model:
        os.environ["LLM_MODEL"] = args.model
    # 重置单例使新环境变量生效
    if args.api_key or args.base_url or args.model:
        from .llm.client import reset_client
        reset_client()

    # ── 命令路由 ─────────────────────────────────────────────────────────────
    if args.cmd == "bootstrap":
        p = args.run_md or (root / "input" / "run.md")
        intent = parse_run_md(p)
        out = write_signals_yaml(intent)
        print(json.dumps({"signals_path": str(out)}, ensure_ascii=False, indent=2))

    elif args.cmd == "loop":
        p = args.run_md or (root / "input" / "run.md")
        print(json.dumps(run_loop_once(p), ensure_ascii=False, indent=2))

    elif args.cmd == "watch":
        p = args.run_md or (root / "input" / "run.md")
        last_digest: str | None = None
        print("watching", p, "interval", args.interval, file=sys.stderr)
        while True:
            try:
                text = p.read_text(encoding="utf-8")
            except OSError:
                time.sleep(args.interval)
                continue
            d = sha256_text(text)
            if d != last_digest:
                last_digest = d
                print(json.dumps(run_loop_once(p), ensure_ascii=False, indent=2), flush=True)
            time.sleep(args.interval)

    elif args.cmd == "evolve":
        fp = args.file or (root / "input" / "evolve_rules.yaml")
        if not fp.is_file():
            print(json.dumps({"error": "missing file", "path": str(fp)}, ensure_ascii=False), file=sys.stderr)
            sys.exit(1)
        path, n = append_from_evolve_yaml(fp)
        print(json.dumps({"learned_path": str(path), "appended": n}, ensure_ascii=False, indent=2))

    elif args.cmd == "run":
        sig = args.signals or (root / "input" / "signals.generated.yaml")
        if not sig.is_file():
            print(
                json.dumps(
                    {
                        "error": "缺少 signals 文件",
                        "hint": "先编辑 input/run.md 后执行 python -m core bootstrap，或复制 input/signals.template.yaml 再 --signals 指定",
                        "path": str(sig),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                file=sys.stderr,
            )
            sys.exit(2)
        summary = run_campaign_loop(sig)
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    elif args.cmd == "analyze":
        ex = root / "experiments"
        recs = load_records(ex)
        out = args.out or (root / "_meta" / "reports")
        out.mkdir(parents=True, exist_ok=True)
        write_campaign_table(recs, out / "all_experiments.csv")
        write_markdown_summary(recs, out / "summary.md")
        plots = try_plot_metrics(recs, out / "plots", x_key=args.x)
        print(json.dumps({"rows": len(recs), "plots": [str(p) for p in plots]}, ensure_ascii=False, indent=2))

    elif args.cmd == "record":
        if args.record_cmd == "init":
            path = init_result_skeleton(
                args.campaign,
                args.family,
                params={},
                hypotheses=[],
                notes=args.notes or "",
            )
            print(json.dumps({"result_json": str(path)}, ensure_ascii=False, indent=2))

    elif args.cmd == "chat":
        from .agent.chat import run_chat
        run_chat()

    elif args.cmd == "debug":
        _handle_debug(args, root)


def _handle_debug(args: argparse.Namespace, root: Path) -> None:
    """处理 debug 子命令。"""
    debug_dir = root / "_meta" / "debug"

    if args.debug_cmd == "show":
        handoff = debug_dir / "handoff.md"
        if not handoff.exists():
            print("（无 handoff.md，当前无未处理错误）")
        else:
            print(handoff.read_text(encoding="utf-8"))

    elif args.debug_cmd == "clear":
        from .debug.handoff import clear_handoff
        clear_handoff()
        print("✅ 已清除 _meta/debug/ 下的调试文件。")

    elif args.debug_cmd == "repair":
        _cmd_repair(args, debug_dir)

    elif args.debug_cmd == "status":
        _cmd_status()


def _cmd_repair(args: argparse.Namespace, debug_dir: Path) -> None:
    """读取 last_error.json，重建异常上下文，请 LLM 诊断并执行修复。"""
    import traceback as tb_mod

    from .debug.repair import llm_diagnose_and_repair

    error_file: Path = args.error_file or (debug_dir / "last_error.json")
    if not error_file.exists():
        print(
            json.dumps(
                {"error": "找不到错误文件", "path": str(error_file)},
                ensure_ascii=False,
                indent=2,
            )
        )
        sys.exit(1)

    payload = json.loads(error_file.read_text(encoding="utf-8"))
    error_type = payload.get("error_type", "Exception")
    message = payload.get("message", "")
    tb_text = payload.get("traceback", "")
    context = dict(payload.get("context") or {})
    context["_source"] = "last_error.json"
    context["_traceback"] = tb_text

    # 重建一个轻量级异常对象（不需要真实 raise）
    exc_class = getattr(__builtins__, error_type, Exception)
    if not isinstance(exc_class, type):
        exc_class = Exception
    exc = exc_class(message)

    print(f"📋 错误类型: {error_type}", flush=True)
    print(f"📋 错误信息: {message}", flush=True)
    print("🔍 正在请 LLM 诊断并修复...\n", flush=True)

    result = llm_diagnose_and_repair(exc, context=context)

    output = {
        "success": result.success,
        "diagnosis": result.diagnosis,
        "fix_commands": result.fix_commands,
        "executed": result.executed,
        "failed": result.failed,
        "should_retry": result.should_retry,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))

    if result.success and result.should_retry:
        print("\n✅ 修复成功！建议重新执行原始命令。", flush=True)
    elif not result.success:
        print("\n❌ 修复未能完全成功，请查看上方输出手动处理。", flush=True)


def _cmd_status() -> None:
    """显示 LLM 客户端配置状态。"""
    from .llm.client import get_client
    client = get_client()
    status = {
        "llm_available": client.is_available(),
        "model": client.model,
        "base_url": client.base_url,
        "api_key_set": bool(client.api_key),
        "api_key_preview": (client.api_key[:8] + "…") if client.api_key else "（未设置）",
    }
    print(json.dumps(status, ensure_ascii=False, indent=2))
    if not client.is_available():
        print(
            "\n⚠️  LLM 不可用。请在项目根目录创建 .env 文件并设置：\n"
            "   OPENAI_API_KEY=sk-xxx\n"
            "   OPENAI_BASE_URL=https://api.openai.com/v1  # 可选，默认 OpenAI\n"
            "   LLM_MODEL=gpt-4o-mini                      # 可选\n",
            flush=True,
        )


if __name__ == "__main__":
    main()
