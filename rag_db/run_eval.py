#!/usr/bin/env python3
"""固定案例評測與架構對照（1agent vs 3agent vs 5agent）命令列入口。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation import (  # noqa: E402
    render_markdown_report,
    run_full_evaluation,
    save_evaluation_reports,
)
from app.llm_client import LLMClient  # noqa: E402
from app.pipeline import LiuyaoPipeline  # noqa: E402
from env.settings import UserSettings, load_provider_presets, load_settings  # noqa: E402
from rag_db.database import LiuyaoDatabase  # noqa: E402
from rag_db.retrieval import HybridRetriever, KnowledgeBase  # noqa: E402


def main() -> int:
    """命令列進入點：執行品質檢核與固定案例評測並輸出報告。"""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="執行易學－六爻智庫品質檢核與固定案例評測")
    parser.add_argument("--mode", choices=("offline", "online"), default="offline", help="使用離線確定性模式或線上設定之 LLM API")
    parser.add_argument("--compare", default="1agent,3agent,5agent", help="要對照的代理架構（逗號分隔）")
    parser.add_argument("--provider", default=None, help="線上模式時指定服務商預設（如 gemini / groq）")
    parser.add_argument("--top-k", type=int, default=5, help="每次檢索篇數")
    parser.add_argument("--cases", default=None, help="選填，僅評測指定端到端題號（逗號分隔，如 E01,E04,E13）")
    parser.add_argument("--out-dir", default=None, help="報告輸出目錄（預設為 rag_db/reports/）")
    parser.add_argument("--prefix", default=None, help="輸出報告檔名前綴")
    args = parser.parse_args()

    settings = load_settings()
    if args.mode == "offline":
        settings = UserSettings(provider="offline", text_model="offline-deterministic", vision_model="offline-sample-parser")
    elif args.provider:
        presets = load_provider_presets()
        if args.provider not in presets:
            raise SystemExit(f"未知服務商預設：{args.provider}")
        p = presets[args.provider]
        settings = settings.model_copy(
            update={
                "provider": args.provider,
                "base_url": p.get("base_url", ""),
                "text_model": p.get("default_text_model", settings.text_model),
                "vision_model": p.get("default_vision_model", settings.vision_model),
            }
        )

    kb = KnowledgeBase()
    retriever = HybridRetriever(kb, backend=settings.retrieval_backend)
    llm = LLMClient(settings)
    pipeline = LiuyaoPipeline(kb, retriever, llm)

    modes = tuple(m.strip() for m in args.compare.split(",") if m.strip() in ("1agent", "3agent", "5agent"))
    if not modes:
        modes = ("1agent", "3agent", "5agent")

    case_ids = {x.strip() for x in args.cases.split(",") if x.strip()} if args.cases else None
    print(
        f"開始執行評測：mode={args.mode} | provider={llm.provider} | model={llm.text_model} | "
        f"compare={modes} | cases={sorted(case_ids) if case_ids else 'ALL'}",
        flush=True,
    )
    report = run_full_evaluation(kb, retriever, pipeline, modes=modes, top_k=args.top_k, case_ids=case_ids)
    out_dir = Path(args.out_dir).resolve() if args.out_dir else None
    prefix = args.prefix or f"eval_{'offline' if llm.is_offline else llm.provider}"
    json_path, md_path = save_evaluation_reports(report, out_dir=out_dir, prefix=prefix)

    # 同步寫入 SQLite 評測紀錄
    db = LiuyaoDatabase()
    db.save_eval_run(
        provider=report["provider"],
        model=report["model"],
        summary={
            "retrieval": f"{report['retrieval_benchmark']['hits']}/{report['retrieval_benchmark']['total']}",
            "safety": f"{report['safety_benchmark']['passed']}/{report['safety_benchmark']['total']}",
            "modes": {
                k: f"{v['passed']}/{v['total']}" for k, v in report["e2e_benchmark"]["results_by_mode"].items()
            },
        },
        report_md_path=str(md_path),
    )

    print(render_markdown_report(report))
    print(f"\n已輸出 JSON：{json_path}")
    print(f"已輸出 Markdown：{md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
