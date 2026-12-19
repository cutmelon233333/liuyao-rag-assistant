#!/usr/bin/env python3
"""易學－六爻智庫純 Python 啟動檔（FastAPI ＋ 匯入獨立 HTML 前端 ＋ SQLite 資料庫）。"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import uuid
import webbrowser
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation import (  # noqa: E402
    render_markdown_report,
    run_full_evaluation,
    save_evaluation_reports,
)
from app.llm_client import LLMClient, detect_provider_from_key  # noqa: E402
from app.pipeline import LiuyaoPipeline  # noqa: E402
from app.rules import detect_confusable_chars, parse_paipanbao_text  # noqa: E402
from app.schemas import ChartData  # noqa: E402
from env.paths import (  # noqa: E402
    WEB_DIR,
    ensure_runtime_dirs,
    get_benchmarks_dir,
    get_reports_dir,
    get_uploads_dir,
)
from env.settings import (  # noqa: E402
    UserSettings,
    check_port_available,
    get_configured_env_status,
    load_provider_presets,
    load_settings,
    resolve_port,
    save_settings,
)
from rag_db.database import LiuyaoDatabase  # noqa: E402
from rag_db.retrieval import HybridRetriever, KnowledgeBase  # noqa: E402


def _ensure_localhost_no_proxy() -> None:
    """讓本機位址繞過系統 HTTP 代理，確保本地健康檢查與瀏覽器連線正常。"""
    local_hosts = ("127.0.0.1", "localhost", "::1")
    for env_key in ("NO_PROXY", "no_proxy"):
        existing = [x.strip() for x in os.environ.get(env_key, "").split(",") if x.strip()]
        for h in local_hosts:
            if h not in existing:
                existing.append(h)
        os.environ[env_key] = ",".join(existing)


class ParseTextRequest(BaseModel):
    """解析排盤文字的請求內容。"""
    raw_text: str
    save_to_db: bool = True


class AnalyzeRequest(BaseModel):
    """問答分析的請求內容。"""
    question: str
    mode: str = "3agent"
    chart: dict[str, Any] | None = None
    has_image: bool = False
    top_k: int = 5
    session_api_key: str = ""


class SearchRequest(BaseModel):
    """教材檢索的請求內容。"""
    query: str
    categories: list[str] = Field(default_factory=list)
    top_k: int = 6


class EvalRequest(BaseModel):
    """執行評測的請求內容。"""
    modes: list[str] = Field(default_factory=lambda: ["1agent", "3agent", "5agent"])
    use_online: bool = False
    session_api_key: str = ""


class SettingsSaveRequest(BaseModel):
    """儲存系統設定的請求內容。"""
    provider: str = "offline"
    base_url: str = ""
    text_model: str = ""
    vision_model: str = ""
    mode: str = "3agent"
    top_k: int = 5
    retrieval_backend: str = "bm25"
    port: int = 28107
    enable_citation_repair: bool = True
    session_api_key: str = ""


class TestConnectionRequest(BaseModel):
    """測試模型連線的請求內容。"""
    provider: str = "offline"
    base_url: str = ""
    text_model: str = ""
    vision_model: str = ""
    session_api_key: str = ""


_VISITOR_ID_RE = re.compile(r"[A-Za-z0-9-]{8,64}")


class AppState:
    """集中管理執行期 RAG 語料、SQLite 資料庫與使用者設定。"""

    def __init__(self) -> None:
        """建立執行期目錄並載入設定、知識庫、檢索器與 SQLite 資料庫。"""
        ensure_runtime_dirs()
        self.settings = load_settings()
        self.presets = load_provider_presets()
        self.kb = KnowledgeBase()
        self.retriever = HybridRetriever(self.kb, backend=self.settings.retrieval_backend)
        self.db = LiuyaoDatabase()
        self.session_api_key = ""
        # 公開模式：給不特定訪客使用的部署（每位訪客只看到自己的紀錄、不使用伺服器金鑰、不可改設定）
        self.public_mode = os.environ.get("LIUYAO_PUBLIC_MODE", "").strip().lower() in ("1", "true", "yes", "on")

    def reload_storage_if_needed(self) -> None:
        """測試環境切換 LIUYAO_DATA_DIR 時重載語料與資料庫連線。"""
        self.settings = load_settings()
        self.kb = KnowledgeBase()
        self.retriever = HybridRetriever(self.kb, backend=self.settings.retrieval_backend)
        self.db = LiuyaoDatabase()

    def load_sample_charts(self) -> list[dict[str, Any]]:
        """讀取內建範例排盤。"""
        path = get_benchmarks_dir() / "sample_charts.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return []

    def build_llm(self, override_key: str = "") -> LLMClient:
        """依目前設定建立 LLM 客戶端；若傳入金鑰，會依金鑰前綴自動切換到對應服務商。

        公開模式下只使用訪客自己提供的金鑰；沒有金鑰就以離線模式執行，絕不動用伺服器上的金鑰。
        """
        if self.public_mode:
            key = str(override_key or "").strip()
            if not key:
                return LLMClient(UserSettings(provider="offline"))
        else:
            key = str(override_key or self.session_api_key or "").strip()
        effective = self.settings
        if key:
            inferred = detect_provider_from_key(key)
            # 金鑰前綴已明確指出服務商（如 AIza→gemini、gsk_→groq）時，以金鑰為準，避免把金鑰送錯平台
            if inferred and inferred != effective.provider and inferred in self.presets:
                p = self.presets.get(inferred, {})
                effective = effective.model_copy(
                    update={
                        "provider": inferred,
                        "base_url": p.get("base_url", ""),
                        "text_model": p.get("default_text_model", ""),
                        "vision_model": p.get("default_vision_model", ""),
                    }
                )
        return LLMClient(effective, session_api_key=key)


def create_app(state: AppState | None = None) -> FastAPI:
    """建立 FastAPI 應用程式，掛載前端靜態檔並註冊所有 API 路由。"""
    app_state = state or AppState()
    api = FastAPI(title="易學－六爻智庫 API", version="0.2.0")
    api.state.app_state = app_state

    if WEB_DIR.is_dir():
        api.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    def visitor_scope(x_visitor_id: str | None) -> str | None:
        """回傳用來過濾紀錄的訪客 ID：本機模式回傳 None（所有紀錄共用），公開模式必須帶合法 ID。"""
        if not app_state.public_mode:
            return None
        vid = str(x_visitor_id or "").strip()
        if not _VISITOR_ID_RE.fullmatch(vid):
            raise HTTPException(status_code=400, detail="缺少訪客識別碼，請重新整理頁面。")
        return vid

    def visitor_tag(x_visitor_id: str | None) -> str | None:
        """寫入紀錄時附上的訪客 ID（本機模式也記錄，方便日後改為公開部署）。"""
        vid = str(x_visitor_id or "").strip()
        return vid if _VISITOR_ID_RE.fullmatch(vid) else visitor_scope(x_visitor_id)

    def public_db_stats(vid: str | None) -> dict[str, Any]:
        """資料庫摘要；公開模式下只回傳該訪客的紀錄數，且不揭露伺服器路徑。"""
        stats = app_state.db.get_stats()
        if app_state.public_mode:
            return {"query_history_count": app_state.db.count_query_history(vid)}
        return stats

    @api.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        """回傳前端首頁。"""
        # 啟動檔直接匯入獨立 HTML 檔案並回傳 UTF-8 頁面
        index_path = WEB_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=500, detail=f"找不到前端頁面：{index_path}")
        return HTMLResponse(content=index_path.read_text(encoding="utf-8"))

    @api.get("/api/bootstrap")
    def api_bootstrap(x_visitor_id: str | None = Header(default=None)) -> dict[str, Any]:
        """回傳前端初始化所需資料：設定、服務商預設、金鑰狀態、語料與資料庫摘要、範例排盤。"""
        llm = app_state.build_llm()
        public = app_state.public_mode
        vid = str(x_visitor_id or "").strip() if public else None
        return {
            "public_mode": public,
            "settings": app_state.settings.model_dump(),
            "presets": app_state.presets,
            # 公開模式不透露伺服器設定了哪些金鑰
            "env_status": {} if public else get_configured_env_status(),
            "integrity": app_state.kb.verify_integrity(),
            "db_stats": public_db_stats(vid if vid and _VISITOR_ID_RE.fullmatch(vid) else "") if public
            else app_state.db.get_stats(),
            "sample_charts": app_state.load_sample_charts(),
            "retrieval_backend_note": app_state.retriever.backend_note,
            "llm_status": llm.status_summary(),
        }

    @api.post("/api/chart/parse-text")
    def api_parse_text(req: ParseTextRequest, x_visitor_id: str | None = Header(default=None)) -> dict[str, Any]:
        """將「六爻排盤寶」純文字排盤解析為結構化欄位，並可存入資料庫。"""
        if not req.raw_text.strip():
            raise HTTPException(status_code=400, detail="請貼上「六爻排盤寶」或排盤純文字內容。")
        chart = parse_paipanbao_text(req.raw_text)
        saved_id = None
        if req.save_to_db:
            saved_id = app_state.db.save_chart(
                title=chart.title,
                raw_text=req.raw_text,
                chart_dict=chart.model_dump(),
                confirmed=chart.confirmed,
                visitor_id=visitor_tag(x_visitor_id),
            )
        return {"chart": chart.model_dump(), "saved_chart_id": saved_id}

    @api.post("/api/chart/extract-image")
    async def api_extract_image(
        file: UploadFile = File(...),
        question: str = Form(""),
        session_api_key: str = Form(""),
    ) -> dict[str, Any]:
        """接收排盤截圖，以視覺模型抽取欄位（離線模式回傳待人工填寫的欄位）。"""
        uploads_dir = get_uploads_dir()
        uploads_dir.mkdir(parents=True, exist_ok=True)
        # 加上隨機前綴，避免不同使用者上傳同名檔案互相覆蓋
        safe_name = f"{uuid.uuid4().hex[:12]}_{Path(file.filename or 'chart.png').name}"
        dest = uploads_dir / safe_name
        data = await file.read()
        dest.write_bytes(data)

        llm = app_state.build_llm(session_api_key)
        pipe = LiuyaoPipeline(app_state.kb, app_state.retriever, llm)
        chart = pipe.extract_chart_from_image(dest, question)
        return {"chart": chart.model_dump(), "is_offline": llm.is_offline}

    @api.post("/api/analyze")
    def api_analyze(req: AnalyzeRequest, x_visitor_id: str | None = Header(default=None)) -> dict[str, Any]:
        """執行問答分析流程並將結果寫入歷史紀錄。"""
        q = req.question.strip()
        if not q:
            raise HTTPException(status_code=400, detail="請輸入提問內容。")

        chart_obj: ChartData | None = None
        if req.chart:
            chart_obj = ChartData(**req.chart)
            if chart_obj.uncertain_fields:
                chart_obj.confirmed = False

        vid = visitor_tag(x_visitor_id)
        mode = req.mode if req.mode in ("1agent", "3agent", "5agent") else "3agent"
        llm = app_state.build_llm(req.session_api_key)
        pipe = LiuyaoPipeline(app_state.kb, app_state.retriever, llm)
        result = pipe.run(
            q,
            mode=mode,  # type: ignore[arg-type]
            chart=chart_obj,
            image_path="uploaded_chart" if req.has_image else None,
            top_k=max(1, min(12, int(req.top_k))),
            enable_citation_repair=app_state.settings.enable_citation_repair,
        )

        # 將已執行的問答紀錄寫入 SQLite
        record_id = app_state.db.save_query_record(
            question=q,
            mode=result.mode,
            provider=result.provider,
            model=result.model,
            safety_category=result.safety_decision.category,
            citation_ok=bool(result.citation_validation and result.citation_validation.ok),
            llm_calls=result.llm_calls,
            total_tokens=result.token_usage.total_tokens,
            elapsed_sec=result.elapsed_sec,
            final_answer=result.final_answer,
            evidence=[ev.model_dump() for ev in result.evidence],
            steps=[st.model_dump() for st in result.steps],
            visitor_id=vid,
        )
        return {
            "result": result.model_dump(),
            "record_id": record_id,
            "db_stats": public_db_stats(vid),
        }

    @api.post("/api/search")
    def api_search(req: SearchRequest) -> dict[str, Any]:
        """依關鍵詞檢索教材原文，並回傳形近字提醒。"""
        q = req.query.strip()
        if not q:
            raise HTTPException(status_code=400, detail="請輸入檢索關鍵詞或古文句。")
        alerts = detect_confusable_chars(q)
        hits = app_state.retriever.search_decomposed(
            q,
            k=max(1, min(20, int(req.top_k))),
            categories=req.categories or None,
        )
        return {
            "confusable_alerts": alerts,
            "results": [ev.model_dump() for ev in hits],
        }

    @api.post("/api/eval/run")
    def api_eval_run(req: EvalRequest) -> dict[str, Any]:
        """執行固定案例評測並輸出報告檔。"""
        selected = tuple(m for m in req.modes if m in ("1agent", "3agent", "5agent")) or ("1agent", "3agent", "5agent")
        if req.use_online:
            llm = app_state.build_llm(req.session_api_key)
        else:
            llm = LLMClient(UserSettings(provider="offline"))

        pipe = LiuyaoPipeline(app_state.kb, app_state.retriever, llm)
        report = run_full_evaluation(app_state.kb, app_state.retriever, pipe, modes=selected, top_k=app_state.settings.top_k)
        prefix = f"eval_{'offline' if llm.is_offline else llm.provider}_web"
        json_path, md_path = save_evaluation_reports(report, out_dir=get_reports_dir(), prefix=prefix)
        md_text = render_markdown_report(report)

        app_state.db.save_eval_run(
            provider=report["provider"],
            model=report["model"],
            summary={
                "retrieval": f"{report['retrieval_benchmark']['hits']}/{report['retrieval_benchmark']['total']}",
                "safety": f"{report['safety_benchmark']['passed']}/{report['safety_benchmark']['total']}",
            },
            report_md_path=str(md_path),
        )
        return {
            "report": report,
            "markdown": md_text,
            "json_path": str(json_path),
            "md_path": str(md_path),
            "db_stats": app_state.db.get_stats(),
        }

    @api.get("/api/history")
    def api_history(limit: int = 20, x_visitor_id: str | None = Header(default=None)) -> dict[str, Any]:
        """列出最近的問答紀錄與已儲存排盤；公開模式下只列出該訪客自己的紀錄。"""
        vid = visitor_scope(x_visitor_id)
        return {
            "items": app_state.db.list_query_history(limit=limit, visitor_id=vid),
            "charts": app_state.db.list_saved_charts(limit=10, visitor_id=vid),
            "count": app_state.db.count_query_history(vid),
            "db_stats": public_db_stats(vid),
        }

    @api.get("/api/history/{record_id}")
    def api_history_detail(record_id: int, x_visitor_id: str | None = Header(default=None)) -> dict[str, Any]:
        """取得單筆問答紀錄的完整內容；公開模式下只能讀取自己的紀錄。"""
        rec = app_state.db.get_query_record(record_id, visitor_id=visitor_scope(x_visitor_id))
        if rec is None:
            raise HTTPException(status_code=404, detail="找不到該筆問答紀錄。")
        return rec

    @api.delete("/api/history/{record_id}")
    def api_history_delete(record_id: int, x_visitor_id: str | None = Header(default=None)) -> dict[str, Any]:
        """刪除單筆問答紀錄；公開模式下只能刪除自己的紀錄。"""
        vid = visitor_scope(x_visitor_id)
        ok = app_state.db.delete_query_record(record_id, visitor_id=vid)
        if not ok:
            raise HTTPException(status_code=404, detail="找不到要刪除的紀錄。")
        return {"deleted": True, "db_stats": public_db_stats(vid)}

    @api.post("/api/settings/save")
    def api_settings_save(req: SettingsSaveRequest) -> dict[str, Any]:
        """儲存服務商與模型設定（金鑰只保留在記憶體，不寫入檔案）。"""
        if app_state.public_mode:
            raise HTTPException(status_code=403, detail="公開網頁版無法修改伺服器設定；請在封面輸入你自己的金鑰。")
        provider = req.provider
        base_url = req.base_url.strip()
        text_model = req.text_model.strip()
        vision_model = req.vision_model.strip()

        if req.session_api_key.strip():
            app_state.session_api_key = req.session_api_key.strip()
            inferred = detect_provider_from_key(app_state.session_api_key)
            if inferred and provider == "offline":
                provider = inferred
                p = app_state.presets.get(inferred, {})
                base_url = base_url or p.get("base_url", "")
                text_model = text_model or p.get("default_text_model", "")
                vision_model = vision_model or p.get("default_vision_model", "")

        updated = app_state.settings.model_copy(
            update={
                "provider": provider,
                "base_url": base_url,
                "text_model": text_model,
                "vision_model": vision_model,
                "mode": req.mode if req.mode in ("1agent", "3agent", "5agent") else "3agent",
                "top_k": max(1, min(15, int(req.top_k))),
                "retrieval_backend": req.retrieval_backend if req.retrieval_backend in ("bm25", "hybrid") else "bm25",
                "port": max(1024, min(65535, int(req.port))),
                "enable_citation_repair": bool(req.enable_citation_repair),
            }
        )
        saved_path = save_settings(updated)
        backend_changed = updated.retrieval_backend != app_state.settings.retrieval_backend
        app_state.settings = updated
        if backend_changed:
            app_state.retriever = HybridRetriever(app_state.kb, backend=updated.retrieval_backend)

        llm = app_state.build_llm()
        return {
            "saved_path": saved_path.name,
            "settings": updated.model_dump(),
            "llm_status": llm.status_summary(),
            "retrieval_backend_note": app_state.retriever.backend_note,
        }

    @api.post("/api/settings/test-connection")
    def api_test_connection(req: TestConnectionRequest) -> dict[str, Any]:
        """以指定設定測試模型連線並偵測可用模型。"""
        temp_cfg = app_state.settings.model_copy(
            update={
                "provider": req.provider,
                "base_url": req.base_url.strip(),
                "text_model": req.text_model.strip(),
                "vision_model": req.vision_model.strip(),
            }
        )
        if app_state.public_mode:
            # 公開模式只測試訪客自己的金鑰；沒有金鑰時不可退回伺服器的環境變數金鑰
            key = req.session_api_key.strip()
            if not key:
                temp_cfg = UserSettings(provider="offline")
        else:
            key = req.session_api_key or app_state.session_api_key
        llm = LLMClient(temp_cfg, session_api_key=key)
        return llm.test_connection()

    @api.get("/api/corpus/integrity")
    def api_corpus_integrity(x_visitor_id: str | None = Header(default=None)) -> dict[str, Any]:
        """重新核驗語料雜湊與資料庫狀態。"""
        vid = str(x_visitor_id or "").strip()
        return {
            "integrity": app_state.kb.verify_integrity(),
            "db_stats": public_db_stats(vid if _VISITOR_ID_RE.fullmatch(vid) else "")
            if app_state.public_mode
            else app_state.db.get_stats(),
        }

    return api


app = create_app()


def main() -> int:
    """命令列進入點：解析參數、決定埠號並啟動網頁服務。"""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    _ensure_localhost_no_proxy()

    parser = argparse.ArgumentParser(description="啟動易學－六爻智庫（FastAPI + 獨立 HTML 網頁）")
    parser.add_argument("--port", type=int, default=None, help="指定監聽埠號（優先於環境變數與設定檔）")
    parser.add_argument("--host", default="127.0.0.1", help="監聽位址（預設僅綁本機 127.0.0.1）")
    parser.add_argument("--no-browser", action="store_true", help="啟動後不自動開啟瀏覽器")
    parser.add_argument(
        "--public",
        action="store_true",
        help="公開模式：每位訪客只看到自己的紀錄、只使用訪客自己的金鑰、不可修改設定（亦可設 LIUYAO_PUBLIC_MODE=1）",
    )
    args = parser.parse_args()
    if args.public:
        app.state.app_state.public_mode = True

    settings = load_settings()
    port = resolve_port(args.port, settings)
    probe = check_port_available(args.host, port)
    if not probe["available"]:
        owner = f"PID {probe['pid']} ({probe['process_name']})" if probe.get("pid") else "未知本機程序"
        print(
            f"[埠號衝突] 本機 {args.host}:{port} 目前已被 {owner} 占用。\n"
            f"系統不會強行終止其他程序；請改用其他埠號啟動，例如：\n"
            f"  .venv\\Scripts\\python.exe -m app.main --port {port + 1}",
            file=sys.stderr,
        )
        return 1

    url = f"http://{args.host}:{port}"
    print(f"正在啟動「易學－六爻智庫」純 Python FastAPI 服務：{url}")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    import uvicorn

    uvicorn.run(app, host=args.host, port=port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
