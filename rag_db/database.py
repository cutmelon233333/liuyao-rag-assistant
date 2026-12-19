"""SQLite 持久化資料庫存取層：儲存問答紀錄、排盤樣本與固定案例評測歷史。"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from env.paths import get_db_path


class LiuyaoDatabase:
    """輕量級 SQLite 資料庫封裝（WAL 模式，執行緒安全）。"""

    def __init__(self, db_path: Path | None = None) -> None:
        """開啟（必要時建立）SQLite 資料庫並初始化資料表。"""
        self.db_path = db_path or get_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """取得資料庫連線（WAL 模式），區塊結束時自動提交、出錯時回滾。"""
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        """建立問答紀錄、已存排盤與評測紀錄三張資料表。"""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS query_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    safety_category TEXT NOT NULL,
                    citation_ok INTEGER NOT NULL,
                    llm_calls INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    elapsed_sec REAL NOT NULL,
                    final_answer TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    steps_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS saved_charts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    title TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    chart_json TEXT NOT NULL,
                    confirmed INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS eval_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    report_md_path TEXT NOT NULL
                );
                """
            )
            # 舊版資料庫沒有 visitor_id 欄位時自動補上（公開模式用來區分不同訪客的紀錄）
            for table in ("query_history", "saved_charts"):
                cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
                if "visitor_id" not in cols:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN visitor_id TEXT")
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_visitor ON {table}(visitor_id)")

    @staticmethod
    def _visitor_clause(visitor_id: str | None) -> tuple[str, tuple[Any, ...]]:
        """產生依訪客過濾的 SQL 條件；visitor_id 為 None 時不過濾（本機模式）。"""
        if visitor_id is None:
            return "", ()
        return " WHERE visitor_id = ?", (visitor_id,)

    def save_query_record(
        self,
        *,
        question: str,
        mode: str,
        provider: str,
        model: str,
        safety_category: str,
        citation_ok: bool,
        llm_calls: int,
        total_tokens: int,
        elapsed_sec: float,
        final_answer: str,
        evidence: list[dict[str, Any]],
        steps: list[dict[str, Any]],
        visitor_id: str | None = None,
    ) -> int:
        """寫入一筆問答紀錄，回傳新紀錄 ID。"""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO query_history (
                    created_at, question, mode, provider, model, safety_category,
                    citation_ok, llm_calls, total_tokens, elapsed_sec,
                    final_answer, evidence_json, steps_json, visitor_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    question,
                    mode,
                    provider,
                    model,
                    safety_category,
                    1 if citation_ok else 0,
                    int(llm_calls),
                    int(total_tokens),
                    float(elapsed_sec),
                    final_answer,
                    json.dumps(evidence, ensure_ascii=False),
                    json.dumps(steps, ensure_ascii=False),
                    visitor_id,
                ),
            )
            return int(cur.lastrowid or 0)

    def list_query_history(self, limit: int = 20, visitor_id: str | None = None) -> list[dict[str, Any]]:
        """依時間倒序列出最近的問答紀錄摘要；指定 visitor_id 時只列該訪客的紀錄。"""
        where, params = self._visitor_clause(visitor_id)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id, created_at, question, mode, provider, model, safety_category,
                       citation_ok, llm_calls, total_tokens, elapsed_sec
                FROM query_history{where}
                ORDER BY id DESC
                LIMIT ?
                """,
                (*params, int(limit)),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "created_at": r["created_at"],
                "question": r["question"],
                "mode": r["mode"],
                "provider": r["provider"],
                "model": r["model"],
                "safety_category": r["safety_category"],
                "citation_ok": bool(r["citation_ok"]),
                "llm_calls": r["llm_calls"],
                "total_tokens": r["total_tokens"],
                "elapsed_sec": r["elapsed_sec"],
            }
            for r in rows
        ]

    def count_query_history(self, visitor_id: str | None = None) -> int:
        """問答紀錄筆數；指定 visitor_id 時只計算該訪客的紀錄。"""
        where, params = self._visitor_clause(visitor_id)
        with self._connect() as conn:
            return int(conn.execute(f"SELECT COUNT(*) FROM query_history{where}", params).fetchone()[0])

    def get_query_record(self, record_id: int, visitor_id: str | None = None) -> dict[str, Any] | None:
        """取得單筆問答紀錄（含回答、引用與各階段紀錄）；不存在或不屬於該訪客時回傳 None。"""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM query_history WHERE id = ?", (int(record_id),)).fetchone()
        if row is None or (visitor_id is not None and row["visitor_id"] != visitor_id):
            return None
        return {
            "id": row["id"],
            "created_at": row["created_at"],
            "question": row["question"],
            "mode": row["mode"],
            "provider": row["provider"],
            "model": row["model"],
            "safety_category": row["safety_category"],
            "citation_ok": bool(row["citation_ok"]),
            "llm_calls": row["llm_calls"],
            "total_tokens": row["total_tokens"],
            "elapsed_sec": row["elapsed_sec"],
            "final_answer": row["final_answer"],
            "evidence": json.loads(row["evidence_json"]),
            "steps": json.loads(row["steps_json"]),
        }

    def delete_query_record(self, record_id: int, visitor_id: str | None = None) -> bool:
        """刪除單筆問答紀錄，回傳是否有刪到資料；指定 visitor_id 時只能刪除自己的紀錄。"""
        with self._connect() as conn:
            if visitor_id is None:
                cur = conn.execute("DELETE FROM query_history WHERE id = ?", (int(record_id),))
            else:
                cur = conn.execute(
                    "DELETE FROM query_history WHERE id = ? AND visitor_id = ?", (int(record_id), visitor_id)
                )
            return cur.rowcount > 0

    def save_chart(
        self,
        *,
        title: str,
        raw_text: str,
        chart_dict: dict[str, Any],
        confirmed: bool,
        visitor_id: str | None = None,
    ) -> int:
        """儲存一份排盤，回傳新紀錄 ID。"""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO saved_charts (created_at, title, raw_text, chart_json, confirmed, visitor_id)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    title or "未命名排盤",
                    raw_text,
                    json.dumps(chart_dict, ensure_ascii=False),
                    1 if confirmed else 0,
                    visitor_id,
                ),
            )
            return int(cur.lastrowid or 0)

    def list_saved_charts(self, limit: int = 20, visitor_id: str | None = None) -> list[dict[str, Any]]:
        """列出最近儲存的排盤；指定 visitor_id 時只列該訪客的排盤。"""
        where, params = self._visitor_clause(visitor_id)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT id, created_at, title, raw_text, chart_json, confirmed FROM saved_charts{where} "
                "ORDER BY id DESC LIMIT ?",
                (*params, int(limit)),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "created_at": r["created_at"],
                "title": r["title"],
                "raw_text": r["raw_text"],
                "chart": json.loads(r["chart_json"]),
                "confirmed": bool(r["confirmed"]),
            }
            for r in rows
        ]

    def save_eval_run(
        self,
        *,
        provider: str,
        model: str,
        summary: dict[str, Any],
        report_md_path: str,
    ) -> int:
        """寫入一次評測執行的摘要，回傳新紀錄 ID。"""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO eval_runs (created_at, provider, model, summary_json, report_md_path)
                VALUES (?, ?, ?, ?, ?)
                """,
                (now, provider, model, json.dumps(summary, ensure_ascii=False), report_md_path),
            )
            return int(cur.lastrowid or 0)

    def list_eval_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        """列出最近的評測執行紀錄。"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, created_at, provider, model, summary_json, report_md_path FROM eval_runs ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "created_at": r["created_at"],
                "provider": r["provider"],
                "model": r["model"],
                "summary": json.loads(r["summary_json"]),
                "report_md_path": r["report_md_path"],
            }
            for r in rows
        ]

    def get_stats(self) -> dict[str, Any]:
        """回傳資料庫路徑與各資料表筆數。"""
        with self._connect() as conn:
            q_cnt = conn.execute("SELECT COUNT(*) FROM query_history").fetchone()[0]
            c_cnt = conn.execute("SELECT COUNT(*) FROM saved_charts").fetchone()[0]
            e_cnt = conn.execute("SELECT COUNT(*) FROM eval_runs").fetchone()[0]
        return {
            "db_path": str(self.db_path),
            "query_history_count": int(q_cnt),
            "saved_charts_count": int(c_cnt),
            "eval_runs_count": int(e_cnt),
        }
