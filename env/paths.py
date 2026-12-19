"""三大資料夾架構（app / rag_db / env）統一相對路徑解析器。"""

from __future__ import annotations

import os
from pathlib import Path

# 專案根目錄（一律以相對路徑推算，不寫死本機磁碟路徑）
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
APP_DIR: Path = PROJECT_ROOT / "app"
WEB_DIR: Path = APP_DIR / "web"
ENV_DIR: Path = PROJECT_ROOT / "env"
DEFAULT_RAG_DB_DIR: Path = PROJECT_ROOT / "rag_db"

PROVIDERS_CONFIG_PATH: Path = ENV_DIR / "providers.json"
ENV_FILE_PATH: Path = ENV_DIR / ".env"
ROOT_ENV_FALLBACK_PATH: Path = PROJECT_ROOT / ".env"
TESTS_DIR: Path = DEFAULT_RAG_DB_DIR / "tests"


def get_rag_db_dir() -> Path:
    """取得 rag_db 目錄；支援 LIUYAO_DATA_DIR 覆寫（供測試隔離使用）。"""
    override = os.environ.get("LIUYAO_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return DEFAULT_RAG_DB_DIR


def get_corpus_dir() -> Path:
    """教材語料目錄。"""
    return get_rag_db_dir() / "corpus"


def get_raw_sources_dir() -> Path:
    """原始教材檔目錄（選用）。"""
    return get_corpus_dir() / "raw_sources"


def get_bge_cache_dir() -> Path:
    """BGE 向量快取目錄。"""
    return get_rag_db_dir() / "bge_cache"


def get_benchmarks_dir() -> Path:
    """評測案例與範例排盤目錄。"""
    return get_rag_db_dir() / "benchmarks"


def get_reports_dir() -> Path:
    """評測報告輸出目錄。"""
    return get_rag_db_dir() / "reports"


def get_storage_dir() -> Path:
    """執行期資料（資料庫、上傳檔）目錄。"""
    return get_rag_db_dir() / "storage"


def get_db_path() -> Path:
    """SQLite 資料庫檔案路徑。"""
    return get_storage_dir() / "liuyao.db"


def get_uploads_dir() -> Path:
    """上傳截圖存放目錄。"""
    return get_storage_dir() / "uploads"


def get_user_settings_path() -> Path:
    """使用者設定檔路徑；可用 LIUYAO_SETTINGS_PATH 覆寫。"""
    override = os.environ.get("LIUYAO_SETTINGS_PATH", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return ENV_DIR / "user_settings.json"


def ensure_runtime_dirs() -> None:
    """確保執行期資料庫、上傳、報告與 env 目錄存在。"""
    for directory in (
        ENV_DIR,
        get_rag_db_dir(),
        get_corpus_dir(),
        get_bge_cache_dir(),
        get_benchmarks_dir(),
        get_reports_dir(),
        get_storage_dir(),
        get_uploads_dir(),
    ):
        directory.mkdir(parents=True, exist_ok=True)
