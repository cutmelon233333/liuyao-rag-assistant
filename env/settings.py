"""使用者設定原子持久化、環境金鑰安全讀取與本機埠衝突檢測。

絕不把任何 API 金鑰寫入 env/user_settings.json。
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from env.paths import (
    ENV_FILE_PATH,
    PROVIDERS_CONFIG_PATH,
    ROOT_ENV_FALLBACK_PATH,
    ensure_runtime_dirs,
    get_user_settings_path,
)

DEFAULT_PORT = 28107
PORT_ENV_KEY = "LIUYAO_PORT"
TRACKED_ENV_KEYS = (
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "VERTEX_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "SILICONFLOW_API_KEY",
    "LIUYAO_API_KEY",
)


class UserSettings(BaseModel):
    """可持久化的使用者設定（不含任何金鑰）。"""
    schema_version: int = 2
    provider: str = "offline"
    base_url: str = ""
    text_model: str = "offline-deterministic"
    vision_model: str = "offline-sample-parser"
    mode: str = "3agent"
    top_k: int = 5
    retrieval_backend: str = "bm25"
    port: int = DEFAULT_PORT
    show_full_chunks: bool = True
    enable_citation_repair: bool = True
    last_eval_modes: list[str] = Field(default_factory=lambda: ["1agent", "3agent", "5agent"])


def load_env_once() -> None:
    """優先載入 env/.env，若不存在再相容載入專案根目錄 .env（不覆蓋系統既有環境變數）。"""
    if ENV_FILE_PATH.exists():
        load_dotenv(dotenv_path=ENV_FILE_PATH, override=False, encoding="utf-8")
    if ROOT_ENV_FALLBACK_PATH.exists():
        load_dotenv(dotenv_path=ROOT_ENV_FALLBACK_PATH, override=False, encoding="utf-8")


def get_configured_env_status() -> dict[str, bool]:
    """僅回報各平台環境變數是否已設定（True/False），絕不回傳金鑰明文。"""
    load_env_once()
    return {k: bool(os.environ.get(k, "").strip()) for k in TRACKED_ENV_KEYS}


def load_provider_presets(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """讀取服務商預設清單；設定檔不存在時只提供離線模式。"""
    target = path or PROVIDERS_CONFIG_PATH
    if not target.exists():
        return {
            "offline": {
                "label": "離線證據彙整模式（免 API Key）",
                "protocol": "offline",
                "base_url": "",
                "default_text_model": "offline-deterministic",
                "default_vision_model": "offline-sample-parser",
                "text_model_fallbacks": ["offline-deterministic"],
                "vision_model_fallbacks": ["offline-sample-parser"],
                "env_key": "",
                "token_note": "",
            }
        }
    return json.loads(target.read_text(encoding="utf-8"))


def _default_settings_from_env(presets: dict[str, dict[str, Any]]) -> UserSettings:
    """首次啟動時依環境變數中已設定的金鑰挑選預設服務商。"""
    load_env_once()
    preferred = os.environ.get("LIUYAO_DEFAULT_PROVIDER", "").strip()
    if not preferred:
        if os.environ.get("GROQ_API_KEY", "").strip() and "groq" in presets:
            preferred = "groq"
        elif os.environ.get("GEMINI_API_KEY", "").strip() and "gemini" in presets:
            preferred = "gemini"
        elif os.environ.get("OPENAI_API_KEY", "").strip() and "openai" in presets:
            preferred = "openai"
    if preferred and preferred in presets:
        p = presets[preferred]
        return UserSettings(
            provider=preferred,
            base_url=p.get("base_url", ""),
            text_model=p.get("default_text_model", ""),
            vision_model=p.get("default_vision_model", ""),
        )
    return UserSettings()


def load_settings(path: Path | None = None) -> UserSettings:
    """讀取持久化設定；若檔案損毀則自動備份 .corrupt.bak 並回退安全預設。"""
    ensure_runtime_dirs()
    presets = load_provider_presets()
    target = path or get_user_settings_path()
    if not target.exists():
        return _default_settings_from_env(presets)

    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("settings JSON root must be object")
        raw.pop("api_key", None)
        defaults = UserSettings().model_dump()
        merged = {**defaults, **raw}
        return UserSettings(**merged)
    except Exception:
        backup = target.with_suffix(".corrupt.bak")
        try:
            shutil.copy2(target, backup)
        except Exception:
            pass
        return _default_settings_from_env(presets)


def save_settings(settings: UserSettings, path: Path | None = None) -> Path:
    """使用同目錄暫存檔 + flush + fsync + os.replace 原子寫入持久化設定。"""
    target = path or get_user_settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = settings.model_dump()
    payload.pop("api_key", None)

    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    data = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, target)
    return target


def resolve_port(cli_port: int | None = None, settings: UserSettings | None = None) -> int:
    """依序解析埠號：CLI --port > LIUYAO_PORT 環境變數 > env/user_settings.json > 28107。"""
    if cli_port is not None and 1 <= int(cli_port) <= 65535:
        return int(cli_port)
    env_raw = os.environ.get(PORT_ENV_KEY, "").strip()
    if env_raw.isdigit():
        env_port = int(env_raw)
        if 1 <= env_port <= 65535:
            return env_port
    active = settings or load_settings()
    if 1 <= int(active.port) <= 65535:
        return int(active.port)
    return DEFAULT_PORT


def _lookup_windows_port_owner(port: int) -> tuple[int | None, str | None]:
    """在 Windows 上查詢占用指定埠號的程序 ID 與名稱。"""
    if sys.platform != "win32":
        return None, None
    try:
        ps_cmd = (
            f"$c = Get-NetTCPConnection -LocalPort {int(port)} -State Listen -ErrorAction SilentlyContinue | "
            "Select-Object -First 1 -ExpandProperty OwningProcess; "
            "if ($c) { $p = Get-Process -Id $c -ErrorAction SilentlyContinue; "
            "Write-Output \"$c|$($p.ProcessName)\" }"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=5,
            encoding="utf-8",
            errors="replace",
        )
        out = proc.stdout.strip()
        if "|" in out:
            pid_s, name = out.split("|", 1)
            return (int(pid_s) if pid_s.isdigit() else None), (name.strip() or None)
    except Exception:
        pass
    return None, None


def check_port_available(host: str, port: int) -> dict[str, Any]:
    """檢查本地埠是否可用；若被占用則回報 PID 與程序名稱，絕不主動終止無關程序。"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, int(port)))
        return {"available": True, "port": int(port), "pid": None, "process_name": None}
    except OSError as exc:
        pid, proc_name = _lookup_windows_port_owner(int(port))
        return {
            "available": False,
            "port": int(port),
            "pid": pid,
            "process_name": proc_name,
            "error": str(exc),
        }
    finally:
        sock.close()
