"""統一多模態 LLM 客戶端：防 404 模型偵測、401/403 金鑰診斷、省 Token 預設、Token 計數與離線保底。"""

from __future__ import annotations

import base64
import io
import mimetypes
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from app.schemas import TokenUsage
from env.settings import UserSettings, load_env_once, load_provider_presets

_VISION_KEYWORDS = (
    "gemini",
    "gemma",
    "qwen3.8",
    "qwen2.5-vl",
    "qwen-vl",
    "llama-4-scout",
    "llama-4-maverick",
    "gpt-4o",
    "gpt-4.1",
    "gpt-4-turbo",
    "vl",
    "vision",
    "multimodal",
)
_EXCLUDE_MODEL_KEYWORDS = (
    "whisper",
    "tts",
    "guard",
    "playai",
    "distil",
    "embedding",
    "imagen",
    "veo",
    "aqa",
    "transcribe",
    "banana",
    "-image",
    "orpheus",
    "allam",
    "safeguard",
)


def detect_provider_from_key(api_key: str) -> str | None:
    """依金鑰前綴自動推斷服務商，避免把 Groq/AI Studio 模型混用。"""
    k = str(api_key or "").strip()
    if not k:
        return None
    if k.startswith("AQ.") or k.startswith("AIza"):
        return "gemini"
    if k.startswith("gsk_"):
        return "groq"
    if k.startswith("sk-or-"):
        return "openrouter"
    if k.startswith("sk-"):
        return "openai"
    return None


def mask_secret(text: str) -> str:
    """遮罩日誌或錯誤訊息中可能出現的金鑰字元。"""
    s = str(text or "")
    s = re.sub(r"(AQ\.[A-Za-z0-9_\-]{6})[A-Za-z0-9_\-]+", r"\1***", s)
    s = re.sub(r"(gsk_[A-Za-z0-9]{4})[A-Za-z0-9]+", r"\1***", s)
    s = re.sub(r"(AIza[A-Za-z0-9_\-]{4})[A-Za-z0-9_\-]+", r"\1***", s)
    s = re.sub(r"(sk-[A-Za-z0-9_\-]{4})[A-Za-z0-9_\-]+", r"\1***", s)
    return s


def pick_vision_model(
    available_models: list[str],
    preferred_vision_model: str = "",
    fallback_model: str = "",
) -> str:
    """安全挑選支援圖片輸入的視覺模型。"""
    pref = str(preferred_vision_model or "").strip()
    if pref and (not available_models or pref in available_models):
        if any(k in pref.lower() for k in _VISION_KEYWORDS):
            return pref
    for model_id in available_models:
        low = model_id.lower()
        if any(k in low for k in _VISION_KEYWORDS) and not any(ex in low for ex in _EXCLUDE_MODEL_KEYWORDS):
            return model_id
    return pref or fallback_model


def pick_best_low_token_model(
    provider: str,
    available_models: list[str],
    presets: dict[str, dict[str, Any]],
    *,
    kind: str = "text",
) -> str:
    """從平台當下實際活著的模型清單中，依省 Token 順位挑出最佳可用模型。"""
    preset = presets.get(provider, {})
    ranked = preset.get("vision_model_fallbacks" if kind == "vision" else "text_model_fallbacks") or []
    avail_set = set(available_models)
    for cand in ranked:
        if cand in avail_set:
            return cand
    if kind == "vision":
        picked = pick_vision_model(available_models)
        if picked:
            return picked
    return available_models[0] if available_models else str(preset.get("default_text_model") or "")


def prepare_image_payload(image_path: str | Path, max_side: int = 1600, max_bytes: int = 1_800_000) -> tuple[str, str]:
    """讀取並視需要縮小過大截圖，避免觸發 413 Payload Too Large 與過多圖像 Token 消耗。"""
    path = Path(image_path)
    raw = path.read_bytes()
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    try:
        with Image.open(io.BytesIO(raw)) as img:
            w, h = img.size
            if max(w, h) > max_side or len(raw) > max_bytes:
                work = img.convert("RGB")
                if max(w, h) > max_side:
                    work.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                work.save(buf, format="JPEG", quality=88, optimize=True)
                raw = buf.getvalue()
                mime = "image/jpeg"
    except Exception:
        pass
    return mime, base64.b64encode(raw).decode("ascii")


class LLMClient:
    """跨協議多模態模型呼叫器，支援即時型號偵測、404 自動備援與 Token 追蹤。"""

    # 由服務商錯誤訊息學到的單次輸出上限，以 (provider, model) 為鍵跨請求共用
    _OUTPUT_CAPS: dict[tuple[str, str], int] = {}

    def __init__(self, settings: UserSettings, session_api_key: str = "") -> None:
        """依使用者設定與（選填）臨時金鑰決定服務商、模型與連線協定；無可用金鑰時自動退回離線模式。"""
        load_env_once()
        self.presets = load_provider_presets()
        self.settings = settings
        self.session_api_key = str(session_api_key or "").strip()

        self.provider = settings.provider or "offline"
        inferred = detect_provider_from_key(self.session_api_key)
        if inferred and self.provider == "offline":
            self.provider = inferred

        preset = self.presets.get(self.provider, self.presets.get("offline", {}))
        self.protocol = preset.get("protocol", "offline" if self.provider == "offline" else "openai_compat")
        self.base_url = (settings.base_url or preset.get("base_url", "")).strip()
        self.text_model = (settings.text_model or preset.get("default_text_model", "")).strip()
        self.vision_model = (settings.vision_model or preset.get("default_vision_model", "") or self.text_model).strip()
        self.api_key = self._resolve_api_key(preset)

        self.last_usage = TokenUsage()
        self.total_usage = TokenUsage()

        if self.provider != "offline" and self.protocol != "offline" and not self.api_key and self.provider != "ollama":
            self.protocol = "offline"

    def _resolve_api_key(self, preset: dict[str, Any]) -> str:
        """依優先順序取得金鑰：臨時金鑰 → 服務商對應環境變數 → 其他常見金鑰環境變數。"""
        if self.session_api_key:
            return self.session_api_key
        if self.provider == "offline":
            return ""
        env_key = str(preset.get("env_key") or "").strip()
        if env_key and os.environ.get(env_key, "").strip():
            return os.environ[env_key].strip()
        if self.provider == "gemini" and os.environ.get("VERTEX_API_KEY", "").strip():
            return os.environ["VERTEX_API_KEY"].strip()
        for fallback in ("GEMINI_API_KEY", "GROQ_API_KEY", "VERTEX_API_KEY", "OPENAI_API_KEY", "LIUYAO_API_KEY"):
            val = os.environ.get(fallback, "").strip()
            if val:
                return val
        return ""

    @property
    def is_offline(self) -> bool:
        """是否為離線模式（不呼叫任何線上模型）。"""
        return self.protocol == "offline" or self.provider == "offline"

    def status_summary(self) -> str:
        """回傳目前後端狀態的一行文字摘要，供介面顯示。"""
        if self.is_offline:
            return "離線證據彙整模式（零外呼，純依本地語料與確定性規則）"
        return f"線上模式｜{self.provider}｜文字：{self.text_model}｜視覺：{self.vision_model}"

    def _record_usage(self, prompt_t: int, completion_t: int, total_t: int | None = None) -> None:
        """記錄單次呼叫的 Token 用量並累加至總用量。"""
        tot = total_t if total_t is not None else (prompt_t + completion_t)
        self.last_usage = TokenUsage(prompt_tokens=prompt_t, completion_tokens=completion_t, total_tokens=tot)
        self.total_usage = TokenUsage(
            prompt_tokens=self.total_usage.prompt_tokens + prompt_t,
            completion_tokens=self.total_usage.completion_tokens + completion_t,
            total_tokens=self.total_usage.total_tokens + tot,
        )

    def list_live_models(self) -> dict[str, Any]:
        """先查伺服器 /models 端點：明確區分 401/403 金鑰失敗與 200 金鑰存活（避免把 404 當成金鑰死了）。"""
        if self.is_offline:
            return {
                "ok": True,
                "http_status": 200,
                "diagnosis": "offline",
                "models": ["offline-deterministic"],
                "vision_models": ["offline-sample-parser"],
                "detail": "離線模式無需線上模型清單。",
            }

        if self.protocol == "vertex_express":
            return {
                "ok": bool(self.api_key),
                "http_status": None,
                "diagnosis": "unknown_until_ping",
                "models": self.presets.get("vertex_express", {}).get("text_model_fallbacks", []),
                "vision_models": self.presets.get("vertex_express", {}).get("vision_model_fallbacks", []),
                "detail": "Vertex AI Express 無公開 /models 列表，將直接測試發送。",
            }

        base = self.base_url.rstrip("/")
        # Google AI Studio OpenAI 相容端點用 /v1beta/openai/models（Bearer）或 /v1beta/models（x-goog-api-key）
        if "generativelanguage.googleapis.com" in base:
            url = "https://generativelanguage.googleapis.com/v1beta/models"
            headers = {"x-goog-api-key": self.api_key}
        else:
            url = f"{base}/models"
            headers = {"Authorization": f"Bearer {self.api_key or 'ollama'}"}

        try:
            with httpx.Client(timeout=18.0) as client:
                resp = client.get(url, headers=headers)
            if resp.status_code in (401, 403):
                body = mask_secret(resp.text[:350])
                hint = (
                    "該金鑰被 Google 驗證拒絕（HTTP 401/403）。若為 AQ. 金鑰請到 Google Cloud Console 將金鑰 API 限制改為"
                    "「Generative Language API」，或直接於 Google AI Studio 重新建立標準 AIza... 金鑰。"
                    if ("AQ." in self.api_key or "generativelanguage" in base)
                    else "API 金鑰無效或無權限（HTTP 401/403），請確認 env/.env 或工作階段金鑰是否正確。"
                )
                return {
                    "ok": False,
                    "http_status": resp.status_code,
                    "diagnosis": "key_invalid_or_restricted",
                    "models": [],
                    "vision_models": [],
                    "detail": f"{hint}（伺服器回應：{body}）",
                }
            if resp.status_code != 200:
                return {
                    "ok": False,
                    "http_status": resp.status_code,
                    "diagnosis": "models_endpoint_error",
                    "models": [],
                    "vision_models": [],
                    "detail": f"查詢 /models 回傳 HTTP {resp.status_code}：{mask_secret(resp.text[:220])}",
                }

            payload = resp.json()
            raw_list = payload.get("models") if "models" in payload else payload.get("data", [])
            models: list[str] = []
            for item in raw_list:
                if "supportedGenerationMethods" in item and "generateContent" not in item.get("supportedGenerationMethods", []):
                    continue
                mid = str(item.get("id") or item.get("name") or "").replace("models/", "").strip()
                if not mid:
                    continue
                low = mid.lower()
                if any(ex in low for ex in _EXCLUDE_MODEL_KEYWORDS):
                    continue
                if mid not in models:
                    models.append(mid)
            vision_models = [m for m in models if any(k in m.lower() for k in _VISION_KEYWORDS)]
            return {
                "ok": True,
                "http_status": 200,
                "diagnosis": "key_alive",
                "models": models,
                "vision_models": vision_models,
                "detail": f"金鑰驗證有效，共偵測到 {len(models)} 個可用對話模型（其中視覺模型 {len(vision_models)} 個）。",
            }
        except Exception as exc:
            return {
                "ok": False,
                "http_status": None,
                "diagnosis": "network_error",
                "models": [],
                "vision_models": [],
                "detail": f"無法連線至模型清單端點：{mask_secret(str(exc))}",
            }

    def _call_vertex_express(
        self,
        *,
        model: str,
        system: str,
        user: str,
        image_path: str | Path | None = None,
        max_tokens: int = 1000,
        temperature: float = 0.1,
    ) -> str:
        """以 Gemini 原生 generateContent 介面（Vertex Express 金鑰）呼叫模型，支援附圖。"""
        base = (self.base_url or "https://aiplatform.googleapis.com/v1/publishers/google/models").rstrip("/")
        parts: list[dict[str, Any]] = [{"text": user}]
        if image_path:
            mime, b64 = prepare_image_payload(image_path)
            parts.append({"inlineData": {"mimeType": mime, "data": b64}})

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        if system.strip():
            payload["systemInstruction"] = {"parts": [{"text": system}]}

        candidates_m = [model] + [
            m for m in (self.presets.get("vertex_express", {}).get("text_model_fallbacks") or []) if m != model
        ]
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        last_error = ""
        for target_model in candidates_m:
            url = f"{base}/{target_model}:generateContent"
            for attempt in range(3):
                try:
                    with httpx.Client(timeout=60.0) as client:
                        resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code == 200:
                        data = resp.json()
                        usage = data.get("usageMetadata") or {}
                        self._record_usage(
                            int(usage.get("promptTokenCount", 0)),
                            int(usage.get("candidatesTokenCount", 0)),
                            int(usage.get("totalTokenCount", 0)),
                        )
                        cands = data.get("candidates") or []
                        if not cands:
                            raise RuntimeError(f"Vertex AI 回應無候選內容：{str(data)[:200]}")
                        out_parts = cands[0].get("content", {}).get("parts", [])
                        text = "".join(p.get("text", "") for p in out_parts).strip()
                        if target_model != model:
                            self.text_model = target_model
                        return text
                    last_error = f"HTTP {resp.status_code}: {mask_secret(resp.text[:300])}"
                    if resp.status_code == 404:
                        break
                    if resp.status_code in (429, 503) and attempt < 2:
                        time.sleep(min(float(resp.headers.get("Retry-After", 4 * (attempt + 1))), 20.0))
                        continue
                    raise RuntimeError(last_error)
                except httpx.HTTPError as exc:
                    last_error = mask_secret(str(exc))
                    if attempt < 2:
                        time.sleep(2 * (attempt + 1))
                        continue
                    raise RuntimeError(last_error) from exc
        raise RuntimeError(last_error or "Vertex AI Express 呼叫失敗")

    def _call_openai_compat(
        self,
        *,
        model: str,
        system: str,
        user: str,
        image_path: str | Path | None = None,
        max_tokens: int = 1000,
        temperature: float = 0.1,
    ) -> str:
        """以 OpenAI 相容介面呼叫模型；處理 404 自動換模型、速率限制等待與單次輸出上限縮小重試。"""
        from openai import OpenAI

        api_key = self.api_key or ("ollama" if self.provider == "ollama" else "")
        client = OpenAI(api_key=api_key, base_url=self.base_url or None, timeout=45.0, max_retries=0)

        target_model = model
        content: list[dict[str, Any]] = [{"type": "text", "text": user}]
        if image_path:
            mime, b64 = prepare_image_payload(image_path)
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

        fallback_tried = False
        use_extra = (
            self.provider == "groq"
            and "qwen" in target_model.lower()
            and not image_path
        )
        for attempt in range(4):
            try:
                kwargs: dict[str, Any] = {
                    "model": target_model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": content},
                    ],
                    "temperature": temperature,
                    "max_tokens": min(max_tokens, LLMClient._OUTPUT_CAPS.get((self.provider, target_model), max_tokens)),
                }
                if use_extra:
                    kwargs["extra_body"] = {"reasoning_effort": "none"}
                resp = client.chat.completions.create(**kwargs)
                u = getattr(resp, "usage", None)
                if u is not None:
                    self._record_usage(
                        int(getattr(u, "prompt_tokens", 0) or 0),
                        int(getattr(u, "completion_tokens", 0) or 0),
                        int(getattr(u, "total_tokens", 0) or 0),
                    )
                return (resp.choices[0].message.content or "").strip()
            except Exception as exc:
                msg = mask_secret(str(exc))
                if use_extra and ("reasoning_effort" in msg or "400" in msg):
                    use_extra = False
                    continue
                # 404 模型不存在且金鑰可能有效：即時查詢可用模型並切至省 Token 模型重試一次
                if "404" in msg and not fallback_tried:
                    fallback_tried = True
                    probe = self.list_live_models()
                    if probe.get("ok") and probe.get("models"):
                        kind = "vision" if image_path else "text"
                        alt = pick_best_low_token_model(self.provider, probe["models"], self.presets, kind=kind)
                        if alt and alt != target_model:
                            target_model = alt
                            if image_path:
                                self.vision_model = alt
                            else:
                                self.text_model = alt
                            continue
                # 單次請求的輸出上限超過方案配額（如 Groq 免費層 OTPM 1000）：記住上限並立即縮小重試，等待無濟於事
                cap_match = re.search(r"output tokens per minute.*?Limit\s+(\d+)", msg, flags=re.IGNORECASE | re.S)
                if cap_match and "request too large" in msg.lower():
                    new_cap = max(64, int(int(cap_match.group(1)) * 0.95))
                    cap_key = (self.provider, target_model)
                    if new_cap < LLMClient._OUTPUT_CAPS.get(cap_key, 10**9):
                        LLMClient._OUTPUT_CAPS[cap_key] = new_cap
                        print(f"[{self.provider}] 單次輸出上限超出配額，改以 max_tokens={new_cap} 重試", flush=True)
                        continue
                if any(tok in msg.lower() for tok in ("429", "413", "rate_limit", "tokens per minute")) and attempt < 3:
                    retry_match = re.search(r"try again in\s+(\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
                    if retry_match:
                        wait_s = min(68.0, float(retry_match.group(1)) + 1.5)
                    else:
                        wait_s = float(12 * (attempt + 1))
                    print(f"[{self.provider}] 觸發速率上限 (429/413)，等待 {wait_s:.1f}s 後重試...", flush=True)
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(msg) from exc
        raise RuntimeError("OpenAI 相容端點重試次數已耗盡")

    def chat(
        self,
        *,
        system: str,
        user: str,
        image_path: str | Path | None = None,
        max_tokens: int = 1000,
        temperature: float = 0.1,
        use_vision: bool = False,
    ) -> str:
        """對外統一的對話介面：依協定分派到對應呼叫方式；use_vision 時改用視覺模型。"""
        if self.is_offline:
            raise RuntimeError("離線模式不支援直接呼叫線上 chat()，請改由 Pipeline 離線引擎執行。")
        model = self.vision_model if (use_vision or image_path) else self.text_model
        if self.protocol == "vertex_express":
            return self._call_vertex_express(
                model=model,
                system=system,
                user=user,
                image_path=image_path,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        return self._call_openai_compat(
            model=model,
            system=system,
            user=user,
            image_path=image_path,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def test_connection(self) -> dict[str, Any]:
        """精準診斷 API 連線狀態（先辨別 401/403 金鑰死亡與 404 模型錯誤，並推薦省 Token 模型）。"""
        if self.is_offline:
            return {
                "ok": True,
                "diagnosis": "offline",
                "http_status": 200,
                "provider": "offline",
                "model": "offline-deterministic",
                "recommended_text_model": "offline-deterministic",
                "recommended_vision_model": "offline-sample-parser",
                "latency_sec": 0.0,
                "message": "目前為離線證據彙整模式，免 API Key 即可執行全套檢索與三代理流程。",
                "models": ["offline-deterministic"],
                "vision_models": ["offline-sample-parser"],
            }

        t0 = time.perf_counter()
        probe = self.list_live_models()
        if not probe.get("ok") and probe.get("diagnosis") == "key_invalid_or_restricted":
            return {
                "ok": False,
                "diagnosis": "key_invalid_or_restricted",
                "http_status": probe.get("http_status"),
                "provider": self.provider,
                "model": self.text_model,
                "recommended_text_model": "",
                "recommended_vision_model": "",
                "latency_sec": round(time.perf_counter() - t0, 2),
                "message": probe.get("detail", "金鑰驗證失敗"),
                "models": [],
                "vision_models": [],
            }

        avail_models: list[str] = probe.get("models", [])
        avail_vision: list[str] = probe.get("vision_models", [])
        rec_text = pick_best_low_token_model(self.provider, avail_models, self.presets, kind="text") if avail_models else self.text_model
        rec_vision = pick_best_low_token_model(self.provider, avail_models, self.presets, kind="vision") if avail_models else self.vision_model

        orig_model = self.text_model
        try:
            reply = self.chat(
                system="你是測試助理，請只回覆「OK」。",
                user="請回覆 OK",
                max_tokens=16,
                temperature=0.0,
            )
            switched = self.text_model != orig_model
            diag = "auto_switched_model" if switched else "ok"
            msg = (
                f"金鑰有效！原模型「{orig_model}」不可用（404），已自動切換省 Token 可用模型「{self.text_model}」並連線成功：{reply[:30]}"
                if switched
                else f"連線成功（{self.provider} / {self.text_model}）：{reply[:30]}"
            )
            return {
                "ok": True,
                "diagnosis": diag,
                "http_status": 200,
                "provider": self.provider,
                "model": self.text_model,
                "auto_switched_model": self.text_model if switched else None,
                "recommended_text_model": rec_text,
                "recommended_vision_model": rec_vision,
                "usage": self.last_usage.model_dump(),
                "latency_sec": round(time.perf_counter() - t0, 2),
                "message": msg,
                "models": avail_models[:40],
                "vision_models": avail_vision[:20],
            }
        except Exception as exc:
            err = mask_secret(str(exc))
            if "401" in err or "403" in err or "UNAUTHENTICATED" in err:
                diag = "key_invalid_or_restricted"
                hint = f"金鑰未通過身分驗證：{err}"
            elif "404" in err:
                diag = "model_not_found_key_alive" if avail_models else "model_or_endpoint_not_found"
                hint = (
                    f"金鑰本身存活，但模型「{orig_model}」在此平台不存在（404）。請改選可用模型（推薦：{rec_text}）。原始錯誤：{err}"
                    if avail_models
                    else f"端點或模型回傳 404（注意 Groq 與 Google AI Studio 模型名稱不互通）：{err}"
                )
            else:
                diag = "network_or_quota_error"
                hint = f"連線失敗：{err}"
            return {
                "ok": False,
                "diagnosis": diag,
                "http_status": 401 if "401" in err else (404 if "404" in err else probe.get("http_status")),
                "provider": self.provider,
                "model": orig_model,
                "recommended_text_model": rec_text,
                "recommended_vision_model": rec_vision,
                "latency_sec": round(time.perf_counter() - t0, 2),
                "message": hint,
                "models": avail_models[:40],
                "vision_models": avail_vision[:20],
            }
