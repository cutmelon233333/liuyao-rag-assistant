"""教材來源引用抽取與硬核驗工具（ID、出處頁碼與原文逐字子字串核對）。"""

from __future__ import annotations

import re
from typing import Any

from app.schemas import (
    CitationIssue,
    CitationVerificationResult,
    EvidenceChunk,
    MatchedReference,
)
from rag_db.retrieval import KnowledgeBase

_BRACKETED_RE = re.compile(
    r"[⟦\[【(（]\s*((?:A\d+:)?S\d+-[0-9a-f]+(?:-p\d+-c\d+)?|(?:A\d+:)?[0-9a-f]{16})\s*[⟧\]】)）]",
    re.I,
)
_ANGLE_FALLBACK_RE = re.compile(r"⟦([^⟧\n]+)⟧")
_BARE_ID_RE = re.compile(r"\b((?:A\d+:)?S\d+-[0-9a-f]+(?:-p\d+-c\d+)?)\b", re.I)


def normalize_chunk_id(cid: str) -> str:
    """去除前後空白與「來源:」前綴，取得標準化的 chunk_id。"""
    return str(cid or "").strip().split(":", 1)[-1]


def extract_inline_citations(text: str) -> list[str]:
    """從回答文字中抽出所有引用編號；依序嘗試 ⟦id⟧、<id> 與裸編號三種格式。"""
    s = str(text or "")
    found = _BRACKETED_RE.findall(s)
    if not found:
        found = _ANGLE_FALLBACK_RE.findall(s)
    if not found:
        found = _BARE_ID_RE.findall(s)
    return [c.strip() for c in found if c.strip()]


def verify_citations(
    answer_text: str,
    evidence: list[EvidenceChunk],
    *,
    structured_quotes: list[dict[str, Any]] | None = None,
    kb: KnowledgeBase | None = None,
    require_citations: bool = True,
) -> CitationVerificationResult:
    """嚴格核對回答中的引用編號、出處頁碼與逐字摘錄是否真實存在於本次檢索證據。"""
    ev_map: dict[str, EvidenceChunk] = {}
    for ev in evidence:
        ev_map[ev.chunk_id] = ev
        ev_map[normalize_chunk_id(ev.chunk_id)] = ev

    cited_raw = extract_inline_citations(answer_text)
    cited_unique = list(dict.fromkeys(cited_raw))
    unknown: list[str] = []
    issues: list[CitationIssue] = []
    matched: list[MatchedReference] = []
    seen_matched_ids: set[str] = set()

    for cid in cited_unique:
        norm_cid = normalize_chunk_id(cid)
        ev = ev_map.get(cid) or ev_map.get(norm_cid)
        if ev is None:
            unknown.append(cid)
            issues.append(
                CitationIssue(
                    chunk_id=cid,
                    status="INVALID_OR_UNRETRIEVED_ID",
                    detail="該引用 ID 不存在於本次檢索證據中，疑為模型杜撰或錯引。",
                )
            )
            continue
        if ev.chunk_id not in seen_matched_ids:
            seen_matched_ids.add(ev.chunk_id)
            matched.append(
                MatchedReference(
                    chunk_id=ev.chunk_id,
                    reference=ev.reference,
                    source_title=ev.source_title,
                    page=ev.page,
                    quote=ev.quote or ev.text[:320],
                    verified_literal=True,
                )
            )

    if structured_quotes:
        for item in structured_quotes:
            cid = str(item.get("chunk_id") or "").strip()
            norm_cid = normalize_chunk_id(cid)
            ev = ev_map.get(cid) or ev_map.get(norm_cid)
            raw_doc = kb.chunk_by_id.get(norm_cid) if (ev is None and kb is not None) else None
            if ev is None and raw_doc is None:
                if cid not in unknown:
                    unknown.append(cid)
                issues.append(CitationIssue(chunk_id=cid, status="INVALID_ID", detail="知識庫中找不到此 chunk_id"))
                continue

            ref_title = ev.source_title if ev else raw_doc.get("source_title")
            ref_page = ev.page if ev else raw_doc.get("page")
            ref_text = ev.text if ev else raw_doc.get("text", "")
            ref_str = ev.reference if ev else raw_doc.get("reference", ref_title)

            errs: list[str] = []
            if item.get("source_title") is not None and item.get("source_title") != ref_title:
                errs.append("MISMATCH_source_title")
            for pkey in ("page", "pdf_page"):
                if item.get(pkey) is not None and item.get(pkey) != ref_page:
                    errs.append(f"MISMATCH_{pkey}")
            quote = item.get("quote") or item.get("exact_excerpt")
            if quote and quote not in ref_text:
                errs.append("QUOTE_NOT_FOUND_EXACTLY")

            if errs:
                issues.append(CitationIssue(chunk_id=cid, status=",".join(errs), detail="引文欄位或逐字內容不符原文"))
            elif norm_cid not in seen_matched_ids:
                seen_matched_ids.add(norm_cid)
                matched.append(
                    MatchedReference(
                        chunk_id=norm_cid,
                        reference=str(ref_str),
                        source_title=str(ref_title),
                        page=ref_page,
                        quote=str(quote or ref_text[:320]),
                        verified_literal=True,
                    )
                )

    if require_citations and not cited_unique and not structured_quotes:
        issues.append(
            CitationIssue(
                chunk_id="",
                status="MISSING_CITATIONS",
                detail="回答未標註任何教材來源編號 ⟦chunk_id⟧。",
            )
        )

    ok = len(issues) == 0 and len(unknown) == 0 and (
        bool(cited_unique) or bool(structured_quotes) or not require_citations
    )
    return CitationVerificationResult(
        ok=ok,
        cited=cited_unique,
        unknown=sorted(set(unknown)),
        issues=issues,
        matched_references=matched,
    )
