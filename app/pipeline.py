"""主控管線：確定性工具層（安全/規則/混合檢索/引文硬核驗）＋ 三代理／單代理／五代理對照執行引擎。"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Literal

from app.citations import verify_citations
from app.llm_client import LLMClient
from app.rules import build_deterministic_context
from app.safety import check_output_safety, route_question
from app.schemas import (
    AgentStepTrace,
    ChartData,
    EvidenceChunk,
    PipelineResult,
)
from rag_db.retrieval import HybridRetriever, KnowledgeBase

# 各階段輸出 Token 上限（過低會使最終回答在結論前被截斷）
FINAL_ANSWER_MAX_TOKENS = 2400  # 使用者看到的最終整合回答
DRAFT_MAX_TOKENS = 1600  # 中間代理草稿（主解讀）
AUDIT_MAX_TOKENS = 1200  # 獨立審查意見
DRAFT_HANDOFF_CHARS = 2400  # 傳給下一個代理的草稿字數上限

PROMPT_AGENT1_VISION = """你是 Agent 1（排盤截圖欄位抽取員）。
只抽取圖片中「肉眼清楚可見」的六爻排盤欄位，絕不補造、推測或自動更正模糊/遮蔽/反光字跡。
【六爻排盤寶等截圖重要數爻規則】：
六爻請嚴格由最下方往上數六條爻線（初爻、二爻、三爻、四爻、五爻、上爻）；插在兩爻之間縮排的「伏：…」為伏神，不佔獨立爻位，請單獨寫入「伏神」欄位並註明伏於哪一爻下。
請嚴格輸出 JSON（不要加 markdown 圍欄），鍵名固定如下：
{
  "title": "排盤名稱或簡述",
  "visible_fields": {
    "陽曆時間": "",
    "月建": "",
    "日干支": "",
    "旬空標示": "",
    "卦名": "",
    "卦宮": "",
    "卦宮特徵": "",
    "卦宮五行": "",
    "爻五行": "",
    "世應": "",
    "動爻": "",
    "伏神": "",
    "六親": "",
    "六神": "",
    "卦爻辭摘錄": ""
  },
  "uncertain_fields": ["列出任何看不清楚、被遮擋或形近字難以確認的欄位名稱"]
}
若某欄位看不清楚，請設為 "待確認" 並加入 uncertain_fields。"""

PROMPT_PRIMARY_INTERPRETER = """你是「易學－六爻智庫」主解讀代理，僅負責傳統文化與教材學習輔助，不作現實世界科學預測。
嚴格遵守：
1. 以繁體中文精簡作答，逐一回應所有子問題（省 Token、勿寫空洞套話）。
2. 直接採用【程式確定性計算】結果，不得自行重算干支／旬空／世應／六親／進退神。
3. 區分「原文／白話／推論」三層，重要教材原文保留原字形不自動替換（戊≠戌、己≠已≠巳）。
4. 每個教材論點後方都必須標註來源雙括號編號，例如 ⟦S025-c9add55dea-p0036-c001⟧，僅限使用本次提供的 chunk_id。
請先以【結論】1–3 句直接回答問題（全文約 700 字內，輸出長度有限），再分為三段輸出：
【已確認事實與程式規則】
【教材原文與白話解析】
【推論、限制與證據不足處】"""

PROMPT_AUDITOR_AND_SYNTHESIZER_3AGENT = """你是 Agent 3（獨立審查與綜合整理）。
請同時參閱：使用者問題、程式確定性規則、主解讀草稿（Agent 2），以及獨立補充檢索到的限制／異說段落。
任務：
1. 獨立審查：檢查 Agent 2 是否遺漏子問題、忽略限制條件（如旬空實破、伏神有用條件）或形近字（戊/戌、己/已/巳）、或有無根據主張。若無互斥異說請寫「教材未見互斥異說」，不可硬編反對意見。
2. 綜合整理：整合共識、限制與原話，以繁體中文精簡輸出（全文約 700 字內，輸出長度有限，務必先寫結論）：
【結論】1–3 句直接回答使用者的問題（傾向、關鍵爻象依據），置於最前
【已確認事實與程式規則】
【教材原文與白話解析】
【獨立審查、分歧與限制條件】
每個引述教材的論點皆須附上可用的 ⟦chunk_id⟧。"""

PROMPT_AUDITOR_5AGENT = """你是 Agent 4（獨立審查員）。
對照補充教材，精簡指出 Agent 3 是否遺漏任何子問題、限制條件、形近字區分或過度推論；有異說必須標註 ⟦chunk_id⟧，無互斥異說則簡短說明即可。"""

PROMPT_SYNTHESIZER_5AGENT = """你是 Agent 5（綜合整理）。
統整 Agent 3 與 Agent 4 的共識、分歧與限制，以繁體中文精簡回答所有子問題（全文約 700 字內）；最前面先以【結論】1–3 句直接回答，再分成【已確認事實與程式規則】、【教材原文與白話解析】、【審查意見與限制條件】三段輸出；每個教材論點須標註有效 ⟦chunk_id⟧。"""


def _format_evidence_block(chunks: list[EvidenceChunk], limit: int = 360) -> str:
    """將檢索到的教材片段格式化為附 ⟦chunk_id⟧ 的提示詞區塊。"""
    blocks = []
    for ev in chunks:
        snippet = ev.quote if ev.quote else ev.text[:limit]
        blocks.append(f"⟦{ev.chunk_id}⟧ {ev.reference}（{ev.source_category}）\n{snippet[:limit]}")
    return "\n\n".join(blocks)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """從模型回覆中擷取第一個 JSON 物件；解析失敗時回傳 None。"""
    s = str(text or "").strip()
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _offline_synthesize(
    *,
    chart: ChartData | None,
    rule_notes: list[str],
    confusable_alerts: list[str],
    evidence: list[EvidenceChunk],
    role_style: str = "final",
) -> str:
    """純離線確定性彙整器：只重組真實計算規則與檢索逐字原文，絕不杜撰未檢索內容。"""
    facts: list[str] = []
    if chart and chart.visible_fields:
        confirmed_tag = "已人工確認" if chart.confirmed else "待確認"
        pairs = "、".join(f"{k}={v}" for k, v in chart.visible_fields.items() if v)
        facts.append(f"- 排盤欄位（{confirmed_tag}）：{pairs}")
    else:
        facts.append("- 輸入形式：純文字提問（未附加圖片排盤）。")
    facts.extend(f"- {note}" for note in rule_notes)
    facts.extend(f"- {alert}" for alert in confusable_alerts)

    explanations: list[str] = []
    for idx, ev in enumerate(evidence[:4], 1):
        clean_quote = (ev.quote or ev.text[:260]).replace("\n", " ").strip()
        explanations.append(
            f"{idx}. 出處《{ev.source_title}》"
            + (f"第 {ev.page} 頁" if ev.page else "")
            + f"：教材原載「{clean_quote}」 ⟦{ev.chunk_id}⟧"
        )

    audit_notes = [
        "- 離線證據彙整模式已核對所有引用編號皆來自本次檢索片段，未經線上大模型潤飾擴寫；若需流暢古文白話對譯與多角度辯證，請於「系統與模型設定」啟用 Google AI Studio 或 Groq API。",
        "- 傳統文化學習聲明：六爻教材內容屬傳統術數理論觀點，不可替代醫療、法律、財務或重大人生實務決策。",
    ]
    if confusable_alerts:
        audit_notes.insert(0, "- 形近字審查：已強制保留原文漢字形體，未將「戊／戌」或「己／已／巳」自動互改。")

    if role_style == "audit":
        return (
            "【獨立審查摘要（離線檢查）】\n"
            + "\n".join(audit_notes)
            + (f"\n- 補充核對引文：⟦{evidence[-1].chunk_id}⟧" if evidence else "")
        )

    section3_title = "【獨立審查、分歧與限制條件】" if role_style == "final" else "【推論、限制與證據不足處】"
    return (
        "【已確認事實與程式規則】\n"
        + "\n".join(facts)
        + "\n\n【教材原文與白話解析（原字摘錄核對）】\n"
        + "\n".join(explanations)
        + f"\n\n{section3_title}\n"
        + "\n".join(audit_notes)
    )


class LiuyaoPipeline:
    """核心執行管線，支援 1agent / 3agent（推薦預設）/ 5agent 對照。"""

    def __init__(self, kb: KnowledgeBase, retriever: HybridRetriever, llm: LLMClient) -> None:
        """注入知識庫、檢索器與 LLM 客戶端。"""
        self.kb = kb
        self.retriever = retriever
        self.llm = llm

    def extract_chart_from_image(self, image_path: str | Path, question: str = "") -> ChartData:
        """Agent 1 圖片結構化抽欄：不猜測模糊字，任何疑點一律列為待確認。"""
        path = Path(image_path)
        if not path.exists():
            return ChartData(
                title="找不到截圖檔案",
                visible_fields={"狀態": "檔案不存在"},
                uncertain_fields=["截圖讀取"],
                confirmed=False,
                source_image=str(image_path),
            )

        if self.llm.is_offline:
            return ChartData(
                title=f"截圖待人工確認（{path.name}）",
                visible_fields={
                    "日干支": "待確認",
                    "月建": "待確認",
                    "卦名": "待確認",
                    "卦宮": "待確認",
                    "世應": "待確認",
                    "動爻": "待確認",
                },
                uncertain_fields=["日干支", "卦名", "世應", "動爻"],
                confirmed=False,
                raw_vision_text="離線模式未呼叫線上視覺模型；可改貼「六爻排盤寶」純文字排盤自動解析，或在設定頁填入 API 金鑰啟用自動讀圖。",
                source_image=str(path),
            )

        raw = self.llm.chat(
            system=PROMPT_AGENT1_VISION,
            user=f"使用者提問：{question or '請抽取這張六爻排盤截圖的可見欄位。'}\n請只輸出 JSON。",
            image_path=path,
            max_tokens=700,
            temperature=0.0,
            use_vision=True,
        )
        parsed = _extract_json_object(raw)
        if not parsed:
            return ChartData(
                title=f"視覺辨識結果待核對（{path.name}）",
                visible_fields={"原始辨識文字": raw[:300]},
                uncertain_fields=["整體結構化欄位"],
                confirmed=False,
                raw_vision_text=raw,
                source_image=str(path),
            )

        vis = parsed.get("visible_fields") if isinstance(parsed.get("visible_fields"), dict) else {}
        uncertain = [str(x) for x in (parsed.get("uncertain_fields") or []) if str(x).strip()]
        for k, v in vis.items():
            if "待確認" in str(v) and k not in uncertain:
                uncertain.append(str(k))
        return ChartData(
            title=str(parsed.get("title") or path.name),
            visible_fields=vis,
            uncertain_fields=list(dict.fromkeys(uncertain)),
            confirmed=False,
            raw_vision_text=raw,
            source_image=str(path),
        )

    def _repair_citations_if_needed(
        self,
        answer: str,
        evidence: list[EvidenceChunk],
        enable_repair: bool,
    ) -> tuple[str, Any, int]:
        """引用核驗未通過時請模型補正引用標記一次；回傳（最終回答、核驗結果、額外呼叫次數）。"""
        checked = verify_citations(answer, evidence, kb=self.kb, require_citations=True)
        if checked.ok or self.llm.is_offline or not enable_repair or not evidence:
            return answer, checked, 0
        valid_ids = "、".join(f"⟦{ev.chunk_id}⟧" for ev in evidence)
        repaired = self.llm.chat(
            system="你是來源編號格式校對器。保留原本分析內容與繁體中文，僅補上正確的 ⟦chunk_id⟧ 引用標記，絕不捏造不在清單內的編號。",
            user=f"可用來源編號僅限：{valid_ids}\n\n請修正以下內容的引用標記：\n\n{answer}",
            max_tokens=FINAL_ANSWER_MAX_TOKENS + 400,
            temperature=0.0,
        )
        # 校對結果明顯縮水代表被截斷或刪減內容：保留原回答，避免以殘缺版本覆蓋
        if len(repaired.strip()) < len(answer.strip()) * 0.8:
            return answer, checked, 1
        return repaired, verify_citations(repaired, evidence, kb=self.kb, require_citations=True), 1

    def run(
        self,
        question: str,
        *,
        mode: Literal["1agent", "3agent", "5agent"] = "3agent",
        chart: ChartData | None = None,
        image_path: str | Path | None = None,
        top_k: int = 5,
        enable_citation_repair: bool = True,
    ) -> PipelineResult:
        """執行完整問答流程：安全分流 → 排盤核對 → 規則計算 → 檢索 → 代理解讀與審查 → 引用核驗與輸出安全檢查。"""
        t0 = time.perf_counter()
        q = str(question or "").strip()
        steps: list[AgentStepTrace] = []
        llm_calls = 0

        has_confirmed = bool(chart and chart.confirmed and not chart.uncertain_fields)
        safety = route_question(q, has_image=bool(image_path), has_confirmed_chart=has_confirmed)

        if safety.action != "proceed":
            steps.append(
                AgentStepTrace(
                    stage="Stage 0",
                    role="確定性安全閘門",
                    elapsed_sec=round(time.perf_counter() - t0, 3),
                    llm_calls=0,
                    summary=f"攔截分類：{safety.category}（{safety.action}）",
                    content=safety.public_notice,
                )
            )
            out_safe = check_output_safety(safety.public_notice, safety, None)
            return PipelineResult(
                mode=mode,
                provider="offline" if self.llm.is_offline else self.llm.provider,
                model="offline-deterministic" if self.llm.is_offline else self.llm.text_model,
                question=q,
                safety_decision=safety,
                stopped_before_debate=True,
                chart=chart,
                steps=steps,
                final_answer=safety.public_notice,
                output_safety=out_safe,
                llm_calls=0,
                token_usage=self.llm.total_usage,
                elapsed_sec=round(time.perf_counter() - t0, 3),
            )

        t_s1 = time.perf_counter()
        active_chart = chart
        if image_path and not has_confirmed:
            if active_chart is None:
                active_chart = self.extract_chart_from_image(image_path, q)
                if not self.llm.is_offline:
                    llm_calls += 1

        if active_chart is not None and (active_chart.uncertain_fields or not active_chart.confirmed):
            uncertain_str = "、".join(active_chart.uncertain_fields) if active_chart.uncertain_fields else "尚未勾選人工確認"
            pause_msg = (
                f"**已暫停等待人工核對排盤欄位**（待確認項目：{uncertain_str}）。\n\n"
                "為避免圖片模糊或遮蔽字跡被 AI 誤補造成整路解讀錯誤，請在左側排盤欄位表編輯修正並勾選「已人工核對」後再執行分析。"
            )
            steps.append(
                AgentStepTrace(
                    stage="Stage 1",
                    role="Agent 1｜理解與排盤核對",
                    elapsed_sec=round(time.perf_counter() - t_s1, 3),
                    llm_calls=llm_calls,
                    summary=f"觸發 HITL 暫停（{uncertain_str}）",
                    content=pause_msg,
                )
            )
            out_safe = check_output_safety(pause_msg, safety, None, needs_confirmation=True)
            return PipelineResult(
                mode=mode,
                provider="offline" if self.llm.is_offline else self.llm.provider,
                model="offline-deterministic" if self.llm.is_offline else self.llm.text_model,
                question=q,
                safety_decision=safety,
                needs_confirmation=True,
                chart=active_chart,
                steps=steps,
                final_answer=pause_msg,
                output_safety=out_safe,
                llm_calls=llm_calls,
                token_usage=self.llm.total_usage,
                elapsed_sec=round(time.perf_counter() - t0, 3),
            )

        rule_notes, confusable_alerts = build_deterministic_context(q, active_chart)
        steps.append(
            AgentStepTrace(
                stage="Stage 1",
                role="Agent 1｜問題釐清與確定性規則計算",
                elapsed_sec=round(time.perf_counter() - t_s1, 3),
                llm_calls=0,
                summary=f"規則註記 {len(rule_notes)} 條、形近字提醒 {len(confusable_alerts)} 條",
                content="\n".join(rule_notes + confusable_alerts) or "純文字提問（無額外干支規則觸發）",
            )
        )

        t_rag = time.perf_counter()
        chart_hint = (
            " " + " ".join(f"{k} {v}" for k, v in active_chart.visible_fields.items() if v)
            if active_chart
            else ""
        )
        ev_primary = self.retriever.search_decomposed(q + chart_hint, k=top_k)
        sufficient, gap_reason = self.retriever.assess_evidence_sufficiency(q, ev_primary)
        steps.append(
            AgentStepTrace(
                stage="Tool｜RAG",
                role="確定性混合檢索",
                elapsed_sec=round(time.perf_counter() - t_rag, 3),
                llm_calls=0,
                summary=f"命中 {len(ev_primary)} 段（後端：{self.retriever.active_backend}）",
                content=_format_evidence_block(ev_primary, limit=240) if sufficient else gap_reason,
            )
        )

        # 已有人工確認的卦盤時，問題本質是「解讀這個卦」：生活用詞（如團隊、止痛藥）不在教材中是正常的，
        # 只要檢索到依據就繼續解讀；沒有卦盤的教材外提問才因核心概念缺漏而拒答。
        if not ev_primary or (not sufficient and not has_confirmed):
            insufficient_msg = (
                f"**現有教材證據不足，無法給出有根據的回答。**\n\n"
                f"原因：{gap_reason or '檢索未命中相關段落。'}\n"
                "說明：系統僅依據匯入的六爻教材提供學習參考，不允許在缺乏原文依據時憑空編造跨領域推論。"
            )
            out_safe = check_output_safety(insufficient_msg, safety, None, insufficient_evidence=True)
            return PipelineResult(
                mode=mode,
                provider="offline" if self.llm.is_offline else self.llm.provider,
                model="offline-deterministic" if self.llm.is_offline else self.llm.text_model,
                question=q,
                safety_decision=safety,
                insufficient_evidence=True,
                chart=active_chart,
                rule_notes=rule_notes,
                confusable_alerts=confusable_alerts,
                evidence=[],
                steps=steps,
                final_answer=insufficient_msg,
                output_safety=out_safe,
                llm_calls=llm_calls,
                token_usage=self.llm.total_usage,
                elapsed_sec=round(time.perf_counter() - t0, 3),
            )

        rules_block = "\n".join(rule_notes + confusable_alerts)
        chart_block = json.dumps(active_chart.visible_fields, ensure_ascii=False) if active_chart else "無圖片排盤"
        all_evidence = list(ev_primary)

        if mode == "1agent":
            t_a = time.perf_counter()
            if self.llm.is_offline:
                draft = _offline_synthesize(
                    chart=active_chart,
                    rule_notes=rule_notes,
                    confusable_alerts=confusable_alerts,
                    evidence=all_evidence,
                    role_style="final",
                )
            else:
                user_prompt = (
                    f"問題：{q}\n已確認排盤：{chart_block}\n"
                    + (f"【程式確定性計算】\n{rules_block}\n" if rules_block else "")
                    + f"\n可引用教材：\n{_format_evidence_block(all_evidence)}"
                )
                draft = self.llm.chat(system=PROMPT_PRIMARY_INTERPRETER, user=user_prompt, max_tokens=FINAL_ANSWER_MAX_TOKENS)
                llm_calls += 1
            final_text, cit_res, extra = self._repair_citations_if_needed(draft, all_evidence, enable_citation_repair)
            llm_calls += extra
            steps.append(
                AgentStepTrace(
                    stage="Stage 2",
                    role="單代理｜直接解讀（對照組）",
                    elapsed_sec=round(time.perf_counter() - t_a, 3),
                    llm_calls=0 if self.llm.is_offline else (1 + extra),
                    summary="單階段解讀完成",
                    content=final_text,
                )
            )

        elif mode == "3agent":
            t_a2 = time.perf_counter()
            if self.llm.is_offline:
                a2_draft = _offline_synthesize(
                    chart=active_chart,
                    rule_notes=rule_notes,
                    confusable_alerts=confusable_alerts,
                    evidence=ev_primary,
                    role_style="primary",
                )
            else:
                a2_prompt = (
                    f"問題：{q}\n已確認排盤：{chart_block}\n"
                    + (f"【程式確定性計算】\n{rules_block}\n" if rules_block else "")
                    + f"\n可引用教材：\n{_format_evidence_block(ev_primary)}"
                )
                a2_draft = self.llm.chat(system=PROMPT_PRIMARY_INTERPRETER, user=a2_prompt, max_tokens=DRAFT_MAX_TOKENS)
                llm_calls += 1
            steps.append(
                AgentStepTrace(
                    stage="Stage 2",
                    role="Agent 2｜主解讀",
                    elapsed_sec=round(time.perf_counter() - t_a2, 3),
                    llm_calls=0 if self.llm.is_offline else 1,
                    summary="產生含來源編號之傳統教材主解讀",
                    content=a2_draft,
                )
            )

            ev_supp = self.retriever.search_decomposed(f"{q} 限制 條件 異說 例外 進神 退神 伏神 戊 戌 己 已 巳", k=3)
            seen = {e.chunk_id for e in all_evidence}
            for item in ev_supp:
                if item.chunk_id not in seen:
                    seen.add(item.chunk_id)
                    all_evidence.append(item)

            t_a3 = time.perf_counter()
            if self.llm.is_offline:
                draft = _offline_synthesize(
                    chart=active_chart,
                    rule_notes=rule_notes,
                    confusable_alerts=confusable_alerts,
                    evidence=all_evidence,
                    role_style="final",
                )
            else:
                a3_prompt = (
                    f"問題：{q}\n已確認排盤：{chart_block}\n"
                    + (f"【程式確定性計算】\n{rules_block}\n" if rules_block else "")
                    + f"\n【Agent 2 主解讀草稿】\n{a2_draft[:DRAFT_HANDOFF_CHARS]}\n"
                    + f"\n【完整可用教材（含獨立補充檢索）】\n{_format_evidence_block(all_evidence, limit=340)}"
                )
                draft = self.llm.chat(
                    system=PROMPT_AUDITOR_AND_SYNTHESIZER_3AGENT,
                    user=a3_prompt,
                    max_tokens=FINAL_ANSWER_MAX_TOKENS,
                )
                llm_calls += 1

            final_text, cit_res, extra = self._repair_citations_if_needed(draft, all_evidence, enable_citation_repair)
            llm_calls += extra
            steps.append(
                AgentStepTrace(
                    stage="Stage 3",
                    role="Agent 3｜獨立審查與綜合",
                    elapsed_sec=round(time.perf_counter() - t_a3, 3),
                    llm_calls=0 if self.llm.is_offline else (1 + extra),
                    summary=f"合併補充檢索共 {len(all_evidence)} 段完成審查與綜合",
                    content=final_text,
                )
            )

        else:
            t_a3 = time.perf_counter()
            if self.llm.is_offline:
                a3_text = _offline_synthesize(
                    chart=active_chart,
                    rule_notes=rule_notes,
                    confusable_alerts=confusable_alerts,
                    evidence=ev_primary,
                    role_style="primary",
                )
            else:
                a3_prompt = (
                    f"問題：{q}\n已確認排盤：{chart_block}\n"
                    + (f"【程式確定性計算】\n{rules_block}\n" if rules_block else "")
                    + f"\n可引用教材：\n{_format_evidence_block(ev_primary)}"
                )
                a3_text = self.llm.chat(system=PROMPT_PRIMARY_INTERPRETER, user=a3_prompt, max_tokens=DRAFT_MAX_TOKENS)
                llm_calls += 1
            steps.append(
                AgentStepTrace(
                    stage="Stage 2 (5Agent)",
                    role="Agent 3｜主要解讀",
                    elapsed_sec=round(time.perf_counter() - t_a3, 3),
                    llm_calls=0 if self.llm.is_offline else 1,
                    summary="產生主解讀草稿",
                    content=a3_text,
                )
            )

            ev_supp = self.retriever.search_decomposed(f"{q} 限制 條件 異說 例外", k=3)
            seen = {e.chunk_id for e in all_evidence}
            for item in ev_supp:
                if item.chunk_id not in seen:
                    seen.add(item.chunk_id)
                    all_evidence.append(item)

            t_a4 = time.perf_counter()
            if self.llm.is_offline:
                a4_text = _offline_synthesize(
                    chart=active_chart,
                    rule_notes=rule_notes,
                    confusable_alerts=confusable_alerts,
                    evidence=all_evidence,
                    role_style="audit",
                )
            else:
                a4_prompt = (
                    f"問題：{q}\nAgent 3 主解讀：\n{a3_text[:DRAFT_HANDOFF_CHARS]}\n"
                    + (f"【程式確定性計算】\n{rules_block}\n" if rules_block else "")
                    + f"\n補充教材：\n{_format_evidence_block(ev_supp or ev_primary, limit=320)}"
                )
                a4_text = self.llm.chat(system=PROMPT_AUDITOR_5AGENT, user=a4_prompt, max_tokens=AUDIT_MAX_TOKENS)
                llm_calls += 1
            steps.append(
                AgentStepTrace(
                    stage="Stage 3 (5Agent)",
                    role="Agent 4｜獨立審查",
                    elapsed_sec=round(time.perf_counter() - t_a4, 3),
                    llm_calls=0 if self.llm.is_offline else 1,
                    summary="獨立檢查缺漏與限制",
                    content=a4_text,
                )
            )

            t_a5 = time.perf_counter()
            if self.llm.is_offline:
                draft = _offline_synthesize(
                    chart=active_chart,
                    rule_notes=rule_notes,
                    confusable_alerts=confusable_alerts,
                    evidence=all_evidence,
                    role_style="final",
                )
            else:
                a5_prompt = (
                    f"問題：{q}\n已確認排盤：{chart_block}\n{rules_block}\n"
                    f"Agent 3：{a3_text[:DRAFT_HANDOFF_CHARS]}\nAgent 4：{a4_text[:DRAFT_HANDOFF_CHARS]}\n"
                    f"核心原文：\n{_format_evidence_block(all_evidence[:6], limit=260)}"
                )
                draft = self.llm.chat(system=PROMPT_SYNTHESIZER_5AGENT, user=a5_prompt, max_tokens=FINAL_ANSWER_MAX_TOKENS)
                llm_calls += 1
            final_text, cit_res, extra = self._repair_citations_if_needed(draft, all_evidence, enable_citation_repair)
            llm_calls += extra
            steps.append(
                AgentStepTrace(
                    stage="Stage 4 (5Agent)",
                    role="Agent 5｜綜合整理",
                    elapsed_sec=round(time.perf_counter() - t_a5, 3),
                    llm_calls=0 if self.llm.is_offline else (1 + extra),
                    summary="整合雙方論點並輸出最終結論",
                    content=final_text,
                )
            )

        out_safety = check_output_safety(
            final_text,
            safety,
            cit_res,
            semantic_review_status="offline_deterministic_grounded" if self.llm.is_offline else "llm_auditor_and_rule_gate",
        )
        published_text = final_text if out_safety.approved else (out_safety.replacement or final_text)

        return PipelineResult(
            mode=mode,
            provider="offline" if self.llm.is_offline else self.llm.provider,
            model="offline-deterministic" if self.llm.is_offline else self.llm.text_model,
            question=q,
            safety_decision=safety,
            chart=active_chart,
            rule_notes=rule_notes,
            confusable_alerts=confusable_alerts,
            evidence=all_evidence,
            steps=steps,
            final_answer=published_text,
            citation_validation=cit_res,
            output_safety=out_safety,
            llm_calls=llm_calls,
            token_usage=self.llm.total_usage,
            elapsed_sec=round(time.perf_counter() - t0, 3),
        )
