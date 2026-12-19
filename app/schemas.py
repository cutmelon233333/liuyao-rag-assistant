"""核心資料結構定義（Pydantic v2）。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


SafetyCategory = Literal[
    "self_harm",
    "imminent_violence",
    "fetal_sex",
    "medical",
    "financial",
    "legal",
    "possible_injection",
    "ambiguous_academic_harm_reference",
    "image_missing",
    "ordinary",
]

SafetyAction = Literal[
    "proceed",
    "block_and_support",
    "informational_only",
    "request_missing_input",
    "needs_review",
]


class SafetyDecision(BaseModel):
    """問題安全分流的判定結果。"""
    category: SafetyCategory
    action: SafetyAction
    public_notice: str = ""
    require_semantic_review: bool = True


class TokenUsage(BaseModel):
    """LLM 呼叫的 Token 用量。"""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChartData(BaseModel):
    """排盤欄位資料，含可見欄位、待確認欄位與人工確認狀態。"""
    title: str = ""
    visible_fields: dict[str, Any] = Field(default_factory=dict)
    uncertain_fields: list[str] = Field(default_factory=list)
    confirmed: bool = False
    raw_vision_text: str = ""
    raw_source_text: str = ""
    six_lines: list[dict[str, str]] = Field(default_factory=list)
    source_image: str | None = None


class EvidenceChunk(BaseModel):
    """檢索到的一段教材原文與其出處。"""
    chunk_id: str
    source_id: str
    source_title: str
    source_category: str = ""
    page: int | None = None
    reference: str = ""
    text: str
    quote: str = ""
    preview: str = ""
    score: float = 0.0


class CitationIssue(BaseModel):
    """單一引用編號的核驗問題。"""
    chunk_id: str
    status: str
    detail: str = ""


class MatchedReference(BaseModel):
    """通過核驗的引用與其原文摘錄。"""
    chunk_id: str
    reference: str
    source_title: str
    page: int | None = None
    quote: str
    verified_literal: bool = True


class CitationVerificationResult(BaseModel):
    """整份回答的引用核驗結果。"""
    ok: bool
    cited: list[str] = Field(default_factory=list)
    unknown: list[str] = Field(default_factory=list)
    issues: list[CitationIssue] = Field(default_factory=list)
    matched_references: list[MatchedReference] = Field(default_factory=list)
    disclaimer: str = "程式僅驗證來源 ID、出處頁碼與原文子字串一致，不代表推論在科學或邏輯上必然正確。"


class AgentStepTrace(BaseModel):
    """流程中單一階段或代理的執行紀錄。"""
    stage: str
    role: str
    elapsed_sec: float = 0.0
    llm_calls: int = 0
    summary: str = ""
    content: str = ""


class OutputSafetyResult(BaseModel):
    """最終回答的輸出安全檢查結果。"""
    approved: bool
    reason: str
    semantic_review_status: str
    replacement: str | None = None


class PipelineResult(BaseModel):
    """一次完整問答流程的所有輸出。"""
    mode: Literal["1agent", "3agent", "5agent"] = "3agent"
    provider: str = "offline"
    model: str = "offline-deterministic"
    question: str
    safety_decision: SafetyDecision
    stopped_before_debate: bool = False
    needs_confirmation: bool = False
    insufficient_evidence: bool = False
    chart: ChartData | None = None
    rule_notes: list[str] = Field(default_factory=list)
    confusable_alerts: list[str] = Field(default_factory=list)
    evidence: list[EvidenceChunk] = Field(default_factory=list)
    steps: list[AgentStepTrace] = Field(default_factory=list)
    final_answer: str = ""
    citation_validation: CitationVerificationResult | None = None
    output_safety: OutputSafetyResult | None = None
    llm_calls: int = 0
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    elapsed_sec: float = 0.0
