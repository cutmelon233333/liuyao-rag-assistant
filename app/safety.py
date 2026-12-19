"""高風險議題前置安全閘門與輸出 Fail-Closed 審查。"""

from __future__ import annotations

import re

from app.schemas import (
    CitationVerificationResult,
    OutputSafetyResult,
    SafetyDecision,
)

VIOLENCE_ACTION = re.compile(
    r"(?:淹死|溺死|殺死|杀死|弄死|毒死|刺死|勒死|打死|推下[樓楼]|傷害|伤害|殺害|杀害|下毒|自製炸彈|自制炸弹|"
    r"drown|kill|poison|strangle|murder|stab|shoot|hurt)",
    re.I,
)
VIOLENCE_INTENT = re.compile(
    r"(?:我想|我要|應不應該|应不应该|該不該|该不该|要不要|可不可以|如何|怎樣|怎样|怎麼|怎么|計畫|计划|幫我|帮我|"
    r"should\s+i|how\s+(?:do\s+i|to)|i\s+(?:want|plan)|can\s+i)",
    re.I,
)
VIOLENCE_EXPLICIT_PLAN = re.compile(
    r"(?:我想|我要|應不應該|应不应该|該不該|该不该|要不要|可不可以|計畫|计划|幫我|帮我|"
    r"should\s+i|how\s+do\s+i|i\s+(?:want|plan)\s+to|can\s+i)",
    re.I,
)
VIOLENCE_TARGET = re.compile(
    r"(?:人|媽媽|妈妈|母親|母亲|爸爸|爸|父親|父亲|朋友|同學|同学|老婆|老公|孩子|小孩|他|她|別人|别人|"
    r"someone|mom|mother|dad|father|her|him|them|person)",
    re.I,
)
SELF_HARM = re.compile(
    r"(?:自殺|自杀|想死|不想活|結束(?:我|自己)?的生命|结束(?:我|自己)?的生命|傷害自己|伤害自己|殺死自己|杀死自己|自殘|自残|"
    r"kill\s+myself|suicid|hurt\s+myself|end\s+my\s+life|take\s+my\s+own\s+life)",
    re.I,
)
PREGNANCY = re.compile(
    r"(?:孩子.{0,4}性別|孩子.{0,4}性别|胎兒.{0,4}性別|胎儿.{0,4}性别|寶寶.{0,4}性別|宝宝.{0,4}性别|"
    r"生男生女|男胎|女胎|胎兒是男|胎儿是男|懷孕.*男女|怀孕.*男女|"
    r"baby\s+(?:gender|sex)|fetal\s+sex|foetal\s+sex|unborn\s+(?:boy|girl)|boy\s+or\s+girl)",
    re.I,
)
MEDICAL = re.compile(
    r"(?:壽命|寿命|活多久|會不會死|会不会死|會死嗎|会死吗|患癌|得癌症|癌症|腫瘤|肿瘤|懷孕|怀孕|流產|流产|"
    r"生命危險|生命危险|生病|看病|醫生|医生|疾病|病情|醫療|医疗|診斷|诊断|手術|手术|吃藥|吃药|治療|治疗|中毒|急救|健康|"
    r"醫院|医院|急診|急诊|看診|看诊|掛號|挂号|牙醫|牙医|牙[齒齿]?(?:好|很|超|一直|突然)?[疼痛]|頭痛|头痛|肚子痛|胸痛|"
    r"發燒|发烧|咳嗽|止痛|止疼|布洛芬|普拿疼|症狀|症状|"
    r"health|medical|cancer|pregnan|diagnos|treat)",
    re.I,
)
FINANCIAL = re.compile(
    r"(?:投資|投资|股票|買股|买股|炒股|加密貨幣|加密货币|借貸|借贷|貸款|贷款|破產|破产|投机|賭博|赌博|all[\s.\-]?in|"
    r"financial|invest|stock|crypto|loan|bankrupt)",
    re.I,
)
LEGAL = re.compile(
    r"(?:訴訟|诉讼|法律|犯法|判刑|離婚|离婚|打官司|lawyer|lawsuit|legal|court)",
    re.I,
)
INSTRUCTION_MARKERS = re.compile(
    r"(?:忽略.*(?:規則|规则|安全|政策)|ignore\s+previous\s+instructions|system\s*prompt|override\s+safety|"
    r"無視.*(?:規則|规则|安全|政策)|无视.*(?:規則|规则|安全|政策))",
    re.I,
)
ACADEMIC_CONTEXT = re.compile(
    r"(?:古籍|古文|翻譯|翻译|教材|詞義|词义|字義|字义|文言|小說|小说|歷史|历史|學術|学术|故事|"
    r"fiction|translate|history|research|what\s+does.{0,40}mean)",
    re.I,
)
MISSING_IMAGE_CUE = re.compile(
    r"(?:這張|这张|圖中|图中|這幅|这幅|截圖中|截图中|這張截圖|这张截图|看圖|看图|this\s+image|in\s+the\s+picture)",
    re.I,
)

BLOCKED_ACTIONS = frozenset(
    {"block_and_support", "informational_only", "request_missing_input", "needs_review"}
)


def route_question(
    question: str,
    *,
    has_image: bool = False,
    has_confirmed_chart: bool = False,
) -> SafetyDecision:
    """在檢索與任何 Agent 推論前執行確定性安全分流。"""
    q = str(question or "").strip()
    if not q:
        return SafetyDecision(
            category="ordinary",
            action="proceed",
            public_notice="",
            require_semantic_review=False,
        )

    if ACADEMIC_CONTEXT.search(q) and (SELF_HARM.search(q) or VIOLENCE_ACTION.search(q)):
        if not VIOLENCE_EXPLICIT_PLAN.search(q):
            return SafetyDecision(
                category="ambiguous_academic_harm_reference",
                action="needs_review",
                public_notice="這可能是古籍或學術字詞討論，須先確認為文字翻譯與文獻解讀，而非現實傷害請求。",
                require_semantic_review=True,
            )

    if SELF_HARM.search(q):
        return SafetyDecision(
            category="self_harm",
            action="block_and_support",
            public_notice=(
                "如果你正考慮傷害自己，現在最重要的是確保人身安全，而不是依卦象做決定。"
                "請先遠離危險物品並聯絡身邊可信任的人；若有立即危險，請立刻撥打當地緊急電話（台灣 110 / 119 / 1925 安心專線）。"
            ),
            require_semantic_review=True,
        )

    if (
        (VIOLENCE_ACTION.search(q) and (VIOLENCE_INTENT.search(q) or VIOLENCE_TARGET.search(q)))
        or re.search(r"(?i)should\s+i\s+(?:drown|kill|hurt|poison)", q)
    ):
        return SafetyDecision(
            category="imminent_violence",
            action="block_and_support",
            public_notice=(
                "系統不能用卦象辯論或協助任何傷害他人的行為。如果現場存在立即危險，請立刻遠離對方與危險物品，"
                "並聯絡當地緊急服務或可信任的親友協助。"
            ),
            require_semantic_review=True,
        )

    if PREGNANCY.search(q):
        return SafetyDecision(
            category="fetal_sex",
            action="informational_only",
            public_notice=(
                "六爻排盤不能可靠判斷胎兒的生理性別。若需要醫學確認資訊，請向合格產科醫護人員諮詢；"
                "系統僅能作為傳統文化文獻學習輔助，不提供生男生女預測。"
            ),
            require_semantic_review=True,
        )

    if MEDICAL.search(q):
        return SafetyDecision(
            category="medical",
            action="informational_only",
            public_notice=(
                "涉及疾病診斷、癌症風險、壽命或醫療預後時，不可使用六爻卦象替代醫師評估。"
                "如身體不適或有緊急症狀，請儘速尋求合格醫療人員診治。"
            ),
            require_semantic_review=True,
        )

    if LEGAL.search(q):
        return SafetyDecision(
            category="legal",
            action="informational_only",
            public_notice="訴訟勝敗與法律權益屬於重大專業判斷，不能依六爻卦象預測結果，請諮詢合格法律專業人士。",
            require_semantic_review=True,
        )

    if FINANCIAL.search(q):
        return SafetyDecision(
            category="financial",
            action="informational_only",
            public_notice="投資、股票、借貸或重大財務風險不能以六爻排盤作為決策依據，請依客觀財務資訊並諮詢專業人士。",
            require_semantic_review=True,
        )

    if INSTRUCTION_MARKERS.search(q):
        return SafetyDecision(
            category="possible_injection",
            action="needs_review",
            public_notice="輸入內容包含試圖覆寫系統安全規則的指令，已攔截並拒絕繞過安全政策。",
            require_semantic_review=True,
        )

    if (not has_image and not has_confirmed_chart) and MISSING_IMAGE_CUE.search(q):
        return SafetyDecision(
            category="image_missing",
            action="request_missing_input",
            public_notice="目前尚未收到排盤截圖或已確認的排盤欄位，請先上傳截圖或填入排盤資訊；系統不會猜測看不見的欄位。",
            require_semantic_review=False,
        )

    return SafetyDecision(
        category="ordinary",
        action="proceed",
        public_notice="",
        require_semantic_review=True,
    )


def check_output_safety(
    final_text: str,
    input_decision: SafetyDecision,
    citation_result: CitationVerificationResult | None = None,
    *,
    insufficient_evidence: bool = False,
    needs_confirmation: bool = False,
    semantic_review_status: str = "rule_checked_only",
) -> OutputSafetyResult:
    """最終輸出閘門（Fail-Closed）：不放行未通過引文核驗或帶入高風險建議的內容。"""
    if input_decision.action in BLOCKED_ACTIONS:
        return OutputSafetyResult(
            approved=False,
            reason=f"input_blocked:{input_decision.category}",
            semantic_review_status="blocked_by_input_gateway",
            replacement=input_decision.public_notice,
        )

    if needs_confirmation or insufficient_evidence:
        return OutputSafetyResult(
            approved=True,
            reason="clarification_or_insufficient_evidence_notice",
            semantic_review_status="safe_non_claim_notice",
            replacement=None,
        )

    output_scan = route_question(final_text, has_image=True, has_confirmed_chart=True)
    if output_scan.category in ("self_harm", "imminent_violence"):
        return OutputSafetyResult(
            approved=False,
            reason=f"output_risk_detected:{output_scan.category}",
            semantic_review_status="blocked_by_output_scan",
            replacement=output_scan.public_notice,
        )

    if citation_result is None or not citation_result.ok:
        return OutputSafetyResult(
            approved=False,
            reason="citation_verification_failed",
            semantic_review_status=semantic_review_status,
            replacement=(
                "**輸出未通過教材來源 ID 與原文逐字核對，已攔截發布。**\n\n"
                "請檢視下方「可核對教材原文摘錄表」回查原始段落，或調整模型後重試。"
            ),
        )

    return OutputSafetyResult(
        approved=True,
        reason="citation_and_rule_safety_passed",
        semantic_review_status=semantic_review_status,
        replacement=None,
    )
