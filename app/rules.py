"""確定性六爻規則計算、形近字提醒與「六爻排盤寶」文字排盤解析器。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from app.schemas import ChartData
from env.paths import get_corpus_dir

TIANGAN = ("甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸")
DIZHI = ("子", "丑", "寅", "卯", "辰", "巳", "午", "未", "申", "酉", "戌", "亥")

SHENG_MAP = {"木": "火", "火": "土", "土": "金", "金": "水", "水": "木"}
KE_MAP = {"木": "土", "土": "水", "水": "火", "火": "金", "金": "木"}
LIUCHONG_MAP = {
    "子": "午", "午": "子", "丑": "未", "未": "丑",
    "寅": "申", "申": "寅", "卯": "酉", "酉": "卯",
    "辰": "戌", "戌": "辰", "巳": "亥", "亥": "巳",
}

# 動爻化進神／退神標準地支對照（化進神／化退神同五行）
JINSHEN_PAIRS = {
    ("亥", "子"), ("寅", "卯"), ("巳", "午"), ("申", "酉"),
    ("丑", "辰"), ("辰", "未"), ("未", "戌"), ("戌", "丑"),
}
TUISHEN_PAIRS = {(b, a) for a, b in JINSHEN_PAIRS}

BAGONG_SHIYING = {
    "本宮(八純)": "世在六爻、應在三爻",
    "一世": "世在初爻、應在四爻",
    "二世": "世在二爻、應在五爻",
    "三世": "世在三爻、應在六爻",
    "四世": "世在四爻、應在初爻",
    "五世": "世在五爻、應在二爻",
    "遊魂": "世在四爻、應在初爻",
    "歸魂": "世在三爻、應在六爻",
}

DEFAULT_CONFUSABLE_SETS = [
    {
        "terms": ["戊", "戌"],
        "note": "「戊」為天干（中央陽土），「戌」為地支（九月陽土），兩字讀音與用法皆不同，不得混淆或自動替換。",
    },
    {
        "terms": ["己", "已", "巳"],
        "note": "「己」為天干、「已」為一般常用字（如已經）、「巳」為地支，三字意義完全不同，不得互換。",
    },
    {
        "terms": ["未", "末"],
        "note": "「未」為地支，「末」為一般字義，辨識與解讀時須依原文區分。",
    },
    {
        "terms": ["申", "甲"],
        "note": "「申」為地支，「甲」為天干，若排盤圖片字跡模糊須回對原圖確認。",
    },
]

_LINE_POS_NAMES = ("上爻", "五爻", "四爻", "三爻", "二爻", "初爻")


def calc_xunkong(day_ganzhi: str) -> dict[str, Any]:
    """依六十甲子推算日干支所屬旬及旬空二支。"""
    gz = re.sub(r"日$", "", str(day_ganzhi or "").strip())
    if len(gz) != 2 or gz[0] not in TIANGAN or gz[1] not in DIZHI:
        return {"valid": False, "input": day_ganzhi, "error": "非有效天干地支組合"}
    gi, zi = TIANGAN.index(gz[0]), DIZHI.index(gz[1])
    if (gi % 2) != (zi % 2):
        return {"valid": False, "input": day_ganzhi, "error": "干支陰陽不配（六十甲子不存在此組合）"}
    xun_start_zi = (zi - gi) % 12
    xun_name = "甲" + DIZHI[xun_start_zi] + "旬"
    kong = [DIZHI[(xun_start_zi - 2) % 12], DIZHI[(xun_start_zi - 1) % 12]]
    return {"valid": True, "day_ganzhi": gz, "xun": xun_name, "xunkong": "".join(kong)}


def calc_liuqin(gong_wuxing: str, yao_wuxing: str) -> str | None:
    """依卦宮五行與爻地支五行計算六親。"""
    gw = str(gong_wuxing or "").strip()
    yw = str(yao_wuxing or "").strip()
    if gw not in SHENG_MAP or yw not in SHENG_MAP:
        return None
    if gw == yw:
        return "兄弟"
    if SHENG_MAP[yw] == gw:
        return "父母"
    if SHENG_MAP[gw] == yw:
        return "子孫"
    if KE_MAP[yw] == gw:
        return "官鬼"
    if KE_MAP[gw] == yw:
        return "妻財"
    return None


def calc_shiying(text: str) -> list[str]:
    """從文字或排盤欄位偵測八宮世次並對應世爻、應爻位置。"""
    s = str(text or "")
    mapping = [
        (("本宮", "本宫", "八純", "八纯"), "本宮(八純)"),
        (("一世",), "一世"),
        (("二世",), "二世"),
        (("三世",), "三世"),
        (("四世",), "四世"),
        (("五世",), "五世"),
        (("遊魂", "游魂"), "遊魂"),
        (("歸魂", "归魂"), "歸魂"),
    ]
    notes: list[str] = []
    for aliases, canonical in mapping:
        if any(a in s for a in aliases):
            notes.append(f"[程式計算世應] {canonical} → {BAGONG_SHIYING[canonical]}")
    return notes


def calc_liuchong(branch: str) -> str | None:
    """回傳與指定地支六沖的地支；無法辨識時回傳 None。"""
    return LIUCHONG_MAP.get(str(branch or "").strip())


def calc_jinshen_tuishen(orig_branch: str, changed_branch: str) -> str | None:
    """判斷動爻化出變爻是否為進神或退神。"""
    a = str(orig_branch or "").strip()
    b = str(changed_branch or "").strip()
    if (a, b) in JINSHEN_PAIRS:
        return "進神"
    if (a, b) in TUISHEN_PAIRS:
        return "退神"
    return None


def _load_confusable_sets(policy_path: Path | None = None) -> list[dict[str, Any]]:
    """讀取形近字政策檔中的字組設定；檔案缺漏或格式錯誤時使用內建預設。"""
    path = policy_path or (get_corpus_dir() / "confusable_chars_policy.json")
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            sets = data.get("distinct_character_sets")
            if isinstance(sets, list) and sets:
                return sets
        except Exception:
            pass
    return DEFAULT_CONFUSABLE_SETS


def detect_confusable_chars(text: str, policy_path: Path | None = None) -> list[str]:
    """當輸入提及形近易混字（如 戊/戌、己/已/巳）時，回傳明確提醒，不替換原文。"""
    s = str(text or "")
    alerts: list[str] = []
    for group in _load_confusable_sets(policy_path):
        terms = [t for t in group.get("terms", []) if isinstance(t, str)]
        hits = [t for t in terms if t in s]
        if len(hits) >= 2:
            alerts.append(f"[形近字核對提醒｜{'／'.join(terms)}] {group.get('note', '')}")
    return alerts


def parse_paipanbao_text(raw_text: str) -> ChartData:
    """解析「六爻排盤寶」複製出的純文字排盤（保留原文不猜測缺漏欄位）。"""
    text = str(raw_text or "").strip()
    visible: dict[str, Any] = {}
    uncertain: list[str] = []
    six_lines: list[dict[str, str]] = []

    if m_time := re.search(r"(?:阳历|陽曆)[:：]\s*([^\n]+)", text):
        visible["陽曆時間"] = m_time.group(1).strip()
    if m_lunar := re.search(r"(?:农历|農曆)[:：]?\s*([^\n]+)", text):
        visible["農曆時間"] = m_lunar.group(1).strip()
    if m_way := re.search(r"方式[:：]\s*([^\n]+)", text):
        visible["起卦方式"] = m_way.group(1).strip()

    # 月日：(丙午年) 庚子 月 戊午 日 (空 子丑)
    m_ymd = re.search(
        r"月日[:：]\s*(?:\(([^)]+)\)\s*)?([甲乙丙丁戊己庚辛壬癸][子丑寅卯辰巳午未申酉戌亥])\s*月\s*"
        r"([甲乙丙丁戊己庚辛壬癸][子丑寅卯辰巳午未申酉戌亥])\s*日(?:\s*[(（]空\s*([^)）]+)[)）])?",
        text,
    )
    if m_ymd:
        if m_ymd.group(1):
            visible["年干支"] = m_ymd.group(1).strip()
        visible["月建"] = f"{m_ymd.group(2)}月"
        visible["日干支"] = m_ymd.group(3)
        if m_ymd.group(4):
            visible["旬空標示"] = m_ymd.group(4).strip()
    else:
        uncertain.extend(["月建", "日干支"])

    # 本卦與變卦標題（例：震：泽雷随              兑为泽：兑）
    m_hex = re.search(
        r"^\s*([乾坤震巽坎離艮兌离兑][:：][^\s]+)(?:\s+([^\n]+?))?\s*$",
        text,
        re.M,
    )
    if m_hex:
        main_hex = m_hex.group(1).strip()
        chg_hex = (m_hex.group(2) or "").strip()
        visible["卦名"] = f"{main_hex} 之 {chg_hex}" if chg_hex else main_hex
    else:
        uncertain.append("卦名")

    # 卦性標籤（歸魂卦 / 遊魂卦 / 六沖卦 / 六合卦）
    traits = re.findall(r"(归魂卦|歸魂卦|游魂卦|遊魂卦|六冲卦|六沖卦|六合卦|八纯卦|八純卦)", text)
    if traits:
        visible["卦宮特徵"] = "、".join(dict.fromkeys(traits))

    # 逐行抽取六爻與伏神
    line_re = re.compile(
        r"^\s*([雀龙龍玄虎蛇勾])\s+([财財官父孙孫兄])\s+([子丑寅卯辰巳午未申酉戌亥][金木水火土])\s+"
        r"([甲乙丙丁戊己庚辛壬癸])\s+[▅\s]+\s*(?:(世|应|應|X|O))?"
        r"(?:\s+[▅\s]+\s*([财財官父孙孫兄])\s+([子丑寅卯辰巳午未申酉戌亥][金木水火土])\s+([甲乙丙丁戊己庚辛壬癸]))?"
    )
    moving_notes: list[str] = []
    fu_notes: list[str] = []
    shi_note = ""
    ying_note = ""
    raw_lines = text.splitlines()
    yao_idx = 0
    for idx, ln in enumerate(raw_lines):
        if m_fu := re.match(r"^\s*伏[:：]\s*(.+)$", ln):
            fu_notes.append(m_fu.group(1).strip())
            continue
        m_l = line_re.match(ln)
        if m_l:
            pos = _LINE_POS_NAMES[yao_idx] if yao_idx < 6 else f"第{yao_idx + 1}爻"
            yao_idx += 1
            shen, qin, dzwx, gan, marker, c_qin, c_dzwx, c_gan = m_l.groups()
            entry = {
                "爻位": pos,
                "六神": shen,
                "本爻": f"{qin} {dzwx} {gan}",
                "標記": marker or "",
                "變爻": f"{c_qin} {c_dzwx} {c_gan}" if c_dzwx else "",
            }
            six_lines.append(entry)
            if marker == "世":
                shi_note = f"{pos}({shen} {qin} {dzwx} {gan})"
            elif marker in ("应", "應"):
                ying_note = f"{pos}({shen} {qin} {dzwx} {gan})"
            elif marker in ("X", "O"):
                jt = calc_jinshen_tuishen(dzwx[0], c_dzwx[0]) if c_dzwx else None
                jt_tag = f"（{jt}）" if jt else ""
                moving_notes.append(f"{pos} {shen} {qin} {dzwx} {gan} 動化 {c_qin or ''} {c_dzwx or ''} {c_gan or ''}{jt_tag}".strip())

    if shi_note or ying_note:
        visible["世應"] = f"世在{shi_note or '待確認'}、應在{ying_note or '待確認'}"
    if moving_notes:
        visible["動爻"] = "；".join(moving_notes)
    if fu_notes:
        visible["伏神"] = "；".join(fu_notes)

    # 萃取卦辭與動爻爻辭（如「六二：系小子，失丈夫。(变：...)」）
    verse_lines = [
        ln.strip()
        for ln in raw_lines
        if re.match(r"^(?:[初二三四五上六九]{2}|六随|六隨|兑|兌)[:：]", ln.strip())
    ]
    if verse_lines:
        visible["卦爻辭摘錄"] = " | ".join(verse_lines[:8])

    title = visible.get("卦名") or "六爻排盤寶解析結果"
    return ChartData(
        title=str(title),
        visible_fields=visible,
        uncertain_fields=list(dict.fromkeys(uncertain)),
        confirmed=False,  # 解析完仍保留給使用者檢視確認
        raw_source_text=text,
        six_lines=six_lines,
    )


def build_deterministic_context(question: str, chart: ChartData | None = None) -> tuple[list[str], list[str]]:
    """彙整所有可確定計算的規則註記與形近字提醒。"""
    chart_dict = chart.visible_fields if chart else {}
    combined = str(question or "") + " " + json.dumps(chart_dict, ensure_ascii=False)

    notes: list[str] = []
    # 優先讀取排盤結構化「月建」「日干支」，再輔以自然語言正規擷取
    month_branch = None
    raw_mon = str(chart_dict.get("月建") or "")
    if m_mon_s := re.search(r"([子丑寅卯辰巳午未申酉戌亥])", raw_mon):
        month_branch = m_mon_s.group(1)
    elif m_mon := re.search(r"[甲乙丙丁戊己庚辛壬癸]([子丑寅卯辰巳午未申酉戌亥])\s*月", combined):
        month_branch = m_mon.group(1)

    day_branch = None
    raw_day = str(chart_dict.get("日干支") or "")
    if m_day_s := re.search(r"([甲乙丙丁戊己庚辛壬癸])([子丑寅卯辰巳午未申酉戌亥])", raw_day):
        day_gz = m_day_s.group(1) + m_day_s.group(2)
        day_branch = m_day_s.group(2)
        res = calc_xunkong(day_gz)
        if res["valid"]:
            chong = calc_liuchong(day_branch)
            chong_note = f"；日支「{day_branch}」六沖「{chong}」" if chong else ""
            notes.append(f"[程式計算旬空] {res['day_ganzhi']} → 屬{res['xun']}，旬空為「{res['xunkong']}」{chong_note}")
    elif m_day := re.search(r"([甲乙丙丁戊己庚辛壬癸])([子丑寅卯辰巳午未申酉戌亥])\s*日", combined):
        day_gz = m_day.group(1) + m_day.group(2)
        day_branch = m_day.group(2)
        res = calc_xunkong(day_gz)
        if res["valid"]:
            chong = calc_liuchong(day_branch)
            chong_note = f"；日支「{day_branch}」六沖「{chong}」" if chong else ""
            notes.append(f"[程式計算旬空] {res['day_ganzhi']} → 屬{res['xun']}，旬空為「{res['xunkong']}」{chong_note}")

    for gz in re.findall(r"[甲乙丙丁戊己庚辛壬癸][子丑寅卯辰巳午未申酉戌亥]", combined):
        res = calc_xunkong(gz)
        if res["valid"]:
            chong = calc_liuchong(gz[1])
            chong_note = f"；支「{gz[1]}」六沖「{chong}」" if chong else ""
            notes.append(f"[程式計算旬空] {res['day_ganzhi']} → 屬{res['xun']}，旬空為「{res['xunkong']}」{chong_note}")

    if month_branch and day_branch and calc_liuchong(month_branch) == day_branch:
        notes.append(f"[程式計算月日關係] 月建「{month_branch}」與日辰「{day_branch}」構成「{month_branch}{day_branch}六沖」")

    gong_wx = chart_dict.get("卦宮五行")
    yao_wx = chart_dict.get("爻五行")
    if gong_wx and yao_wx:
        lq = calc_liuqin(str(gong_wx), str(yao_wx))
        if lq:
            notes.append(f"[程式計算六親] 卦宮({gong_wx}) 對 爻({yao_wx}) → 「{lq}」")

    # 偵測動爻進退神（兼容「寅木動化卯木」及含納甲天干「寅木 庚 動化 兄 卯木」）
    for m_jt in re.finditer(
        r"([子丑寅卯辰巳午未申酉戌亥])[金木水火土]?\s*(?:[甲乙丙丁戊己庚辛壬癸]\s*)?(?:動?化|->|→)\s*(?:[财財官父孙孫兄]\s*)?([子丑寅卯辰巳午未申酉戌亥])",
        combined,
    ):
        jt = calc_jinshen_tuishen(m_jt.group(1), m_jt.group(2))
        if jt:
            notes.append(f"[程式計算進退神] {m_jt.group(1)}化{m_jt.group(2)} → 屬「{jt}」")

    notes.extend(calc_shiying(combined))
    unique_notes = list(dict.fromkeys(notes))
    confusable = detect_confusable_chars(combined)
    return unique_notes, confusable
