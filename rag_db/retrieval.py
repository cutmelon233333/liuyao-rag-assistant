"""語料庫載入、完整性驗證與領域加權混合檢索器（保留 V3 15/15 實證準確度）。"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from app.schemas import EvidenceChunk
from env.paths import get_bge_cache_dir, get_corpus_dir, get_raw_sources_dir

# 移植自 V3 search_knowledge.py 的繁簡對照字表，僅用於檢索查詢側匹配，絕不修改原文
CURATED_T2S = {
    "應": "应", "親": "亲", "財": "财", "術": "术", "辭": "辞", "詞": "词", "義": "义", "書": "书",
    "爾": "尔", "變": "变", "論": "论", "註": "注", "釋": "释", "陰": "阴", "陽": "阳",
    "動": "动", "靜": "静", "學": "学", "氣": "气", "龍": "龙", "屬": "属", "剋": "克", "課": "课",
    "斷": "断", "測": "测", "預": "预", "關": "关", "係": "系", "問": "问", "題": "题", "時": "时",
    "對": "对", "擇": "择", "顯": "显", "實": "实", "與": "与", "為": "为", "這": "这", "種": "种",
    "個": "个", "來": "来", "麼": "么", "說": "说", "號": "号", "圖": "图", "識": "识", "資": "资",
    "誰": "谁", "華": "华", "經": "经", "澤": "泽", "簡": "简", "體": "体", "幫": "帮",
    "後": "后", "裡": "里", "佔": "占", "請": "请", "怎": "怎", "樣": "样",
    "發": "发", "現": "现", "處": "处", "理": "理", "驗": "验", "證": "证", "確": "确", "認": "认",
    "內": "内", "須": "须", "輕": "轻", "況": "况", "從": "从",
    "盤": "盘", "傳": "传", "統": "统", "類": "类", "規": "规", "則": "则", "師": "师",
    "歲": "岁", "宮": "宫", "門": "门", "飛": "飞", "張": "张", "幾": "几", "嗎": "吗",
}
_TRANS_TABLE = str.maketrans(CURATED_T2S)

try:
    from opencc import OpenCC

    _OPENCC_T2S = OpenCC("t2s")
except Exception:
    _OPENCC_T2S = None

try:
    import jieba

    jieba.setLogLevel(20)
except Exception:
    jieba = None

GLOSSARY_TERMS = (
    "世爻", "应爻", "六亲", "五行", "相生", "相克", "天干", "地支", "旬空",
    "伏神", "飞神", "用神", "原神", "忌神", "动爻", "变爻", "妻财", "官鬼",
    "父母", "子孙", "兄弟", "本卦", "变卦", "暗动", "日破", "月破",
    "进神", "退神", "归魂", "六冲", "戊", "戌", "己", "已", "巳",
)

STOP_CONCEPTS = frozenset({
    "如何", "怎么", "怎样", "什么", "为什么", "是否", "可以", "请问", "依据", "根据",
    "教材", "原文", "白话", "解释", "说明", "区分", "分别", "进行", "搭配", "以及",
    "还有", "哪些", "情况", "时候", "六爻", "占卜", "排盘", "卦象", "这个", "那个",
    "一下", "帮我", "应该", "不能", "什么样", "意思",
})


def normalize_for_search(text: str) -> str:
    """將查詢或索引比對文本正規化為小寫簡體（不更動原始顯示文字）。"""
    s = str(text or "").strip().lower()
    if _OPENCC_T2S is not None:
        s = _OPENCC_T2S.convert(s)
    else:
        s = s.translate(_TRANS_TABLE)
    return re.sub(r"\s+", " ", s)


def tokenize_bigrams(text: str) -> list[str]:
    """保留 V3 實測 15/15 的中文雙字切詞基線。"""
    s = normalize_for_search(text)
    units: list[str] = []
    for run in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", s):
        if re.match(r"[a-z0-9]", run):
            units.append(run)
            continue
        units.extend(run[i : i + 2] for i in range(len(run) - 1))
        if len(run) == 1:
            units.append(run)
    return units


def expand_query_for_search(query: str) -> str:
    """僅擴展檢索意圖關鍵詞，絕不改寫或合併形近字的原本字形。"""
    norm_q = normalize_for_search(query)
    compact = re.sub(r"[\s，,、/与和及？！?：:;；]+", "", norm_q)
    if all(c in compact for c in ("己", "已", "巳")) and any(
        t in compact for t in ("区分", "区别", "不同", "差别", "怎", "辨", "分清")
    ):
        return f"{query} 十天干 十二地支 己 巳 天干 地支"
    if all(c in compact for c in ("戊", "戌")) and any(
        t in compact for t in ("区分", "区别", "不同", "差别", "怎", "辨", "相同", "一样")
    ):
        return f"{query} 十天干 十二地支 戊 戌 天干 地支"
    return query


def excerpt_for_query(text: str, query: str, limit: int = 440) -> tuple[str, str]:
    """回傳 (quote, preview)：quote 保證為原文嚴格逐字子字串（無省略號），preview 供畫面摘要展示。"""
    raw = str(text or "")
    if len(raw) <= limit:
        return raw, raw

    terms = [z for z in re.findall(r"[\u3400-\u9fff]{2,8}", normalize_for_search(query)) if len(z) >= 2]
    norm_text = normalize_for_search(raw)
    locations: list[int] = []
    for term in terms:
        idx = norm_text.find(term)
        if idx >= 0:
            locations.append(idx)

    pos = min(locations) if locations else 0
    start = max(0, pos - 70)
    if start > 0:
        nl = raw.rfind("\n", max(0, start - 35), start + 1)
        if nl >= 0:
            start = nl + 1
    end = min(len(raw), start + limit)
    quote = raw[start:end]
    preview = ("…" if start > 0 else "") + quote + ("…" if end < len(raw) else "")
    return quote, preview


class KnowledgeBase:
    """讀取與管理已匯入的六爻知識庫、來源清冊與術語索引。"""

    def __init__(self, corpus_dir: Path | None = None, raw_sources_dir: Path | None = None) -> None:
        """載入教材語料目錄中的片段、來源清單與術語證據。"""
        self.corpus_dir = corpus_dir or get_corpus_dir()
        self.raw_sources_dir = raw_sources_dir or get_raw_sources_dir()
        self.chunks_path = self.corpus_dir / "knowledge_chunks.jsonl"
        self.manifest_path = self.corpus_dir / "source_manifest.json"
        self.terms_evidence_path = self.corpus_dir / "terms_with_source_evidence.jsonl"
        self.chunks: list[dict[str, Any]] = []
        self.chunk_by_id: dict[str, dict[str, Any]] = {}
        self.manifest: list[dict[str, Any]] = []
        self.terms: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        """載入教材片段、來源清單與術語證據；排除評測用資料以避免答案洩漏。"""
        if self.chunks_path.exists():
            raw_lines = self.chunks_path.read_text(encoding="utf-8").splitlines()
            loaded = [json.loads(line) for line in raw_lines if line.strip()]
            # 評測題組不可載入知識庫，避免檢索時直接取得標準答案
            self.chunks = [c for c in loaded if c.get("source_category") != "evaluation"]
            self.chunk_by_id = {c["chunk_id"]: c for c in self.chunks}
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if self.terms_evidence_path.exists():
            self.terms = [
                json.loads(line)
                for line in self.terms_evidence_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

    @property
    def corpus_signature(self) -> str:
        """以全部片段內容計算語料簽章，用來比對向量快取是否對應目前語料。"""
        joined = "|".join(hashlib.sha256(c["text"].encode("utf-8")).hexdigest() for c in self.chunks)
        return hashlib.sha256(("BAAI/bge-small-zh-v1.5|" + joined).encode("utf-8")).hexdigest()[:16]

    def verify_integrity(self) -> dict[str, Any]:
        """核對片段唯一性、評測資料隔離、BGE 快取一致性與隨包原始檔 SHA-256。"""
        manifest_ids = {s["source_id"] for s in self.manifest}
        unique_ids = {c["chunk_id"] for c in self.chunks}
        eval_leaks = sum(1 for c in self.chunks if c.get("source_category") == "evaluation")
        invalid_source_refs = sum(1 for c in self.chunks if c.get("source_id") not in manifest_ids)

        raw_present = 0
        raw_valid = 0
        mismatches: list[str] = []
        for entry in self.manifest:
            rel = entry.get("source_path")
            if not rel:
                continue
            fpath = self.raw_sources_dir / rel
            if fpath.exists():
                raw_present += 1
                if hashlib.sha256(fpath.read_bytes()).hexdigest() == entry.get("sha256"):
                    raw_valid += 1
                else:
                    mismatches.append(rel)

        sig = self.corpus_signature if self.chunks else ""
        bge_dir = get_bge_cache_dir()
        bge_files = [p.name for p in bge_dir.glob("*.npy")] if bge_dir.exists() else []
        bge_matched = bool(sig and any(sig in fn for fn in bge_files))

        indexed_sources = sum(1 for s in self.manifest if s.get("chunks", 0) > 0)
        unindexed_sources = len(self.manifest) - indexed_sources
        ok = (
            len(self.chunks) > 0
            and len(self.chunks) == len(unique_ids)
            and eval_leaks == 0
            and invalid_source_refs == 0
            and raw_valid == raw_present
        )
        return {
            "ok": ok,
            "chunks": len(self.chunks),
            "unique_chunk_ids": len(unique_ids),
            "evaluation_leaks": eval_leaks,
            "invalid_source_refs": invalid_source_refs,
            "manifest_sources": len(self.manifest),
            "indexed_sources": indexed_sources,
            "unindexed_ocr_pending_sources": unindexed_sources,
            "raw_files_present": raw_present,
            "raw_hashes_valid": raw_valid,
            "hash_mismatches": mismatches,
            "corpus_sig": sig,
            "bge_cache_files": bge_files,
            "bge_cache_matched": bge_matched,
        }


class HybridRetriever:
    """混合檢索器：V3 實證 BM25 基線 ＋ 選配預計算 BGE 向量融合 ＋ 領域低信度偵測。"""

    def __init__(
        self,
        kb: KnowledgeBase,
        *,
        backend: str = "bm25",
        bge_model_name: str = "BAAI/bge-small-zh-v1.5",
    ) -> None:
        """建立 BM25 索引；backend 為 hybrid 時嘗試啟用 BGE 向量檢索。"""
        self.kb = kb
        self.docs = kb.chunks
        self.requested_backend = backend
        self.bge_model_name = bge_model_name

        self.doc_counters = [collections.Counter(tokenize_bigrams(d["text"])) for d in self.docs]
        self.doc_lengths = [sum(c.values()) for c in self.doc_counters]
        self.avg_dl = sum(self.doc_lengths) / max(1, len(self.doc_lengths))
        self.df = collections.Counter()
        for c in self.doc_counters:
            self.df.update(c.keys())
        self.doc_norms = [normalize_for_search(d["text"]) for d in self.docs]

        self.dense_vectors: np.ndarray | None = None
        self.dense_model: Any = None
        self.active_backend = "bm25"
        self.backend_note = "BM25 領域加權檢索（零額外模型依賴）"
        if backend == "hybrid":
            self._try_enable_dense()

    def _try_enable_dense(self) -> None:
        """若存在對應語料簽章的 BGE 向量快取與模型，啟用 BM25＋向量混合檢索。"""
        if not self.docs:
            return
        cache_file = get_bge_cache_dir() / f"vec_a2_{self.kb.corpus_signature}.npy"
        if not cache_file.exists():
            self.backend_note = "找不到對應語料簽章的 BGE 快取，已自動退回 BM25"
            return
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            loaded = np.load(cache_file)
            if len(loaded) != len(self.docs):
                self.backend_note = "BGE 快取列數與語料不一致，已退回 BM25"
                return
            self.dense_vectors = loaded
            self.dense_model = SentenceTransformer(self.bge_model_name, device="cpu")
            self.active_backend = "hybrid"
            self.backend_note = f"BM25 + BGE 預計算快取混合檢索（{cache_file.name}）"
        except Exception as exc:
            self.dense_vectors = None
            self.dense_model = None
            self.active_backend = "bm25"
            self.backend_note = f"未安裝或無法載入 sentence-transformers，已退回 BM25（{str(exc)[:60]}）"

    def _lexical_scores(self, query: str, category_filter: set[str] | None = None) -> np.ndarray:
        """以雙字詞 BM25 加上領域術語加權，計算每個片段的詞彙相關分數。"""
        n = len(self.docs)
        scores = np.zeros(n, dtype=float)
        if n == 0:
            return scores

        retrieval_q = expand_query_for_search(query)
        qt = collections.Counter(tokenize_bigrams(retrieval_q))
        if not qt:
            return scores

        qnorm = normalize_for_search(query)
        cleaned = re.sub(r"\s+", "", qnorm)
        mode_definition = any(
            x in query for x in ("什麼", "什么", "意思", "定義", "定义", "解释", "解釋", "如何理解", "差別", "区别", "怎麼", "怎么", "如何")
        )
        mode_case = any(x in query for x in ("案例", "卦例", "實例", "实例", "排盤", "排盘", "測", "测卦"))

        wanted = [term for term in GLOSSARY_TERMS if term in qnorm]
        if not any(x in qnorm for x in ("区别", "不同", "一样", "同一个", "差别", "比较")):
            wanted = [t for t in wanted if len(t) > 1]
        ganzhi_pairs = re.findall(r"[甲乙丙丁戊己庚辛壬癸][子丑寅卯辰巳午未申酉戌亥]", query)

        for idx, (doc, counts, dl, text_norm) in enumerate(
            zip(self.docs, self.doc_counters, self.doc_lengths, self.doc_norms)
        ):
            if category_filter and doc.get("source_category") not in category_filter:
                continue
            sc = 0.0
            matched = 0
            for tok in qt:
                freq = counts.get(tok, 0)
                if not freq:
                    continue
                matched += 1
                idf = math.log(1.0 + (n - self.df[tok] + 0.5) / (self.df[tok] + 0.5))
                sc += idf * (freq * 2.2) / (freq + 1.2 * (0.25 + 0.75 * dl / max(1.0, self.avg_dl)))
            if sc <= 0:
                continue

            if all(ch in qnorm for ch in ("己", "已", "巳")) and any(
                x in qnorm for x in ("区分", "区别", "不同", "差别", "辨")
            ):
                if "十天干" in text_norm:
                    sc += 55.0
                if "十二地支" in text_norm:
                    sc += 55.0
                if "己" in doc["text"] and "巳" in doc["text"]:
                    sc += 3.0
            elif "戊" in qnorm and "戌" in qnorm and any(
                x in qnorm for x in ("区分", "区别", "不同", "差别", "辨", "相同", "一样")
            ):
                if "十天干" in text_norm:
                    sc += 50.0
                if "十二地支" in text_norm:
                    sc += 50.0
                if "戊" in doc["text"] and "戌" in doc["text"]:
                    sc += 3.0

            coverage = matched / max(1, len(qt))
            sc *= 0.7 + 0.3 * coverage

            matched_terms = [t for t in wanted if t in text_norm]
            if wanted and matched_terms:
                sc += 4.4 * len(matched_terms) / len(wanted)
                front = text_norm[:850]
                if mode_definition and doc.get("source_category") in ("foundation", "dictionary"):
                    if any(re.search(r"第[一二三四五六七八九十0-9]+节.{0,22}" + re.escape(t), front) for t in matched_terms):
                        sc += 10.0
                    elif any(re.search(re.escape(t) + r".{0,24}(是指|是|指的是|的排法|的含义|含义|叫做)", front) for t in matched_terms):
                        sc += 5.0

            if len(cleaned) >= 2 and cleaned in re.sub(r"\s+", "", text_norm):
                sc += 2.4

            # 若查詢指名特定日干支（如丙戌日），優先拉高實際提及該干支組合的段落
            if ganzhi_pairs:
                for gz in ganzhi_pairs:
                    if gz in doc["text"]:
                        sc += 12.0

            cat = doc.get("source_category", "")
            if mode_definition:
                cat_weights = {"foundation": 1.55, "dictionary": 1.4, "classics": 1.03, "examples": 0.82, "supplementary": 0.95}
                sc *= cat_weights.get(cat, 1.0)
                if any(k in text_norm[:230] for k in ("第一节", "第二节", "第三节", "第四节", "第五节", "第六节", "什么是", "是指", "指的是", "的含义", "所谓")):
                    sc *= 1.24
            elif mode_case:
                sc *= {"examples": 1.3, "foundation": 1.15, "classics": 1.1}.get(cat, 1.0)
            else:
                sc *= {"foundation": 1.24, "dictionary": 1.2, "classics": 1.05, "examples": 0.92}.get(cat, 1.0)

            head = doc["text"][:100]
            if "目 录" in head or "目\n录" in head:
                sc *= 0.32
            if len(doc["text"]) < 150:
                sc *= 0.84
            scores[idx] = sc

        return scores

    def search(
        self,
        query: str,
        *,
        k: int = 5,
        categories: list[str] | None = None,
        diversify: bool = True,
    ) -> list[EvidenceChunk]:
        """檢索最相關的教材片段；可依分類過濾，並避免同一來源占滿結果。"""
        if not self.docs or not str(query or "").strip():
            return []

        cat_filter = set(categories) if categories else None
        lex = self._lexical_scores(query, category_filter=cat_filter)
        if np.max(lex) <= 0:
            return []

        if self.active_backend == "hybrid" and self.dense_vectors is not None and self.dense_model is not None:
            q_vec = self.dense_model.encode(
                [normalize_for_search(query)], normalize_embeddings=True, show_progress_bar=False
            )[0]
            dense = np.clip(np.asarray(self.dense_vectors @ q_vec, dtype=float), 0.0, 1.0)
            if cat_filter:
                mask = np.array([1.0 if d.get("source_category") in cat_filter else 0.0 for d in self.docs])
                dense = dense * mask
            final_scores = np.where(lex > 0, lex * (0.72 + 0.28 * dense), dense * 3.0)
        else:
            final_scores = lex

        order = np.argsort(-final_scores)
        results: list[EvidenceChunk] = []
        per_source: collections.Counter[str] = collections.Counter()
        seen_places: set[tuple[str, Any]] = set()

        for ix in order:
            sc = float(final_scores[int(ix)])
            if sc <= 0:
                break
            doc = self.docs[int(ix)]
            if diversify:
                sid = doc["source_id"]
                if per_source[sid] >= 3:
                    continue
                place = (sid, doc.get("page"))
                if place in seen_places:
                    continue
                per_source[sid] += 1
                seen_places.add(place)
            quote, preview = excerpt_for_query(doc["text"], query, limit=440)
            results.append(
                EvidenceChunk(
                    chunk_id=doc["chunk_id"],
                    source_id=doc["source_id"],
                    source_title=doc["source_title"],
                    source_category=doc.get("source_category", ""),
                    page=doc.get("page"),
                    reference=doc.get("reference") or doc["source_title"],
                    text=doc["text"],
                    quote=quote,
                    preview=preview,
                    score=round(sc, 4),
                )
            )
            if len(results) >= k:
                break
        return results

    @staticmethod
    def decompose_query(query: str) -> list[str]:
        """將含多個子問題的提問拆成數個子查詢（保留原句）。"""
        q = str(query or "").strip()
        if not q:
            return []
        parts = [q]
        for raw in re.split(r"[，,、？?；;！!\n]+|以及|還有|並且|并且|順便", q):
            p = raw.strip(" 「」『』\"'")
            if len(p) >= 3 and p not in parts:
                parts.append(p)
        if all(ch in q for ch in ("己", "已", "巳")):
            parts.append("己 已 巳 天干 地支 區分")
        if "戊" in q and "戌" in q:
            parts.append("戊 戌 天干 地支 區分")
        return parts[:5]

    def search_decomposed(self, query: str, *, k: int = 5, categories: list[str] | None = None) -> list[EvidenceChunk]:
        """先保留完整主查詢的高權重結果，再交錯補齊子問題證據，避免單一問題頁次退化。"""
        sub_queries = self.decompose_query(query)
        if len(sub_queries) <= 1:
            return self.search(query, k=k, categories=categories)

        primary = self.search(sub_queries[0], k=max(3, k), categories=categories)
        extra_buckets = [
            self.search(sq, k=max(2, k // 2), categories=categories) for sq in sub_queries[1:]
        ]
        merged: list[EvidenceChunk] = []
        seen_ids: set[str] = set()
        for chunk in primary[: min(3, k)]:
            if chunk.chunk_id not in seen_ids:
                seen_ids.add(chunk.chunk_id)
                merged.append(chunk)
        for rank in range(k):
            for bucket in [primary] + extra_buckets:
                if rank >= len(bucket):
                    continue
                chunk = bucket[rank]
                if chunk.chunk_id not in seen_ids:
                    seen_ids.add(chunk.chunk_id)
                    merged.append(chunk)
                    if len(merged) >= k:
                        return merged
        return merged[:k]

    def assess_evidence_sufficiency(self, query: str, evidence: list[EvidenceChunk]) -> tuple[bool, str]:
        """判斷教材是否真的涵蓋問題核心概念，防止跨領域或教材外提問硬湊引文。"""
        if not evidence:
            return False, "知識庫中沒有命中任何相關段落。"

        qnorm = normalize_for_search(query)
        if any(term in qnorm for term in GLOSSARY_TERMS if len(term) >= 2):
            return True, ""
        if all(c in qnorm for c in ("戊", "戌")) or all(c in qnorm for c in ("己", "已", "巳")):
            return True, ""

        tokens_q: list[str] = []
        for run in re.findall(r"[\u3400-\u9fff]+", qnorm):
            if jieba is not None:
                tokens_q.extend(w for w in jieba.cut(run) if len(w) >= 2)
            else:
                tokens_q.extend(run[i : i + 2] for i in range(len(run) - 1))

        stop_norm = {normalize_for_search(s) for s in STOP_CONCEPTS}
        distinctive = list(dict.fromkeys(t for t in tokens_q if t not in stop_norm))
        if not distinctive:
            return True, ""

        top_norms = " ".join(normalize_for_search(ev.text) for ev in evidence[:3])
        missing_in_corpus = []
        matched_in_top = 0
        for term in distinctive:
            if term in top_norms:
                matched_in_top += 1
            bgs = [term[i : i + 2] for i in range(len(term) - 1)]
            if bgs and any(self.df.get(bg, 0) == 0 for bg in bgs):
                missing_in_corpus.append(term)

        top_score = max(ev.score for ev in evidence)
        if len(missing_in_corpus) >= 2 and matched_in_top / len(distinctive) < 0.45:
            return False, f"核心概念（{'、'.join(missing_in_corpus[:4])}）在現有六爻教材語料中未見記載。"
        if top_score < 2.2 and matched_in_top == 0:
            return False, "檢索分數過低且未命中核心概念，現有教材不足以回答此問題。"
        return True, ""
