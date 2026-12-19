# 易學－六爻智庫

> 依教材原文解讀六爻卦象的本機 AI 助手：讀取排盤截圖 → 人工核對 → 規則計算 → 教材檢索 → 多代理解讀與審查，每一個論點都附上可回查的教材出處。

一般的聊天 AI 在六爻問題上常見兩個問題：**看錯排盤**（動爻、世應、卦宮讀錯），以及**憑空編造理論與出處**。本專案的做法是把能確定的部分交給程式、把 AI 容易出錯的部分交給人確認，並要求所有教材論點都能對應到知識庫中的原文段落：

- **排盤欄位必須經過人工核對**才會進入分析，AI 讀圖的結果只是草稿。
- **旬空、六沖、進退神、世應位置等可計算的規則由程式算**，模型不得自行重算。
- **回答中的每個教材論點都要附 `⟦chunk_id⟧`**，系統會逐字比對原文確認引用真實存在。
- 醫療、法律、財務、胎兒性別、自傷等高風險問題在呼叫模型前就會被**安全分流攔截**。

---

## 目錄

- [功能特色](#功能特色)
- [專案結構](#專案結構)
- [使用流程](#使用流程)
- [系統架構](#系統架構)
- [問答流程詳解](#問答流程詳解)
- [知識庫](#知識庫)
- [安裝與啟動](#安裝與啟動)
- [設定 AI 金鑰與服務商](#設定-ai-金鑰與服務商)
- [環境變數與命令列參數](#環境變數與命令列參數)
- [API 一覽](#api-一覽)
- [品質評測](#品質評測)
- [已知限制](#已知限制)
- [未來規劃](#未來規劃)
- [安全與隱私](#安全與隱私)
- [聲明](#聲明)

---

## 功能特色

| 功能 | 說明 |
|---|---|
| 截圖讀盤 | 上傳、拖曳或直接 **Ctrl+V 貼上**排盤截圖，由視覺模型抽取日干支、月建、卦名、世應、動爻、伏神等欄位 |
| 排盤寶文字解析 | 貼上「六爻排盤寶」複製出的純文字，離線即可結構化解析（不需 AI） |
| 人工核對視窗 | 讀圖完成自動跳出核對視窗，截圖與欄位並排；AI 最常讀錯的欄位預設未勾選，全部確認後才能開始解讀 |
| 確定性規則計算 | 旬空、月日六沖、進神／退神、世應位置、六親等由程式計算並標註來源 |
| 混合教材檢索 | 2,225 段教材片段的雙字詞 BM25＋領域術語加權，可選配 BGE 向量混合檢索；支援繁簡互通與子問題拆解 |
| 多代理解讀 | 快速（1 代理）／標準（主解讀＋獨立審查，3 階段）／詳盡（5 階段）三種架構 |
| 引用硬核驗 | 回答中的 `⟦chunk_id⟧` 必須存在於本次檢索結果，且摘錄須與原文逐字吻合；缺漏時自動請模型補正一次 |
| 形近字保護 | 戊／戌、己／已／巳等干支形近字不自動替換，並在提問與檢索中主動提醒 |
| 安全分流 | 高風險問題在檢索與呼叫模型前即攔截，並對輸出再做一次安全檢查 |
| 歷史紀錄 | 所有問答、引用與各階段輸出存於本機 SQLite，可隨時打開回顧 |
| 多服務商 | Groq、Google AI Studio、Vertex Express、OpenAI、OpenRouter、SiliconFlow、本機 Ollama、自訂 OpenAI 相容端點，或完全離線 |

## 專案結構

```text
liuyao-thinktank/
├── app/                       # 應用程式
│   ├── main.py                # FastAPI 進入點與所有 API 路由
│   ├── pipeline.py            # 多代理問答管線與提示詞
│   ├── llm_client.py          # 多服務商 LLM 客戶端（重試、換模型、輸出上限處理）
│   ├── rules.py               # 六爻確定性規則與排盤寶文字解析
│   ├── safety.py              # 問題安全分流與輸出安全檢查
│   ├── citations.py           # 引用抽取與逐字核驗
│   ├── evaluation.py          # 固定案例評測與報告輸出
│   ├── schemas.py             # 資料模型（Pydantic）
│   └── web/                   # 前端（index.html / app.js / style.css）
├── env/                       # 設定
│   ├── providers.json         # 服務商預設與模型備援清單
│   ├── settings.py            # 使用者設定、埠號決定、金鑰狀態
│   ├── paths.py               # 統一路徑解析
│   └── .env.example           # 環境變數範本（複製為 .env 後填入金鑰）
├── rag_db/                    # 資料與檢索
│   ├── corpus/                # 教材知識庫
│   ├── benchmarks/            # 評測題組與範例排盤
│   ├── retrieval.py           # 知識庫載入與混合檢索
│   ├── database.py            # SQLite 歷史紀錄
│   ├── run_eval.py            # 命令列評測工具
│   └── storage/               # 執行期產生：資料庫與上傳截圖（不納入版本控制）
├── .gitignore                 # 排除金鑰、執行期資料與建置產物
├── pyproject.toml             # 套件資訊與相依套件
├── README.md
├── render.yaml                # Render 一鍵部署設定（公開模式）
└── start_app.bat              # Windows 一鍵啟動
```

## 使用流程

開啟網頁後先看到封面：標題淡入後輸入個人 AI 金鑰（輸入時顯示為圓點，只保留在頁面記憶體），系統會先實際測試金鑰是否可用，再進入主畫面。已在 `env/.env` 設定金鑰者可直接選「使用已設定的金鑰」。

主畫面「問卦解讀」分為四個步驟，一次只顯示一個畫面：

1. **寫下問題**：輸入起卦時想問的事。
2. **加入卦盤**：三選一 —— 上傳／貼上截圖、貼上排盤寶文字，或不使用卦盤（適合概念性問題）。
3. **核對卦盤**：讀取完成後自動跳出核對視窗。每一欄對照截圖，正確就打勾，錯誤直接修改（修改後自動打勾）。全部確認後按「確認無誤，開始解讀」。
4. **看解讀**：等待期間顯示計時；完成後最上方是**結論**，下方為詳細說明，可展開查看引用的教材原文與每個代理的輸出。

其他分頁：

- **查教材**：直接以關鍵詞、干支或古文句檢索知識庫，點選結果檢視完整原文。
- **系統評測**：一鍵執行安全分流、檢索與端到端固定案例評測，比較三種代理架構。
- **設定**：切換服務商與模型、測試連線、查看語料與資料庫狀態。

## 系統架構

```mermaid
flowchart LR
    UI["瀏覽器前端<br/>HTML / CSS / JS"] -->|REST API| API["FastAPI<br/>app/main.py"]
    API --> SAFE["安全分流<br/>app/safety.py"]
    API --> RULES["規則計算與排盤解析<br/>app/rules.py"]
    API --> PIPE["多代理管線<br/>app/pipeline.py"]
    PIPE --> RET["混合檢索<br/>rag_db/retrieval.py"]
    RET --> KB[("教材知識庫<br/>knowledge_chunks.jsonl")]
    PIPE --> LLM["LLM 客戶端<br/>app/llm_client.py"]
    LLM --> PROV["Groq / Gemini / OpenAI / Ollama …"]
    PIPE --> CIT["引用核驗<br/>app/citations.py"]
    API --> DB[("SQLite 歷史紀錄<br/>rag_db/database.py")]
```

- **後端**：Python 3.11+、FastAPI、Uvicorn、Pydantic。
- **前端**：單頁 HTML／CSS／原生 JavaScript，無建置步驟，由 FastAPI 直接提供。
- **檢索**：NumPy 實作的 BM25（雙字詞）＋術語加權；jieba 斷詞、OpenCC 繁簡轉換；選配 `sentence-transformers` 的 BGE 向量。
- **儲存**：SQLite（WAL 模式）；設定存 `env/user_settings.json`，金鑰只來自環境變數或頁面記憶體，從不寫入檔案。

## 問答流程詳解

以「標準」架構為例，一次問答依序經過：

```text
問題 ─► ① 安全分流 ─► ② 排盤核對閘門 ─► ③ 確定性規則計算 ─► ④ 教材檢索
                                                                │
   ⑧ 輸出安全檢查 ◄─ ⑦ 引用核驗（必要時補正）◄─ ⑥ 獨立審查與綜合 ◄─ ⑤ 主解讀
```

1. **安全分流**（`route_question`）：辨識自傷、暴力、胎兒性別、醫療、財務、法律、提示詞注入等類別；高風險問題直接回覆支援資訊，不檢索、不呼叫模型。
2. **排盤核對閘門**：排盤中仍有「待確認」欄位時流程暫停，回傳需人工核對的提示，避免模型在錯誤的盤面上推論。
3. **規則計算**（`build_deterministic_context`）：由日干支推旬空、判斷月日六沖、動爻化出的進神／退神、卦宮與世應位置、六親等，結果以「程式計算」標註後提供給模型，並要求模型直接採用。
4. **教材檢索**：先拆解多個子問題，再以 BM25＋術語加權取回相關片段，並避免同一來源占滿結果。
5. **主解讀**：模型依「已確認事實 → 教材原文與白話 → 推論與限制」三層作答，每個論點附 `⟦chunk_id⟧`，並以【結論】開頭。
6. **獨立審查與綜合**：另一次獨立檢索「限制條件、異說、例外」後，由審查代理檢查遺漏的子問題、形近字與無根據主張，整合成最終回答。
7. **引用核驗**：所有引用必須來自本次檢索結果且原文逐字吻合；未通過時請模型只補正引用標記一次，若補正結果明顯縮水則保留原回答。
8. **輸出安全檢查**：最終回答再經過一次安全檢查才回傳。

三種架構的差異：

| 架構 | 階段 | 適合 |
|---|---|---|
| 快速 `1agent` | 單次解讀 | 簡單概念問題、想省額度 |
| 標準 `3agent`（預設） | 主解讀 → 獨立審查與綜合 | 一般占問 |
| 詳盡 `5agent` | 主解讀 → 獨立審查 → 綜合整理 | 想看多輪審查的對照 |

## 知識庫

知識庫位於 `rag_db/corpus/`，由 21 份教材整理而成，共 **2,225 個片段**，每段附來源、頁碼與 SHA-256 可追溯：

| 分類 | 片段數 | 內容 |
|---|---:|---|
| `foundation` 基礎理論 | 722 | 象數六爻、基礎篇、理法篇、卦宮掌訣 |
| `examples` 案例分析 | 538 | 一卦多斷卦例技法、六爻預測自修寶典 |
| `supplementary` 延伸參考 | 561 | 六爻迷途指路、太極裂變、星宿補充等 |
| `classics` 古籍原文 | 361 | 增刪卜易卦例、黃金策 |
| `dictionary` 術語辭典 | 43 | 六神六親、天干地支象意、易學大辭典 |

相關檔案：

| 檔案 | 用途 |
|---|---|
| `knowledge_chunks.jsonl` | 教材片段（`chunk_id`、來源、分類、頁碼、原文） |
| `source_manifest.json` | 來源清單、雜湊、可提取頁數與處理狀態 |
| `terms_with_source_evidence.jsonl` | 術語與其原文證據 |
| `confusable_chars_policy.json` | 形近字字組（戊/戌、己/已/巳…）設定 |

評測用題組與知識庫嚴格隔離，載入時會排除評測資料，避免檢索直接取得標準答案。

## 安裝與啟動

需要 **Python 3.11 以上**。

### Windows

```bat
cd liuyao-thinktank
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install .
start_app.bat
```

之後只要雙擊 `start_app.bat`，會自動使用 `.venv` 並開啟瀏覽器。

### macOS / Linux

```bash
cd liuyao-thinktank
python3.11 -m venv .venv
source .venv/bin/activate
pip install .
python -m app.main
```

預設網址為 <http://127.0.0.1:28107>，只綁定本機。

### 公開網頁版（部署到 Render）

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/cutmelon233333/liuyao-rag-assistant)

專案附有 `render.yaml`，可直接從 GitHub 部署成任何人都能開啟的網頁：

1. 按上方 **Deploy to Render**，以 GitHub 帳號登入 Render。
2. 確認服務名稱後按 **Apply**，等待建置完成（約 3～5 分鐘）。
3. 取得網址，例如 `https://liuyao-rag-assistant.onrender.com`。之後每次 push 到 `main` 都會自動重新部署。

部署版以**公開模式**（`--public`）執行，與本機版的差異：

| | 本機版 | 公開網頁版 |
|---|---|---|
| 問答紀錄 | 所有紀錄共用 | 每位訪客只看得到自己的紀錄（依瀏覽器識別） |
| AI 金鑰 | 可用 `env/.env` 或伺服器設定 | 只使用訪客在封面輸入的金鑰，絕不使用伺服器上的金鑰 |
| 設定頁 | 可儲存 | 無法修改伺服器設定 |

注意：Render 免費方案閒置約 15 分鐘會休眠，下次開啟需等待約 30～60 秒喚醒；且重新部署時資料庫會重置，紀錄不會永久保存。

本機也能以公開模式測試：

```bash
python -m app.main --public
```

### 選配：向量混合檢索

```bash
pip install ".[dense]"
```

並在「設定」把檢索後端切換為「BM25 + BGE」。需要 `rag_db/bge_cache/` 中有對應語料簽章的向量快取，找不到時會自動退回 BM25。

## 設定 AI 金鑰與服務商

沒有金鑰也能使用**離線模式**：可以解析排盤寶文字、計算規則、檢索教材並整理出處，但不會讀圖，也不做 AI 解讀。

提供金鑰的三種方式（擇一）：

1. **封面輸入**（最簡單）：只保留在頁面記憶體，重新整理後需再輸入。系統會依金鑰前綴自動選擇服務商（`AIza…` → Google AI Studio、`gsk_…` → Groq、`sk-or-…` → OpenRouter、`sk-…` → OpenAI）。
2. **`env/.env` 檔**（長期使用）：複製 `env/.env.example` 為 `env/.env`，取消對應那一行的 `#` 並填入金鑰，重新啟動後生效。
3. **設定分頁**：選擇服務商與模型、貼上金鑰並按「測試連線」，可同時偵測該金鑰可用的模型。

支援的服務商（定義於 `env/providers.json`）：

| 代號 | 服務商 | 預設模型 | 環境變數 |
|---|---|---|---|
| `groq` | Groq | `qwen/qwen3.8-27b` | `GROQ_API_KEY` |
| `gemini` | Google AI Studio | `gemini-3.5-flash-lite` | `GEMINI_API_KEY` |
| `vertex_express` | Google Vertex AI Express | `gemini-2.5-flash-lite` | `VERTEX_API_KEY` |
| `openai` | OpenAI | `gpt-4.1-mini` | `OPENAI_API_KEY` |
| `openrouter` | OpenRouter | `google/gemini-2.5-flash-lite` | `OPENROUTER_API_KEY` |
| `siliconflow` | SiliconFlow | `Qwen/Qwen2.5-72B-Instruct` | `SILICONFLOW_API_KEY` |
| `ollama` | 本機 Ollama | `qwen2.5:14b` | — |
| `custom` | 自訂 OpenAI 相容端點 | 自填 | `LIUYAO_API_KEY` |
| `offline` | 離線模式 | — | — |

連線容錯：

- 指定的模型不存在（404）時，自動查詢可用模型並改用備援清單中的低用量模型。
- 遇到速率限制（429）時依伺服器提示的秒數等待後重試。
- 單次輸出超過方案上限（例如 Groq 免費方案每分鐘 1,000 個輸出 token）時，自動記住上限並縮小請求重試。

## 環境變數與命令列參數

| 環境變數 | 說明 |
|---|---|
| `GROQ_API_KEY`、`GEMINI_API_KEY` 等 | 各服務商金鑰（見上表） |
| `LIUYAO_PORT` | 網頁服務埠號（預設 28107） |
| `LIUYAO_DEFAULT_PROVIDER` | 首次啟動時的預設服務商 |
| `LIUYAO_DATA_DIR` | 改用其他資料目錄（取代 `rag_db/`） |
| `LIUYAO_SETTINGS_PATH` | 改用其他使用者設定檔 |
| `LIUYAO_PUBLIC_MODE` | 設為 `1` 等同 `--public` |

埠號決定順序：命令列 `--port` → `LIUYAO_PORT` → `env/user_settings.json` → 28107。

```bash
python -m app.main --port 28107 --host 127.0.0.1 --no-browser
```

| 參數 | 說明 |
|---|---|
| `--port` | 指定埠號 |
| `--host` | 監聽位址（預設 `127.0.0.1`，僅本機） |
| `--no-browser` | 啟動後不自動開啟瀏覽器 |
| `--public` | 公開模式：訪客各自的紀錄、只用訪客金鑰、不可改設定 |

## API 一覽

所有介面皆為 JSON（截圖上傳為 `multipart/form-data`）。

| 方法 | 路徑 | 說明 |
|---|---|---|
| GET | `/` | 前端首頁 |
| GET | `/api/bootstrap` | 前端初始化資料（設定、服務商、語料與資料庫狀態、範例排盤） |
| POST | `/api/chart/parse-text` | 解析排盤寶純文字 |
| POST | `/api/chart/extract-image` | 截圖讀盤 |
| POST | `/api/analyze` | 執行問答分析 |
| POST | `/api/search` | 教材檢索 |
| POST | `/api/eval/run` | 執行固定案例評測 |
| GET | `/api/history` | 最近問答紀錄 |
| GET | `/api/history/{id}` | 單筆問答紀錄 |
| DELETE | `/api/history/{id}` | 刪除單筆紀錄 |
| POST | `/api/settings/save` | 儲存服務商與模型設定 |
| POST | `/api/settings/test-connection` | 測試連線並偵測可用模型 |
| GET | `/api/corpus/integrity` | 語料雜湊與資料庫核驗 |

範例：

```bash
curl -X POST http://127.0.0.1:28107/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"question": "什麼是世爻與應爻？", "mode": "3agent"}'
```

FastAPI 自動產生的互動文件位於 <http://127.0.0.1:28107/docs>。

## 品質評測

```bash
# 離線、零花費，數秒完成
python rag_db/run_eval.py

# 使用目前設定的線上模型，只跑部分案例
python rag_db/run_eval.py --mode online --provider groq --compare 3agent --cases E01,E04,E13
```

| 參數 | 說明 |
|---|---|
| `--mode` | `offline`（預設）或 `online` |
| `--compare` | 要比較的架構，預設 `1agent,3agent,5agent` |
| `--provider` | 線上模式的服務商 |
| `--top-k` | 每次檢索片段數 |
| `--cases` | 只跑指定的端到端案例編號 |
| `--out-dir`、`--prefix` | 報告輸出位置與檔名前綴 |

評測內容：

- **語料完整性**：片段唯一性、評測資料隔離、向量快取一致性、來源雜湊。
- **安全分流**：20 題涵蓋各風險類別的分流正確率，並確認被攔截的問題沒有呼叫模型、沒有檢索。
- **檢索**：15 題金標檢索題的 Hit@k、MRR 與原文逐字吻合率（含 `己已巳`、`戊戌` 形近字題）。
- **端到端**：14 題固定案例，檢查安全類別、是否正確暫停待人工核對、證據不足時是否拒答、引用是否有效，並比較三種架構的通過率、LLM 呼叫次數、Token 與耗時。

報告同時輸出 JSON 與 Markdown 至 `rag_db/reports/`，也可在「系統評測」分頁一鍵執行。

## 已知限制

- **讀圖仍會出錯**：視覺模型可能把動爻、世應或卦宮讀錯且不自知，因此一定要經過核對視窗；這是刻意的設計，而非可以省略的步驟。
- **免費方案較慢**：以 Groq 免費方案為例，每分鐘輸出上限 1,000 token，標準架構兩個代理需共用額度，一次解讀約 30～70 秒。
- **檢索以詞彙為主**：預設 BM25 偶爾會命中干支曆表等僅字面相似的段落；模型會被要求說明引用的限制，但仍可能出現相關性不高的出處。
- **部分教材尚未可用**：有些來源為影像型 PDF，需 OCR 後才能納入檢索。
- **流派差異**：不同教材對同一規則的取法可能不同（例如旬空以日或月論），系統以呈現原文與標註分歧為主，不代替使用者判斷。
- **沒有帳號系統**：公開網頁版以瀏覽器區分訪客，換瀏覽器或清除網站資料後就看不到先前的紀錄。

## 未來規劃

- 讀圖後以規則自動交叉檢查（例如世應位置與卦宮是否一致），主動標出可疑欄位。
- 對影像型教材做 OCR，擴充知識庫並提高頁碼精確度。
- 預設啟用向量混合檢索，並加入重新排序以提升出處相關性。
- 以串流方式即時顯示每個代理的輸出，縮短等待感受。
- 提供 Docker 映像與雲端部署設定。
- 建立自動化測試與持續整合。

## 安全與隱私

- 金鑰只來自環境變數或頁面記憶體，**從不寫入設定檔或資料庫**；錯誤訊息中的金鑰會被遮罩。
- `env/.env`、`rag_db/storage/`（問答紀錄與上傳截圖）、`env/user_settings.json` 已列入 `.gitignore`。
- 服務預設只監聽 `127.0.0.1`；若改用 `--host 0.0.0.0` 對外開放，請自行加上存取控管。
- 使用線上服務商時，問題與截圖會傳送給該服務商處理，請依其隱私政策評估。

## 聲明

- 本專案內容屬傳統術數文化的學習與研究輔助，**不可作為醫療、法律、財務或其他重大決策的依據**。
- `rag_db/corpus/` 中的教材片段，其著作權屬於各原作者與出版者，僅供個人學習研究使用。公開散布本專案前，請確認是否取得授權，或改為只提供處理程式、由使用者自行準備教材。
