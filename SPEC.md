# Free-Of-Rumors — 專案規格文件

## 專案目標

以 LINE Bot 為介面，結合 LLM + RAG 技術，讓使用者傳入訊息或新聞，系統自動查證並回覆可信度分析。
回覆必須附可追溯來源，採連續風險評分機制（0–100），不做二元判斷（真/假）。

---

## 技術棧

> 本表以程式碼實際呼叫為準（2026-09-19 逐檔核對）。歷史版本曾規劃 OpenAI GPT-4o／
> text-embedding-3-small／ChromaDB／Vision AI／Speech-to-Text，**均未採用**，已全數改為
> Google Cloud 生態系。

| 類別 | 技術 | 備註 |
|---|---|---|
| 語言 | Python 3.12 | 全專案統一，不使用 Node.js |
| 框架 | FastAPI + Uvicorn | Webhook 接收、API 路由 |
| 介面 | LINE Bot (Messaging API) | line-bot-sdk-python |
| LLM | Vertex AI Gemini 3.8 Flash | `gemini-3.8-flash`（`global` 區域，可用環境變數 `GEMINI_MODEL`／`GEMINI_LOCATION` 更換）；查核評分與多模態文字提取各建一個實例，後者不帶 system prompt。原用 `gemini-2.5-flash`，Vertex AI 已於 2026-10-20 退役 |
| 結構化輸出 | Vertex AI `response_schema` | `response_mime_type="application/json"`，強制 LLM 回傳可解析 JSON |
| Embedding | Vertex AI `gemini-embedding-001` | 原生 3072 維，經 Matryoshka 降維輸出 768 維 |
| 向量資料庫 | PostgreSQL + pgvector | 與關聯式資料庫同一台 Cloud SQL；`Vector(768)` + HNSW 索引，cosine 距離 `<=>` |
| 關聯式資料庫 | PostgreSQL（Cloud SQL） | SQLAlchemy ORM + asyncpg，Cloud SQL Python Connector（IAM 驗證，免開 port） |
| 多模態 | Vertex AI Gemini（圖片／語音／影片） | **不使用 Vision AI / Speech-to-Text**；OCR 與語音轉譯由 Gemini 單次呼叫完成 |
| 媒體中轉 | Cloud Storage (GCS) | 自 LINE 下載後上傳 GCS，以 GCS URI 餵給 Gemini，取代 base64 打包 |
| 任務佇列 | Cloud Tasks | webhook 即時回覆「查證中」，實際查核由 worker 非同步處理 |
| 部署 | Cloud Run | 容器化部署，服務名 `for-backend` |
| 環境變數 | python-dotenv | .env 管理，絕不上傳 GitHub |

---

## 專案結構

```
Free-Of-Rumors/
├── app/
│   ├── api/
│   │   └── line_webhook.py     # Webhook 接收、簽章驗證、媒體下載、限流、派工
│   ├── core/
│   │   ├── config.py           # 環境變數載入
│   │   ├── types.py            # 跨模組共用 TypedDict
│   │   └── pending_state.py    # 防重複查證的 pending 狀態
│   ├── services/
│   │   ├── llm_service.py      # Gemini 呼叫、Prompt 組裝、加權風險評分
│   │   ├── rag_service.py      # pgvector 檢索 + Cofacts / Google Fact Check 三路並發
│   │   ├── embedding_service.py# gemini-embedding-001 單一進入點（查詢與建庫共用）
│   │   ├── preprocessing_service.py # URL 清洗、網頁爬取、社群影音抓取
│   │   └── storage_service.py  # GCS media 中轉上傳
│   ├── main.py                 # FastAPI 入口（掛載 webhook + worker router）
│   └── worker.py               # 非同步查核 pipeline（Cloud Tasks HTTP endpoint）
├── models/
│   ├── database.py             # Cloud SQL Connector、Session、init_db
│   └── schemas.py              # FactCheck、Users、Chat_Logs、Risk_Assessments ORM
├── scripts/                    # 知識庫匯入與重建向量的一次性腳本
├── data/                       # 知識庫原始資料
├── tests/                      # 單元測試與整合測試
├── requirements.txt
├── Dockerfile                  # Cloud Run 部署用
├── .env                        # 絕不上傳 GitHub
├── .env.example                # 範本，可上傳
└── SPEC.md                     # 本文件
```

---

## 資料庫 Schema

> 以 `models/schemas.py` 為準（2026-09-19 核對）。

### fact_checks（知識庫／向量檢索用）
| 欄位 | 類型 | 說明 |
|---|---|---|
| id | INT PK | 自動遞增 |
| source_name | VARCHAR(100) | 來源機構（目前全部為 Cofacts） |
| verdict | VARCHAR(50) | 該來源的原始判定 |
| source_url | VARCHAR(500) | 原文網址，回覆時附給使用者 |
| rag_text | TEXT | 供語意檢索的內文 |
| embedding_v2 | Vector(768) | `gemini-embedding-001` 向量 + HNSW 索引，實際檢索欄位 |

> ⚠️ 已知漂移：`schemas.py` 目前仍宣告舊欄位 `embedding`，但 `rag_service.py` 查的是
> `embedding_v2`（2026-09-02 全量重建時新增）。`embedding` 為退役模型寫入的舊資料，未使用。

### Users
| 欄位 | 類型 | 說明 |
|---|---|---|
| user_id | INT PK | 自動遞增 |
| line_user_id | VARCHAR(50) UNIQUE | LINE 官方 ID |
| created_at | TIMESTAMP | 建立時間 |

### Chat_Logs
| 欄位 | 類型 | 說明 |
|---|---|---|
| log_id | INT PK | 自動遞增 |
| message_id | VARCHAR(100) UNIQUE | LINE 訊息 ID，可為 NULL |
| user_id | INT FK | 對應 Users（ON DELETE CASCADE） |
| input_type | VARCHAR(50) | text / image / audio / video / url |
| content | TEXT | 前處理後的查核文字 |
| ocr_asr_text | TEXT | 保留欄位，目前未寫入（提取結果已併入 content） |
| timestamp | TIMESTAMP | 紀錄時間 |

### Risk_Assessments
| 欄位 | 類型 | 說明 |
|---|---|---|
| assessment_id | INT PK | 自動遞增 |
| log_id | INT FK UNIQUE | 對應 Chat_Logs（一對一，ON DELETE CASCADE） |
| status | VARCHAR(50) | pending / completed / failed |
| risk_score | INT | 加權後風險分數 0–100 |
| verdict_label | VARCHAR(50) | 高風險／中風險／低風險／無法判斷 |
| ai_summary | TEXT | 給使用者看的查核總結 |
| confidence | VARCHAR(20) | high / medium / low |
| extracted_keywords | JSON | 萃取之關鍵字陣列 |
| rag_source_urls | JSON | 闢謠來源網址陣列 |
| fallback_used | BOOLEAN | 是否走降級路徑（LLM 失敗時為 true） |
| updated_at | TIMESTAMP | 最後更新時間 |

---

## 第三方資料來源

查核時由 `get_verification_context()` 三路**並發**查詢，彙整後一併送進 LLM：

| 來源 | 狀態 | 用途 |
|---|---|---|
| 本地知識庫（Cofacts 語料） | ✅ 已上線 | 43,336 筆已向量化，pgvector 語意檢索，相似度門檻 0.75 |
| Cofacts GraphQL API | ✅ 已上線 | 即時查詢，補本地庫未收錄的新謠言 |
| Google Fact Check Tools API | ✅ 已上線 | 國際事實查核 |
| 衛福部 / 疾管署 | ❌ 未採用 | 原規劃，未串接 |
| GNews API / NYT API | ❌ 未採用 | 原規劃，未串接 |

---

## 分工配置

### 前端組（3 人）
- **前端 A**：Webhook 接收、簽章驗證、輸入類型判斷、狀態管理（防重複查證）
- **前端 B**：Flex Message 設計、Quick Reply、Source Card 組裝
- **前端 C**：圖文選單、指令處理、外部 FAQ 網站

### 後端組（4 人）
- **後端 A**：FastAPI 骨架、PostgreSQL ORM、環境建置、GitHub 策略
- **後端 B**：llm_service、rag_service、Prompt 設計
- **後端 C**：Cofacts 資料清洗、第三方 API 串接
- **後端 D**：gcp_service（OCR/ASR）、URL parsing、測試、錯誤處理

---

## 語言規範

- 程式碼、變數、函式名稱、註解：**一律英文**
- 與使用者溝通、commit message、PR 描述：**繁體中文**
