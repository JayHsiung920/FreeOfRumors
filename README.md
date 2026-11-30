# 消謠資在 FreeOfRumors

多模態、主動式資訊查證系統——以 LINE Bot 為介面，使用者把可疑的文字、網址、圖片或語音傳進來，系統自動檢索已知的查核資料、交給 LLM 評估，並回覆**風險分數（0–100）、查核摘要與可追溯的來源連結**。

> 資管專案（七人團隊）。本 repo 是公開展示版本，只包含程式碼與技術文件，不含內部開發紀錄與部署設定。

---

## 設計重點

- **連續風險評分，而非真／假二分**：輸出 0–100 的風險分數與高／中／低／無法判斷的等級，並附信心程度。證據不足時明確回答「無法判斷」，不硬猜。
- **每個結論都附來源**：回覆附上闢謠文章或查核報告的網址，使用者可以自己點開驗證。
- **多模態輸入**：文字、網址（自動抓取網頁內文）、圖片（OCR）、語音，皆由 Gemini 單次呼叫完成文字提取，不另串 Vision / Speech-to-Text。
- **RAG 檢索**：本地知識庫（Cofacts 語料向量化，pgvector 語意檢索）、Cofacts GraphQL API、Google Fact Check Tools API 三路並發查詢，彙整後一併送進 LLM。
- **非同步處理**：webhook 立即回覆「查證中」，實際查核由 Cloud Tasks 派發給 worker，避免 LINE 回覆逾時。
- **使用保護**：同一使用者同時僅允許一件查核進行中、每人每分鐘頻率上限、worker endpoint 以共享密鑰驗證。

## 系統架構

```
LINE 使用者
    │  訊息（文字／網址／圖片／語音）
    ▼
Cloud Run：FastAPI webhook ── 簽章驗證、限流、媒體中轉到 GCS
    │  建立任務
    ▼
Cloud Tasks ──► Cloud Run：worker
                   ├─ 前處理（URL 清洗、網頁抓取、Gemini 提取圖片／語音文字）
                   ├─ 三路並發檢索（pgvector 知識庫／Cofacts／Google Fact Check）
                   ├─ Gemini 評分（結構化 JSON 輸出）
                   └─ 回覆風險分數、摘要與來源給使用者
```

## 技術棧

| 類別 | 技術 |
|---|---|
| 語言／框架 | Python 3.12、FastAPI、Uvicorn |
| 介面 | LINE Messaging API |
| LLM／多模態 | Vertex AI Gemini（`response_schema` 強制結構化輸出） |
| Embedding | Vertex AI `gemini-embedding-001`（768 維） |
| 資料庫 | PostgreSQL + pgvector（Cloud SQL），SQLAlchemy + asyncpg |
| 非同步任務 | Cloud Tasks |
| 媒體中轉 | Cloud Storage |
| 部署 | Docker、Cloud Run |
| CI | GitHub Actions（pytest） |

完整規格（目錄結構、資料庫 schema、資料來源）請見 [SPEC.md](SPEC.md)。

## 專案結構

```
app/
├── api/line_webhook.py        # webhook 接收、簽章驗證、限流、派工
├── services/
│   ├── llm_service.py         # Gemini 呼叫、Prompt、加權風險評分
│   ├── rag_service.py         # 三路並發檢索
│   ├── embedding_service.py   # 查詢與建庫共用的 embedding 進入點
│   ├── preprocessing_service.py  # URL 清洗、網頁抓取
│   └── storage_service.py     # GCS 媒體中轉
├── worker.py                  # 非同步查核 pipeline
models/                        # ORM schema 與資料庫連線
scripts/                       # 知識庫匯入、向量重建、統計與主題分類腳本
tests/                         # 單元測試與整合測試
docs/                          # 技術文件
```

## 本機執行測試

```bash
pip install -r requirements-dev.txt
python -m pytest -v
```

標記為 `requires_gcp` 的測試會實際呼叫 Vertex AI，沒有 GCP 憑證時會自動跳過。

要在本機啟動服務，請複製 `.env.example` 為 `.env` 並填入自己的 LINE、GCP 與資料庫設定；本 repo 不含任何金鑰。

## 資料來源與授權

知識庫語料來自 [Cofacts](https://cofacts.tw/) 開放資料，另外串接 Google Fact Check Tools API。程式碼以 [LICENSE](LICENSE) 授權。
