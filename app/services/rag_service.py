import asyncio
import httpx
from sqlalchemy import text

from app.core.config import GOOGLE_API_KEY
from app.services.embedding_service import embed_query
from models.database import async_session


async def get_embedding(text_content: str) -> list[float]:
    """Embed a user message via the shared embedding contract.

    Model selection, dimensionality, truncation, normalization and retry all live in
    embedding_service so that this query path and the fact_checks backfill can never drift
    onto different models again -- which is exactly what left 43,336 rows unreachable.
    """
    try:
        return await embed_query(text_content)
    except Exception as e:
        print(f"❌ Embedding 失敗: {type(e).__name__}: {e}")
        return []

# ==========================================
# 1. 功能一：本地 RAG 查詢 (PostgreSQL + pgvector)
# ==========================================
# 相似度低於此門檻的結果不納入查核依據，避免不相關來源干擾 LLM 判斷。
#
# Calibrated for gemini-embedding-001 on 2026-09-02 and NOT transferable to another model:
# this model puts unrelated Chinese sentences around 0.68, so the previous 0.6 would admit
# everything. Measured on the pilot corpus:
#     0.94-0.98  a document retrieved by its own text
#     0.83-0.88  the correct rumour for a real user query
#     0.76-0.80  same rumour family, still useful context
#     0.63-0.68  unrelated text, must be rejected
# 0.75 sits in the gap. Re-measure whenever the embedding model changes.
_MIN_SIMILARITY = 0.75

# 多取幾倍候選再去重，讓重複文章不會吃掉 top_k 的名額。HNSW 索引下多取的成本很低
# （實測整次查詢 1.77ms），但能確保回傳的是 top_k 則「不同的」佐證。
_OVERFETCH = 4


async def search_similar_claims(query_text: str, top_k: int = 3) -> list[dict]:
    if not query_text.strip():
        return []
    
    # 步驟 A：先拿到查詢文字的向量座標
    query_vector = await get_embedding(query_text)
    if not query_vector:
        return []

    rag_results = []
    try:
        # 步驟 B：去 PostgreSQL 裡面尋找最相近的闢謠文章 (已精準對接資料表欄位)
        async with async_session() as session:
            sql_query = text("""
                SELECT 
                    source_name, 
                    verdict, 
                    source_url, 
                    rag_text, 
                    1 - (embedding_v2 <=> CAST(:vector AS vector)) AS similarity
                FROM fact_checks
                WHERE embedding_v2 IS NOT NULL
                ORDER BY embedding_v2 <=> CAST(:vector AS vector)
                LIMIT :top_k
            """)
            
            # 執行 SQL 查詢 (將 query_vector 轉為字串格式讓 pgvector 讀取)
            result = await session.execute(sql_query, {
                "vector": str(query_vector),
                "top_k": top_k * _OVERFETCH,
            })
            rows = result.fetchall()

            seen_urls: set[str] = set()
            for row in rows:
                if row.similarity < _MIN_SIMILARITY:
                    continue
                # Cofacts 語料庫本身含重複與近似重複文章（全庫 43,336 筆中約 713 筆
                # 向量重複），同一則謠言會連續佔掉好幾個名額。實測「微波爐致癌」
                # 三個名額有兩個是同一篇，等於少帶回一則有效佐證。
                if row.source_url in seen_urls:
                    continue
                seen_urls.add(row.source_url)
                rag_results.append({
                    "source": row.source_name,
                    "similarity": round(row.similarity, 2),
                    "text": row.rag_text,
                    "verdict": row.verdict,
                    "source_url": row.source_url
                })
                if len(rag_results) >= top_k:
                    break

        # Always log the outcome. Returning an empty list silently is how this path stayed
        # broken from 2026-05 to 2026-09: it looked identical to "no rumour matched".
        if rows:
            top = max(r.similarity for r in rows)
            print(f"[RAG] hits={len(rag_results)} candidates={len(rows)} "
                  f"top_similarity={top:.3f} threshold={_MIN_SIMILARITY}")
        else:
            print("[RAG] hits=0 (no rows with embedding_v2 yet)")

        return rag_results
    except Exception as e:
        print(f"❌ PostgreSQL RAG 檢索失敗: {e}")
        return []

# ==========================================
# 2. 功能二：Google Fact Check API 查詢
# ==========================================
async def fetch_google_fact_check(query_text: str) -> list[dict]:
    url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
    params = {"query": query_text, "key": GOOGLE_API_KEY, "languageCode": "zh-TW"}
    api_results = []
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(url, params=params)
            data = response.json()
            if "claims" in data:
                for claim in data["claims"][:2]:
                    review = claim["claimReview"][0]
                    api_results.append({
                        "source": "Google 查核工具",
                        "publisher": review["publisher"]["name"],
                        "claim": claim["text"],
                        "verdict": review.get("textualRating", "標籤未知"),
                        "source_url": review.get("url", "")
                    })
        return api_results
    except Exception:
        return []

# ==========================================
# 3. 功能三：Cofacts (真的假的) API 查詢
# ==========================================
async def fetch_cofacts_api(query_text: str) -> list[dict]:
    url = "https://api.cofacts.tw/graphql"
    query = """
    query GetArticles($text: String) {
      ListArticles(filter: {moreLikeThis: {like: $text}}, first: 2) {
        edges { node { id text articleReplies(status: NORMAL) { reply { type text } } } }
      }
    }
    """
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(url, json={"query": query, "variables": {"text": query_text}})
            data = response.json()
            cofacts_results = []
            articles = data.get("data", {}).get("ListArticles", {}).get("edges", [])
            for art in articles:
                node = art["node"]
                replies = node.get("articleReplies", [])
                if replies:
                    cofacts_results.append({
                        "source": "Cofacts 真的假的",
                        "publisher": "社群協作查核",
                        "claim": node["text"][:100],
                        "verdict": replies[0]["reply"]["type"],
                        "source_url": f"https://cofacts.tw/article/{node.get('id', '')}"
                    })
            return cofacts_results
    except Exception:
        return []

# ==========================================
# 4. 總指揮官：一鍵獲取所有情報
# ==========================================
async def get_verification_context(query_text: str) -> dict:
    """
    同時啟動三路搜尋，並將結果整合成大腦所需的 VerificationContext 格式。
    """
    rag_task = search_similar_claims(query_text)
    google_task = fetch_google_fact_check(query_text)
    cofacts_task = fetch_cofacts_api(query_text)
    
    # 同步並發執行，節省等待時間
    rag_data, google_data, cofacts_data = await asyncio.gather(rag_task, google_task, cofacts_task)
    
    all_api_data = google_data + cofacts_data
    
    return {
        "has_results": bool(rag_data) or bool(all_api_data),
        "rag_results": rag_data,
        "api_results": all_api_data
    }
