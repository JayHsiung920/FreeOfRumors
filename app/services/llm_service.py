import json
import re
import asyncio

from google import genai
from google.genai import types as genai_types

from app.core.config import GCP_PROJECT_ID, GEMINI_LOCATION, GEMINI_MODEL
from app.core.types import (
    AssessmentResult,
    CleanedInput,
    VerificationContext,
)

# gemini-3.x is served only from Vertex AI's "global" location. The google-genai client
# carries its own location, so this does not touch vertexai.init(), which the embedding
# service keeps on VERTEX_AI_LOCATION.
_client = genai.Client(vertexai=True, project=GCP_PROJECT_ID or None, location=GEMINI_LOCATION)

# 各評分維度的加權比例，總和為 1.0。
# 權重排序（source_credibility ≈ factual_accuracy > logical_consistency > timeliness）
# 參考 NewsGuard、MBFC 等機構的可信度評估方法論判斷各維度的相對重要性，
# 數值由此排序以專家判斷方式設定，並非引用特定論文的固定權重。
_WEIGHTS = {
    "source_credibility": 0.35,
    "factual_accuracy":   0.35,
    "logical_consistency": 0.2,
    "timeliness":          0.1,
}

# 定義 LLM 必須回傳的 JSON 結構。
# 搭配 response_mime_type="application/json" 確保回應可被 json.loads() 解析。
_OUTPUT_SCHEMA = {
    "scores": {
        "source_credibility":  "<int 0-100>",
        "factual_accuracy":    "<int 0-100>",
        "logical_consistency": "<int 0-100>",
        "timeliness":          "<int 0-100>",
    },
    "verdict_label":      "高風險 | 中風險 | 低風險 | 無法判斷",
    "ai_summary":         "<2-3句繁體中文查核總結>",
    "extracted_keywords": ["最多5個關鍵詞"],
    "risk_warning":       "<若判定為謠言則依格式生成警語，否則為空字串 \"\">",
    "confidence":         "high | medium | low",
}

_SYSTEM_PROMPT = """\
你是一位專業的台灣事實查核 AI。分析使用者傳入的訊息，判斷其可信度，並輸出結構化的查核結果。

評分維度（各給 0–100 分）：
- source_credibility：有無可信來源明確反駁或支持（0=已知假訊息，100=多方權威來源確認為真）
- factual_accuracy：內容是否違反已知事實或科學共識
- logical_consistency：訊息內部是否自相矛盾或誇大
- timeliness：是否用過期資訊製造錯誤印象

ai_summary 撰寫規則：
- 繁體中文，2–3 句
- 第一句：查核結論（是否可信）
- 第二句：主要判斷依據
- 第三句（選填）：使用者應注意的事
- 語氣客觀，避免聳動，寫給一般民眾看

ai_summary 範例：
「此訊息與多個查核機構的結論相符，屬於已知不實謠言。根據衛福部資料，所謂『喝鹽水可殺菌』並無科學根據，長期飲用反而有害健康。建議不要轉傳，並向親友說明正確資訊。」

risk_warning 撰寫規則：
- 僅當內容判定為謠言時撰寫，否則輸出空字串 ""
- 固定格式：「⚠️ 提醒您留意，此為{描述}謠言，請勿{轉傳/轉發/繼續轉傳}以免{後果}。」
- {描述}：依該謠言的性質簡短描述（例如散播動機、出現時機、造謠手法），非制式分類標籤
- {後果}：依該謠言可能造成的實際危害簡短描述，避免空泛用詞
- 繁體中文，整句不超過 40 字

risk_warning 範例：
「⚠️ 提醒您留意，此為刻意引發民眾恐慌之交通謠言，請勿繼續轉傳以免造成誤導。」
「⚠️ 提醒您留意，此為每年特定時期重複出現之舊謠言，請勿轉發以免親友受騙。」

嚴格只輸出 JSON，不加任何其他文字。"""

_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "scores": {
            "type": "object",
            "properties": {
                "source_credibility": {"type": "integer"},
                "factual_accuracy":   {"type": "integer"},
                "logical_consistency":{"type": "integer"},
                "timeliness":         {"type": "integer"},
            },
            "required": ["source_credibility", "factual_accuracy", "logical_consistency", "timeliness"],
        },
        "verdict_label": {
            "type": "string",
            "enum": ["高風險", "中風險", "低風險", "無法判斷"],
        },
        "ai_summary":         {"type": "string"},
        "extracted_keywords": {"type": "array", "items": {"type": "string"}},
        "risk_warning":       {"type": "string"},
        "confidence": {
            "type": "string",
            "enum": ["high", "medium", "low"],
        },
    },
    "required": ["scores", "verdict_label", "ai_summary", "extracted_keywords", "risk_warning", "confidence"],
}

# No tools are passed, so automatic function calling is off; leaving it on only logs a
# warning on every call.
_NO_AFC = genai_types.AutomaticFunctionCallingConfig(disable=True)

_generation_configs = [
    genai_types.GenerateContentConfig(
        system_instruction=_SYSTEM_PROMPT,
        temperature=t,
        response_mime_type="application/json",
        response_schema=_RESPONSE_SCHEMA,
        automatic_function_calling=_NO_AFC,
    )
    for t in (0, 0.3, 0.7)
]

# 媒體文字提取用獨立設定，不帶 system_instruction，
# 避免查核用的 system prompt 干擾 OCR / 轉譯的輸出格式。
_extract_config = genai_types.GenerateContentConfig(automatic_function_calling=_NO_AFC)

_EXTRACT_PROMPT = (
    "請從這個媒體內容中提取所有文字資訊（圖片 OCR、語音逐字稿、影片字幕）。"
    "若媒體無文字，請描述主要視覺或聲音內容。只輸出提取的純文字，不加任何說明。"
)


async def _generate(contents, config: genai_types.GenerateContentConfig) -> str:
    """Every Gemini call goes through here, so tests stub this one function."""
    response = await _client.aio.models.generate_content(
        model=GEMINI_MODEL, contents=contents, config=config
    )
    return response.text or ""


def _build_user_prompt(cleaned_input: CleanedInput, context: VerificationContext) -> str:
    lines: list[str] = []

    lines += ["【待查證訊息】", cleaned_input["cleaned_text"], ""]
    lines += ["【來源網址】", cleaned_input["source_url"] or "無", ""]

    if context["has_results"]:
        if context["rag_results"]:
            lines.append("【資料庫查詢結果】")
            for i, r in enumerate(context["rag_results"], 1):
                verdict = r["verdict"] or "未知"
                lines.append(
                    f"{i}. [{r['source']}] 相似度 {r['similarity']:.2f}"
                    f" ─ 「{r['text'][:100]}」→ 判定：{verdict}"
                )
                lines.append(f"   來源：{r['source_url']}")
            lines.append("")

        if context["api_results"]:
            lines.append("【即時查核結果】")
            for i, r in enumerate(context["api_results"], 1):
                lines.append(
                    f"{i}. [{r['source']}] 查核機構：{r['publisher']}"
                    f" ─ 聲明：「{r['claim'][:100]}」→ 判定：{r['verdict']}"
                )
                lines.append(f"   來源：{r['source_url']}")
            lines.append("")
    else:
        lines += [
            "【查核資料】",
            "目前無相關查核資料。",
            "注意：缺乏外部佐證時，除非訊息內容明顯違反已知科學事實，否則 confidence 必須設為 'low'。",
            "",
        ]

    lines += [
        "【輸出格式】",
        json.dumps(_OUTPUT_SCHEMA, ensure_ascii=False, indent=2),
    ]

    return "\n".join(lines)


def _calculate_risk_score(scores: dict) -> int:
    # 各維度分數代表「可信度」（高=真實），需反轉才能得到「風險分數」（高=危險）。
    credibility = round(sum(scores[dim] * w for dim, w in _WEIGHTS.items()))
    return 100 - credibility


# 0–30 → 低風險 ｜ 31–69 → 中風險 ｜ 70–100 → 高風險
def _resolve_verdict_label(risk_score: int) -> str:
    if risk_score >= 70:
        return "高風險"
    if risk_score >= 31:
        return "中風險"
    return "低風險"


def _collect_source_urls(context: VerificationContext) -> list[str]:
    seen: set[str] = set()
    urls: list[str] = []
    for r in [*context["rag_results"], *context["api_results"]]:
        url = r["source_url"]
        if url and url not in seen:
            seen.add(url)
            urls.append(url)
    return urls[:5]


def _parse_llm_response(raw: str, context: VerificationContext) -> AssessmentResult:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    data = json.loads(cleaned)
    scores = data["scores"]
    risk_score = _calculate_risk_score(scores)

    # LLM 給的 verdict_label 僅在「無法判斷」時採用，其餘一律由 risk_score 重新計算，
    # 確保標籤與分數一致，避免 LLM 幻覺導致標籤與數字矛盾。
    verdict_label = (
        "無法判斷"
        if data.get("verdict_label") == "無法判斷"
        else _resolve_verdict_label(risk_score)
    )

    return AssessmentResult(
        risk_score=risk_score,
        verdict_label=verdict_label,
        ai_summary=data["ai_summary"],
        extracted_keywords=data.get("extracted_keywords", [])[:5],
        risk_warning=data.get("risk_warning", ""),
        rag_source_urls=_collect_source_urls(context),
        confidence=data.get("confidence", "low"),
        fallback_used=False,
    )


def _fallback_result() -> AssessmentResult:
    return AssessmentResult(
        risk_score=-1,
        verdict_label="無法判斷",
        ai_summary=(
            "系統目前無法完成查核，請稍後再試。"
            "若此訊息涉及重要健康或安全資訊，建議向可信機構查證。"
        ),
        extracted_keywords=[],
        risk_warning="",
        rag_source_urls=[],
        confidence="low",
        fallback_used=True,
    )


async def extract_text_from_media(media: bytes | str, mime_type: str) -> str:
    """媒體文字提取（多媒體查核的第 1 次 Gemini 呼叫）。
    將圖片/語音/影片傳給 Gemini multimodal，取得純文字後
    再交由 get_verification_context + assess_claim 進行查核。
    media 可以是原始 bytes（TikTok 等 worker 內部下載的情況），
    也可以是 gs:// 開頭的 GCS URI（LINE 原生上傳，透過 storage_service 中轉，避免大檔案塞爆 Cloud Tasks payload）。
    失敗時回傳空字串，worker 會繼續以空的 cleaned_text 執行（最終觸發 fallback）。
    """
    if isinstance(media, str):
        print(f"[MEDIA] extract_text_from_media: mime={mime_type} source={media}")
        part = genai_types.Part.from_uri(file_uri=media, mime_type=mime_type)
    else:
        print(f"[MEDIA] extract_text_from_media: mime={mime_type} size={len(media)} bytes")
        part = genai_types.Part.from_bytes(data=media, mime_type=mime_type)
    try:
        text = await asyncio.wait_for(
            _generate([_EXTRACT_PROMPT, part], _extract_config), timeout=120.0
        )
        return text.strip()
    except Exception as e:
        print(f"[MEDIA ERROR] {type(e).__name__}: {e}")
        return ""


async def assess_claim(
    cleaned_input: CleanedInput,
    context: VerificationContext,
) -> AssessmentResult:
    if not cleaned_input["cleaned_text"].strip():
        return _fallback_result()

    user_prompt = _build_user_prompt(cleaned_input, context)

    for attempt, config in enumerate(_generation_configs):
        raw_text = ""
        try:
            raw_text = await asyncio.wait_for(_generate(user_prompt, config), timeout=30.0)
            return _parse_llm_response(raw_text, context)
        except Exception as e:
            print(f"[LLM ERROR] attempt {attempt}: {type(e).__name__}: {e}")
            if raw_text:
                print(f"[LLM RAW] {raw_text[:500]}")
            if attempt < 2:
                await asyncio.sleep(2)

    return _fallback_result()
