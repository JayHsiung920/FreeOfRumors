import json
import asyncio
import hmac
import re
import time
from datetime import datetime, timezone

import httpx
from fastapi import APIRouter, Request, HTTPException, status
from sqlalchemy import select

from app.core.config import settings, GCP_PROJECT_ID, GCP_LOCATION, WORKER_SHARED_SECRET
from app.core.pending_state import clear_pending
from app.core.types import CleanedInput, AssessmentResult, RequestMeta
from app.services.rag_service import get_verification_context
from app.services.llm_service import assess_claim, extract_text_from_media
from app.services.preprocessing_service import extract_urls, fetch_webpage_text, fetch_tiktok_video
from models.database import async_session
from models.schemas import User, ChatLog, RiskAssessment

router = APIRouter()

_LINE_PUSH_URL = "https://api.line.me/v2/bot/message/push"

# LINE 回傳的查核結果前置 emoji，讓使用者一眼看出風險等級。
_VERDICT_EMOJI = {
    "高風險": "🔴",
    "中風險": "🟡",
    "低風險": "🟢",
    "無法判斷": "⚪",
}

# LLM 針對「高風險／中風險」判定，若因內容較模稜兩可而未生成 risk_warning，
# 用這裡的通用版本補上，確保只要判定為有風險，使用者一定會看到提醒。
_DEFAULT_RISK_WARNING = {
    "高風險": "⚠️ 提醒您留意，此訊息經查證風險偏高，請勿轉傳以免誤導他人。",
    "中風險": "⚠️ 提醒您留意，此訊息尚有疑慮未獲證實，請勿貿然轉傳以免造成誤導。",
}


def _format_result(result: AssessmentResult) -> str:
    """將 AssessmentResult 轉成使用者可讀的 LINE 訊息文字。"""
    emoji = _VERDICT_EMOJI.get(result["verdict_label"], "⚪")
    # 「無法判斷」時模型仍會為四個維度填數字、算出一個分數，但那個數字沒有意義，
    # 顯示出來會與標籤互相矛盾（例如「無法判斷」配「50 / 100」），因此不顯示。
    risk_score_line = (
        "風險分數：無法評估"
        if result["fallback_used"] or result["verdict_label"] == "無法判斷"
        else f"風險分數：{result['risk_score']} / 100"
    )
    lines = [
        f"【查核結果】{emoji} {result['verdict_label']}",
        risk_score_line,
        "",
        result["ai_summary"],
    ]
    if result["verdict_label"] in ("高風險", "中風險"):
        warning = result["risk_warning"] or _DEFAULT_RISK_WARNING[result["verdict_label"]]
        lines += ["", warning]
    if result["rag_source_urls"]:
        lines += ["", "📌 參考來源："]
        lines += result["rag_source_urls"]
    if result["confidence"] == "low":
        lines += ["", "⚠️ 此結果可信度較低，建議向可信機構進一步查證。"]
    if result["fallback_used"]:
        lines += ["", "⚠️ 系統目前無法完成完整查核，以上為初步判斷。"]
    return "\n".join(lines)


async def _push_line_message(line_user_id: str, text: str) -> None:
    """透過 LINE Push API 主動推送查核結果給使用者。
    Push API 不需要 reply_token，可在 webhook 回應後非同步呼叫。
    """
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {settings.LINE_CHANNEL_ACCESS_TOKEN}",
    }
    body = {
        "to": line_user_id,
        "messages": [{"type": "text", "text": text}],
    }
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(_LINE_PUSH_URL, headers=headers, json=body)
        if resp.status_code != 200:
            print(f"[PUSH ERROR] status={resp.status_code} body={resp.text}")


_SOURCE_TYPES = ("user", "group", "room")


def _request_meta(body: dict, push_target: str) -> RequestMeta:
    """Where the request came from and when LINE says it was sent, from the webhook's payload.

    Everything is optional and checked: a task queued by an older revision carries neither
    field, and nothing in a payload should be able to make the check itself fail.
    """
    source_type = body.get("source_type")
    if source_type not in _SOURCE_TYPES:
        source_type = None

    message_at = None
    stamp = body.get("event_timestamp_ms")
    if isinstance(stamp, (int, float)) and not isinstance(stamp, bool) and stamp > 0:
        try:
            message_at = datetime.fromtimestamp(stamp / 1000, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            message_at = None

    return {
        "source_type": source_type,
        # push_target is the group/room ID in a group and the user's own ID otherwise.
        "chat_id": push_target if source_type in ("group", "room") else None,
        "message_at": message_at,
    }


def _with_timing(meta: RequestMeta, started: float) -> RequestMeta:
    """Add the two durations, measured at the moment the result has been pushed.

    total_ms runs from LINE's own timestamp, so it includes everything the user waited for:
    LINE to our webhook (cold start included), the queue, and the check. worker_ms is just the
    check, which is what the "預估時間" in the acknowledgement should be calibrated against.
    """
    timed = dict(meta)
    timed["worker_ms"] = int((time.monotonic() - started) * 1000)
    message_at = meta.get("message_at")
    if message_at:
        timed["total_ms"] = max(0, int((datetime.now(timezone.utc) - message_at).total_seconds() * 1000))
    return timed  # type: ignore[return-value]


async def _save_to_db(
    line_user_id: str,
    cleaned_input: CleanedInput,
    result: AssessmentResult,
    meta: RequestMeta | None = None,
) -> None:
    """將查核結果寫入資料庫。
    User → ChatLog → RiskAssessment 三層關聯，若 user 不存在則自動建立。
    content 截斷至 255 字，避免超過 ChatLog.content 欄位長度限制。
    meta carries the source (one-on-one, group or room) and the timings; see RequestMeta.
    """
    meta = meta or {}
    async with async_session() as session:
        async with session.begin():
            user = (
                await session.execute(
                    select(User).where(User.line_user_id == line_user_id)
                )
            ).scalar_one_or_none()

            if not user:
                user = User(line_user_id=line_user_id)
                session.add(user)
                await session.flush()  # 取得 user.user_id 供後續使用

            log = ChatLog(
                user_id=user.user_id,
                message_id=cleaned_input.get("message_id"),
                input_type=cleaned_input["input_type"],
                content=cleaned_input["cleaned_text"],
                source_type=meta.get("source_type"),
                chat_id=meta.get("chat_id"),
                message_at=meta.get("message_at"),
                total_ms=meta.get("total_ms"),
                worker_ms=meta.get("worker_ms"),
            )
            session.add(log)
            await session.flush()  # 取得 log.log_id 供後續使用

            session.add(RiskAssessment(
                log_id=log.log_id,
                status="completed",
                risk_score=result["risk_score"],
                verdict_label=result["verdict_label"],
                ai_summary=result["ai_summary"],
                confidence=result["confidence"],
                extracted_keywords=result["extracted_keywords"],
                rag_source_urls=result["rag_source_urls"],
                fallback_used=result["fallback_used"],
            ))


# LLM prompt 中網頁內文的最大字元數，超過截斷，避免 prompt 過長影響回應品質與速度。
_MAX_WEBPAGE_CHARS = 2000

# 使用者輸入文字的最大長度，超過截斷後繼續處理。
_MAX_INPUT_CHARS = 1000


_TIKTOK_DOMAINS = ("tiktok.com", "vt.tiktok.com")


async def _handle_tiktok_url(cleaned_input: CleanedInput) -> CleanedInput:
    """若輸入文字含有 TikTok 連結，透過 TikWM API 下載影片並用 Gemini 提取內容。
    提取成功後以轉出文字取代 cleaned_text，讓後續 RAG + LLM 流程正常執行。
    """
    urls = extract_urls(cleaned_input["cleaned_text"])
    tiktok_url = next(
        (u for u in urls if any(d in u for d in _TIKTOK_DOMAINS)),
        None,
    )
    if not tiktok_url:
        return cleaned_input

    print(f"[WORKER] TikTok URL 偵測到，嘗試下載: {tiktok_url}")
    result = await fetch_tiktok_video(tiktok_url)
    if not result:
        print(f"[WORKER] TikTok 下載失敗，改以文字繼續查核")
        return cleaned_input

    print(f"[WORKER] TikTok 下載成功，影片大小: {len(result['file_bytes'])} bytes ({len(result['file_bytes']) // 1024} KB)")
    extracted = await extract_text_from_media(result["file_bytes"], result["mime_type"])
    if not extracted:
        print(f"[WORKER] Gemini 無法提取 TikTok 內容，改以文字繼續查核")
        return cleaned_input

    print(f"[WORKER] TikTok 內容提取成功（{len(extracted)} 字）")
    return {**cleaned_input, "cleaned_text": extracted, "source_url": None}


_URL_RE = re.compile(r"https?://\S+")

_UNREADABLE_PAGE_MESSAGE = (
    "⚠️ 這個網頁的內容無法自動讀取（可能需要登入，或網站阻擋了自動讀取）。\n"
    "請直接複製貼上文章的文字，我來幫您查證。"
)


def _has_text_besides_urls(text: str) -> bool:
    return bool(_URL_RE.sub("", text).strip())


async def _enrich_with_webpage(cleaned_input: CleanedInput) -> tuple[CleanedInput, bool]:
    """若輸入含有網址，抓取內容並附加至 cleaned_text，讓 LLM 有更完整的上下文。

    Returns the updated input and whether a URL was found but its page could not be read.
    """
    target_url = cleaned_input["source_url"]

    if not target_url:
        urls = extract_urls(cleaned_input["cleaned_text"])
        if urls:
            target_url = urls[0]
            cleaned_input = {**cleaned_input, "source_url": target_url}

    if not target_url:
        return cleaned_input, False

    webpage_text = await fetch_webpage_text(target_url)
    if webpage_text.startswith("無法讀取此網頁內容") or not webpage_text.strip():
        return cleaned_input, True

    truncated = webpage_text[:_MAX_WEBPAGE_CHARS]
    combined = f"{cleaned_input['cleaned_text']}\n\n{truncated}".strip()
    return {**cleaned_input, "cleaned_text": combined}, False


@router.post("/worker")
async def run_worker(request: Request):
    """Cloud Tasks 呼叫的查核 worker endpoint。

    完整查核流程（依序執行）：
    1. 多媒體輸入：呼叫 Gemini 提取文字（第 1 次 LLM 呼叫）
    2. URL 偵測：爬取網頁內文附加至 cleaned_text
    3. RAG 查詢：pgvector 相似度搜尋 + Google Fact Check API + Cofacts API
    4. LLM 評分：Gemini（GEMINI_MODEL）綜合判斷（第 2 次 LLM 呼叫，或文字的第 1 次）
    5. LINE Push：推送查核結果給使用者
    6. DB 寫入：記錄本次查核（失敗不影響回傳，避免阻塞使用者端）

    僅限 Cloud Tasks 呼叫：與 /callback 共用同一個 public Cloud Run service，
    IAM invoker 權限無法只鎖這一條路徑，改用共享密鑰 header 驗證呼叫來源。
    """
    secret = request.headers.get("X-Worker-Secret", "")
    if not WORKER_SHARED_SECRET or not hmac.compare_digest(secret, WORKER_SHARED_SECRET):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="unauthorized")

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="invalid payload")

    line_user_id: str = body.get("line_user_id", "")
    if not line_user_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="missing line_user_id")
    # 群組/多人聊天室觸發的查核，結果要推回原本的對話（groupId/roomId），
    # 而非私訊給觸發查核的個人；一對一聊天則沒有這個欄位，直接用 line_user_id。
    push_target: str = body.get("push_target") or line_user_id
    started = time.monotonic()
    meta = _request_meta(body, push_target)

    try:
        # 防重複：同一 message_id 若已存在 ChatLog，代表先前已處理過，直接略過。
        message_id = body.get("message_id")
        if message_id:
            async with async_session() as session:
                existing = (
                    await session.execute(
                        select(ChatLog).where(ChatLog.message_id == message_id)
                    )
                ).scalar_one_or_none()
            if existing:
                print(f"[WORKER] duplicate message_id={message_id}, skipping")
                return {"status": "ok", "skipped": True}

        cleaned_input: CleanedInput = {
            "line_user_id": line_user_id,
            "message_id": message_id,
            "input_type": body.get("input_type", "text"),
            "cleaned_text": body.get("cleaned_text", ""),
            "source_url": body.get("source_url"),
            "original_length": len(body.get("cleaned_text", "")),
            "truncated": False,
        }

        # 多媒體分流：圖片/語音/影片先透過 Gemini multimodal 提取文字，
        # 再以提取結果進入後續的 RAG + LLM 查核流程（共 2 次 Gemini 呼叫）。
        # 文字訊息直接跳過此段，只需 1 次 Gemini 呼叫。
        if cleaned_input["input_type"] != "text":
            media_gcs_uri: str = body.get("media_gcs_uri", "")
            mime_type: str = body.get("mime_type", "image/jpeg")
            if media_gcs_uri:
                extracted = await extract_text_from_media(media_gcs_uri, mime_type)
                if extracted:
                    cleaned_input = {**cleaned_input, "cleaned_text": extracted}

        # 超長截斷：使用者輸入或媒體提取文字超過上限時截斷，記錄截斷狀態供後續參考。
        if len(cleaned_input["cleaned_text"]) > _MAX_INPUT_CHARS:
            cleaned_input = {
                **cleaned_input,
                "cleaned_text": cleaned_input["cleaned_text"][:_MAX_INPUT_CHARS],
                "truncated": True,
            }

        # TikTok URL：下載影片並透過 Gemini 提取內容，取代 cleaned_text 進入查核流程。
        if cleaned_input["input_type"] == "text":
            cleaned_input = await _handle_tiktok_url(cleaned_input)

        # URL 爬取：若輸入含有網址，將網頁內文附加至 cleaned_text。
        cleaned_input, page_unreadable = await _enrich_with_webpage(cleaned_input)
        # A bare link whose page can't be read leaves nothing to check; ask for the text
        # instead of letting the model judge a URL alone.
        if page_unreadable and not _has_text_besides_urls(cleaned_input["cleaned_text"]):
            await _push_line_message(push_target, _UNREADABLE_PAGE_MESSAGE)
            return {"status": "ok"}

        context = await get_verification_context(cleaned_input["cleaned_text"])
        result = await assess_claim(cleaned_input, context)

        await _push_line_message(push_target, _format_result(result))
        meta = _with_timing(meta, started)

        # DB 寫入失敗不應影響使用者收到查核結果，因此用 try/except 隔離。
        try:
            await _save_to_db(line_user_id, cleaned_input, result, meta)
        except Exception as e:
            print(f"[DB ERROR] {e}")

    except Exception as e:
        print(f"[WORKER ERROR] {type(e).__name__}: {e}")
        try:
            await _push_line_message(
                push_target,
                "⚠️ 查核過程發生錯誤，請稍後再試。\n若問題持續發生，請聯繫管理員。",
            )
        except Exception:
            pass

    finally:
        # 不論成功、失敗、或上面的防重複略過，都要清除 pending 標記，
        # 讓這位使用者可以送下一次查核（見 app/core/pending_state.py）。
        clear_pending(line_user_id)

    return {"status": "ok"}
