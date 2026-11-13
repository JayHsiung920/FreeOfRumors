import os
import re
import time
import hmac
import hashlib
import base64
import json
import asyncio
from collections import deque
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, Request, Header, HTTPException, status
from google.cloud import tasks_v2

from app.core.config import settings, GCP_PROJECT_ID, GCP_LOCATION, WORKER_SHARED_SECRET
from app.core.pending_state import try_mark_pending, clear_pending
from app.services.preprocessing_service import fetch_trending_rumors
from app.services.storage_service import load_group_text, save_group_text, upload_media

router = APIRouter()

_CLOUD_TASKS_QUEUE = os.getenv("CLOUD_TASKS_QUEUE", "for-worker-queue")
_WORKER_URL = os.getenv("WORKER_URL", "")
_LINE_REPLY_URL = "https://api.line.me/v2/bot/message/reply"
# LINE 媒體下載端點，message_id 由事件物件提供。
_LINE_CONTENT_URL = "https://api-data.line.me/v2/bot/message/{message_id}/content"

# LINE 原生媒體訊息（image/audio/video）與對應 MIME Type 及 CleanedInput.input_type。
_SUPPORTED_MEDIA = {
    "image": ("image/jpeg", "image"),
    "audio": ("audio/m4a",  "voice"),
    "video": ("video/mp4",  "video"),
}

# 使用者主動上傳的檔案（file 類型訊息）：以副檔名判斷 MIME type。
# 僅支援 Gemini multimodal 可解析的音訊與圖片格式。
_FILE_MIME_MAP = {
    ".mp3":  ("audio/mpeg",  "voice"),
    ".m4a":  ("audio/m4a",   "voice"),
    ".wav":  ("audio/wav",   "voice"),
    ".ogg":  ("audio/ogg",   "voice"),
    ".aac":  ("audio/aac",   "voice"),
    ".flac": ("audio/flac",  "voice"),
    ".jpg":  ("image/jpeg",  "image"),
    ".jpeg": ("image/jpeg",  "image"),
    ".png":  ("image/png",   "image"),
    ".webp": ("image/webp",  "image"),
}

# Cloud Run 記憶體與處理時間的合理上限，非 Cloud Tasks payload 限制
# （媒體已改走 GCS 中轉，Cloud Tasks 只傳 gs:// 路徑，不受 ~1MB payload 限制）。
_MAX_FILE_BYTES = 50_000_000

# 讀取逾時放寬到 60 秒：httpx 的 read timeout 是「每一段 chunk」而非整體，但 50MB 的
# 影片在連線不穩時仍可能單段卡住，原本的 10 秒過緊。
_MEDIA_DOWNLOAD_TIMEOUT = httpx.Timeout(connect=10.0, read=60.0, write=30.0, pool=10.0)

# 收到請求當下即時估算處理時間（非查表固定值）：
# - video/voice：用 LINE webhook 事件本身附帶的 duration（毫秒）換算，收到事件就能拿到，不用等下載完檔案
# - image：無 duration 可用，OCR 耗時跟圖片大小關係不大，給固定值
# - file 類型上傳：無 duration，改用事件裡的 fileSize 換算
# _BASE_SECONDS 是 RAG 查詢 + LLM 評分的固定耗時；比例係數（RATIO）是粗估起點，
# 目前沒有實際正式環境數據校準，之後可比對 Cloud Run log 的實際耗時回頭調整。
_BASE_SECONDS = 15
_DURATION_RATIO = {"voice": 0.4, "video": 0.8}  # 每秒媒體長度，約再增加多少秒處理時間
_FILE_SIZE_RATIO_PER_MB = 2  # file 類型上傳沒有 duration，每 MB 約再增加多少秒


def _estimate_seconds(
    input_type: str,
    *,
    duration_ms: int | None = None,
    file_bytes: int | None = None,
) -> int:
    if input_type == "image":
        return _BASE_SECONDS + 8
    if input_type in _DURATION_RATIO and duration_ms:
        return round(_BASE_SECONDS + (duration_ms / 1000) * _DURATION_RATIO[input_type])
    if file_bytes:
        return round(_BASE_SECONDS + (file_bytes / 1_000_000) * _FILE_SIZE_RATIO_PER_MB)
    return _BASE_SECONDS


def _format_seconds(seconds: int) -> str:
    if seconds < 60:
        return f"{seconds} 秒"
    return f"{seconds // 60} 分 {seconds % 60} 秒" if seconds % 60 else f"{seconds // 60} 分"


def _format_estimate(seconds: int) -> str:
    low, high = round(seconds * 0.7), round(seconds * 1.4)
    return f"約 {_format_seconds(low)}–{_format_seconds(high)}"


def _processing_reply(input_type: str, **kwargs) -> str:
    estimate = _format_estimate(_estimate_seconds(input_type, **kwargs))
    return f"收到！正在為您查證，預估{estimate}，請稍候..."

# Cloud Tasks 客戶端在模組載入時初始化一次，避免每次請求重複建立。
_tasks_client = tasks_v2.CloudTasksClient()

# 每位使用者的節流狀態，只存在單一 Cloud Run instance 記憶體內（非跨 instance 精準同步）。
# 展覽規模小、流量低，記憶體內計數已足夠擋下手滑連點或惡搞灌訊息，避免浪費 LLM/GCS 成本。
_RATE_LIMIT_MAX = 5
_RATE_LIMIT_WINDOW_SECONDS = 60
_rate_limit_state: dict[str, deque[float]] = {}


def _check_rate_limit(user_id: str) -> bool:
    """回傳 True 表示可放行；False 表示已超過節流上限。"""
    now = time.monotonic()
    timestamps = _rate_limit_state.setdefault(user_id, deque())
    while timestamps and now - timestamps[0] > _RATE_LIMIT_WINDOW_SECONDS:
        timestamps.popleft()
    if len(timestamps) >= _RATE_LIMIT_MAX:
        return False
    timestamps.append(now)
    return True


_RATE_LIMIT_REPLY = (
    f"⚠️ 您在短時間內傳送過多查核請求，請稍後再試"
    f"（每 {_RATE_LIMIT_WINDOW_SECONDS} 秒最多 {_RATE_LIMIT_MAX} 次）。"
)

# 與 rate limiting 不同：擋的是「前一則還沒查完又送一次」，避免同一人的兩則查核同時
# 處理（浪費 Gemini/GCS 成本，且推播結果順序可能跟送出順序不一致）。
_PENDING_REPLY = "⚠️ 您有一則查核正在處理中，請稍候完成後再試。"

_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FFFF\U00002600-\U000027FF\U0000FE00-\U0000FE0F‍]+"
)
_URL_RE = re.compile(r'https?://\S+')
_MIN_TEXT_LEN = 10

# 需要登入才能讀取內容的社群媒體網域，爬取必定失敗，提前攔截給使用者明確提示。
# tiktok.com 已移除：透過 TikWM API 可下載公開影片，由 worker 處理。
# youtube.com / youtu.be：2026-08-03 實測 yt-dlp 從 Cloud Run 下載幾乎必然被 YouTube
# 機器人偵測擋下（"Sign in to confirm you're not a bot"，不分 Shorts 或一般影片），
# 已嘗試接上 worker 處理後復原，維持攔截，之後若無新的繞過方法不用重新嘗試。
_UNSCRAPABLE_DOMAINS: frozenset[str] = frozenset({
    "instagram.com",
    "facebook.com",
    "fb.com",
    "twitter.com",
    "x.com",
    "threads.net",
    "youtube.com",
    "youtu.be",
})

# 圖文選單的「謠言趨勢」指令。由 webhook 自己回應（非 LINE 自動回應），因此需要
# 節流，且在群組中必須先通過 @ 提及檢查。
_TRENDING_KEYWORD = "了解最新謠言趨勢"

# 選單指令關鍵字：由 LINE 自動回應系統處理，webhook 收到後靜默跳過，避免雙重回覆。
_PASSTHROUGH_KEYWORDS: frozenset[str] = frozenset({
    "FOR 使用教學",
    "FOR使用教學",
    "個人對話教學",
    "群組對話教學",
    "USE",
    "查詢可疑圖片與影片",
    "如何查證語音訊息？",
})


def _strip_self_mentions(text: str, mentionees: list[dict]) -> str:
    """移除文字中 @ 到機器人自己的片段，保留其他內容（例如提及其他使用者的部分）。
    index/length 對照的是原始文字，故由後往前刪除，避免刪除時位置位移影響後續片段。
    """
    spans = sorted(((m["index"], m["index"] + m["length"]) for m in mentionees), reverse=True)
    for start, end in spans:
        text = text[:start] + text[end:]
    return text.strip()


def _check_text(text: str) -> str | None:
    """回傳錯誤提示字串；None 表示文字合法可送查核。"""
    stripped = text.strip()
    if not stripped:
        return "請傳送文字內容，我來幫您查證。"
    without_emoji = _EMOJI_RE.sub("", stripped).strip()
    if len(without_emoji) < _MIN_TEXT_LEN:
        return "訊息太短或僅含表情符號，請傳送較完整的內容（例如新聞標題或謠言全文）讓我查證。"
    return None


def _check_social_media_url(text: str) -> str | None:
    """若訊息主體是無法爬取的社群媒體網址，回傳提示字串；否則回傳 None。
    有足夠文字內容時（使用者附上說明文字）不攔截，繼續以文字內容查核。
    """
    urls = _URL_RE.findall(text)
    if not urls:
        return None

    has_unscrapable = False
    for url in urls:
        try:
            domain = urlparse(url).netloc.lower().removeprefix("www.")
            if domain in _UNSCRAPABLE_DOMAINS or any(domain.endswith("." + d) for d in _UNSCRAPABLE_DOMAINS):
                has_unscrapable = True
                break
        except Exception:
            pass

    if not has_unscrapable:
        return None

    text_only = _EMOJI_RE.sub("", _URL_RE.sub("", text)).strip()
    if len(text_only) < _MIN_TEXT_LEN:
        return (
            "⚠️ 此連結（Instagram / Facebook / X / YouTube 等）無法自動讀取內容。\n"
            "請直接複製貼上訊息或影片說明欄的文字，我來幫您查證。"
        )
    return None


async def _reply(reply_token: str, text: str) -> None:
    """使用 Reply API 立即回覆使用者。
    reply_token 只能使用一次，且有效期約 30 秒，務必在 webhook 處理期間呼叫。
    """
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {settings.LINE_CHANNEL_ACCESS_TOKEN}",
    }
    body = {
        "replyToken": reply_token,
        "messages": [{"type": "text", "text": text}],
    }
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(_LINE_REPLY_URL, headers=headers, json=body)
        if resp.status_code != 200:
            print(f"[REPLY ERROR] status={resp.status_code} body={resp.text}")


class MediaTooLarge(Exception):
    """媒體超過 _MAX_FILE_BYTES，下載中途即中止。"""

    def __init__(self, size_bytes: int):
        super().__init__(f"{size_bytes} bytes")
        self.size_bytes = size_bytes


async def _download_media(message_id: str) -> bytes:
    """從 LINE 伺服器下載媒體檔案（圖片/語音/影片）的原始 bytes。
    下載連結在事件送達後有效，webhook 回應後仍可存取，但建議盡快下載。

    以串流方式讀取並在超過上限時立即中止：LINE 影片上限高於本服務的 50MB，
    整包讀進記憶體再檢查大小會讓 Cloud Run instance 有 OOM 風險。
    """
    url = _LINE_CONTENT_URL.format(message_id=message_id)
    headers = {"Authorization": f"Bearer {settings.LINE_CHANNEL_ACCESS_TOKEN}"}
    async with httpx.AsyncClient(timeout=_MEDIA_DOWNLOAD_TIMEOUT) as client:
        async with client.stream("GET", url, headers=headers) as response:
            response.raise_for_status()

            declared = response.headers.get("Content-Length")
            if declared and declared.isdigit() and int(declared) > _MAX_FILE_BYTES:
                raise MediaTooLarge(int(declared))

            buffer = bytearray()
            async for chunk in response.aiter_bytes():
                buffer.extend(chunk)
                if len(buffer) > _MAX_FILE_BYTES:
                    raise MediaTooLarge(len(buffer))
            return bytes(buffer)


async def _download_or_report(reply_token: str, message_id: str) -> bytes | None:
    """下載媒體，失敗時直接回覆使用者並回傳 None。

    在此攔截而非讓例外往外拋，是因為 reply_token 只能用一次：例外一旦逃出去，
    使用者不但收不到查核結果，連「為什麼失敗」都不會知道。LINE 的內容有保留期限，
    過期後 Get Content API 會回 404，這是正常會發生的情況、不是異常。
    """
    try:
        return await _download_media(message_id)
    except MediaTooLarge as e:
        print(f"[DOWNLOAD] too large: {e.size_bytes} bytes")
        await _reply(reply_token, _TOO_LARGE_REPLY)
    except Exception as e:
        print(f"[DOWNLOAD ERROR] {type(e).__name__}: {e}")
        await _reply(reply_token, _DOWNLOAD_FAILED_REPLY)
    return None


_CONTENT_TYPE_TO_INPUT_TYPE = {"image": "image", "video": "video", "audio": "voice"}


async def _fetch_quoted_media(quoted_message_id: str) -> tuple[bytes, str, str] | None:
    """Fetch the quoted message's media via the Get Content API, so replying to an earlier
    image/video/audio with an @mention (or a plain reply in a one-on-one chat) verifies it,
    without the bot keeping any copy of the media.
    LINE has no API that reports the quoted message's type, so this simply tries the
    download: success means it was media; failure means it was text, or media LINE has
    already purged. The two cannot be told apart here -- the caller then tries the stored
    group text copy (load_group_text).
    Returns (bytes, mime_type, input_type), or None when nothing could be fetched.
    """
    url = _LINE_CONTENT_URL.format(message_id=quoted_message_id)
    headers = {"Authorization": f"Bearer {settings.LINE_CHANNEL_ACCESS_TOKEN}"}
    try:
        async with httpx.AsyncClient(timeout=_MEDIA_DOWNLOAD_TIMEOUT) as client:
            response = await client.get(url, headers=headers)
    except Exception as e:
        # 網路問題或逾時：跟「被回覆的是文字訊息」一樣當作查不到，讓呼叫端走既有的
        # 提示流程，而不是讓例外往外拋、把整批事件連帶打掉。
        print(f"[QUOTED MEDIA ERROR] {type(e).__name__}: {e}")
        return None
    if response.status_code != 200:
        return None
    if len(response.content) > _MAX_FILE_BYTES:
        print(f"[QUOTED MEDIA] too large: {len(response.content)} bytes")
        return None
    mime_type = response.headers.get("Content-Type", "")
    input_type = _CONTENT_TYPE_TO_INPUT_TYPE.get(mime_type.split("/")[0])
    if not input_type:
        return None
    return response.content, mime_type, input_type


async def _finish_media_dispatch(
    *,
    reply_token: str,
    user_id: str,
    push_target: str,
    message_id: str,
    media_bytes: bytes,
    mime_type: str,
    input_type: str,
    duration_ms: int | None = None,
    origin: dict | None = None,
) -> None:
    """媒體 bytes 到手後的共用收尾：pending 檢查 → 大小檢查 → GCS 上傳 → 回覆預估時間 → 派發查核任務。
    pending 標記在這裡統一處理（而非交給呼叫端）：只要沒有走到最後成功派發，都要清除標記，
    否則使用者會被鎖住到 pending 保險逾時（見 app/core/pending_state.py）才能再送查核。
    """
    if not try_mark_pending(user_id):
        await _reply(reply_token, _PENDING_REPLY)
        return
    if len(media_bytes) > _MAX_FILE_BYTES:
        await _reply(
            reply_token,
            f"⚠️ 檔案過大（{len(media_bytes) // 1024 // 1024} MB），請上傳 50 MB 以下的媒體。",
        )
        clear_pending(user_id)
        return
    try:
        gcs_uri = await upload_media(media_bytes, mime_type, message_id)
    except Exception as e:
        print(f"[GCS ERROR] {type(e).__name__}: {e}")
        await _reply(reply_token, "⚠️ 系統暫時無法處理您的檔案，請稍後再試。")
        clear_pending(user_id)
        return
    # 先派發再回覆：Cloud Tasks 建立只要幾百毫秒，遠在 reply_token 期限內，
    # 而這個順序讓派發失敗時還有 token 可以告訴使用者，不會讓人收到「查證中」
    # 之後永遠等不到結果、還被 pending 鎖住到保險逾時。
    try:
        await _dispatch_worker_task({
            "line_user_id": user_id,
            "push_target": push_target,
            "message_id": message_id,
            "input_type": input_type,
            "cleaned_text": "",
            "source_url": None,
            "media_gcs_uri": gcs_uri,
            "mime_type": mime_type,
            **(origin or {}),
        })
    except Exception as e:
        print(f"[DISPATCH ERROR] {type(e).__name__}: {e}")
        await _reply(reply_token, _DISPATCH_FAILED_REPLY)
        clear_pending(user_id)
        return

    await _reply(
        reply_token,
        _processing_reply(input_type, duration_ms=duration_ms, file_bytes=len(media_bytes)),
    )


# Shown when a quote-reply's target can be recovered neither as media nor as a stored group
# text. The causes cannot be told apart (expired copy, too short to have been stored, sent
# before the bot joined, or expired media), so the message covers each way forward.
_QUOTED_MESSAGE_UNAVAILABLE_REPLY = (
    "⚠️ 讀不到您回覆的那則訊息，可能已超過保存期限或內容太短。\n"
    "文字：請直接傳給我（群組中請和標註打在同一則訊息）。\n"
    "圖片／影片：請重新傳送（群組中傳送後，再回覆它並標註我）。"
)

_DISPATCH_FAILED_REPLY = "⚠️ 系統忙碌中，這次查證沒有送出，請稍後再試一次。"
_DOWNLOAD_FAILED_REPLY = "⚠️ 無法取得這個檔案，可能是訊息太舊或網路不穩，請重新傳一次。"
_TOO_LARGE_REPLY = "⚠️ 檔案過大（超過 50 MB），請上傳小一點的媒體。"


async def _dispatch_worker_task(payload: dict) -> None:
    """將查核任務派發至 Cloud Tasks queue。
    Cloud Tasks SDK 是同步的，透過 asyncio.to_thread 避免阻塞 event loop。
    payload 以 JSON 序列化後作為 HTTP request body 傳給 /worker endpoint。
    """
    def _create():
        parent = _tasks_client.queue_path(GCP_PROJECT_ID, GCP_LOCATION, _CLOUD_TASKS_QUEUE)
        task = {
            "http_request": {
                "http_method": tasks_v2.HttpMethod.POST,
                "url": f"{_WORKER_URL}/worker",
                "headers": {
                    "Content-Type": "application/json",
                    "X-Worker-Secret": WORKER_SHARED_SECRET,
                },
                "body": json.dumps(payload).encode(),
            }
        }
        _tasks_client.create_task(request={"parent": parent, "task": task})
    await asyncio.to_thread(_create)


@router.post("/callback")
async def callback(request: Request, x_line_signature: str = Header(None)):
    """接收 LINE Webhook 事件的主入口。

    處理流程：
    1. HMAC-SHA256 簽章驗證，確認請求來自 LINE 官方伺服器
    2. 解析事件列表，只處理 message 類型事件
    3. 文字訊息：直接派發至 Cloud Tasks
       媒體訊息（圖片/語音/影片）：先下載 bytes、上傳至 GCS 中轉後，只把 gs:// 路徑派發給 worker
    4. 所有訊息在派發前先回覆「查證中...」，讓使用者知道系統已收到（GCS 上傳失敗則改回錯誤訊息，不派發）

    群組／多人聊天室（source.type 為 group/room）行為與一對一聊天不同：
    - 文字訊息必須 @ 提及機器人本身才會觸發查核，避免把一般聊天內容誤判為查核請求
    - 圖片／語音／影片／檔案訊息無法附加 @ 提及（LINE 限制），群組內一律略過，請使用者改用一對一聊天查證
    - 查核結果推播回原本的群組／聊天室（push_target），而非私訊給觸發查核的個人

    Quote-reply + @mention verifies the quoted message itself:
    - Media (image/video/audio): fetched from LINE by quotedMessageId, no copy kept
      (see _fetch_quoted_media). Works in groups and one-on-one chats.
    - Group/room text: LINE has no API that returns a text message by ID, so every group
      text long enough to verify is copied to GCS as it arrives (save_group_text) and read
      back by quotedMessageId (load_group_text). Copies expire with the bucket's one-day
      lifecycle rule; the sender is not stored.
    """
    if not x_line_signature:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="缺少 X-Line-Signature 標頭",
        )

    body_bytes = await request.body()

    # 以 Channel Secret 作為 HMAC-SHA256 金鑰對 request body 計算簽章，
    # 與 LINE 傳入的 X-Line-Signature 比對，防止偽造請求。
    hash_raw = hmac.new(
        settings.LINE_CHANNEL_SECRET.encode("utf-8"),
        body_bytes,
        hashlib.sha256,
    ).digest()
    my_signature = base64.b64encode(hash_raw).decode("utf-8")

    if my_signature != x_line_signature:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="簽章驗證失敗",
        )

    data = json.loads(body_bytes)
    events = data.get("events", [])

    for event in events:
        # 每個事件各自隔離：一則事件處理失敗（LINE 內容過期、Cloud Tasks 暫時不可用、
        # 缺少預期欄位）不應該讓同一批次的其他事件跟著不被處理，也不該讓 /callback
        # 回 500——那會讓使用者連一則錯誤訊息都收不到。
        try:
            await _handle_event(event)
        except Exception as e:
            print(f"[EVENT ERROR] {type(e).__name__}: {e}")

    return "OK"


async def _handle_event(event: dict) -> None:
    if event.get("type") != "message":
        return

    source = event.get("source", {})
    source_type = source.get("type")  # "user" | "group" | "room"
    # 群組/多人聊天室查核結果要推回原本的對話，不是私訊給個人。
    push_target = source.get("groupId") or source.get("roomId") or source.get("userId")
    # userId 在使用者尚未同意官方帳號使用條款時可能不存在；節流與 pending 需要一個
    # 穩定的鍵，退而用 push_target，兩者都沒有就無從追蹤，直接略過。
    user_id = source.get("userId") or push_target
    reply_token = event.get("replyToken")
    if not user_id or not reply_token:
        print(f"[EVENT] skipped: missing userId/replyToken (source_type={source_type})")
        return

    message = event.get("message", {})
    message_type = message.get("type")
    # Where the request came from and when LINE says it was sent. The worker stores both next
    # to the check; the timestamp is LINE's, so it also covers a cold start on our side.
    origin = {"source_type": source_type, "event_timestamp_ms": event.get("timestamp")}

    if message_type == "text":
        user_query = message.get("text", "")
        if user_query.strip() in _PASSTHROUGH_KEYWORDS:
            return

        if source_type in ("group", "room"):
            # 群組內只有 @ 提及機器人才觸發查核，避免把一般聊天內容誤判為查核請求。
            self_mentions = [
                m for m in message.get("mention", {}).get("mentionees", [])
                if m.get("isSelf")
            ]
            if not self_mentions:
                # Stay silent, but keep a copy of anything long enough to verify, so a later
                # quote-reply + @mention can check it (see save_group_text).
                if _check_text(user_query) is None:
                    await save_group_text(push_target, message["id"], user_query)
                return
            user_query = _strip_self_mentions(user_query, self_mentions)

        # 謠言趨勢：必須放在群組 mention 檢查「之後」，否則群組裡任何人打這幾個字都會
        # 讓機器人主動回話，違反「群組內只有 @ 才回應」的設計。也要計入節流——它會對外
        # 做兩次網頁抓取（各 15 秒逾時），不設限等於開放濫用，也可能拖過 reply_token 期限。
        if user_query.strip() == _TRENDING_KEYWORD:
            if not _check_rate_limit(user_id):
                await _reply(reply_token, _RATE_LIMIT_REPLY)
                return
            await _reply(reply_token, await fetch_trending_rumors())
            return

        # Quote-reply verifies the quoted message: media is fetched from LINE, group text is
        # read back from the copy saved when it arrived. See the callback docstring.
        quoted_message_id = message.get("quotedMessageId")
        if quoted_message_id:
            quoted_media = await _fetch_quoted_media(quoted_message_id)
            if quoted_media:
                if not _check_rate_limit(user_id):
                    await _reply(reply_token, _RATE_LIMIT_REPLY)
                    return
                media_bytes, mime_type, input_type = quoted_media
                # worker.py 用 message_id 判斷重複、GCS 物件名稱也用它命名，必須用「這次
                # 回覆/tag 訊息本身」的 ID，不能用 quoted_message_id——否則同一張圖被
                # 查過一次後，之後任何人回覆同一張圖再查證都會被 worker 的防重複機制
                # 誤判成「已處理過」而靜默略過，永遠收不到回覆。
                await _finish_media_dispatch(
                    reply_token=reply_token,
                    user_id=user_id,
                    push_target=push_target,
                    message_id=message["id"],
                    media_bytes=media_bytes,
                    mime_type=mime_type,
                    input_type=input_type,
                    origin=origin,
                )
                return
            quoted_text = None
            if source_type in ("group", "room"):
                quoted_text = await load_group_text(push_target, quoted_message_id)
            if quoted_text:
                # The claim to verify is the quoted message. Whatever was typed next to the
                # mention is usually a question about it ("這是真的嗎？"), not the claim.
                user_query = quoted_text
            elif _check_text(user_query):
                await _reply(reply_token, _QUOTED_MESSAGE_UNAVAILABLE_REPLY)
                return
            # Otherwise the user typed enough text of their own: verify that, as before.

        social_err = _check_social_media_url(user_query)
        if social_err:
            await _reply(reply_token, social_err)
            return
        err = _check_text(user_query)
        if err:
            await _reply(reply_token, err)
            return
        if not _check_rate_limit(user_id):
            await _reply(reply_token, _RATE_LIMIT_REPLY)
            return
        if not try_mark_pending(user_id):
            await _reply(reply_token, _PENDING_REPLY)
            return

        # 先派發再回覆，理由同 _finish_media_dispatch：派發失敗時還有 reply_token
        # 可以告知使用者，不會讓人收到「查證中」卻永遠等不到結果。
        try:
            await _dispatch_worker_task({
                "line_user_id": user_id,
                "push_target": push_target,
                "message_id": message["id"],
                "input_type": "text",
                "cleaned_text": user_query,
                "source_url": None,
                **origin,
            })
        except Exception as e:
            print(f"[DISPATCH ERROR] {type(e).__name__}: {e}")
            await _reply(reply_token, _DISPATCH_FAILED_REPLY)
            clear_pending(user_id)
            return
        await _reply(reply_token, _processing_reply("text"))

    elif message_type in _SUPPORTED_MEDIA:
        if source_type in ("group", "room"):
            # 圖片/語音/影片無法附加 @ 提及，群組內暫不支援媒體查證，請使用者改用一對一聊天。
            return
        if not _check_rate_limit(user_id):
            await _reply(reply_token, _RATE_LIMIT_REPLY)
            return
        message_id = message["id"]
        mime_type, input_type = _SUPPORTED_MEDIA[message_type]
        media_bytes = await _download_or_report(reply_token, message_id)
        if media_bytes is None:
            return
        await _finish_media_dispatch(
            reply_token=reply_token,
            user_id=user_id,
            push_target=push_target,
            message_id=message_id,
            media_bytes=media_bytes,
            mime_type=mime_type,
            input_type=input_type,
            duration_ms=message.get("duration"),
            origin=origin,
        )

    elif message_type == "file":
        if source_type in ("group", "room"):
            # 檔案訊息無法附加 @ 提及，群組內暫不支援，請使用者改用一對一聊天。
            return
        if not _check_rate_limit(user_id):
            await _reply(reply_token, _RATE_LIMIT_REPLY)
            return

        file_name = message.get("fileName", "")
        file_size = message.get("fileSize", 0)
        ext = os.path.splitext(file_name)[1].lower()
        file_info = _FILE_MIME_MAP.get(ext)

        if not file_info:
            await _reply(
                reply_token,
                f"⚠️ 不支援「{ext or '此'}」格式。\n"
                "目前支援：圖片（JPG / PNG / WebP）、音訊（MP3 / M4A / WAV / OGG）。",
            )
            return
        # 事件本身就帶 fileSize，先擋掉再下載，省下一趟大檔傳輸。
        if file_size > _MAX_FILE_BYTES:
            await _reply(reply_token, _TOO_LARGE_REPLY)
            return

        message_id = message["id"]
        mime_type, input_type = file_info
        media_bytes = await _download_or_report(reply_token, message_id)
        if media_bytes is None:
            return
        # 與媒體訊息共用同一條收尾路徑（pending 標記、GCS 上傳、派發、錯誤處理），
        # 避免兩處邏輯日後各自改壞——這正是 2026-08 抽出 _finish_media_dispatch 的原因。
        await _finish_media_dispatch(
            reply_token=reply_token,
            user_id=user_id,
            push_target=push_target,
            message_id=message_id,
            media_bytes=media_bytes,
            mime_type=mime_type,
            input_type=input_type,
            origin=origin,
        )

    else:
        print(f"⚠️ 收到不支援的訊息格式: {message_type}")
