import asyncio

from google.api_core.exceptions import NotFound
from google.cloud import storage

from app.core.config import GCP_PROJECT_ID, GCS_MEDIA_BUCKET

# 模組載入時初始化一次，避免每次上傳重複建立連線（仿照 line_webhook.py 的 _tasks_client 模式）。
_storage_client = storage.Client(project=GCP_PROJECT_ID)

_MIME_EXT_MAP = {
    "image/jpeg": "jpg",
    "image/png": "png",
    "image/webp": "webp",
    "audio/m4a": "m4a",
    "audio/mp4": "m4a",
    "audio/mpeg": "mp3",
    "audio/wav": "wav",
    "audio/ogg": "ogg",
    "audio/aac": "aac",
    "audio/flac": "flac",
    "video/mp4": "mp4",
}


def _object_name(message_id: str, mime_type: str) -> str:
    ext = _MIME_EXT_MAP.get(mime_type, "bin")
    return f"line-media/{message_id}.{ext}"


async def upload_media(file_bytes: bytes, mime_type: str, message_id: str) -> str:
    """上傳 LINE 媒體 bytes 至 GCS，回傳 gs:// URI 供 Gemini Part.from_uri() 使用。
    message_id 已是 worker.py 用來防重複的唯一鍵，重複上傳同一物件是安全的 idempotent overwrite。
    失敗時直接拋出例外，不吞掉——由呼叫端（line_webhook.py）決定如何回應使用者。
    物件清理交給 bucket 的 lifecycle rule（1 天後自動刪除），這裡不做 explicit delete。
    """
    object_name = _object_name(message_id, mime_type)

    def _upload():
        bucket = _storage_client.bucket(GCS_MEDIA_BUCKET)
        blob = bucket.blob(object_name)
        blob.upload_from_string(file_bytes, content_type=mime_type, timeout=10)

    await asyncio.wait_for(asyncio.to_thread(_upload), timeout=12.0)
    return f"gs://{GCS_MEDIA_BUCKET}/{object_name}"


# Group text copies share the media bucket, so its lifecycle rule (delete at age 1 day,
# applied to the whole bucket) expires them too. Both calls run inside the webhook
# request, so they are bounded tightly: a slow GCS call must not hold the reply token.
_GROUP_TEXT_PREFIX = "group-text"
_GROUP_TEXT_TIMEOUT_SECONDS = 3.0


def _group_text_object_name(chat_id: str, message_id: str) -> str:
    return f"{_GROUP_TEXT_PREFIX}/{chat_id}/{message_id}.txt"


async def save_group_text(chat_id: str, message_id: str, text: str) -> None:
    """Keep a copy of a group/room text message so a later quote-reply + @mention can verify it.

    A quote-reply event carries only quotedMessageId, and LINE has no API that returns a
    text message's content by ID, so the webhook's own copy is the only way to recover it.
    Only the text is stored -- not the sender -- under the chat's own prefix, so a lookup
    can never return text from a different group.

    Best effort: failures are logged and swallowed. A missing copy only means a later
    quote-reply falls back to asking the user to send the text directly.
    """
    object_name = _group_text_object_name(chat_id, message_id)

    def _upload():
        blob = _storage_client.bucket(GCS_MEDIA_BUCKET).blob(object_name)
        blob.upload_from_string(
            text, content_type="text/plain; charset=utf-8", timeout=_GROUP_TEXT_TIMEOUT_SECONDS
        )

    try:
        await asyncio.wait_for(asyncio.to_thread(_upload), timeout=_GROUP_TEXT_TIMEOUT_SECONDS + 1)
    except Exception as e:
        print(f"[GROUP TEXT SAVE ERROR] {type(e).__name__}: {e}")


async def load_group_text(chat_id: str, message_id: str) -> str | None:
    """Return the stored copy of a group/room text message, or None when there is none.

    None covers every miss the caller cannot act on differently: never stored (too short,
    sent before this feature or before the bot joined), already expired, or GCS failing.
    """
    object_name = _group_text_object_name(chat_id, message_id)

    def _download() -> str:
        blob = _storage_client.bucket(GCS_MEDIA_BUCKET).blob(object_name)
        return blob.download_as_text(encoding="utf-8", timeout=_GROUP_TEXT_TIMEOUT_SECONDS)

    try:
        return await asyncio.wait_for(
            asyncio.to_thread(_download), timeout=_GROUP_TEXT_TIMEOUT_SECONDS + 1
        )
    except NotFound:
        return None
    except Exception as e:
        print(f"[GROUP TEXT LOAD ERROR] {type(e).__name__}: {e}")
        return None
