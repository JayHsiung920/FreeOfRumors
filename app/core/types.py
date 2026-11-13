from datetime import datetime
from typing import Literal
from typing_extensions import TypedDict


class KnowledgeBaseResult(TypedDict):
    text:        str
    source:      str
    source_url:  str
    verdict:     str
    similarity:  float


class ApiResult(TypedDict):
    source:      str
    source_url:  str
    claim:       str
    verdict:     str
    publisher:   str


class VerificationContext(TypedDict):
    rag_results:  list[KnowledgeBaseResult]
    api_results:  list[ApiResult]
    has_results:  bool


class CleanedInput(TypedDict):
    line_user_id:    str
    message_id:      str | None
    input_type:      Literal["text", "image", "voice", "url"]
    cleaned_text:    str
    source_url:      str | None
    original_length: int
    truncated:       bool


class AssessmentResult(TypedDict):
    risk_score:         int
    verdict_label:      Literal["高風險", "中風險", "低風險", "無法判斷"]
    ai_summary:         str
    extracted_keywords: list[str]
    risk_warning:       str
    rag_source_urls:    list[str]
    confidence:         Literal["high", "medium", "low"]
    fallback_used:      bool


class RequestMeta(TypedDict, total=False):
    """Where a check came from and how long it took; stored next to the Chat_Logs row.

    All keys are optional: a task queued by an older revision carries none of them, and every
    one is nullable in the database.
    """
    source_type: str | None      # "user" (one-on-one) | "group" | "room"
    chat_id:     str | None      # group/room ID; None in a one-on-one chat
    message_at:  datetime | None  # when LINE says the user sent the message that triggered this
    total_ms:    int | None      # message_at -> result pushed (includes cold starts and queueing)
    worker_ms:   int | None      # worker started -> result pushed
