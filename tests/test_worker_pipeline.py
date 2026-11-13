"""Worker pipeline tests: /worker's end-to-end wiring, mocked at its external boundaries.

worker.py has never had test coverage even though it's where every input type converges
(text, media, TikTok, overlong input) before reaching RAG + LLM, and where the failure
handling that keeps a user from being silently dropped actually lives (top-level
try/except/finally, DB-write isolation, pending-state cleanup). This file exercises that
wiring without a live LINE channel, Vertex AI credentials, or a real database:
get_verification_context / assess_claim / extract_text_from_media / the LINE push call are
all stubbed, and the DB session is a small in-memory fake that mimics just enough of
SQLAlchemy's async session API (add/flush/execute/begin) to prove _save_to_db links
User -> ChatLog -> RiskAssessment correctly.

    python3 tests/test_worker_pipeline.py      # standalone
    python3 -m pytest tests/ -v                # with pytest installed
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import HTTPException  # noqa: E402

import app.worker as worker  # noqa: E402
from app.core.pending_state import _pending_since, clear_pending  # noqa: E402
from models.schemas import ChatLog, RiskAssessment, User  # noqa: E402


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeRequest:
    """Stands in for FastAPI's Request: only .headers and async .json() are used."""

    def __init__(self, body: dict, headers: dict | None = None):
        self._body = body
        self.headers = headers or {}

    async def json(self):
        return self._body


class FakeAsyncCM:
    def __init__(self, value):
        self._value = value

    async def __aenter__(self):
        return self._value

    async def __aexit__(self, *exc):
        return False


class FakeScalarResult:
    def __init__(self, value):
        self._value = value

    def scalar_one_or_none(self):
        return self._value


class FakeSession:
    """Enough of AsyncSession to drive _save_to_db without a database.

    execute_results is consumed in call order: the first .execute() (the User lookup) gets
    the first entry, and so on. flush() assigns fake autoincrement ids to whatever was
    add()-ed since the last flush, mirroring what a real session does after INSERT.
    """

    def __init__(self, execute_results: list):
        self._execute_results = list(execute_results)
        self.added: list = []
        self.history: list = []  # everything ever add()-ed, survives flush() for assertions
        self._next_id = 1

    async def execute(self, *args, **kwargs):
        return self._execute_results.pop(0)

    def add(self, obj):
        self.added.append(obj)
        self.history.append(obj)

    async def flush(self):
        for obj in self.added:
            if isinstance(obj, User) and obj.user_id is None:
                obj.user_id = self._next_id
                self._next_id += 1
            elif isinstance(obj, ChatLog) and obj.log_id is None:
                obj.log_id = self._next_id
                self._next_id += 1
        self.added.clear()

    def begin(self):
        return FakeAsyncCM(self)


def fake_async_session_factory(session: FakeSession):
    return lambda: FakeAsyncCM(session)


class PushRecorder:
    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    async def push(self, push_target, text):
        self.calls.append((push_target, text))


_RESULT_TEMPLATE = {
    "risk_score": 80,
    "verdict_label": "高風險",
    "ai_summary": "測試摘要",
    "extracted_keywords": ["關鍵詞"],
    "risk_warning": "⚠️ 提醒您留意，此為測試謠言，請勿轉傳以免造成誤導。",
    "rag_source_urls": ["https://example.com/a"],
    "confidence": "high",
    "fallback_used": False,
}


def _context():
    return {"has_results": True, "rag_results": [], "api_results": []}


async def _ok_context(text):
    """Stand-in for get_verification_context: must be a coroutine function, since
    run_worker does `await get_verification_context(...)` -- a plain lambda returning a
    dict would blow up on the await, not on the assertion, and mask what's under test."""
    return _context()


async def _ok_assess(cleaned_input, context):
    """Stand-in for assess_claim; see _ok_context for why this must be async."""
    return dict(_RESULT_TEMPLATE)


async def _noop_save(*args, **kwargs):
    """Stand-in for _save_to_db; run_worker awaits it too, so it must be a coroutine."""
    return None


def _patch(monkeypatch: dict, **updates):
    """Apply updates to worker's module namespace, remembering originals in monkeypatch."""
    for name, value in updates.items():
        monkeypatch[name] = getattr(worker, name)
        setattr(worker, name, value)


def _restore(monkeypatch: dict):
    for name, value in monkeypatch.items():
        setattr(worker, name, value)


# ---------------------------------------------------------------------------
# Auth / input validation (raised before the try/except, so they propagate)
# ---------------------------------------------------------------------------

async def test_worker_rejects_missing_secret():
    saved = {}
    _patch(saved, WORKER_SHARED_SECRET="s3cr3t")
    try:
        req = FakeRequest({"line_user_id": "U1"}, headers={})
        try:
            await worker.run_worker(req)
            assert False, "should have raised"
        except HTTPException as e:
            assert e.status_code == 401, e.status_code
    finally:
        _restore(saved)


async def test_worker_rejects_wrong_secret():
    saved = {}
    _patch(saved, WORKER_SHARED_SECRET="s3cr3t")
    try:
        req = FakeRequest({"line_user_id": "U1"}, headers={"X-Worker-Secret": "wrong"})
        try:
            await worker.run_worker(req)
            assert False, "should have raised"
        except HTTPException as e:
            assert e.status_code == 401, e.status_code
    finally:
        _restore(saved)


async def test_worker_rejects_missing_line_user_id():
    saved = {}
    _patch(saved, WORKER_SHARED_SECRET="s3cr3t")
    try:
        req = FakeRequest({}, headers={"X-Worker-Secret": "s3cr3t"})
        try:
            await worker.run_worker(req)
            assert False, "should have raised"
        except HTTPException as e:
            assert e.status_code == 400, e.status_code
    finally:
        _restore(saved)


# ---------------------------------------------------------------------------
# Pipeline behaviour past auth
# ---------------------------------------------------------------------------

async def test_worker_skips_duplicate_message_id_and_clears_pending():
    """message_id already in Chat_Logs -> skip without touching RAG/LLM/push."""
    rec = PushRecorder()
    called = []
    session = FakeSession(execute_results=[FakeScalarResult(ChatLog(log_id=1))])
    saved = {}
    _patch(
        saved,
        WORKER_SHARED_SECRET="s3cr3t",
        async_session=fake_async_session_factory(session),
        _push_line_message=rec.push,
        assess_claim=lambda *a, **k: called.append("assess") or _RESULT_TEMPLATE,
    )
    clear_pending("U_DUP")
    try:
        req = FakeRequest(
            {"line_user_id": "U_DUP", "message_id": "M1", "cleaned_text": "some text"},
            headers={"X-Worker-Secret": "s3cr3t"},
        )
        resp = await worker.run_worker(req)
        assert resp == {"status": "ok", "skipped": True}, resp
        assert called == [], "assess_claim should not run for a duplicate"
        assert rec.calls == [], "no push for a duplicate"
        assert "U_DUP" not in _pending_since, "pending flag left set after dedupe skip"
    finally:
        _restore(saved)
        clear_pending("U_DUP")


async def test_worker_text_pipeline_pushes_formatted_result_and_saves():
    rec = PushRecorder()
    saved_calls = []

    async def fake_context(text):
        saved_calls.append(("context", text))
        return _context()

    async def fake_assess(cleaned_input, context):
        saved_calls.append(("assess", cleaned_input["cleaned_text"]))
        return dict(_RESULT_TEMPLATE)

    async def fake_save(line_user_id, cleaned_input, result, meta=None):
        saved_calls.append(("save", line_user_id))

    saved = {}
    session = FakeSession(execute_results=[FakeScalarResult(None)])
    _patch(
        saved,
        WORKER_SHARED_SECRET="s3cr3t",
        async_session=fake_async_session_factory(session),
        get_verification_context=fake_context,
        assess_claim=fake_assess,
        _push_line_message=rec.push,
        _save_to_db=fake_save,
    )
    clear_pending("U_OK")
    try:
        req = FakeRequest(
            {"line_user_id": "U_OK", "message_id": "M2", "cleaned_text": "打疫苗會導致不孕"},
            headers={"X-Worker-Secret": "s3cr3t"},
        )
        resp = await worker.run_worker(req)
        assert resp == {"status": "ok"}, resp
        assert ("context", "打疫苗會導致不孕") in saved_calls
        assert ("assess", "打疫苗會導致不孕") in saved_calls
        assert ("save", "U_OK") in saved_calls
        assert len(rec.calls) == 1
        push_target, text = rec.calls[0]
        assert push_target == "U_OK"
        assert "🔴 高風險" in text
        assert "風險分數：80 / 100" in text
        assert "提醒您留意" in text
        assert "https://example.com/a" in text
        assert "U_OK" not in _pending_since
    finally:
        _restore(saved)
        clear_pending("U_OK")


async def test_worker_group_push_target_used_instead_of_user_id():
    """Group-triggered checks must push to the group, not DM the triggering user."""
    rec = PushRecorder()
    session = FakeSession(execute_results=[FakeScalarResult(None)])
    saved = {}
    _patch(
        saved,
        WORKER_SHARED_SECRET="s3cr3t",
        async_session=fake_async_session_factory(session),
        get_verification_context=_ok_context,
        assess_claim=_ok_assess,
        _push_line_message=rec.push,
        _save_to_db=_noop_save,
    )
    clear_pending("U_TRIGGER")
    try:
        req = FakeRequest(
            {
                "line_user_id": "U_TRIGGER",
                "push_target": "G_ROOM",
                "message_id": "M3",
                "cleaned_text": "訊息內容",
            },
            headers={"X-Worker-Secret": "s3cr3t"},
        )
        await worker.run_worker(req)
        assert rec.calls[0][0] == "G_ROOM", rec.calls
    finally:
        _restore(saved)
        clear_pending("U_TRIGGER")


async def test_worker_media_input_extracts_text_before_verification():
    """Non-text input must go through extract_text_from_media before RAG/LLM see it."""
    seen_text = []
    rec = PushRecorder()
    session = FakeSession(execute_results=[FakeScalarResult(None)])
    saved = {}

    async def fake_extract(gcs_uri, mime_type):
        assert gcs_uri == "gs://bucket/x.jpg"
        assert mime_type == "image/jpeg"
        return "OCR 擷取出來的文字"

    async def fake_context(text):
        seen_text.append(text)
        return _context()

    _patch(
        saved,
        WORKER_SHARED_SECRET="s3cr3t",
        async_session=fake_async_session_factory(session),
        extract_text_from_media=fake_extract,
        get_verification_context=fake_context,
        assess_claim=_ok_assess,
        _push_line_message=rec.push,
        _save_to_db=_noop_save,
    )
    try:
        req = FakeRequest(
            {
                "line_user_id": "U_IMG",
                "message_id": "M4",
                "input_type": "image",
                "media_gcs_uri": "gs://bucket/x.jpg",
                "mime_type": "image/jpeg",
                "cleaned_text": "",
            },
            headers={"X-Worker-Secret": "s3cr3t"},
        )
        await worker.run_worker(req)
        assert seen_text == ["OCR 擷取出來的文字"], seen_text
    finally:
        _restore(saved)
        clear_pending("U_IMG")


async def test_worker_truncates_overlong_text_before_verification():
    seen_text = []
    rec = PushRecorder()
    session = FakeSession(execute_results=[FakeScalarResult(None)])
    saved = {}
    overlong = "字" * (worker._MAX_INPUT_CHARS + 500)

    async def fake_context(text):
        seen_text.append(text)
        return _context()

    _patch(
        saved,
        WORKER_SHARED_SECRET="s3cr3t",
        async_session=fake_async_session_factory(session),
        get_verification_context=fake_context,
        assess_claim=_ok_assess,
        _push_line_message=rec.push,
        _save_to_db=_noop_save,
    )
    try:
        req = FakeRequest(
            {"line_user_id": "U_LONG", "message_id": "M5", "cleaned_text": overlong},
            headers={"X-Worker-Secret": "s3cr3t"},
        )
        await worker.run_worker(req)
        assert len(seen_text[0]) == worker._MAX_INPUT_CHARS, len(seen_text[0])
    finally:
        _restore(saved)
        clear_pending("U_LONG")


async def test_worker_db_write_failure_does_not_block_push():
    """_save_to_db raising must not stop the user from getting their result."""
    rec = PushRecorder()
    saved = {}

    async def failing_save(*a, **k):
        raise RuntimeError("connection reset")

    _patch(
        saved,
        WORKER_SHARED_SECRET="s3cr3t",
        get_verification_context=_ok_context,
        assess_claim=_ok_assess,
        _push_line_message=rec.push,
        _save_to_db=failing_save,
    )
    try:
        req = FakeRequest(
            {"line_user_id": "U_DBFAIL", "cleaned_text": "測試文字內容"},
            headers={"X-Worker-Secret": "s3cr3t"},
        )
        resp = await worker.run_worker(req)
        assert resp == {"status": "ok"}, resp
        assert len(rec.calls) == 1, "user should still get the real result, not an error"
        assert "🔴" in rec.calls[0][1]
    finally:
        _restore(saved)
        clear_pending("U_DBFAIL")


async def test_worker_verification_failure_pushes_generic_error_and_clears_pending():
    """assess_claim blowing up must not leave the user with silence."""
    rec = PushRecorder()
    saved = {}

    async def failing_assess(cleaned_input, context):
        raise RuntimeError("Vertex AI unavailable")

    _patch(
        saved,
        WORKER_SHARED_SECRET="s3cr3t",
        get_verification_context=_ok_context,
        assess_claim=failing_assess,
        _push_line_message=rec.push,
    )
    clear_pending("U_CRASH")
    try:
        req = FakeRequest(
            {"line_user_id": "U_CRASH", "cleaned_text": "測試文字內容"},
            headers={"X-Worker-Secret": "s3cr3t"},
        )
        resp = await worker.run_worker(req)
        assert resp == {"status": "ok"}, resp
        assert len(rec.calls) == 1
        assert "發生錯誤" in rec.calls[0][1]
        assert "U_CRASH" not in _pending_since
    finally:
        _restore(saved)
        clear_pending("U_CRASH")


# ---------------------------------------------------------------------------
# Links: page text is appended; an unreadable bare link asks for the text instead
# ---------------------------------------------------------------------------

async def _unreadable_page(url):
    return "無法讀取此網頁內容 (錯誤: ConnectTimeout)"


async def test_worker_appends_webpage_text_to_link_input():
    rec = PushRecorder()
    seen = []
    saved = {}

    async def fake_fetch(url):
        return "喝熱檸檬水能防癌？\n文章內文"

    async def fake_assess(cleaned_input, context):
        seen.append(cleaned_input)
        return dict(_RESULT_TEMPLATE)

    _patch(
        saved,
        WORKER_SHARED_SECRET="s3cr3t",
        fetch_webpage_text=fake_fetch,
        get_verification_context=_ok_context,
        assess_claim=fake_assess,
        _push_line_message=rec.push,
        _save_to_db=_noop_save,
    )
    clear_pending("U_LINK")
    try:
        req = FakeRequest(
            {"line_user_id": "U_LINK", "cleaned_text": "https://example.com/news/1"},
            headers={"X-Worker-Secret": "s3cr3t"},
        )
        resp = await worker.run_worker(req)
        assert resp == {"status": "ok"}, resp
        assert len(seen) == 1
        assert seen[0]["source_url"] == "https://example.com/news/1"
        assert "文章內文" in seen[0]["cleaned_text"]
        assert "🔴 高風險" in rec.calls[0][1]
    finally:
        _restore(saved)
        clear_pending("U_LINK")


async def test_worker_unreadable_bare_link_asks_for_text_without_assessing():
    rec = PushRecorder()
    assessed = []
    saved = {}

    async def fake_assess(cleaned_input, context):
        assessed.append(cleaned_input)
        return dict(_RESULT_TEMPLATE)

    _patch(
        saved,
        WORKER_SHARED_SECRET="s3cr3t",
        fetch_webpage_text=_unreadable_page,
        get_verification_context=_ok_context,
        assess_claim=fake_assess,
        _push_line_message=rec.push,
        _save_to_db=_noop_save,
    )
    clear_pending("U_BADLINK")
    try:
        req = FakeRequest(
            {"line_user_id": "U_BADLINK", "cleaned_text": "https://example.com/locked"},
            headers={"X-Worker-Secret": "s3cr3t"},
        )
        resp = await worker.run_worker(req)
        assert resp == {"status": "ok"}, resp
        assert assessed == []
        assert rec.calls == [("U_BADLINK", worker._UNREADABLE_PAGE_MESSAGE)]
        assert "U_BADLINK" not in _pending_since
    finally:
        _restore(saved)
        clear_pending("U_BADLINK")


async def test_worker_unreadable_link_with_text_still_checks_the_text():
    rec = PushRecorder()
    assessed = []
    saved = {}

    async def fake_assess(cleaned_input, context):
        assessed.append(cleaned_input)
        return dict(_RESULT_TEMPLATE)

    _patch(
        saved,
        WORKER_SHARED_SECRET="s3cr3t",
        fetch_webpage_text=_unreadable_page,
        get_verification_context=_ok_context,
        assess_claim=fake_assess,
        _push_line_message=rec.push,
        _save_to_db=_noop_save,
    )
    clear_pending("U_TEXTLINK")
    try:
        req = FakeRequest(
            {
                "line_user_id": "U_TEXTLINK",
                "cleaned_text": "每天喝熱檸檬水可以殺死癌細胞 https://example.com/locked",
            },
            headers={"X-Worker-Secret": "s3cr3t"},
        )
        resp = await worker.run_worker(req)
        assert resp == {"status": "ok"}, resp
        assert len(assessed) == 1
        assert assessed[0]["cleaned_text"].startswith("每天喝熱檸檬水可以殺死癌細胞")
        assert "🔴 高風險" in rec.calls[0][1]
    finally:
        _restore(saved)
        clear_pending("U_TEXTLINK")


# ---------------------------------------------------------------------------
# _save_to_db wiring, exercised directly against the fake session
# ---------------------------------------------------------------------------

async def test_save_to_db_creates_user_when_missing_and_links_records():
    session = FakeSession(execute_results=[FakeScalarResult(None)])  # no existing user
    saved = {}
    _patch(saved, async_session=fake_async_session_factory(session))
    try:
        cleaned_input = {
            "line_user_id": "U_NEW",
            "message_id": "M9",
            "input_type": "text",
            "cleaned_text": "訊息內容",
            "source_url": None,
            "original_length": 4,
            "truncated": False,
        }
        result = dict(_RESULT_TEMPLATE)
        await worker._save_to_db("U_NEW", cleaned_input, result)

        users = [o for o in session.history if isinstance(o, User)]
        logs = [o for o in session.history if isinstance(o, ChatLog)]
        assessments = [o for o in session.history if isinstance(o, RiskAssessment)]
        assert len(users) == 1, "should create exactly one new User"
        assert users[0].line_user_id == "U_NEW"
        assert users[0].user_id == 1, "flush() should have assigned an id"

        assert len(logs) == 1
        assert logs[0].user_id == users[0].user_id, "ChatLog must point at the new user"
        assert logs[0].message_id == "M9"
        assert logs[0].content == "訊息內容"

        assert len(assessments) == 1
        assert assessments[0].log_id == logs[0].log_id, "RiskAssessment must point at the log"
        assert assessments[0].status == "completed"
        assert assessments[0].risk_score == result["risk_score"]
        assert assessments[0].verdict_label == result["verdict_label"]
        assert assessments[0].rag_source_urls == result["rag_source_urls"]
    finally:
        _restore(saved)


async def test_save_to_db_reuses_existing_user():
    existing_user = User(line_user_id="U_EXISTING")
    existing_user.user_id = 42
    session = FakeSession(execute_results=[FakeScalarResult(existing_user)])
    saved = {}
    _patch(saved, async_session=fake_async_session_factory(session))
    try:
        cleaned_input = {
            "line_user_id": "U_EXISTING",
            "message_id": "M10",
            "input_type": "text",
            "cleaned_text": "訊息內容",
            "source_url": None,
            "original_length": 4,
            "truncated": False,
        }
        await worker._save_to_db("U_EXISTING", cleaned_input, dict(_RESULT_TEMPLATE))

        users = [o for o in session.history if isinstance(o, User)]
        logs = [o for o in session.history if isinstance(o, ChatLog)]
        assert users == [], "must not create a duplicate User when one already exists"
        assert logs[0].user_id == 42, "ChatLog must point at the existing user's id"
    finally:
        _restore(saved)


# ---------------------------------------------------------------------------
# _format_result
# ---------------------------------------------------------------------------

def test_format_result_shows_fallback_message_instead_of_score():
    result = dict(_RESULT_TEMPLATE)
    result["fallback_used"] = True
    text = worker._format_result(result)
    assert "風險分數：無法評估" in text
    assert "系統目前無法完成完整查核" in text


def test_format_result_hides_score_when_model_cannot_determine():
    """The model still fills in dimension scores when it answers 無法判斷, so risk_score is a
    meaningless number (e.g. 50) that must not be shown next to that label. This is the
    model's own choice, not a fallback, so the fallback notice must not appear."""
    result = dict(_RESULT_TEMPLATE)
    result["verdict_label"] = "無法判斷"
    result["risk_score"] = 50
    result["fallback_used"] = False
    text = worker._format_result(result)
    assert "風險分數：無法評估" in text
    assert "50 / 100" not in text
    assert "系統目前無法完成完整查核" not in text


def test_format_result_still_shows_score_for_determined_verdicts():
    for label, score in (("低風險", 20), ("中風險", 50), ("高風險", 85)):
        result = dict(_RESULT_TEMPLATE)
        result["verdict_label"] = label
        result["risk_score"] = score
        text = worker._format_result(result)
        assert f"風險分數：{score} / 100" in text


def test_format_result_adds_low_confidence_warning():
    result = dict(_RESULT_TEMPLATE)
    result["confidence"] = "low"
    text = worker._format_result(result)
    assert "此結果可信度較低" in text


def test_format_result_omits_empty_sections():
    result = dict(_RESULT_TEMPLATE)
    result["verdict_label"] = "低風險"
    result["rag_source_urls"] = []
    text = worker._format_result(result)
    assert "提醒您留意" not in text
    assert "參考來源" not in text


def test_format_result_shows_risk_warning_for_high_risk():
    result = dict(_RESULT_TEMPLATE)
    result["verdict_label"] = "高風險"
    text = worker._format_result(result)
    assert result["risk_warning"] in text


def test_format_result_shows_risk_warning_for_medium_risk():
    result = dict(_RESULT_TEMPLATE)
    result["verdict_label"] = "中風險"
    text = worker._format_result(result)
    assert result["risk_warning"] in text


def test_format_result_falls_back_to_default_warning_when_llm_leaves_it_blank():
    """The LLM sometimes leaves risk_warning empty for borderline content (e.g. folk
    superstition) even though the computed risk_score still lands on 高風險/中風險 --
    the display must still show *some* caution line rather than silently dropping it."""
    result = dict(_RESULT_TEMPLATE)
    result["verdict_label"] = "高風險"
    result["risk_warning"] = ""
    text = worker._format_result(result)
    assert worker._DEFAULT_RISK_WARNING["高風險"] in text


def test_format_result_falls_back_to_default_warning_for_medium_risk_when_blank():
    result = dict(_RESULT_TEMPLATE)
    result["verdict_label"] = "中風險"
    result["risk_warning"] = ""
    text = worker._format_result(result)
    assert worker._DEFAULT_RISK_WARNING["中風險"] in text


def test_format_result_omits_risk_warning_for_low_risk():
    """Even if the LLM produced a risk_warning string, a message ultimately scored
    低風險/無法判斷 by our own risk_score math must not tell the user 'this is a rumor' --
    that would contradict the verdict shown right above it."""
    result = dict(_RESULT_TEMPLATE)
    result["verdict_label"] = "低風險"
    text = worker._format_result(result)
    assert result["risk_warning"] not in text


def test_format_result_omits_risk_warning_for_cannot_determine():
    result = dict(_RESULT_TEMPLATE)
    result["verdict_label"] = "無法判斷"
    text = worker._format_result(result)
    assert result["risk_warning"] not in text


async def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            if asyncio.iscoroutinefunction(test):
                await test()
            else:
                test()
            print(f"  PASS  {test.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {test.__name__}: {e}")
        except Exception as e:
            failed += 1
            print(f"  ERROR {test.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    asyncio.run(main())
