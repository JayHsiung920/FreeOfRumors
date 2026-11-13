"""Recording where a check came from and how long it took.

Three layers, all offline:
  * line_webhook puts the source type and LINE's own event timestamp into every task it queues
    (text, media, quoted media, file);
  * worker turns that payload into a RequestMeta -- tolerating anything an older revision or a
    malformed task might send -- measures the two durations, and saves them with the check;
  * database.init_db adds the new columns to an existing Chat_Logs table, only when missing, and
    never lets a migration problem stop the bot from starting.

    python3 tests/test_source_and_latency.py      # standalone
    python3 -m pytest tests/ -v                   # with pytest installed
"""

import asyncio
import os
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import app.api.line_webhook as webhook  # noqa: E402
import app.worker as worker  # noqa: E402
import models.database as database  # noqa: E402
from app.core.pending_state import clear_pending  # noqa: E402
from models.schemas import ChatLog  # noqa: E402
from test_group_text_reply import RUMOR, _Stubbed, _event  # noqa: E402
from test_worker_pipeline import (  # noqa: E402
    FakeRequest, FakeScalarResult, FakeSession, PushRecorder, _RESULT_TEMPLATE, _ok_assess, _ok_context,
    _patch, _restore, fake_async_session_factory,
)

LINE_TIMESTAMP_MS = 1_790_000_000_000


# ---------------------------------------------------------------------------
# Webhook: every queued task says where it came from and when it was sent
# ---------------------------------------------------------------------------

def _with_timestamp(event, ms=LINE_TIMESTAMP_MS):
    return {**event, "timestamp": ms}


async def test_one_on_one_text_task_carries_source_and_timestamp():
    with _Stubbed(user_id="U_DM") as s:
        await webhook._handle_event(_with_timestamp(_event(RUMOR, source_type="user", user_id="U_DM")))
    (payload,) = s.dispatched
    assert payload["source_type"] == "user"
    assert payload["event_timestamp_ms"] == LINE_TIMESTAMP_MS


async def test_group_mention_task_says_group():
    with _Stubbed(user_id="U_G") as s:
        await webhook._handle_event(
            _with_timestamp(_event("@FOR " + RUMOR, user_id="U_G", mention_self=True)))
    (payload,) = s.dispatched
    assert payload["source_type"] == "group" and payload["push_target"] == "G1"
    assert payload["event_timestamp_ms"] == LINE_TIMESTAMP_MS


async def test_room_task_says_room():
    with _Stubbed(user_id="U_R") as s:
        await webhook._handle_event(
            _with_timestamp(_event("@FOR " + RUMOR, source_type="room", user_id="U_R", mention_self=True)))
    assert s.dispatched[0]["source_type"] == "room"


async def test_quoted_group_text_uses_the_replys_timestamp():
    """The wait the user feels starts when they sent the reply, not when the rumor was posted."""
    with _Stubbed(stored={("G1", "Q1"): RUMOR}, user_id="U_Q") as s:
        await webhook._handle_event(
            _with_timestamp(_event("@FOR", user_id="U_Q", mention_self=True, quotedMessageId="Q1")))
    (payload,) = s.dispatched
    assert payload["cleaned_text"] == RUMOR and payload["event_timestamp_ms"] == LINE_TIMESTAMP_MS


async def _dispatch_media(event, user_id, quoted=False):
    """Run a media event through the webhook with GCS and Cloud Tasks stubbed out."""
    with _Stubbed(user_id=user_id) as s:
        async def fake_upload(media_bytes, mime_type, message_id):
            return f"gs://bucket/{message_id}"

        async def fake_download(reply_token, message_id):
            return b"bytes"

        async def fake_quoted(quoted_id):
            return b"bytes", "image/jpeg", "image"

        orig = (webhook.upload_media, webhook._download_or_report, webhook._fetch_quoted_media)
        webhook.upload_media, webhook._download_or_report = fake_upload, fake_download
        if quoted:
            webhook._fetch_quoted_media = fake_quoted
        try:
            await webhook._handle_event(event)
        finally:
            webhook.upload_media, webhook._download_or_report, webhook._fetch_quoted_media = orig
        return s.dispatched


async def test_image_task_carries_source_and_timestamp():
    event = _with_timestamp({
        "type": "message", "replyToken": "T", "source": {"type": "user", "userId": "U_IMG"},
        "message": {"id": "IMG1", "type": "image"}})
    (payload,) = await _dispatch_media(event, "U_IMG")
    assert payload["input_type"] == "image"
    assert payload["source_type"] == "user" and payload["event_timestamp_ms"] == LINE_TIMESTAMP_MS


async def test_file_task_carries_source_and_timestamp():
    event = _with_timestamp({
        "type": "message", "replyToken": "T", "source": {"type": "user", "userId": "U_FILE"},
        "message": {"id": "F1", "type": "file", "fileName": "clip.mp3", "fileSize": 1000}})
    (payload,) = await _dispatch_media(event, "U_FILE")
    assert payload["input_type"] == "voice" and payload["source_type"] == "user"


async def test_quoted_group_media_task_says_group():
    event = _with_timestamp(_event("@FOR", user_id="U_QM", mention_self=True, quotedMessageId="IMGQ"))
    (payload,) = await _dispatch_media(event, "U_QM", quoted=True)
    assert payload["source_type"] == "group" and payload["push_target"] == "G1"
    assert payload["event_timestamp_ms"] == LINE_TIMESTAMP_MS


async def test_event_without_timestamp_still_dispatches():
    with _Stubbed(user_id="U_NT") as s:
        await webhook._handle_event(_event(RUMOR, source_type="user", user_id="U_NT"))
    (payload,) = s.dispatched
    assert payload["event_timestamp_ms"] is None and payload["source_type"] == "user"


# ---------------------------------------------------------------------------
# Worker: parsing the payload
# ---------------------------------------------------------------------------

def test_meta_for_a_group_check_records_the_group():
    meta = worker._request_meta({"source_type": "group", "event_timestamp_ms": LINE_TIMESTAMP_MS}, "G123")
    assert meta["source_type"] == "group" and meta["chat_id"] == "G123"
    assert meta["message_at"] == datetime.fromtimestamp(LINE_TIMESTAMP_MS / 1000, tz=timezone.utc)


def test_meta_for_a_one_on_one_check_has_no_chat_id():
    meta = worker._request_meta({"source_type": "user", "event_timestamp_ms": LINE_TIMESTAMP_MS}, "U123")
    assert meta["source_type"] == "user" and meta["chat_id"] is None


def test_meta_from_an_old_task_is_empty_not_an_error():
    meta = worker._request_meta({}, "U123")
    assert meta == {"source_type": None, "chat_id": None, "message_at": None}


def test_meta_ignores_garbage_instead_of_failing_the_check():
    for stamp in ("1790000000000", None, -5, 0, True, float("inf"), 10 ** 30, [1]):
        meta = worker._request_meta({"source_type": "group", "event_timestamp_ms": stamp}, "G1")
        assert meta["message_at"] is None, stamp
    assert worker._request_meta({"source_type": "channel"}, "G1")["source_type"] is None
    assert worker._request_meta({"source_type": "channel"}, "G1")["chat_id"] is None


def test_timing_measures_both_durations():
    sent = datetime.now(timezone.utc) - timedelta(seconds=30)
    started = worker.time.monotonic() - 12  # the worker has been running 12 s
    timed = worker._with_timing({"source_type": "user", "chat_id": None, "message_at": sent}, started)
    assert 11_900 <= timed["worker_ms"] <= 13_000, timed
    assert 29_900 <= timed["total_ms"] <= 31_000, timed
    assert timed["source_type"] == "user"


def test_timing_without_a_send_time_still_gives_the_worker_duration():
    timed = worker._with_timing({"source_type": None, "chat_id": None, "message_at": None}, worker.time.monotonic())
    assert timed["worker_ms"] >= 0 and "total_ms" not in timed


def test_total_is_never_negative_when_clocks_disagree():
    future = datetime.now(timezone.utc) + timedelta(seconds=5)  # LINE's clock a little ahead of ours
    timed = worker._with_timing({"message_at": future}, worker.time.monotonic())
    assert timed["total_ms"] == 0


# ---------------------------------------------------------------------------
# Worker: saved with the check
# ---------------------------------------------------------------------------

_CLEANED = {"line_user_id": "U_NEW", "message_id": "M9", "input_type": "text", "cleaned_text": "訊息內容",
            "source_url": None, "original_length": 4, "truncated": False}


async def test_save_to_db_stores_source_and_timings_on_the_chat_log():
    session = FakeSession(execute_results=[FakeScalarResult(None)])
    saved = {}
    _patch(saved, async_session=fake_async_session_factory(session))
    sent = datetime(2026, 10, 20, 12, 0, tzinfo=timezone.utc)
    try:
        await worker._save_to_db("U_NEW", dict(_CLEANED), dict(_RESULT_TEMPLATE), {
            "source_type": "group", "chat_id": "G1", "message_at": sent, "total_ms": 21_500, "worker_ms": 11_000})
        (log,) = [o for o in session.history if isinstance(o, ChatLog)]
        assert (log.source_type, log.chat_id, log.message_at) == ("group", "G1", sent)
        assert (log.total_ms, log.worker_ms) == (21_500, 11_000)
    finally:
        _restore(saved)


async def test_save_to_db_without_meta_leaves_the_new_columns_empty():
    session = FakeSession(execute_results=[FakeScalarResult(None)])
    saved = {}
    _patch(saved, async_session=fake_async_session_factory(session))
    try:
        await worker._save_to_db("U_NEW", dict(_CLEANED), dict(_RESULT_TEMPLATE))
        (log,) = [o for o in session.history if isinstance(o, ChatLog)]
        assert (log.source_type, log.chat_id, log.message_at, log.total_ms, log.worker_ms) == (None,) * 5
    finally:
        _restore(saved)


async def test_run_worker_saves_a_group_check_with_source_and_both_durations():
    rec = PushRecorder()
    stored = []

    async def fake_save(line_user_id, cleaned_input, result, meta=None):
        stored.append(meta)

    sent_ms = int((datetime.now(timezone.utc) - timedelta(seconds=20)).timestamp() * 1000)
    saved = {}
    _patch(saved, WORKER_SHARED_SECRET="s3cr3t",
           async_session=fake_async_session_factory(FakeSession(execute_results=[FakeScalarResult(None)])),
           get_verification_context=_ok_context, assess_claim=_ok_assess,
           _push_line_message=rec.push, _save_to_db=fake_save)
    clear_pending("U_W")
    try:
        req = FakeRequest(
            {"line_user_id": "U_W", "push_target": "G9", "message_id": "MW", "cleaned_text": "打疫苗會導致不孕",
             "source_type": "group", "event_timestamp_ms": sent_ms},
            headers={"X-Worker-Secret": "s3cr3t"})
        assert await worker.run_worker(req) == {"status": "ok"}
        (meta,) = stored
        assert meta["source_type"] == "group" and meta["chat_id"] == "G9"
        assert 19_900 <= meta["total_ms"] <= 25_000 and 0 <= meta["worker_ms"] < 5_000, meta
        assert rec.calls[0][0] == "G9"  # the result still goes to the group
    finally:
        _restore(saved)
        clear_pending("U_W")


async def test_run_worker_accepts_a_task_queued_by_the_previous_revision():
    """In-flight Cloud Tasks from before this deploy carry no source or timestamp."""
    rec = PushRecorder()
    stored = []

    async def fake_save(line_user_id, cleaned_input, result, meta=None):
        stored.append(meta)

    saved = {}
    _patch(saved, WORKER_SHARED_SECRET="s3cr3t",
           async_session=fake_async_session_factory(FakeSession(execute_results=[FakeScalarResult(None)])),
           get_verification_context=_ok_context, assess_claim=_ok_assess,
           _push_line_message=rec.push, _save_to_db=fake_save)
    clear_pending("U_OLD")
    try:
        req = FakeRequest({"line_user_id": "U_OLD", "message_id": "MO", "cleaned_text": "打疫苗會導致不孕"},
                          headers={"X-Worker-Secret": "s3cr3t"})
        assert await worker.run_worker(req) == {"status": "ok"}
        (meta,) = stored
        assert meta["source_type"] is None and meta["chat_id"] is None and "total_ms" not in meta
        assert meta["worker_ms"] >= 0 and len(rec.calls) == 1
    finally:
        _restore(saved)
        clear_pending("U_OLD")


# ---------------------------------------------------------------------------
# Migration: init_db adds the columns, once, and never blocks startup
# ---------------------------------------------------------------------------

class _FakeConn:
    """Answers the information_schema query and records everything else."""

    def __init__(self, existing=()):
        self.existing = list(existing)
        self.executed: list[str] = []

    async def execute(self, statement, params=None):
        sql = str(statement)
        self.executed.append(sql)
        if "information_schema" in sql:
            return [(name,) for name in self.existing]
        return None

    @property
    def alters(self):
        return [sql for sql in self.executed if sql.startswith("ALTER TABLE")]


async def test_migration_adds_every_missing_column():
    conn = _FakeConn(existing=["log_id", "user_id", "content"])
    added = await database._ensure_columns(conn, "Chat_Logs", database._CHAT_LOG_ADDED_COLUMNS)
    assert added == list(database._CHAT_LOG_ADDED_COLUMNS)
    assert len(conn.alters) == len(database._CHAT_LOG_ADDED_COLUMNS)
    assert all('ADD COLUMN IF NOT EXISTS' in sql and '"Chat_Logs"' in sql for sql in conn.alters)
    assert any("lock_timeout" in sql for sql in conn.executed)


async def test_migration_leaves_a_current_table_completely_alone():
    conn = _FakeConn(existing=["log_id", *database._CHAT_LOG_ADDED_COLUMNS])
    assert await database._ensure_columns(conn, "Chat_Logs", database._CHAT_LOG_ADDED_COLUMNS) == []
    assert len(conn.executed) == 1, "a normal cold start must only read the catalog, never lock"


async def test_migration_only_adds_what_is_missing():
    conn = _FakeConn(existing=["log_id", "source_type", "chat_id"])
    added = await database._ensure_columns(conn, "Chat_Logs", database._CHAT_LOG_ADDED_COLUMNS)
    assert added == ["message_at", "total_ms", "worker_ms"]
    assert len(conn.alters) == 3


def test_migration_list_matches_the_orm_model():
    """The two places that name the new columns must not drift apart."""
    model_columns = {c.name: str(c.type) for c in ChatLog.__table__.columns}
    for name, ddl in database._CHAT_LOG_ADDED_COLUMNS.items():
        assert name in model_columns, f"{name} is migrated but missing from the ChatLog model"
        assert ChatLog.__table__.columns[name].nullable, f"{name} must be nullable"
    new_in_model = {n for n in model_columns} - {"log_id", "message_id", "user_id", "input_type", "content",
                                                  "ocr_asr_text", "timestamp"}
    assert new_in_model == set(database._CHAT_LOG_ADDED_COLUMNS), "model has a column the migration lacks"


class _FakeEngine:
    """Stands in for async_engine: begin() hands out connections; the second one can fail."""

    def __init__(self, existing, fail_second=False):
        self.conns, self.existing, self.fail_second = [], existing, fail_second

    def begin(self):
        engine, conn = self, _FakeConn(self.existing)

        class _Ctx:
            async def __aenter__(self_inner):
                if engine.fail_second and len(engine.conns) == 1:
                    raise RuntimeError("lock timeout")
                engine.conns.append(conn)
                conn.run_sync = lambda fn: asyncio.sleep(0)  # create_all is not under test here
                return conn

            async def __aexit__(self_inner, *exc):
                return False

        return _Ctx()


async def test_init_db_survives_a_failed_migration(capsys):
    saved = database.async_engine
    database.async_engine = _FakeEngine(existing=[], fail_second=True)
    try:
        await database.init_db()  # must not raise: the bot has to start
    finally:
        database.async_engine = saved
    out = capsys.readouterr().out
    assert "[DB MIGRATION ERROR]" in out and "tables ready" in out


async def test_init_db_reports_what_it_added(capsys):
    saved = database.async_engine
    database.async_engine = _FakeEngine(existing=["log_id"])
    try:
        await database.init_db()
    finally:
        database.async_engine = saved
    assert "[DB MIGRATION] Chat_Logs: added source_type" in capsys.readouterr().out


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
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
