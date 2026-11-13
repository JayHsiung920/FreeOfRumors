"""Quote-reply to a group text message + @mention verifies that message.

Before this, replying to a text message and tagging the bot always failed: the event carries
only quotedMessageId, LINE has no API that returns a text message by ID, and the bot answered
"這則訊息太舊了" even seconds after the message was sent. Now every group text long enough to
verify is copied to GCS as it arrives and read back on a quote-reply.

Covers both layers: storage_service's save/load (against a fake GCS client) and the webhook
flow (with the GCS calls, LINE reply and Cloud Tasks dispatch stubbed). Fully offline.

    python3 tests/test_group_text_reply.py      # standalone
    python3 -m pytest tests/ -v                 # with pytest installed
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from google.api_core.exceptions import NotFound  # noqa: E402

import app.api.line_webhook as webhook  # noqa: E402
import app.services.storage_service as storage_service  # noqa: E402
from app.core.pending_state import clear_pending  # noqa: E402

RUMOR = "明天開始電費分三段式，下午13～15點是平常10倍，洗衣服和開冷氣要注意時間。"


# ---------------------------------------------------------------------------
# storage_service: save_group_text / load_group_text
# ---------------------------------------------------------------------------

class _FakeBlob:
    def __init__(self, store, name, fail):
        self.store, self.name, self.fail = store, name, fail

    def upload_from_string(self, data, content_type=None, timeout=None):
        if self.fail:
            raise self.fail
        self.store[self.name] = data

    def download_as_text(self, encoding=None, timeout=None):
        if self.fail:
            raise self.fail
        if self.name not in self.store:
            raise NotFound("no such object")
        return self.store[self.name]


class _FakeStorageClient:
    def __init__(self, fail=None):
        self.store: dict[str, str] = {}
        self.fail = fail

    def bucket(self, name):
        client = self

        class _Bucket:
            def blob(self, object_name):
                return _FakeBlob(client.store, object_name, client.fail)

        return _Bucket()


async def _with_storage_client(fake, coro_fn):
    orig = storage_service._storage_client
    storage_service._storage_client = fake
    try:
        return await coro_fn()
    finally:
        storage_service._storage_client = orig


async def test_saved_text_is_read_back_only_within_the_same_chat():
    fake = _FakeStorageClient()

    async def run():
        await storage_service.save_group_text("G1", "M1", RUMOR)
        assert await storage_service.load_group_text("G1", "M1") == RUMOR
        # Same message ID asked for from another group must not leak across chats.
        assert await storage_service.load_group_text("G2", "M1") is None

    await _with_storage_client(fake, run)
    # Stored under the chat's own prefix, with nothing identifying the sender.
    assert list(fake.store) == ["group-text/G1/M1.txt"], list(fake.store)


async def test_load_returns_none_for_a_message_never_saved():
    async def run():
        assert await storage_service.load_group_text("G1", "NEVER") is None

    await _with_storage_client(_FakeStorageClient(), run)


async def test_storage_errors_are_swallowed_on_both_paths():
    """A GCS outage must not break the webhook: saving is best effort, loading reads as a miss."""
    async def run():
        await storage_service.save_group_text("G1", "M1", RUMOR)  # must not raise
        assert await storage_service.load_group_text("G1", "M1") is None

    await _with_storage_client(_FakeStorageClient(fail=RuntimeError("GCS down")), run)


# ---------------------------------------------------------------------------
# line_webhook: saving group text, and quote-reply lookups
# ---------------------------------------------------------------------------

def _event(text, source_type="group", user_id="U1", mention_self=False, message_id="M1",
           **message_extra):
    message = {"id": message_id, "type": "text", "text": text}
    if mention_self:
        message["mention"] = {"mentionees": [{"index": 0, "length": 4, "isSelf": True}]}
    message.update(message_extra)
    source = {"type": source_type, "userId": user_id}
    if source_type in ("group", "room"):
        source["groupId"] = "G1"
    return {"type": "message", "replyToken": "TOKEN", "source": source, "message": message}


class _Stubbed:
    """Swaps the webhook's outbound calls for recorders, and restores them on exit."""

    def __init__(self, stored=None, user_id="U1"):
        self.stored = dict(stored or {})  # (chat_id, message_id) -> text
        self.saved: list[tuple[str, str, str]] = []
        self.loaded: list[tuple[str, str]] = []
        self.replies: list[str] = []
        self.dispatched: list[dict] = []
        self.user_id = user_id

    async def _save(self, chat_id, message_id, text):
        self.saved.append((chat_id, message_id, text))

    async def _load(self, chat_id, message_id):
        self.loaded.append((chat_id, message_id))
        return self.stored.get((chat_id, message_id))

    async def _reply(self, reply_token, text):
        self.replies.append(text)

    async def _dispatch(self, payload):
        self.dispatched.append(payload)

    async def _no_media(self, quoted_message_id):
        return None

    def __enter__(self):
        self._orig = (webhook.save_group_text, webhook.load_group_text, webhook._reply,
                      webhook._dispatch_worker_task, webhook._fetch_quoted_media)
        (webhook.save_group_text, webhook.load_group_text, webhook._reply,
         webhook._dispatch_worker_task, webhook._fetch_quoted_media) = (
            self._save, self._load, self._reply, self._dispatch, self._no_media)
        self._reset_user_state()
        return self

    def __exit__(self, *exc):
        (webhook.save_group_text, webhook.load_group_text, webhook._reply,
         webhook._dispatch_worker_task, webhook._fetch_quoted_media) = self._orig
        self._reset_user_state()

    def _reset_user_state(self):
        clear_pending(self.user_id)
        webhook._rate_limit_state.pop(self.user_id, None)


async def test_long_group_text_is_saved_and_the_bot_stays_silent():
    with _Stubbed() as s:
        await webhook._handle_event(_event(RUMOR))
    assert s.saved == [("G1", "M1", RUMOR)], s.saved
    assert s.replies == [] and s.dispatched == [], "bot must stay silent without a mention"


async def test_short_group_chat_is_not_saved():
    """Too short to ever pass _check_text, so there is no reason to keep it."""
    with _Stubbed() as s:
        await webhook._handle_event(_event("哈哈好喔 😂"))
    assert s.saved == [], s.saved


async def test_one_on_one_text_is_not_saved():
    """Only group/room text is copied; a one-on-one message is simply verified as before."""
    with _Stubbed(user_id="U_DM") as s:
        await webhook._handle_event(_event(RUMOR, source_type="user", user_id="U_DM"))
    assert s.saved == [], s.saved
    assert len(s.dispatched) == 1, s.dispatched


async def test_quote_reply_with_mention_verifies_the_saved_group_text():
    """The reported bug: reply to a text message + @mention answered "這則訊息太舊了"."""
    with _Stubbed(stored={("G1", "Q1"): RUMOR}, user_id="U_Q") as s:
        await webhook._handle_event(
            _event("@FOR", user_id="U_Q", mention_self=True, quotedMessageId="Q1")
        )
    assert s.loaded == [("G1", "Q1")], s.loaded
    assert len(s.dispatched) == 1, s.dispatched
    payload = s.dispatched[0]
    assert payload["cleaned_text"] == RUMOR, payload
    assert payload["push_target"] == "G1", payload
    # Dedup key must be the reply's own ID, or re-checking the same message would be dropped.
    assert payload["message_id"] == "M1", payload
    assert s.replies and s.replies[0].startswith("收到！"), s.replies


async def test_quote_reply_verifies_the_quoted_text_not_the_typed_question():
    question = "@FOR 這是真的嗎？我阿嬤一直轉傳這個"
    with _Stubbed(stored={("G1", "Q1"): RUMOR}, user_id="U_Q2") as s:
        await webhook._handle_event(
            _event(question, user_id="U_Q2", mention_self=True, quotedMessageId="Q1")
        )
    assert [p["cleaned_text"] for p in s.dispatched] == [RUMOR], s.dispatched


async def test_quote_reply_miss_explains_instead_of_saying_too_old():
    with _Stubbed(user_id="U_Q3") as s:
        await webhook._handle_event(
            _event("@FOR", user_id="U_Q3", mention_self=True, quotedMessageId="GONE")
        )
    assert s.replies == [webhook._QUOTED_MESSAGE_UNAVAILABLE_REPLY], s.replies
    assert s.dispatched == [], s.dispatched


async def test_quote_reply_miss_still_verifies_text_the_user_typed():
    typed = "@FOR 聽說明天開始電費下午會變成平常的十倍"
    with _Stubbed(user_id="U_Q4") as s:
        await webhook._handle_event(
            _event(typed, user_id="U_Q4", mention_self=True, quotedMessageId="GONE")
        )
    assert [p["cleaned_text"] for p in s.dispatched] == [typed[len("@FOR"):].strip()], s.dispatched


async def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            await test()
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
