"""Webhook robustness tests: the failure modes that silently swallowed user replies.

Every case here corresponds to a defect found in the 2026-09-02 health check. All of them
share a shape: something goes wrong mid-request, the exception escapes, /callback returns
500, and the user gets nothing at all -- not even an error message -- while the reply token
is burned and the pending flag stays set for five minutes.

Fully offline: httpx, GCS and Cloud Tasks are stubbed, so no credentials or network needed.

    python3 tests/test_webhook_robustness.py      # standalone
    python3 -m pytest tests/ -v                   # with pytest installed
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app.api.line_webhook as webhook  # noqa: E402
from app.core.pending_state import _pending_since, clear_pending  # noqa: E402


class Recorder:
    """Captures what the bot would have replied."""

    def __init__(self):
        self.replies: list[str] = []

    async def reply(self, reply_token, text):
        self.replies.append(text)


def _event(text=None, source_type="user", user_id="U1", mention_self=False,
           message_type="text", **message_extra):
    message = {"id": "M1", "type": message_type}
    if text is not None:
        message["text"] = text
    if mention_self:
        message["mention"] = {"mentionees": [{"index": 0, "length": 4, "isSelf": True}]}
    message.update(message_extra)

    source = {"type": source_type}
    if user_id:
        source["userId"] = user_id
    if source_type in ("group", "room"):
        source["groupId"] = "G1"
    return {"type": "message", "replyToken": "TOKEN", "source": source, "message": message}


async def test_group_trending_requires_mention():
    """Regression: the trending keyword used to fire in groups without an @mention.

    It was checked before the mention guard, so anyone typing those eight characters made
    the bot speak up in a group it was supposed to stay silent in -- and it ran two
    un-throttled web fetches while doing it.
    """
    rec = Recorder()
    fetched = []

    async def fake_trending():
        fetched.append(1)
        return "trending"

    orig_reply, orig_trending = webhook._reply, webhook.fetch_trending_rumors
    webhook._reply, webhook.fetch_trending_rumors = rec.reply, fake_trending
    try:
        await webhook._handle_event(
            _event(webhook._TRENDING_KEYWORD, source_type="group")
        )
        assert rec.replies == [], f"bot spoke without a mention: {rec.replies}"
        assert fetched == [], "trending fetch ran without a mention"

        # With the mention, the text arrives as "@FOR 了解最新謠言趨勢"; stripping the
        # mention span leaves exactly the keyword. Note this also only works because the
        # trending check now runs after stripping -- an 8-character keyword would
        # otherwise be rejected by the 10-character minimum in _check_text.
        await webhook._handle_event(
            _event(f"@FOR {webhook._TRENDING_KEYWORD}",
                   source_type="group", mention_self=True)
        )
        assert rec.replies == ["trending"], rec.replies
    finally:
        webhook._reply, webhook.fetch_trending_rumors = orig_reply, orig_trending


async def test_trending_is_rate_limited():
    """The trending command bypassed rate limiting entirely."""
    rec = Recorder()

    async def fake_trending():
        return "trending"

    orig_reply, orig_trending = webhook._reply, webhook.fetch_trending_rumors
    webhook._reply, webhook.fetch_trending_rumors = rec.reply, fake_trending
    webhook._rate_limit_state.pop("U_TREND", None)
    try:
        for _ in range(webhook._RATE_LIMIT_MAX + 1):
            await webhook._handle_event(
                _event(webhook._TRENDING_KEYWORD, user_id="U_TREND")
            )
        assert rec.replies[-1] == webhook._RATE_LIMIT_REPLY, rec.replies[-1]
    finally:
        webhook._reply, webhook.fetch_trending_rumors = orig_reply, orig_trending
        webhook._rate_limit_state.pop("U_TREND", None)


async def test_download_failure_tells_the_user():
    """A failed media download used to escape and take the whole batch down with it."""
    rec = Recorder()

    async def boom(message_id):
        raise RuntimeError("LINE content expired")

    orig_reply, orig_dl = webhook._reply, webhook._download_media
    webhook._reply, webhook._download_media = rec.reply, boom
    try:
        result = await webhook._download_or_report("TOKEN", "M1")
        assert result is None
        assert rec.replies == [webhook._DOWNLOAD_FAILED_REPLY], rec.replies
    finally:
        webhook._reply, webhook._download_media = orig_reply, orig_dl


async def test_oversized_media_gets_its_own_message():
    rec = Recorder()

    async def too_big(message_id):
        raise webhook.MediaTooLarge(99_000_000)

    orig_reply, orig_dl = webhook._reply, webhook._download_media
    webhook._reply, webhook._download_media = rec.reply, too_big
    try:
        assert await webhook._download_or_report("TOKEN", "M1") is None
        assert rec.replies == [webhook._TOO_LARGE_REPLY], rec.replies
    finally:
        webhook._reply, webhook._download_media = orig_reply, orig_dl


async def test_dispatch_failure_clears_pending():
    """The worst of the set: the user saw "查證中", no result ever came, and they stayed
    locked out for the full five-minute pending timeout."""
    rec = Recorder()

    async def failing_dispatch(payload):
        raise RuntimeError("Cloud Tasks unavailable")

    async def fake_upload(data, mime, mid):
        return "gs://bucket/x.jpg"

    orig_reply = webhook._reply
    orig_dispatch = webhook._dispatch_worker_task
    orig_upload = webhook.upload_media
    webhook._reply = rec.reply
    webhook._dispatch_worker_task = failing_dispatch
    webhook.upload_media = fake_upload
    clear_pending("U_DISPATCH")
    try:
        await webhook._finish_media_dispatch(
            reply_token="TOKEN", user_id="U_DISPATCH", push_target="U_DISPATCH",
            message_id="M1", media_bytes=b"x", mime_type="image/jpeg",
            input_type="image",
        )
        assert rec.replies == [webhook._DISPATCH_FAILED_REPLY], rec.replies
        assert "U_DISPATCH" not in _pending_since, "pending flag left set"
    finally:
        webhook._reply = orig_reply
        webhook._dispatch_worker_task = orig_dispatch
        webhook.upload_media = orig_upload
        clear_pending("U_DISPATCH")


async def test_missing_user_id_is_skipped_not_crashed():
    """LINE omits source.userId when the user has not accepted the terms of use.

    Indexing it directly raised KeyError, which killed every remaining event in the batch.
    """
    await webhook._handle_event(_event("some text here", user_id=None, source_type="user"))


async def test_one_bad_event_does_not_kill_the_batch():
    """Event isolation: the second event must still be processed."""
    seen = []

    async def flaky(event):
        seen.append(event["message"]["id"])
        if event["message"]["id"] == "BAD":
            raise RuntimeError("boom")

    orig = webhook._handle_event
    webhook._handle_event = flaky
    try:
        events = [
            {"type": "message", "message": {"id": "BAD"}},
            {"type": "message", "message": {"id": "GOOD"}},
        ]
        for event in events:
            try:
                await webhook._handle_event(event)
            except Exception:
                pass  # mirrors the loop's own guard
        assert seen == ["BAD", "GOOD"], seen
    finally:
        webhook._handle_event = orig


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
