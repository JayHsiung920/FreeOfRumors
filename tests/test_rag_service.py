"""rag_service tests: the similarity threshold, dedup, and fan-out logic around the SQL.

This is exactly the code that was silently broken from 2026-05 to 2026-09 (see
test_embedding_contract.py) -- it produced [] for every query without ever raising, so a
regression here would look identical to "no rumour matched" all over again. These tests
don't touch a real Postgres/pgvector instance; they replace async_session with a fake
whose .execute() returns canned rows, so what's actually under test is
search_similar_claims' own logic: the _MIN_SIMILARITY cutoff, the per-source_url dedup,
and top_k truncation happening in that order. fetch_google_fact_check / fetch_cofacts_api
are tested by stubbing httpx.AsyncClient so a live API outage can't fail the build.

    python3 tests/test_rag_service.py      # standalone
    python3 -m pytest tests/ -v            # with pytest installed
"""

import asyncio
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app.services.rag_service as rag_service  # noqa: E402


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

def _row(source_name="Cofacts", verdict="含有錯誤訊息", source_url="https://x/1",
         rag_text="謠言內文", similarity=0.9):
    return types.SimpleNamespace(
        source_name=source_name, verdict=verdict, source_url=source_url,
        rag_text=rag_text, similarity=similarity,
    )


class FakeAsyncCM:
    def __init__(self, value):
        self._value = value

    async def __aenter__(self):
        return self._value

    async def __aexit__(self, *exc):
        return False


class FakeQueryResult:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows


class FakeSession:
    def __init__(self, rows):
        self._rows = rows

    async def execute(self, *args, **kwargs):
        return FakeQueryResult(self._rows)


def _session_factory(rows):
    return lambda: FakeAsyncCM(FakeSession(rows))


class FakeHttpResponse:
    def __init__(self, data):
        self._data = data

    def json(self):
        return self._data


class FakeAsyncClient:
    """Replaces httpx.AsyncClient. get()/post() are overridden per test."""

    def __init__(self, response=None, error: Exception | None = None, *args, **kwargs):
        self._response = response
        self._error = error

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, *args, **kwargs):
        if self._error:
            raise self._error
        return self._response

    async def post(self, *args, **kwargs):
        return await self.get(*args, **kwargs)


def _patch(monkeypatch: dict, **updates):
    for name, value in updates.items():
        monkeypatch[name] = getattr(rag_service, name)
        setattr(rag_service, name, value)


def _restore(monkeypatch: dict):
    for name, value in monkeypatch.items():
        setattr(rag_service, name, value)


async def _fake_embedding(text_content):
    return [0.1, 0.2, 0.3]


# ---------------------------------------------------------------------------
# search_similar_claims
# ---------------------------------------------------------------------------

async def test_search_similar_claims_returns_empty_for_blank_query():
    called = []
    saved = {}
    _patch(saved, get_embedding=lambda t: called.append(t))
    try:
        result = await rag_service.search_similar_claims("   ")
        assert result == []
        assert called == [], "must not embed a blank query"
    finally:
        _restore(saved)


async def test_search_similar_claims_returns_empty_when_embedding_fails():
    saved = {}

    async def empty_embedding(text_content):
        return []

    _patch(saved, get_embedding=empty_embedding)
    try:
        result = await rag_service.search_similar_claims("某個謠言")
        assert result == []
    finally:
        _restore(saved)


async def test_search_similar_claims_filters_below_threshold():
    rows = [
        _row(source_url="https://x/1", similarity=0.9),
        _row(source_url="https://x/2", similarity=0.74),  # just under 0.75
        _row(source_url="https://x/3", similarity=0.75),  # exactly at the cutoff
    ]
    saved = {}
    _patch(saved, get_embedding=_fake_embedding, async_session=_session_factory(rows))
    try:
        result = await rag_service.search_similar_claims("某個謠言")
        urls = [r["source_url"] for r in result]
        assert "https://x/2" not in urls, "below-threshold row must be excluded"
        assert "https://x/1" in urls
        assert "https://x/3" in urls, "the threshold itself must be inclusive (>=)"
    finally:
        _restore(saved)


async def test_search_similar_claims_dedupes_by_source_url():
    """Cofacts corpus has near-duplicate articles; a repeated source_url must not fill
    more than one of the top_k slots (the microwave-cancer regression from 2026-09-02)."""
    rows = [
        _row(source_url="https://dup", similarity=0.95),
        _row(source_url="https://dup", similarity=0.94),
        _row(source_url="https://unique", similarity=0.90),
    ]
    saved = {}
    _patch(saved, get_embedding=_fake_embedding, async_session=_session_factory(rows))
    try:
        result = await rag_service.search_similar_claims("某個謠言", top_k=3)
        urls = [r["source_url"] for r in result]
        assert urls.count("https://dup") == 1, urls
        assert "https://unique" in urls
        assert len(result) == 2, "only two distinct source_urls existed"
    finally:
        _restore(saved)


async def test_search_similar_claims_respects_top_k_after_dedup():
    rows = [_row(source_url=f"https://x/{i}", similarity=0.9) for i in range(10)]
    saved = {}
    _patch(saved, get_embedding=_fake_embedding, async_session=_session_factory(rows))
    try:
        result = await rag_service.search_similar_claims("某個謠言", top_k=3)
        assert len(result) == 3, len(result)
    finally:
        _restore(saved)


async def test_search_similar_claims_survives_db_exception():
    saved = {}

    def broken_session_factory():
        raise RuntimeError("connection refused")

    _patch(saved, get_embedding=_fake_embedding, async_session=broken_session_factory)
    try:
        result = await rag_service.search_similar_claims("某個謠言")
        assert result == []
    finally:
        _restore(saved)


# ---------------------------------------------------------------------------
# fetch_google_fact_check / fetch_cofacts_api: must degrade to [] on any failure
# ---------------------------------------------------------------------------

async def test_fetch_google_fact_check_returns_empty_on_http_error():
    saved = {}
    _patch(saved, httpx=types.SimpleNamespace(
        AsyncClient=lambda *a, **k: FakeAsyncClient(error=RuntimeError("timeout"))
    ))
    try:
        result = await rag_service.fetch_google_fact_check("疫苗")
        assert result == []
    finally:
        _restore(saved)


async def test_fetch_google_fact_check_parses_claims():
    payload = {
        "claims": [
            {
                "text": "喝鹽水可以殺菌",
                "claimReview": [{
                    "publisher": {"name": "台灣事實查核中心"},
                    "textualRating": "錯誤",
                    "url": "https://tfc.example/1",
                }],
            },
        ]
    }
    saved = {}
    _patch(saved, httpx=types.SimpleNamespace(
        AsyncClient=lambda *a, **k: FakeAsyncClient(response=FakeHttpResponse(payload))
    ))
    try:
        result = await rag_service.fetch_google_fact_check("鹽水殺菌")
        assert len(result) == 1
        assert result[0]["publisher"] == "台灣事實查核中心"
        assert result[0]["verdict"] == "錯誤"
        assert result[0]["source_url"] == "https://tfc.example/1"
    finally:
        _restore(saved)


async def test_fetch_cofacts_api_returns_empty_on_http_error():
    saved = {}
    _patch(saved, httpx=types.SimpleNamespace(
        AsyncClient=lambda *a, **k: FakeAsyncClient(error=RuntimeError("timeout"))
    ))
    try:
        result = await rag_service.fetch_cofacts_api("疫苗")
        assert result == []
    finally:
        _restore(saved)


async def test_fetch_cofacts_api_skips_articles_without_replies():
    payload = {
        "data": {
            "ListArticles": {
                "edges": [
                    {"node": {"id": "1", "text": "無人回覆的文章", "articleReplies": []}},
                    {"node": {"id": "2", "text": "已有回覆的文章", "articleReplies": [
                        {"reply": {"type": "RUMOR", "text": "這是謠言"}}
                    ]}},
                ]
            }
        }
    }
    saved = {}
    _patch(saved, httpx=types.SimpleNamespace(
        AsyncClient=lambda *a, **k: FakeAsyncClient(response=FakeHttpResponse(payload))
    ))
    try:
        result = await rag_service.fetch_cofacts_api("某個謠言")
        assert len(result) == 1
        assert result[0]["verdict"] == "RUMOR"
        assert result[0]["source_url"] == "https://cofacts.tw/article/2"
    finally:
        _restore(saved)


# ---------------------------------------------------------------------------
# get_verification_context: combining and the has_results flag
# ---------------------------------------------------------------------------

async def test_get_verification_context_has_results_true_from_api_alone():
    """RAG can be legitimately empty while a live API still has something -- has_results
    must reflect either source, not just the local knowledge base."""
    saved = {}

    async def empty_rag(query_text, top_k=3):
        return []

    async def one_google(query_text):
        return [{"source": "Google 查核工具", "source_url": "https://g/1",
                  "claim": "c", "verdict": "v", "publisher": "p"}]

    async def empty_cofacts(query_text):
        return []

    _patch(
        saved,
        search_similar_claims=empty_rag,
        fetch_google_fact_check=one_google,
        fetch_cofacts_api=empty_cofacts,
    )
    try:
        context = await rag_service.get_verification_context("某個謠言")
        assert context["has_results"] is True
        assert context["rag_results"] == []
        assert len(context["api_results"]) == 1
    finally:
        _restore(saved)


async def test_get_verification_context_has_results_false_when_all_empty():
    saved = {}

    async def empty(*args, **kwargs):
        return []

    _patch(
        saved,
        search_similar_claims=empty,
        fetch_google_fact_check=empty,
        fetch_cofacts_api=empty,
    )
    try:
        context = await rag_service.get_verification_context("某個謠言")
        assert context["has_results"] is False
    finally:
        _restore(saved)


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
