"""llm_service tests: score-to-risk math, JSON parsing, and the retry/fallback ladder.

_calculate_risk_score / _resolve_verdict_label / _parse_llm_response had no coverage even
though they're the only place risk_score and verdict_label are actually computed -- a bug
here means every user sees a wrong number with no signal anything is off (this is exactly
the "confident wrong answer" shape flagged in PROGRESS.md's known-issues list). assess_claim
is tested by stubbing _generate (the single Gemini call seam), so the retry ladder
(temperature 0 -> 0.3 -> 0.7, then fallback) runs in milliseconds with no Vertex AI call.

    python3 tests/test_llm_response_parsing.py      # standalone
    python3 -m pytest tests/ -v                      # with pytest installed
"""

import asyncio
import json
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app.services.llm_service as llm_service  # noqa: E402


def _patch(monkeypatch: dict, **updates):
    for name, value in updates.items():
        monkeypatch[name] = getattr(llm_service, name)
        setattr(llm_service, name, value)


def _restore(monkeypatch: dict):
    for name, value in monkeypatch.items():
        setattr(llm_service, name, value)


def _empty_context():
    return {"has_results": False, "rag_results": [], "api_results": []}


def _cleaned_input(text="測試訊息"):
    return {
        "line_user_id": "U1", "message_id": "M1", "input_type": "text",
        "cleaned_text": text, "source_url": None, "original_length": len(text),
        "truncated": False,
    }


# ---------------------------------------------------------------------------
# Model wiring: gemini-2.5-flash was retired on Vertex AI (2026-10-20)
# ---------------------------------------------------------------------------

def test_client_targets_vertex_ai_on_the_gemini_location():
    api_client = llm_service._client._api_client
    assert api_client.vertexai is True, "must bill through the GCP project, not an API key"
    assert api_client.location == llm_service.GEMINI_LOCATION, api_client.location


def test_default_model_is_not_the_retired_one():
    from app.core import config

    if "GEMINI_MODEL" not in os.environ:
        assert config.GEMINI_MODEL == "gemini-3.8-flash"
        assert config.GEMINI_LOCATION == "global"


def test_gemini_location_does_not_move_the_shared_vertex_init():
    """The embedding service relies on vertexai.init staying on VERTEX_AI_LOCATION."""
    import app.services.embedding_service  # noqa: F401
    from app.core.config import VERTEX_AI_LOCATION
    from google.cloud.aiplatform import initializer

    assert initializer.global_config.location == VERTEX_AI_LOCATION


def test_scoring_configs_carry_system_prompt_and_schema():
    for config, temperature in zip(llm_service._generation_configs, (0, 0.3, 0.7)):
        assert config.system_instruction == llm_service._SYSTEM_PROMPT
        assert config.temperature == temperature
        assert config.response_mime_type == "application/json"
        assert config.automatic_function_calling.disable is True


async def test_extract_text_from_media_sends_bytes_without_scoring_prompt():
    calls = []

    async def fake_generate(contents, config):
        calls.append((contents, config))
        return "  圖片上的文字  "

    saved = {}
    _patch(saved, _generate=fake_generate)
    try:
        text = await llm_service.extract_text_from_media(b"\x89PNG", "image/png")
        assert text == "圖片上的文字"
        contents, config = calls[0]
        assert contents[0] == llm_service._EXTRACT_PROMPT
        assert contents[1].inline_data.data == b"\x89PNG"
        assert contents[1].inline_data.mime_type == "image/png"
        assert config is llm_service._extract_config
        assert config.system_instruction is None, "scoring prompt must not leak into OCR"
    finally:
        _restore(saved)


async def test_extract_text_from_media_reads_gcs_uri():
    calls = []

    async def fake_generate(contents, config):
        calls.append(contents)
        return "影片字幕"

    saved = {}
    _patch(saved, _generate=fake_generate)
    try:
        text = await llm_service.extract_text_from_media("gs://bucket/line-media/1.mp4", "video/mp4")
        assert text == "影片字幕"
        part = calls[0][1]
        assert part.file_data.file_uri == "gs://bucket/line-media/1.mp4"
        assert part.file_data.mime_type == "video/mp4"
    finally:
        _restore(saved)


async def test_extract_text_from_media_returns_empty_string_on_error():
    async def failing_generate(contents, config):
        raise RuntimeError("404 model not found")

    saved = {}
    _patch(saved, _generate=failing_generate)
    try:
        assert await llm_service.extract_text_from_media(b"x", "image/jpeg") == ""
    finally:
        _restore(saved)


# ---------------------------------------------------------------------------
# _calculate_risk_score / _resolve_verdict_label
# ---------------------------------------------------------------------------

def test_calculate_risk_score_inverts_credibility():
    scores = {"source_credibility": 100, "factual_accuracy": 100,
              "logical_consistency": 100, "timeliness": 100}
    assert llm_service._calculate_risk_score(scores) == 0

    scores = {"source_credibility": 0, "factual_accuracy": 0,
              "logical_consistency": 0, "timeliness": 0}
    assert llm_service._calculate_risk_score(scores) == 100


def test_calculate_risk_score_applies_documented_weights():
    """source_credibility is weighted 0.35: 100 there and 0 everywhere else must land at
    risk 65, not risk 75 (an equal-weight average) or risk 0."""
    scores = {"source_credibility": 100, "factual_accuracy": 0,
              "logical_consistency": 0, "timeliness": 0}
    assert llm_service._calculate_risk_score(scores) == 65


def test_resolve_verdict_label_boundaries():
    assert llm_service._resolve_verdict_label(0) == "低風險"
    assert llm_service._resolve_verdict_label(30) == "低風險"
    assert llm_service._resolve_verdict_label(31) == "中風險"
    assert llm_service._resolve_verdict_label(69) == "中風險"
    assert llm_service._resolve_verdict_label(70) == "高風險"
    assert llm_service._resolve_verdict_label(100) == "高風險"


# ---------------------------------------------------------------------------
# _collect_source_urls
# ---------------------------------------------------------------------------

def test_collect_source_urls_dedupes_and_caps_at_five():
    context = {
        "rag_results": [
            {"source_url": "https://a", "source": "s", "similarity": 0.9,
             "text": "t", "verdict": "v"},
            {"source_url": "https://a", "source": "s", "similarity": 0.8,
             "text": "t", "verdict": "v"},  # duplicate, must not appear twice
        ],
        "api_results": [
            {"source_url": f"https://b{i}", "source": "s", "claim": "c",
             "verdict": "v", "publisher": "p"} for i in range(6)
        ],
        "has_results": True,
    }
    urls = llm_service._collect_source_urls(context)
    assert urls.count("https://a") == 1
    assert len(urls) == 5, urls


def test_collect_source_urls_skips_falsy_urls():
    context = {
        "rag_results": [
            {"source_url": "", "source": "s", "similarity": 0.9, "text": "t", "verdict": "v"},
            {"source_url": None, "source": "s", "similarity": 0.9, "text": "t", "verdict": "v"},
            {"source_url": "https://real", "source": "s", "similarity": 0.9,
             "text": "t", "verdict": "v"},
        ],
        "api_results": [],
        "has_results": True,
    }
    urls = llm_service._collect_source_urls(context)
    assert urls == ["https://real"], urls


# ---------------------------------------------------------------------------
# _parse_llm_response
# ---------------------------------------------------------------------------

def _llm_json(scores, verdict_label="低風險", confidence="high", keywords=None, risk_warning=""):
    return json.dumps({
        "scores": scores,
        "verdict_label": verdict_label,
        "ai_summary": "測試摘要文字",
        "extracted_keywords": keywords or ["關鍵字"],
        "risk_warning": risk_warning,
        "confidence": confidence,
    }, ensure_ascii=False)


def test_parse_llm_response_strips_markdown_code_fence():
    scores = {"source_credibility": 100, "factual_accuracy": 100,
              "logical_consistency": 100, "timeliness": 100}
    raw = "```json\n" + _llm_json(scores, verdict_label="低風險") + "\n```"
    result = llm_service._parse_llm_response(raw, _empty_context())
    assert result["risk_score"] == 0
    assert result["verdict_label"] == "低風險"
    assert result["fallback_used"] is False


def test_parse_llm_response_overrides_llm_label_with_computed_one():
    """The LLM's own verdict_label is only honored when it says 無法判斷; otherwise the
    label must come from the risk_score math, so a hallucinated label can't drift from the
    number next to it (this is the whole point of recomputing it server-side)."""
    scores = {"source_credibility": 20, "factual_accuracy": 10,
              "logical_consistency": 30, "timeliness": 50}
    raw = _llm_json(scores, verdict_label="低風險")  # LLM says low risk...
    result = llm_service._parse_llm_response(raw, _empty_context())
    # weighted credibility = 20*.35 + 10*.35 + 30*.2 + 50*.1 = 22 -> risk_score 78 -> 高風險
    assert result["risk_score"] == 78, result["risk_score"]
    assert result["verdict_label"] == "高風險", result["verdict_label"]


def test_parse_llm_response_keeps_cannot_determine_label_verbatim():
    scores = {"source_credibility": 50, "factual_accuracy": 50,
              "logical_consistency": 50, "timeliness": 50}
    raw = _llm_json(scores, verdict_label="無法判斷")
    result = llm_service._parse_llm_response(raw, _empty_context())
    assert result["verdict_label"] == "無法判斷"


def test_parse_llm_response_truncates_keywords_to_five():
    scores = {"source_credibility": 50, "factual_accuracy": 50,
              "logical_consistency": 50, "timeliness": 50}
    raw = _llm_json(scores, keywords=[f"kw{i}" for i in range(8)])
    result = llm_service._parse_llm_response(raw, _empty_context())
    assert len(result["extracted_keywords"]) == 5


def test_parse_llm_response_passes_through_risk_warning():
    scores = {"source_credibility": 50, "factual_accuracy": 50,
              "logical_consistency": 50, "timeliness": 50}
    warning = "⚠️ 提醒您留意，此為測試謠言，請勿轉傳以免誤導他人。"
    raw = _llm_json(scores, risk_warning=warning)
    result = llm_service._parse_llm_response(raw, _empty_context())
    assert result["risk_warning"] == warning


def test_parse_llm_response_defaults_risk_warning_to_empty_string():
    scores = {"source_credibility": 50, "factual_accuracy": 50,
              "logical_consistency": 50, "timeliness": 50}
    raw = json.dumps({
        "scores": scores,
        "verdict_label": "低風險",
        "ai_summary": "測試摘要文字",
        "extracted_keywords": [],
        "confidence": "high",
    }, ensure_ascii=False)
    result = llm_service._parse_llm_response(raw, _empty_context())
    assert result["risk_warning"] == ""


def test_parse_llm_response_pulls_source_urls_from_context_not_from_llm():
    scores = {"source_credibility": 50, "factual_accuracy": 50,
              "logical_consistency": 50, "timeliness": 50}
    raw = _llm_json(scores)
    context = {
        "has_results": True,
        "rag_results": [{"source_url": "https://kb/1", "source": "s", "similarity": 0.9,
                          "text": "t", "verdict": "v"}],
        "api_results": [],
    }
    result = llm_service._parse_llm_response(raw, context)
    assert result["rag_source_urls"] == ["https://kb/1"]


# ---------------------------------------------------------------------------
# assess_claim: empty input, retry ladder, fallback
# ---------------------------------------------------------------------------

async def test_assess_claim_skips_llm_for_blank_text():
    calls = []
    saved = {}
    _patch(saved)  # nothing to override, but keep the try/finally symmetry
    try:
        result = await llm_service.assess_claim(_cleaned_input("   "), _empty_context())
        assert result["fallback_used"] is True
        assert result["risk_score"] == -1
    finally:
        _restore(saved)


async def test_assess_claim_succeeds_on_first_attempt_no_retry():
    scores = {"source_credibility": 90, "factual_accuracy": 90,
              "logical_consistency": 90, "timeliness": 90}
    calls = []

    async def fake_generate(prompt, config):
        calls.append(config)
        return _llm_json(scores, verdict_label="低風險")

    saved = {}
    _patch(saved, _generate=fake_generate)
    try:
        result = await llm_service.assess_claim(_cleaned_input(), _empty_context())
        assert len(calls) == 1, "must not retry when the first attempt succeeds"
        assert calls[0] is llm_service._generation_configs[0], "first attempt uses temp=0"
        assert result["fallback_used"] is False
        assert result["risk_score"] == 10
    finally:
        _restore(saved)


async def test_assess_claim_retries_with_next_config_then_succeeds():
    scores = {"source_credibility": 50, "factual_accuracy": 50,
              "logical_consistency": 50, "timeliness": 50}
    calls = []

    async def flaky_generate(prompt, config):
        calls.append(config)
        if len(calls) == 1:
            raise RuntimeError("503 Service Unavailable")
        return _llm_json(scores)

    saved = {}
    _patch(saved, _generate=flaky_generate, asyncio=types.SimpleNamespace(
        wait_for=asyncio.wait_for, sleep=lambda seconds: asyncio.sleep(0),
    ))
    try:
        result = await llm_service.assess_claim(_cleaned_input(), _empty_context())
        assert len(calls) == 2, "must retry exactly once after a single failure"
        assert calls[0] is llm_service._generation_configs[0]
        assert calls[1] is llm_service._generation_configs[1], "retry must escalate temperature"
        assert result["fallback_used"] is False
    finally:
        _restore(saved)


async def test_assess_claim_falls_back_after_every_attempt_fails():
    calls = []

    async def always_fails(prompt, config):
        calls.append(config)
        raise RuntimeError("permanent outage")

    saved = {}
    _patch(saved, _generate=always_fails, asyncio=types.SimpleNamespace(
        wait_for=asyncio.wait_for, sleep=lambda seconds: asyncio.sleep(0),
    ))
    try:
        result = await llm_service.assess_claim(_cleaned_input(), _empty_context())
        assert len(calls) == len(llm_service._generation_configs), calls
        assert result["fallback_used"] is True
        assert result["risk_score"] == -1
        assert result["verdict_label"] == "無法判斷"
    finally:
        _restore(saved)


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
