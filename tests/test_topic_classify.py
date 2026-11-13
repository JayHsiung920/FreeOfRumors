"""scripts/topic_classify.py: reply parsing, retry behavior, text selection and the privacy shape.

Fully offline: the model and the database are never touched. A fake `call` stands in for Gemini.

    python3 -m pytest tests/test_topic_classify.py -v
"""

import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import topic_classify as tc  # noqa: E402

TAIPEI = ZoneInfo("Asia/Taipei")


def _reply(*pairs):
    return json.dumps([{"id": i, "topic": t} for i, t in pairs])


def _row(**kw):
    base = dict(
        log_id=1,
        timestamp=datetime(2026, 10, 10, 17, 0, tzinfo=timezone.utc),  # 01:00 next day in Taipei
        input_type="text", content="喝鹽水可以殺菌", ocr_asr_text=None, ai_summary="此為謠言。",
        extracted_keywords=["鹽水", "殺菌"], verdict_label="高風險", confidence="high",
        fallback_used=False, rag_source_urls=["https://example.org/a"],
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_taxonomy_is_consistent():
    assert len(set(tc.TOPIC_KEYS)) == len(tc.TOPIC_KEYS)
    assert "other" in tc.TOPIC_KEYS  # the model needs somewhere to put unclear messages
    assert tc.UNCLASSIFIED not in tc.TOPIC_KEYS


def test_prompt_lists_every_topic_and_numbers_items_from_zero():
    prompt = tc.build_prompt(["甲", "乙"])
    for key, label, _ in tc.TOPICS:
        assert key in prompt and label in prompt
    assert "[0] 甲" in prompt and "[1] 乙" in prompt


def test_parse_response_maps_ids_to_topics():
    assert tc.parse_response(_reply((0, "health"), (1, "scam")), 2) == {0: "health", 1: "scam"}


def test_parse_response_drops_untrustworthy_entries():
    raw = json.dumps([
        {"id": 0, "topic": "health"},
        {"id": 0, "topic": "scam"},        # duplicate id: first one wins
        {"id": 5, "topic": "food"},        # out of range
        {"id": 1, "topic": "astrology"},   # not in the taxonomy
        {"id": "2", "topic": "life"},      # id is not an int
        "junk",
    ])
    assert tc.parse_response(raw, 3) == {0: "health"}


def test_parse_response_rejects_non_arrays():
    try:
        tc.parse_response('{"id": 0}', 1)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_classify_batch_fills_holes_by_retrying():
    replies = iter([_reply((0, "health")), _reply((1, "food"))])
    out = tc.classify_batch(["a", "b"], lambda prompt: next(replies), sleep=lambda s: None)
    assert out == ["health", "food"]


def test_classify_batch_gives_up_as_unclassified_not_other():
    def broken(prompt):
        raise RuntimeError("quota")

    calls = []
    out = tc.classify_batch(["a", "b"], lambda p: calls.append(p) or broken(p), sleep=lambda s: None)
    assert out == [tc.UNCLASSIFIED, tc.UNCLASSIFIED]  # a failed call must not look like "other"
    assert len(calls) == tc.MAX_ATTEMPTS


def test_classify_all_keeps_order_across_batches_and_skips_empty_text():
    def call(prompt):
        # Echo a topic derived from the text so order mix-ups would show.
        items = [line for line in prompt.splitlines() if line.startswith("[")]
        return json.dumps([{"id": i, "topic": "health" if "藥" in line else "scam"}
                           for i, line in enumerate(items)])

    texts = ["藥", "", "騙", "藥", "騙"]
    out = tc.classify_all(texts, call, batch_size=2, workers=2)
    assert out == ["health", "other", "scam", "health", "scam"]


def test_classification_text_prefers_users_words_then_summary():
    assert "喝鹽水可以殺菌" in tc.classification_text(_row())
    assert "關鍵詞：鹽水、殺菌" in tc.classification_text(_row())
    media = _row(input_type="image", content="gs://bucket/x.jpg", ocr_asr_text="這是圖片上的字")
    text = tc.classification_text(media)
    assert "這是圖片上的字" in text and "gs://" not in text  # the storage path is not a message
    silent = _row(input_type="video", content="gs://bucket/x.mp4", ocr_asr_text=None, extracted_keywords=None)
    assert tc.classification_text(silent) == "此為謠言。"
    assert tc.classification_text(_row(input_type="video", ocr_asr_text=None, ai_summary=None)) == ""


def test_classification_text_is_clipped():
    long = _row(content="字" * 5000, extracted_keywords=None)
    assert len(tc.classification_text(long)) == tc.CHECK_TEXT_CHARS


def test_check_record_is_content_free_and_uses_report_timezone():
    record = tc.check_record(_row(input_type="audio"), "health", TAIPEI)
    assert record["date"] == "2026-10-11"  # UTC evening is already the next day in Taipei
    assert record["input_type"] == "voice"
    assert record["has_sources"] is True
    # Exactly these keys: no message text, no user or chat identifier can sneak into the CSV.
    assert set(record) == {"log_id", "date", "input_type", "topic", "verdict", "confidence",
                           "fallback_used", "has_sources"}


def test_queries_never_select_user_identifiers():
    sql = str(tc._CHECKS_QUERY).lower()
    for forbidden in ("line_user_id", "chat_id", "users"):
        assert forbidden not in sql


def test_summarize_checks_counts_quality_signals():
    def rec(topic, verdict, sources=True, confidence="high"):
        return {"topic": topic, "verdict": verdict, "has_sources": sources, "confidence": confidence}

    summary = tc.summarize_checks([
        rec("health", "高風險"), rec("health", "低風險", sources=False),
        rec("health", "無法判斷", sources=False, confidence="low"), rec("scam", "高風險"),
    ])
    health = next(t for t in summary["topics"] if t["topic"] == "health")
    assert (health["count"], health["high"], health["low"], health["undetermined"]) == (3, 1, 1, 1)
    assert (health["no_source"], health["low_confidence"]) == (2, 1)
    assert [t["topic"] for t in summary["topics"]] == ["health", "scam"]  # taxonomy order


def test_compare_distributions_gap_sign():
    rows = tc.compare_distributions(Counter(health=6, food=4), Counter(health=2, food=8))
    by = {r["topic"]: r for r in rows}
    assert by["health"]["gap"] > 0  # users ask about health more than the corpus covers it
    assert by["food"]["gap"] < 0
    assert abs(sum(r["gap"] for r in rows)) < 1e-9


def test_render_handles_empty_input():
    assert "沒有資料" in tc.render_checks(tc.summarize_checks([]))
    assert tc.compare_distributions(Counter(), Counter()) == []
