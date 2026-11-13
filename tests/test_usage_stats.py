"""scripts/usage_stats.py: the aggregation, anonymization and privacy guarantees.

Fully offline: the database query is never run. Rows are hand-built stand-ins for what the
query returns, so these tests pin down the arithmetic (new vs returning users, bucket edges,
timezone day boundaries, fallback handling) and the promise that no message content is read.

    python3 tests/test_usage_stats.py      # standalone
    python3 -m pytest tests/ -v            # with pytest installed
"""

import os
import sys
from datetime import date, datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import usage_stats  # noqa: E402

TAIPEI = ZoneInfo("Asia/Taipei")


def _row(user="U1", ts=None, kind="text", verdict="低風險", score=10, confidence="high",
         fallback=False, sources=("https://example.org/a",), **recorded_since_1006):
    """recorded_since_1006: source_type, chat_id, total_ms, worker_ms -- omitted for older rows."""
    return SimpleNamespace(
        **recorded_since_1006,
        line_user_id=user,
        timestamp=ts or datetime(2026, 10, 10, 4, 0, tzinfo=timezone.utc),
        input_type=kind,
        verdict_label=verdict,
        risk_score=score,
        confidence=confidence,
        fallback_used=fallback,
        rag_source_urls=list(sources),
    )


def _summary(rows, **kwargs):
    checks = usage_stats.load_checks(rows, TAIPEI)
    return usage_stats.build_summary(checks, **kwargs)


def _utc(day, hour=4):
    return datetime(2026, 10, day, hour, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Privacy
# ---------------------------------------------------------------------------

def test_query_never_selects_message_content():
    sql = str(usage_stats._QUERY).lower()
    for forbidden in ("content", "ocr_asr_text", "ai_summary", "extracted_keywords"):
        assert forbidden not in sql
    for needed in ("source_type", "chat_id", "total_ms", "worker_ms"):
        assert needed in sql


def test_anonymize_is_stable_salted_and_hides_the_id():
    a = usage_stats.anonymize("Uabc123")
    assert a == usage_stats.anonymize("Uabc123")
    assert a != usage_stats.anonymize("Uabc123", salt="other")
    assert a != usage_stats.anonymize("Uabc124")
    assert len(a) == 8 and "abc123" not in a


def test_terminal_output_never_contains_raw_user_ids():
    rows = [_row(user="Uprivate0123456789", ts=_utc(10)), _row(user="Uprivate0123456789", ts=_utc(11))]
    checks = usage_stats.load_checks(rows, TAIPEI)
    summary = usage_stats.build_summary(checks)
    text = usage_stats.render_text(summary) + usage_stats.render_per_user(summary)
    assert "Uprivate" not in text


# ---------------------------------------------------------------------------
# Loading rows
# ---------------------------------------------------------------------------

def test_day_is_decided_in_the_report_timezone():
    # 16:30 UTC on the 10th is 00:30 on the 11th in Taipei.
    (check,) = usage_stats.load_checks([_row(ts=datetime(2026, 10, 10, 16, 30, tzinfo=timezone.utc))], TAIPEI)
    assert check.day == date(2026, 10, 11)
    assert check.at.hour == 0


def test_naive_timestamp_is_read_as_utc_and_missing_timestamp_is_skipped():
    naive = _row(ts=datetime(2026, 10, 10, 16, 30))
    missing = _row()
    missing.timestamp = None
    checks = usage_stats.load_checks([naive, missing], TAIPEI)
    assert len(checks) == 1 and checks[0].day == date(2026, 10, 11)


def test_exclude_matches_raw_or_anonymized_id():
    rows = [_row(user="Ualice"), _row(user="Ubob"), _row(user="Ucarol")]
    by_raw = usage_stats.load_checks(rows, TAIPEI, exclude=["Ualice"])
    by_anon = usage_stats.load_checks(rows, TAIPEI, exclude=[usage_stats.anonymize("Ubob")])
    assert {c.user for c in by_raw} == {usage_stats.anonymize("Ubob"), usage_stats.anonymize("Ucarol")}
    assert {c.user for c in by_anon} == {usage_stats.anonymize("Ualice"), usage_stats.anonymize("Ucarol")}


def test_legacy_audio_label_is_reported_as_voice():
    checks = usage_stats.load_checks([_row(kind="audio"), _row(kind="voice"), _row(kind="image")], TAIPEI)
    assert [c.input_type for c in checks] == ["voice", "voice", "image"]


def test_fallback_check_has_no_score():
    (check,) = usage_stats.load_checks([_row(verdict="無法判斷", score=-1, fallback=True)], TAIPEI)
    assert check.risk_score is None and check.fallback_used


def test_count_sources_handles_every_shape_the_json_column_can_return():
    assert usage_stats._count_sources(["a", "b"]) == 2
    assert usage_stats._count_sources('["a"]') == 1
    for empty in (None, [], "[]", "null", "not json", 5):
        assert usage_stats._count_sources(empty) == 0


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def test_empty_window_is_reported_not_crashed():
    summary = _summary([_row(ts=_utc(10))], since=date(2026, 11, 1))
    assert summary["checks"] == 0
    assert "No completed checks" in usage_stats.render_text(summary)


def test_users_checks_and_returning_users():
    rows = [
        _row(user="Ua", ts=_utc(10)), _row(user="Ua", ts=_utc(10, 6)),   # same day twice
        _row(user="Ub", ts=_utc(10)), _row(user="Ub", ts=_utc(12)),      # two different days
        _row(user="Uc", ts=_utc(12)),
    ]
    s = _summary(rows)
    assert (s["checks"], s["users"]) == (5, 3)
    assert s["returning_users"] == 1  # only Ub came back on another day
    assert s["checks_per_user_max"] == 2
    assert s["active_days"] == 2 and s["span_days"] == 3


def test_checks_per_user_buckets_split_at_their_edges():
    rows = []
    for user, n in (("U1", 1), ("U2", 2), ("U3", 3), ("U4", 4), ("U5", 9), ("U6", 10)):
        rows += [_row(user=user, ts=_utc(10)) for _ in range(n)]
    buckets = _summary(rows)["user_buckets"]
    assert buckets == {"1 check": 1, "2-3 checks": 2, "4-9 checks": 2, "10+ checks": 1}


def test_new_users_are_judged_against_history_before_the_window():
    rows = [
        _row(user="Uold", ts=_utc(5)),                              # before the window
        _row(user="Uold", ts=_utc(10)), _row(user="Unew", ts=_utc(10)),
    ]
    s = _summary(rows, since=date(2026, 10, 10))
    assert s["users"] == 2
    (day,) = s["daily"]
    assert day["new_users"] == 1  # Uold is a returning user, not a new one


def test_daily_rows_fill_quiet_days_with_zero():
    s = _summary([_row(ts=_utc(10)), _row(ts=_utc(13))])
    assert [d["checks"] for d in s["daily"]] == [1, 0, 0, 1]


def test_weekly_rows_start_on_monday():
    # 2026-10-10 is a Saturday and 2026-10-12 a Monday: two different weeks.
    s = _summary([_row(ts=_utc(10)), _row(ts=_utc(12))])
    assert [w["week_start"] for w in s["weekly"]] == [date(2026, 10, 5), date(2026, 10, 12)]


def test_window_bounds_are_inclusive():
    rows = [_row(ts=_utc(d)) for d in (9, 10, 11, 12)]
    assert _summary(rows, since=date(2026, 10, 10), until=date(2026, 10, 11))["checks"] == 2


def test_risk_mix_and_score_stats_leave_out_fallback_results():
    rows = [
        _row(verdict="低風險", score=10), _row(verdict="中風險", score=50),
        _row(verdict="高風險", score=90), _row(verdict="高風險", score=70),
        _row(verdict="無法判斷", score=-1, fallback=True, confidence="low", sources=()),
    ]
    s = _summary(rows)
    assert s["verdicts"] == {"低風險": 1, "中風險": 1, "高風險": 2, "無法判斷": 1}
    assert s["fallback_checks"] == 1
    assert s["scored_checks"] == 4  # the -1 fallback score is not a score
    assert s["score_mean"] == 55 and (s["score_min"], s["score_max"]) == (10, 90)
    assert s["checks_with_sources"] == 4


def test_verdict_by_input_type_and_input_type_counts():
    rows = [_row(kind="text", verdict="低風險"), _row(kind="image", verdict="高風險", score=80),
            _row(kind="image", verdict="高風險", score=75)]
    s = _summary(rows)
    assert s["input_types"] == {"text": 1, "image": 2}
    assert s["verdict_by_input"]["image"] == {"高風險": 2}


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def test_render_text_lists_the_risk_levels_and_the_gaps_it_cannot_cover():
    out = usage_stats.render_text(_summary([
        _row(verdict="低風險"), _row(verdict="中風險", score=50), _row(verdict="高風險", score=90)]))
    for expected in ("低風險 (low)", "中風險 (medium)", "高風險 (high)", "failed or rejected requests"):
        assert expected in out


def test_long_ranges_print_weekly_rows_only():
    rows = [_row(ts=_utc(1)), _row(ts=datetime(2026, 12, 1, 4, 0, tzinfo=timezone.utc))]
    out = usage_stats.render_text(_summary(rows))
    assert "daily rows are in report.xlsx" in out


def test_select_window_is_inclusive_on_both_ends():
    checks = usage_stats.load_checks([_row(ts=_utc(d)) for d in (9, 10, 11, 12)], TAIPEI)
    picked = usage_stats.select_window(checks, date(2026, 10, 10), date(2026, 10, 11))
    assert [c.day.day for c in picked] == [10, 11]
    assert len(usage_stats.select_window(checks)) == 4


def test_run_folder_name_records_when_and_which_range(tmp_path):
    now = datetime(2026, 10, 20, 22, 30, tzinfo=TAIPEI)
    plain = usage_stats.make_run_dir(str(tmp_path), now)
    ranged = usage_stats.make_run_dir(str(tmp_path), now, date(2026, 10, 10), date(2026, 10, 31))
    assert os.path.basename(plain) == "usage_20261020_2230"
    assert os.path.basename(ranged) == "usage_20261020_2230_from-20261010_to-20261031"
    assert os.path.isdir(plain) and os.path.isdir(ranged)


def test_run_folder_is_never_reused(tmp_path):
    now = datetime(2026, 10, 20, 22, 30, tzinfo=TAIPEI)
    first = usage_stats.make_run_dir(str(tmp_path), now)
    (tmp_path / os.path.basename(first) / "report.html").write_text("earlier run")
    second = usage_stats.make_run_dir(str(tmp_path), now)
    third = usage_stats.make_run_dir(str(tmp_path), now)
    assert len({first, second, third}) == 3
    assert (tmp_path / os.path.basename(first) / "report.html").read_text() == "earlier run"


# ---------------------------------------------------------------------------
# Source (one-on-one / group / room) and processing time
# ---------------------------------------------------------------------------

def _src(source, user="U1", chat=None, total=None, worker=None, day=10, **kw):
    return _row(user=user, ts=_utc(day), source_type=source, chat_id=chat, total_ms=total, worker_ms=worker, **kw)


def test_rows_from_before_the_columns_existed_load_as_not_recorded():
    (check,) = usage_stats.load_checks([_row()], TAIPEI)  # no source/timing attributes at all
    assert check.source == "unknown" and check.chat is None
    assert check.total_ms is None and check.worker_ms is None and check.wait_ms is None


def test_unrecognised_source_is_not_recorded_rather_than_guessed():
    checks = usage_stats.load_checks([_src("user"), _src("group", chat="C1"), _src("room", chat="R1"),
                                      _src("channel"), _src(None)], TAIPEI)
    assert [c.source for c in checks] == ["user", "group", "room", "unknown", "unknown"]


def test_chat_id_is_anonymized_and_never_kept_raw():
    (check,) = usage_stats.load_checks([_src("group", chat="Craw0123456789abcdef")], TAIPEI)
    assert check.chat == usage_stats.anonymize("Craw0123456789abcdef")
    assert "raw0123" not in repr(check)


def test_durations_must_be_non_negative_numbers():
    for bad in (-1, True, "12000", None, [5]):
        assert usage_stats._clean_ms(bad) is None, bad
    assert usage_stats._clean_ms(0) == 0 and usage_stats._clean_ms(12_345.9) == 12_345


def test_wait_is_total_minus_worker_and_never_negative():
    c = usage_stats.load_checks([_src("user", total=15_000, worker=12_000)], TAIPEI)[0]
    assert c.wait_ms == 3_000
    c = usage_stats.load_checks([_src("user", total=1_000, worker=5_000)], TAIPEI)[0]
    assert c.wait_ms == 0
    c = usage_stats.load_checks([_src("user", total=9_000)], TAIPEI)[0]
    assert c.wait_ms is None


def test_source_counts_users_and_overlap():
    rows = [
        _src("user", user="Ua"), _src("user", user="Ub"),
        _src("group", user="Ua", chat="C1"), _src("group", user="Uc", chat="C1"), _src("room", user="Uc", chat="R1"),
        _row(user="Ud"),  # made before the source was recorded
    ]
    s = _summary(rows)
    assert s["source_checks"] == {"user": 2, "group": 2, "room": 1, "unknown": 1}
    assert s["source_users"] == {"user": 2, "group": 2, "room": 1, "unknown": 1}
    assert s["checks_with_source"] == 5
    assert s["users_in_both"] == 1  # Ua used one-on-one and a group; Uc only groups


def test_group_table_counts_checks_users_and_multi_user_groups():
    rows = [_src("group", user="Ua", chat="C1", day=10), _src("group", user="Ub", chat="C1", day=12),
            _src("group", user="Ua", chat="C1", day=12), _src("room", user="Uc", chat="R1", day=11)]
    s = _summary(rows)
    assert s["chat_count"] == 2 and s["chats_multi_user"] == 1
    assert (s["chat_checks_median"], s["chat_checks_max"]) == (2, 3)
    busiest = s["chats"][0]
    assert (busiest["checks"], busiest["users"], busiest["source"]) == (3, 2, "group")
    assert (busiest["first"], busiest["last"]) == (date(2026, 10, 10), date(2026, 10, 12))


def test_no_group_checks_means_no_group_statistics():
    s = _summary([_src("user")])
    assert s["chat_count"] == 0 and s["chat_checks_median"] is None and s["chats"] == []


def test_verdict_is_split_by_source():
    rows = [_src("user", verdict="低風險"), _src("group", chat="C1", verdict="高風險", score=90),
            _src("group", user="U2", chat="C1", verdict="高風險", score=80)]
    assert _summary(rows)["verdict_by_source"] == {"user": {"低風險": 1}, "group": {"高風險": 2}}


def test_excluding_a_chat_drops_every_check_made_in_it():
    rows = [_src("group", user="Ua", chat="Ctest"), _src("group", user="Ub", chat="Ctest"),
            _src("group", user="Uc", chat="Creal"), _src("user", user="Ua")]
    by_raw = usage_stats.load_checks(rows, TAIPEI, exclude=["Ctest"])
    by_anon = usage_stats.load_checks(rows, TAIPEI, exclude=[usage_stats.anonymize("Ctest")])
    assert len(by_raw) == len(by_anon) == 2  # Ua's one-on-one check survives: only the chat was excluded
    assert {c.source for c in by_raw} == {"group", "user"}


def test_percentile_interpolates_between_ranks():
    values = [float(n) for n in range(1, 11)]
    assert usage_stats._percentile(values, 90) == 9.1
    assert usage_stats._percentile(values, 50) == 5.5
    assert usage_stats._percentile([7.0], 90) == 7.0
    assert usage_stats._percentile([2.0, 4.0], 90) == 3.8


def test_distribution_summarises_and_handles_nothing():
    assert usage_stats._distribution([]) is None
    d = usage_stats._distribution([3.0, 1.0, 2.0])
    assert (d["n"], d["median"], d["mean"], d["max"]) == (3, 2.0, 2.0, 3.0)


def test_time_buckets_split_at_their_edges():
    assert [usage_stats._time_bucket(t) for t in (0, 9.99, 10, 19.9, 20, 29.9, 30, 600)] == [
        "<10s", "<10s", "10-20s", "10-20s", "20-30s", "20-30s", "30s+", "30s+"]


def test_timing_summary_covers_total_worker_wait_and_cold_starts():
    rows = [_src("user", total=8_000, worker=7_000),      # wait 1 s
            _src("user", total=14_000, worker=12_000),    # wait 2 s
            _src("user", total=33_000, worker=11_000),    # wait 22 s: a cold start
            _src("user"),                                 # not timed
            _row()]                                       # from before timing existed
    s = _summary(rows)
    assert s["timed_checks"] == 3
    assert s["latency_total"]["median"] == 14.0 and s["latency_total"]["max"] == 33.0
    assert s["latency_worker"]["median"] == 11.0
    assert s["latency_wait"]["n"] == 3 and s["slow_waits"] == 1
    assert dict(s["latency_buckets"]) == {"<10s": 1, "10-20s": 1, "30s+": 1}


def test_a_wait_of_exactly_ten_seconds_counts_as_a_cold_start():
    s = _summary([_src("user", total=20_000, worker=10_000), _src("user", total=19_999, worker=10_000)])
    assert s["slow_waits"] == 1 and s["latency_wait"]["n"] == 2


def test_timing_by_input_type():
    rows = [_src("user", total=10_000, worker=9_000, kind="text"), _src("user", total=12_000, worker=9_000, kind="text"),
            _src("user", total=40_000, worker=30_000, kind="video")]
    by_type = _summary(rows)["latency_by_type"]
    assert by_type["text"]["n"] == 2 and by_type["text"]["median"] == 11.0
    assert by_type["video"]["median"] == 40.0


def test_no_timing_at_all_is_reported_as_missing_not_zero():
    s = _summary([_row(), _row(user="U2")])
    assert s["timed_checks"] == 0 and s["latency_total"] is None and s["slow_waits"] == 0


def test_terminal_report_shows_source_and_timing_sections():
    rows = [_src("user", total=8_000, worker=7_000), _src("group", user="U2", chat="C1", total=30_000, worker=12_000)]
    out = usage_stats.render_text(_summary(rows))
    for expected in ("6. Where checks come from", "one-on-one", "group", "Groups/rooms with a check : 1",
                     "7. Processing time", "Timed 2 of 2 checks", "Waits of 10s or more", "30s+"):
        assert expected in out, expected


def test_terminal_report_says_when_nothing_is_recorded_yet():
    out = usage_stats.render_text(_summary([_row()]))
    assert "Source recorded for 0 of 1 checks" in out and "Timed 0 of 1 checks" in out
    assert "not recorded" in out


def test_terminal_report_never_prints_raw_chat_ids():
    out = usage_stats.render_text(_summary([_src("group", chat="Craw0123456789abcdef")]))
    assert "raw0123" not in out


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
