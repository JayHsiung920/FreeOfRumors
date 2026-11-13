"""scripts/usage_report_html.py: the visual report built from usage_stats summaries.

Offline and DOM-free: the report is a string, so these tests check what must hold in every
render -- it stays one self-contained file, untrusted text is escaped, risk levels are never
colour-only, labels appear only where they fit, and empty or long ranges do not break it.

    python3 tests/test_usage_report_html.py      # standalone
    python3 -m pytest tests/ -v                  # with pytest installed
"""

import json
import os
import re
import sys
from datetime import date, datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import usage_report_html as report  # noqa: E402
import usage_stats  # noqa: E402

TAIPEI = ZoneInfo("Asia/Taipei")


def _row(user="U1", day=10, kind="text", verdict="低風險", score=10, confidence="high",
         fallback=False, sources=("https://example.org/a",), hour=4, **recorded_since_1006):
    return SimpleNamespace(
        **recorded_since_1006,
        line_user_id=user,
        timestamp=datetime(2026, 10, day, hour, 0, tzinfo=timezone.utc),
        input_type=kind, verdict_label=verdict, risk_score=score, confidence=confidence,
        fallback_used=fallback, rag_source_urls=list(sources),
    )


def _html(rows, **kwargs):
    checks = usage_stats.load_checks(rows, TAIPEI)
    summary = usage_stats.build_summary(checks)
    return report.render_html(summary, "Asia/Taipei", "2026-10-20 12:00", **kwargs)


def _mixed_rows():
    return [
        _row(user="Ua", day=10, verdict="低風險", score=10),
        _row(user="Ua", day=11, verdict="中風險", score=50),
        _row(user="Ub", day=11, kind="image", verdict="高風險", score=90),
        _row(user="Uc", day=12, kind="voice", verdict="高風險", score=80),
        _row(user="Uc", day=12, verdict="無法判斷", score=-1, fallback=True, sources=()),
    ]


# ---------------------------------------------------------------------------
# What every render must guarantee
# ---------------------------------------------------------------------------

def test_report_is_one_self_contained_file():
    out = _html(_mixed_rows())
    assert out.startswith("<!doctype html>") and 'lang="zh-Hant"' in out
    assert "http" not in out  # no external fonts, scripts, images or links
    assert not re.search(r"<(link|img|iframe)\b|<script[^>]+src=", out)


def test_untrusted_text_is_escaped_everywhere():
    evil = '<script>alert(1)</script>"><img src=x>'
    rows = [_row(kind=evil, verdict=evil, confidence=evil)]
    out = _html(rows)
    assert "<script>alert(1)" not in out
    assert "<img" not in out
    # Tooltip payloads are JSON in an attribute: they must decode back to the original text.
    payloads = re.findall(r'data-tip="([^"]*)"', out)
    assert payloads
    for raw in payloads:
        import html as html_lib
        json.loads(html_lib.unescape(raw))  # still valid JSON, so nothing broke out of the attribute


def test_report_carries_no_raw_user_ids(tmp_path):
    rows = [_row(user="Uprivate0123456789abcdef", day=10), _row(user="Uprivate0123456789abcdef", day=11)]
    out = _html(rows, include_users=True)
    assert "Uprivate" not in out
    assert "各使用者明細" in out


def test_per_user_table_only_when_asked():
    assert "各使用者明細" not in _html(_mixed_rows())
    assert "各使用者明細" in _html(_mixed_rows(), include_users=True)


def test_every_risk_level_has_a_label_and_an_icon_not_just_a_colour():
    out = _html(_mixed_rows())
    for label in ("低風險", "中風險", "高風險", "無法判斷"):
        assert label in out
    legend = re.search(r'<div class="legend">(?:(?!</div>).)*低風險.*?</div>', out, re.S).group(0)
    for glyph in ("✓", "!", "✕", "?"):
        assert glyph in legend


def test_every_chart_has_a_table_twin():
    out = _html(_mixed_rows())
    assert out.count("<svg") + out.count('class="hrow"') >= 1
    # One "資料表" per chart card: trend x2, frequency x2, content x2, risk x1, source x1.
    assert out.count('<details class="tv">') == 8


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------

def test_headline_numbers_appear():
    out = _html(_mixed_rows())
    assert ">5<" in out  # five completed checks
    assert "回訪使用者" in out and "風險等級分布" in out and "名詞與限制" in out


def test_limitations_say_the_numbers_are_not_accuracy():
    assert "不代表查證準確率" in _html(_mixed_rows())


def test_segment_label_is_printed_only_when_it_fits():
    # 1 of 20 checks is high risk (5%): too thin for a label. 19 low-risk checks are 95%.
    rows = [_row(user=f"U{i}", verdict="低風險") for i in range(19)] + [_row(user="Ux", verdict="高風險", score=90)]
    out = _html(rows)
    segments = re.findall(r'<span class="seg ([\w-]+)"[^>]*>([^<]*)</span>', out)
    texts = {cls: text for cls, text in segments}
    assert texts["v-low"] == "95%"
    assert texts["v-high"] == ""  # tooltip and legend carry it instead


def test_label_ink_follows_the_fill():
    assert report._ink_on("#d03b3b") == "#ffffff"   # red
    assert report._ink_on("#0ca30c") == "#0b0b0b"   # green
    assert report._ink_on("#fab219") == "#0b0b0b"   # yellow


def test_unknown_labels_still_render():
    out = _html([_row(verdict=None, confidence=None, kind="hologram")])
    assert "hologram" in out and "(none)" in out


# ---------------------------------------------------------------------------
# Time axis
# ---------------------------------------------------------------------------

def test_short_range_is_drawn_per_day_and_long_range_per_week():
    short = _html([_row(day=10), _row(day=20)])
    assert "查證次數（每日）" in short
    long_rows = [_row(day=1), SimpleNamespace(**{**_row().__dict__, "timestamp": datetime(2026, 12, 20, 4, tzinfo=timezone.utc)})]
    assert "查證次數（每週）" in _html(long_rows)


def test_weekly_rows_include_the_quiet_weeks():
    far = SimpleNamespace(**{**_row().__dict__, "timestamp": datetime(2026, 10, 27, 4, tzinfo=timezone.utc)})
    checks = usage_stats.load_checks([_row(day=5), far], TAIPEI)
    weeks = usage_stats.build_summary(checks)["weekly"]
    assert [w["week_start"] for w in weeks] == [
        date(2026, 10, 5), date(2026, 10, 12), date(2026, 10, 19), date(2026, 10, 26)]
    assert [w["checks"] for w in weeks] == [1, 0, 0, 1]


def test_empty_summary_renders_a_message_not_a_broken_page():
    summary = usage_stats.build_summary(usage_stats.load_checks([_row(day=10)], TAIPEI), since=date(2027, 1, 1))
    out = report.render_html(summary)
    assert "沒有完成的查證" in out and "<svg" not in out and "名詞與限制" in out


def test_single_day_and_single_user_do_not_break_the_charts():
    out = _html([_row()])
    assert out.count("<svg") == 3  # trend x2 + hours; no division by zero on one column


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------

def test_axis_scale_is_whole_numbers_with_headroom():
    assert report._nice_scale(0) == (4, 1)
    assert report._nice_scale(1) == (1, 1)
    assert report._nice_scale(47) == (60, 20)
    for peak in (1, 2, 3, 7, 12, 29, 99, 100, 101, 480, 1234, 98765):
        top, step = report._nice_scale(peak)
        assert top >= peak and step >= 1 and isinstance(step, int) and top % step == 0
        assert top // step <= 8  # a handful of gridlines, never a wall of them


def test_stacked_columns_draw_both_series_and_label_the_peak():
    out = _html([_row(user="Ua", day=10), _row(user="Ub", day=10), _row(user="Ua", day=11)])
    assert "f-s1" in out and "f-s2" in out
    assert 'class="pk"' in out


# ---------------------------------------------------------------------------
# Source (one-on-one / group / room) and processing time
# ---------------------------------------------------------------------------

def _src(source, user="U1", chat=None, total=None, worker=None, day=10, **kw):
    return _row(user=user, day=day, source_type=source, chat_id=chat, total_ms=total, worker_ms=worker, **kw)


def _with_source_and_timing():
    return [
        _src("user", user="Ua", total=8_000, worker=7_000),
        _src("user", user="Ub", total=14_000, worker=12_000, verdict="高風險", score=90),
        _src("group", user="Ua", chat="Craw0123456789abcdef", total=33_000, worker=11_000, verdict="高風險", score=80),
        _src("group", user="Uc", chat="Craw0123456789abcdef", total=15_000, worker=12_000),
        _row(user="Ud"),  # made before the source was recorded
    ]


def test_source_and_timing_sections_are_drawn_when_recorded():
    out = _html(_with_source_and_timing())
    for expected in ("使用來源", "群組使用情形", "有查證紀錄的群組／聊天室", "處理時間", "總耗時分布",
                     "等待 10 秒以上", "各輸入類型的總耗時", "一對一", "群組", "未記錄"):
        assert expected in out, expected


def test_the_source_card_says_how_much_of_the_history_has_a_source():
    out = _html(_with_source_and_timing())
    assert "4 / 5 筆查證有來源紀錄" in out


def test_without_a_recorded_source_the_report_says_so_instead_of_inventing_one():
    out = _html(_mixed_rows())
    assert "0 / 5 筆查證有來源紀錄" in out and "尚無群組或聊天室的查證紀錄" in out
    assert "來源：" not in out  # no by-source rows in the table twin...
    assert 'class="sep"' not in out and "未記錄（n=" not in out  # ...nor bars that only repeat the overall one


def test_risk_is_split_by_source_once_sources_exist():
    out = _html(_with_source_and_timing())
    assert "來源：一對一" in out and "來源：群組" in out and "來源：未記錄" in out  # table twin
    assert 'class="sep"' in out and "一對一（n=2）" in out and "群組（n=2）" in out and "未記錄（n=1）" in out  # bars


def test_without_any_timing_the_report_explains_the_gap():
    out = _html(_mixed_rows())
    assert "尚無處理時間紀錄" in out and "總耗時分布" not in out


def test_timing_numbers_and_buckets_appear():
    out = _html(_with_source_and_timing())
    assert "14.5" in out                      # median of 8, 14, 15, 33 seconds
    for bucket in ("10 秒內", "10–20 秒", "30 秒以上"):
        assert bucket in out
    assert "1 / 4 筆；多半是冷啟動" in out    # the 22 s wait is the only one of 10 s or more


def test_raw_group_ids_never_reach_the_html():
    out = _html(_with_source_and_timing(), include_users=True)
    assert "raw0123" not in out and "Craw" not in out


def test_every_tooltip_stays_valid_json_with_the_new_charts():
    import html as html_lib
    for raw in re.findall(r'data-tip="([^"]*)"', _html(_with_source_and_timing())):
        json.loads(html_lib.unescape(raw))


def test_limits_note_matches_what_is_now_recorded():
    out = _html(_mixed_rows())
    assert "2026-10-06" in out and "查證來源" in out and "冷啟動" in out


def _stub_rows(monkeypatch, rows=None):
    async def fake_rows():
        return rows if rows is not None else _mixed_rows()

    monkeypatch.setattr(usage_stats, "fetch_rows", fake_rows)


async def test_each_run_writes_its_own_folder_with_html_and_excel(tmp_path, monkeypatch):
    _stub_rows(monkeypatch)
    await usage_stats.main(["--out-dir", str(tmp_path)])
    (folder,) = os.listdir(tmp_path)
    assert folder.startswith("usage_")
    assert sorted(os.listdir(tmp_path / folder)) == ["report.html", "report.xlsx"]
    written = (tmp_path / folder / "report.html").read_text(encoding="utf-8")
    assert "公測使用統計報告" in written and "Uc" not in written

    await usage_stats.main(["--out-dir", str(tmp_path), "--since", "2026-10-11"])
    assert len(os.listdir(tmp_path)) == 2  # the earlier run's folder is still there
    assert (tmp_path / folder / "report.html").read_text(encoding="utf-8") == written


async def test_no_files_flag_prints_only(tmp_path, monkeypatch, capsys):
    _stub_rows(monkeypatch)
    await usage_stats.main(["--out-dir", str(tmp_path), "--no-files"])
    assert os.listdir(tmp_path) == []
    assert "Completed checks" in capsys.readouterr().out


async def test_exclusions_are_recorded_in_the_report(tmp_path, monkeypatch):
    _stub_rows(monkeypatch)
    await usage_stats.main(["--out-dir", str(tmp_path), "--exclude", "Ua"])
    (folder,) = os.listdir(tmp_path)
    assert "已依 --exclude 排除 1 個指定帳號" in (tmp_path / folder / "report.html").read_text(encoding="utf-8")


async def test_html_is_still_written_when_xlsxwriter_is_missing(tmp_path, monkeypatch, capsys):
    _stub_rows(monkeypatch)
    monkeypatch.setitem(sys.modules, "usage_report_xlsx", None)  # makes the import fail
    await usage_stats.main(["--out-dir", str(tmp_path)])
    (folder,) = os.listdir(tmp_path)
    assert os.listdir(tmp_path / folder) == ["report.html"]
    assert "skipped" in capsys.readouterr().out


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
