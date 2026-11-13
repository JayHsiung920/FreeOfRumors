"""scripts/usage_report_xlsx.py: the Excel workbook built from usage_stats summaries.

Offline. An .xlsx is a zip of XML parts, so the tests open it with zipfile and check what the
spreadsheet really contains: the sheets, the native charts, real Excel dates, and -- the part
that matters for safety -- that text from the database is never written as a formula and no
raw user ID reaches the file.

    python3 tests/test_usage_report_xlsx.py      # standalone
    python3 -m pytest tests/ -v                  # with pytest installed
"""

import html as html_lib
import os
import re
import sys
import zipfile
from datetime import date, datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import usage_report_xlsx as xlsx  # noqa: E402
import usage_stats  # noqa: E402

TAIPEI = ZoneInfo("Asia/Taipei")
SHEETS = ["摘要", "每日", "每週", "使用者分組", "各使用者", "時段", "類型與信心度", "風險等級", "使用來源", "各群組",
          "處理時間", "逐筆明細"]
DETAIL = SHEETS.index("逐筆明細") + 1  # worksheets are numbered in creation order


def _row(user="U1", day=10, kind="text", verdict="低風險", score=10, confidence="high",
         fallback=False, sources=("https://example.org/a",), hour=4, **recorded_since_1006):
    return SimpleNamespace(
        **recorded_since_1006,
        line_user_id=user, timestamp=datetime(2026, 10, day, hour, 0, tzinfo=timezone.utc),
        input_type=kind, verdict_label=verdict, risk_score=score, confidence=confidence,
        fallback_used=fallback, rag_source_urls=list(sources))


def _mixed_rows():
    return [
        _row(user="Ua", day=10, verdict="低風險", score=10),
        _row(user="Ua", day=11, verdict="中風險", score=50),
        _row(user="Ub", day=11, kind="image", verdict="高風險", score=90),
        _row(user="Uc", day=12, kind="voice", verdict="高風險", score=80),
        _row(user="Uc", day=12, verdict="無法判斷", score=-1, fallback=True, sources=()),
    ]


def _build(tmp_path, rows, **kwargs):
    checks = usage_stats.load_checks(rows, TAIPEI)
    summary = usage_stats.build_summary(checks, since=kwargs.pop("since", None))
    path = tmp_path / "report.xlsx"
    xlsx.write_xlsx(str(path), summary, usage_stats.select_window(checks, summary["since"], summary["until"]),
                    "Asia/Taipei", "2026-10-20 12:00", **kwargs)
    return path, summary


def _parts(path) -> dict[str, str]:
    with zipfile.ZipFile(path) as z:
        return {name: z.read(name).decode("utf-8", "replace") for name in z.namelist()}


def _sheet_names(parts):
    return [html_lib.unescape(n) for n in re.findall(r'<sheet name="([^"]+)"', parts["xl/workbook.xml"])]


def _strings(parts):
    return [html_lib.unescape(t) for t in re.findall(r"<t[^>]*>([^<]*)</t>", parts.get("xl/sharedStrings.xml", ""))]


def _rows_in(parts, sheet_number):
    return len(re.findall(r"<row ", parts[f"xl/worksheets/sheet{sheet_number}.xml"]))


# ---------------------------------------------------------------------------

def _charts(parts):
    return [n for n in parts if re.fullmatch(r"xl/charts/chart\d+\.xml", n)]


def test_workbook_has_every_sheet_in_order_and_four_native_charts(tmp_path):
    path, _ = _build(tmp_path, _mixed_rows())
    parts = _parts(path)
    assert _sheet_names(parts) == SHEETS
    assert len(_charts(parts)) == 4  # daily, weekly, hours, risk (no timing recorded, so no timing chart)


def test_no_raw_user_id_reaches_the_file(tmp_path):
    rows = [_row(user="Uprivate0123456789abcdef", day=10), _row(user="Uprivate0123456789abcdef", day=11)]
    path, _ = _build(tmp_path, rows)
    assert all("Uprivate" not in text for text in _parts(path).values())


def test_database_text_is_never_written_as_a_formula(tmp_path):
    evil = '=HYPERLINK("http://evil.example","click")'
    path, _ = _build(tmp_path, [_row(kind=evil, verdict="=1+1", confidence="@SUM(A1)")])
    parts = _parts(path)
    assert not any("<f>" in text or "<f " in text for name, text in parts.items() if name.startswith("xl/worksheets/"))
    strings = _strings(parts)
    assert evil in strings and "=1+1" in strings  # present, as inert text


def test_detail_sheet_has_one_row_per_check_plus_header(tmp_path):
    path, summary = _build(tmp_path, _mixed_rows())
    assert _rows_in(_parts(path), DETAIL) == 5 + 1


def test_detail_sheet_respects_the_window(tmp_path):
    path, summary = _build(tmp_path, _mixed_rows(), since=date(2026, 10, 12))
    assert summary["checks"] == 2
    assert _rows_in(_parts(path), DETAIL) == 2 + 1


def test_dates_are_real_excel_dates(tmp_path):
    path, _ = _build(tmp_path, _mixed_rows())
    parts = _parts(path)
    serial = (date(2026, 10, 10) - date(1899, 12, 30)).days
    assert f"<v>{serial}</v>" in parts["xl/worksheets/sheet2.xml"]  # 每日
    assert f"<v>{serial}</v>" in parts[f"xl/worksheets/sheet{DETAIL}.xml"]  # 逐筆明細


def test_daily_and_weekly_sheets_cover_quiet_periods(tmp_path):
    rows = [_row(day=5), SimpleNamespace(**{**_row().__dict__, "timestamp": datetime(2026, 10, 27, 4, tzinfo=timezone.utc)})]
    path, _ = _build(tmp_path, rows)
    parts = _parts(path)
    assert _rows_in(parts, 2) == 23 + 1  # 10/05 .. 10/27
    assert _rows_in(parts, 3) == 4 + 1   # four Mondays


def test_risk_sheet_lists_each_level_and_the_cross_table(tmp_path):
    path, _ = _build(tmp_path, _mixed_rows())
    strings = _strings(_parts(path))
    for expected in ("低風險", "中風險", "高風險", "無法判斷", "Undetermined", "各輸入類型的風險等級（次數）", "圖片", "語音"):
        assert expected in strings


def test_summary_sheet_carries_the_limits_and_the_run_notes(tmp_path):
    path, _ = _build(tmp_path, _mixed_rows(), notes=["已依 --exclude 排除 2 個指定帳號"])
    strings = _strings(_parts(path))
    assert "已依 --exclude 排除 2 個指定帳號" in strings
    assert any("不代表查證準確率" in s for s in strings)
    assert "查證次數" in strings and "使用者數" in strings


def test_empty_window_still_gives_a_valid_workbook(tmp_path):
    path, summary = _build(tmp_path, [_row(day=10)], since=date(2027, 1, 1))
    parts = _parts(path)
    assert summary["checks"] == 0
    assert _sheet_names(parts) == ["摘要"]
    assert "所選期間內沒有完成的查證。" in _strings(parts)


def test_long_notes_get_a_taller_row(tmp_path):
    path, _ = _build(tmp_path, _mixed_rows())
    sheet = _parts(path)["xl/worksheets/sheet1.xml"]
    assert re.search(r'<row [^>]*ht="\d+(\.\d+)?"[^>]*customHeight="1"', sheet)


# ---------------------------------------------------------------------------
# Source and processing time
# ---------------------------------------------------------------------------

def _src(source, user="U1", chat=None, total=None, worker=None, day=10, **kw):
    return _row(user=user, day=day, source_type=source, chat_id=chat, total_ms=total, worker_ms=worker, **kw)


def _recorded_rows():
    return [
        _src("user", user="Ua", total=8_000, worker=7_000),
        _src("group", user="Ua", chat="Craw0123456789abcdef", total=33_000, worker=11_000, verdict="高風險", score=80),
        _src("group", user="Ub", chat="Craw0123456789abcdef", total=15_000, worker=12_000),
        _row(user="Uc"),  # made before the source was recorded
    ]


def test_timing_adds_a_fifth_native_chart(tmp_path):
    path, _ = _build(tmp_path, _recorded_rows())
    assert len(_charts(_parts(path))) == 5


def test_source_and_group_sheets_list_what_was_recorded(tmp_path):
    path, summary = _build(tmp_path, _recorded_rows())
    parts = _parts(path)
    strings = _strings(parts)
    for expected in ("一對一", "群組", "未記錄", "群組使用情形", "有查證紀錄的群組／聊天室", "各來源的風險等級（次數）",
                     "匿名群組編號"):
        assert expected in strings, expected
    assert _rows_in(parts, SHEETS.index("各群組") + 1) == 1 + 1 + 1  # note, header, one group


def test_group_sheet_carries_the_anonymized_id_for_exclude(tmp_path):
    path, summary = _build(tmp_path, _recorded_rows())
    anonymized = summary["chats"][0]["chat"]
    assert anonymized in _strings(_parts(path)) and len(anonymized) == 8


def test_raw_group_ids_never_reach_the_workbook(tmp_path):
    path, _ = _build(tmp_path, _recorded_rows())
    assert all("raw0123" not in text and "Craw" not in text for text in _parts(path).values())


def test_timing_sheet_has_the_distribution_and_the_cold_start_count(tmp_path):
    path, _ = _build(tmp_path, _recorded_rows())
    strings = _strings(_parts(path))
    for expected in ("總耗時（LINE 收到訊息 → 使用者收到結果）", "查核本身（我們伺服器處理）", "總耗時分布", "10 秒內", "30 秒以上",
                     "各輸入類型的總耗時（秒）"):
        assert expected in strings, expected
    assert any("等待 10 秒以上" in s and "1 / 3 筆" in s for s in strings)


def test_timing_sheet_says_so_when_nothing_was_timed(tmp_path):
    path, _ = _build(tmp_path, _mixed_rows())
    assert any("尚無處理時間紀錄" in s for s in _strings(_parts(path)))


def test_detail_sheet_gets_source_chat_and_seconds_columns(tmp_path):
    path, _ = _build(tmp_path, _recorded_rows())
    parts = _parts(path)
    strings = _strings(parts)
    for header in ("來源", "匿名群組編號", "總耗時（秒）", "查核耗時（秒）", "等待（秒）"):
        assert header in strings
    sheet = parts[f"xl/worksheets/sheet{DETAIL}.xml"]
    for seconds in ("33", "11", "22"):  # total, worker and wait of the cold-start group check
        assert f"<v>{seconds}</v>" in sheet, seconds


def test_summary_sheet_reports_group_count_and_timing(tmp_path):
    path, _ = _build(tmp_path, _recorded_rows())
    strings = _strings(_parts(path))
    for expected in ("群組／聊天室數", "有來源紀錄的筆數", "總耗時（中位數，秒）", "總耗時（p90，秒）"):
        assert expected in strings, expected


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
