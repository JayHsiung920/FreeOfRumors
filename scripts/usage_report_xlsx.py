"""Excel workbook for scripts/usage_stats.py.

The same numbers as the HTML report, laid out as plain tables with native Excel charts, plus
one row per check so the team can pivot and chart on their own. Written in Traditional Chinese
like the HTML report, from the same summary: no message content and no raw user IDs.

Sheets: 摘要, 每日, 每週, 使用者分組, 各使用者, 時段, 類型與信心度, 風險等級, 使用來源, 各群組,
處理時間, 逐筆明細.

Needs xlsxwriter (requirements-dev.txt). Values are written as numbers, dates and text -- never
as formulas -- so a stray "=..." coming out of the database stays inert text.
"""

import math
from datetime import date, datetime, time

import xlsxwriter

from usage_report_html import (
    INPUT_TYPE_NAMES, NOTES, SLOW_WAIT_SECONDS, SOURCE_NAMES, SOURCE_ORDER, TIME_BUCKET_NAMES,
    TIME_BUCKET_ORDER, VERDICT_ORDER, VERDICTS, WEEKDAYS, verdict_meta,
)

BLUE = "#2a78d6"      # the report's single-series colour
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
INK2 = "#52514e"
_MAX_TICK_LABELS = 12

_CONFIDENCE_NAMES = {"high": "高（high）", "medium": "中（medium）", "low": "低（low）"}


def _type_name(kind: str) -> str:
    return INPUT_TYPE_NAMES.get(kind, kind)


def _share(n: int, total: int) -> float:
    return n / total if total else 0.0


class _Formats:
    def __init__(self, wb):
        border = {"border": 1, "border_color": GRID}
        self.title = wb.add_format({"bold": True, "font_size": 16})
        self.meta = wb.add_format({"font_color": INK2})
        self.section = wb.add_format({"bold": True, "font_size": 12})
        self.head = wb.add_format({"bold": True, "bg_color": "#E8F0FB", "align": "center", "valign": "vcenter",
                                   "text_wrap": True, "border": 1, "border_color": AXIS})
        self.text = wb.add_format(border)
        self.int = wb.add_format({"num_format": "#,##0", **border})
        self.dec = wb.add_format({"num_format": "0.0", **border})
        self.pct = wb.add_format({"num_format": "0.0%", **border})
        self.date = wb.add_format({"num_format": "yyyy-mm-dd", "align": "left", **border})
        self.dt = wb.add_format({"num_format": "yyyy-mm-dd hh:mm", "align": "left", **border})
        self.wrap = wb.add_format({"text_wrap": True, "valign": "top"})


def _put(ws, row: int, col: int, value, fmt) -> None:
    """Write one cell by type. Strings go through write_string so nothing is read as a formula."""
    if value is None:
        ws.write_blank(row, col, None, fmt)
    elif isinstance(value, bool):
        ws.write_number(row, col, int(value), fmt)
    elif isinstance(value, (int, float)):
        ws.write_number(row, col, value, fmt)
    elif isinstance(value, datetime):
        ws.write_datetime(row, col, value, fmt)
    elif isinstance(value, date):
        ws.write_datetime(row, col, datetime.combine(value, time()), fmt)
    else:
        ws.write_string(row, col, str(value), fmt)


def _table(ws, f: _Formats, row: int, col: int, headers, rows, formats) -> int:
    """Header plus rows starting at (row, col). Returns the index of the last data row."""
    for j, header in enumerate(headers):
        ws.write_string(row, col + j, header, f.head)
    for i, values in enumerate(rows, start=1):
        for j, value in enumerate(values):
            _put(ws, row + i, col + j, value, formats[j])
    return row + len(rows)


def _style_chart(chart, title: str, *, width: int = 620, height: int = 320) -> None:
    chart.set_title({"name": title, "name_font": {"size": 12, "bold": False}})
    chart.set_legend({"none": True})  # one series: the title names it
    chart.set_chartarea({"border": {"none": True}})
    chart.set_size({"width": width, "height": height})
    chart.set_y_axis({
        "min": 0,
        "major_gridlines": {"visible": True, "line": {"color": GRID, "width": 0.75}},
        "line": {"none": True},
        "num_font": {"size": 9, "color": INK2},
    })


def _column_chart(wb, sheet: str, cats: tuple, vals: tuple, title: str, *, every: int = 1, date_fmt: str = ""):
    chart = wb.add_chart({"type": "column"})
    chart.add_series({
        "name": title,
        "categories": [sheet, *cats],
        "values": [sheet, *vals],
        "fill": {"color": BLUE},
        "border": {"none": True},
        "gap": 50,
    })
    _style_chart(chart, title)
    x_axis = {"text_axis": True, "interval_unit": every, "label_position": "low",
              "line": {"color": AXIS}, "num_font": {"size": 9, "color": INK2}}
    if date_fmt:
        x_axis["num_format"] = date_fmt
    chart.set_x_axis(x_axis)
    return chart


def _label_every(n: int) -> int:
    return max(1, math.ceil(n / _MAX_TICK_LABELS))


# ---------------------------------------------------------------------------
# Sheets
# ---------------------------------------------------------------------------

def _summary_sheet(wb, f: _Formats, summary: dict, tz_name: str, generated_at: str, notes) -> None:
    ws = wb.add_worksheet("摘要")
    ws.set_column(0, 0, 26)
    ws.set_column(1, 1, 28)  # wide enough for the date range
    ws.set_column(2, 2, 56)
    ws.write_string(0, 0, "Free-Of-Rumors 公測使用統計報告", f.title)

    period = f"{summary['since'] or '最早'} ～ {summary['until'] or '現在'}"
    meta = [f"統計期間 {period}", f"時區 {tz_name}"]
    if generated_at:
        meta.append(f"產生於 {generated_at}")
    meta.extend(notes)
    for i, line in enumerate(meta, start=1):
        ws.write_string(i, 0, line, f.meta)
    row = len(meta) + 2

    if summary["checks"]:
        total, users = summary["checks"], summary["users"]
        verdicts = summary["verdicts"]
        metrics = [
            ("查證次數", total, f.int, "統計期間內完成的查證"),
            ("使用者數", users, f.int, "完成至少一次查證的帳號（已匿名）"),
            ("資料範圍", f"{summary['first_day']} ～ {summary['last_day']}", f.text,
             f"共 {summary['span_days']} 天，其中 {summary['active_days']} 天有活動"),
            ("回訪使用者", summary["returning_users"], f.int, "在 2 個以上不同日子使用過"),
            ("回訪使用者比例", _share(summary["returning_users"], users), f.pct, ""),
            ("每人查證次數（平均）", summary["checks_per_user_mean"], f.dec, ""),
            ("每人查證次數（中位數）", summary["checks_per_user_median"], f.dec, ""),
            ("每人查證次數（最多）", summary["checks_per_user_max"], f.int, ""),
        ]
        for v in VERDICT_ORDER:
            if v in verdicts:
                metrics.append((f"{v}占比", _share(verdicts[v], total), f.pct, f"{verdicts[v]:,} 筆"))
        metrics += [
            ("有來源紀錄的筆數", summary["checks_with_source"], f.int, "2026-10-06 部署後才開始記錄來源與耗時"),
            ("群組／聊天室數", summary["chat_count"], f.int, "有至少一筆查證的群組或多人聊天室"),
        ]
        if summary["latency_total"]:
            whole = summary["latency_total"]
            metrics += [
                ("總耗時（中位數，秒）", whole["median"], f.dec, f"計 {whole['n']:,} 筆；LINE 收到訊息到使用者收到結果"),
                ("總耗時（p90，秒）", whole["p90"], f.dec, ""),
            ]
        metrics += [
            ("有引用參考來源的筆數", summary["checks_with_sources"], f.int, ""),
            ("有引用參考來源的比例", _share(summary["checks_with_sources"], total), f.pct, ""),
            ("系統 fallback 筆數", summary["fallback_checks"], f.int, "系統無法完成完整查核時的初步判斷"),
            ("系統 fallback 比例", _share(summary["fallback_checks"], total), f.pct, ""),
        ]
        if summary["scored_checks"]:
            metrics += [
                ("風險分數（平均）", summary["score_mean"], f.dec, f"僅計有分數的 {summary['scored_checks']:,} 筆，0–100"),
                ("風險分數（中位數）", summary["score_median"], f.dec, ""),
                ("風險分數（最低）", summary["score_min"], f.int, ""),
                ("風險分數（最高）", summary["score_max"], f.int, ""),
            ]
        for j, header in enumerate(("項目", "數值", "說明")):
            ws.write_string(row, j, header, f.head)
        for i, (label, value, fmt, note) in enumerate(metrics, start=1):
            ws.write_string(row + i, 0, label, f.text)
            _put(ws, row + i, 1, value, fmt)
            ws.write_string(row + i, 2, note, f.text)
        row += len(metrics) + 2
    else:
        ws.write_string(row, 0, "所選期間內沒有完成的查證。", f.text)
        row += 2

    ws.write_string(row, 0, "名詞與限制", f.section)
    for i, note in enumerate(NOTES, start=1):
        ws.merge_range(row + i, 0, row + i, 2, note, f.wrap)
        ws.set_row(row + i, 17 * math.ceil(len(note) / 44))


def _time_sheet(wb, f, name: str, headers, rows, formats, chart_title: str, *, date_fmt: str) -> None:
    ws = wb.add_worksheet(name)
    ws.set_column(0, len(headers) - 1, 13)
    last = _table(ws, f, 0, 0, headers, rows, formats)
    ws.freeze_panes(1, 0)
    chart = _column_chart(wb, name, (1, 0, last, 0), (1, headers.index("查證次數"), last, headers.index("查證次數")),
                          chart_title, every=_label_every(len(rows)), date_fmt=date_fmt)
    ws.insert_chart(1, len(headers) + 1, chart)


def _daily_sheet(wb, f, summary: dict) -> None:
    rows = [[d["date"], f"週{WEEKDAYS[d['date'].weekday()]}", d["checks"], d["users"], d["new_users"],
             d["users"] - d["new_users"]] for d in summary["daily"]]
    _time_sheet(wb, f, "每日", ["日期", "星期", "查證次數", "活躍使用者", "新使用者", "回訪使用者"], rows,
                [f.date, f.text, f.int, f.int, f.int, f.int], "每日查證次數", date_fmt="mm/dd")


def _weekly_sheet(wb, f, summary: dict) -> None:
    rows = [[w["week_start"], w["checks"], w["users"], w["new_users"], w["users"] - w["new_users"]]
            for w in summary["weekly"]]
    _time_sheet(wb, f, "每週", ["週起始日（週一）", "查證次數", "活躍使用者", "新使用者", "回訪使用者"], rows,
                [f.date, f.int, f.int, f.int, f.int], "每週查證次數", date_fmt="mm/dd")


def _frequency_sheets(wb, f, summary: dict) -> None:
    users = summary["users"]
    ws = wb.add_worksheet("使用者分組")
    ws.set_column(0, 2, 14)
    labels = [("1 check", "1 次"), ("2-3 checks", "2–3 次"), ("4-9 checks", "4–9 次"), ("10+ checks", "10 次以上")]
    rows = [[zh, summary["user_buckets"].get(key, 0), _share(summary["user_buckets"].get(key, 0), users)]
            for key, zh in labels]
    _table(ws, f, 0, 0, ["查證次數", "使用者數", "占比"], rows, [f.text, f.int, f.pct])

    ws = wb.add_worksheet("各使用者")
    ws.set_column(0, 4, 14)
    rows = [[u["user"], u["checks"], u["active_days"], u["first"], u["last"]] for u in summary["per_user"]]
    _table(ws, f, 0, 0, ["匿名編號", "查證次數", "活躍天數", "首次使用", "最近使用"], rows,
           [f.text, f.int, f.int, f.date, f.date])
    ws.freeze_panes(1, 0)

    ws = wb.add_worksheet("時段")
    ws.set_column(0, 2, 13)
    total = sum(summary["hours"].values())
    rows = [[f"{h:02d}:00", summary["hours"].get(h, 0), _share(summary["hours"].get(h, 0), total)]
            for h in range(24)]
    last = _table(ws, f, 0, 0, ["時段", "查證次數", "占比"], rows, [f.text, f.int, f.pct])
    ws.freeze_panes(1, 0)
    ws.insert_chart(1, 4, _column_chart(wb, "時段", (1, 0, last, 0), (1, 1, last, 1), "各時段查證次數", every=2))


def _content_sheets(wb, f, summary: dict) -> None:
    total = summary["checks"]
    ws = wb.add_worksheet("類型與信心度")
    ws.set_column(0, 2, 16)
    types = summary["input_types"].most_common()
    ws.write_string(0, 0, "輸入類型", f.section)
    last = _table(ws, f, 1, 0, ["輸入類型", "查證次數", "占比"],
                  [[_type_name(k), n, _share(n, total)] for k, n in types], [f.text, f.int, f.pct])
    conf = summary["confidence"]
    order = [k for k in ("high", "medium", "low") if k in conf] + sorted(k for k in conf if k not in _CONFIDENCE_NAMES)
    ws.write_string(last + 2, 0, "系統信心度", f.section)
    _table(ws, f, last + 3, 0, ["信心度", "查證次數", "占比"],
           [[_CONFIDENCE_NAMES.get(k, k), conf[k], _share(conf[k], total)] for k in order],
           [f.text, f.int, f.pct])

    ws = wb.add_worksheet("風險等級")
    ws.set_column(0, 6, 15)
    verdicts = summary["verdicts"]
    order = [v for v in VERDICT_ORDER if v in verdicts] + sorted(v for v in verdicts if v not in VERDICT_ORDER)
    ws.write_string(0, 0, "風險等級分布（低 0–30、中 31–69、高 70–100；無法判斷＝模型未能判定或系統 fallback）", f.section)
    last = _table(ws, f, 1, 0, ["風險等級", "英文", "查證次數", "占比"],
                  [[v, verdict_meta(v)["gloss"], verdicts[v], _share(verdicts[v], total)] for v in order],
                  [f.text, f.text, f.int, f.pct])

    by_type = summary["verdict_by_input"]
    kinds = sorted(by_type, key=lambda k: -sum(by_type[k].values()))
    ws.write_string(last + 2, 0, "各輸入類型的風險等級（次數）", f.section)
    cross = [[_type_name(k), sum(by_type[k].values())] + [by_type[k].get(v, 0) for v in order] for k in kinds]
    _table(ws, f, last + 3, 0, ["輸入類型", "合計"] + order, cross, [f.text, f.int] + [f.int] * len(order))

    chart = wb.add_chart({"type": "column"})
    chart.add_series({
        "name": "風險等級分布",
        "categories": ["風險等級", 2, 0, last, 0],
        "values": ["風險等級", 2, 2, last, 2],
        "points": [{"fill": {"color": verdict_meta(v)["fill"]}} for v in order],
        "data_labels": {"value": True, "font": {"size": 10}},
        "border": {"none": True},
        "gap": 60,
    })
    _style_chart(chart, "風險等級分布（次數）", width=480)
    chart.set_x_axis({"line": {"color": AXIS}, "num_font": {"size": 10, "color": INK2}})
    ws.insert_chart(1, 6, chart)


def _source_sheets(wb, f, summary: dict) -> None:
    total = summary["checks"]
    counts, users = summary["source_checks"], summary["source_users"]
    present = [s for s in SOURCE_ORDER if counts.get(s)]

    ws = wb.add_worksheet("使用來源")
    ws.set_column(0, 6, 17)
    ws.write_string(0, 0, f"查證來源（有來源紀錄 {summary['checks_with_source']:,} / {total:,} 筆；「未記錄」是 2026-10-06 部署前的查證）", f.section)
    last = _table(ws, f, 1, 0, ["來源", "查證次數", "占比", "使用者數"],
                  [[SOURCE_NAMES[s], counts[s], _share(counts[s], total), users.get(s, 0)] for s in present],
                  [f.text, f.int, f.pct, f.int])

    ws.write_string(last + 2, 0, "群組使用情形", f.section)
    chats = summary["chat_count"]
    kv = [["有查證紀錄的群組／聊天室", chats, f.int],
          ["每個群組的查證次數（中位數）", summary["chat_checks_median"], f.dec],
          ["每個群組的查證次數（最多）", summary["chat_checks_max"], f.int],
          ["有 2 位以上成員使用的群組", summary["chats_multi_user"], f.int],
          ["同時用過一對一與群組的使用者", summary["users_in_both"], f.int]]
    ws.write_string(last + 3, 0, "指標", f.head)
    ws.write_string(last + 3, 1, "數值", f.head)
    for i, (label, value, fmt) in enumerate(kv, start=1):
        ws.write_string(last + 3 + i, 0, label, f.text)
        _put(ws, last + 3 + i, 1, value, fmt)
    after = last + 3 + len(kv)

    by_source = summary["verdict_by_source"]
    order = [v for v in VERDICT_ORDER if any(v in row for row in by_source.values())]
    order += sorted({v for row in by_source.values() for v in row} - set(order))
    ws.write_string(after + 2, 0, "各來源的風險等級（次數）", f.section)
    _table(ws, f, after + 3, 0, ["來源", "合計"] + order,
           [[SOURCE_NAMES[s], sum(by_source[s].values())] + [by_source[s].get(v, 0) for v in order]
            for s in SOURCE_ORDER if s in by_source],
           [f.text, f.int] + [f.int] * len(order))

    ws = wb.add_worksheet("各群組")
    ws.set_column(0, 5, 16)
    ws.write_string(0, 0, "匿名群組編號可用於 --exclude 排除團隊自己的測試群組", f.meta)
    rows = [[c["chat"], SOURCE_NAMES.get(c["source"], c["source"]), c["checks"], c["users"], c["first"], c["last"]]
            for c in summary["chats"]]
    _table(ws, f, 1, 0, ["匿名群組編號", "類型", "查證次數", "使用者數", "首次使用", "最近使用"], rows,
           [f.text, f.text, f.int, f.int, f.date, f.date])
    ws.freeze_panes(2, 0)


def _timing_sheet(wb, f, summary: dict) -> None:
    ws = wb.add_worksheet("處理時間")
    ws.set_column(0, 5, 19)
    total, timed = summary["checks"], summary["timed_checks"]
    if not timed:
        ws.write_string(0, 0, "尚無處理時間紀錄。處理耗時從 2026-10-06 部署後才開始記錄。", f.text)
        return
    ws.write_string(0, 0, f"處理時間（秒）；計 {timed:,} / {total:,} 筆，更早的查證沒有計時", f.section)
    dists = [("總耗時（LINE 收到訊息 → 使用者收到結果）", summary["latency_total"]),
             ("查核本身（我們伺服器處理）", summary["latency_worker"]),
             ("開始處理前的等待（LINE 到伺服器、排隊、冷啟動）", summary["latency_wait"])]
    rows = [[label, d["n"], d["median"], d["mean"], d["p90"], d["max"]] for label, d in dists if d]
    last = _table(ws, f, 1, 0, ["項目", "筆數", "中位數", "平均", "p90", "最長"], rows,
                  [f.text, f.int, f.dec, f.dec, f.dec, f.dec])
    waits = summary["latency_wait"]["n"] if summary["latency_wait"] else 0
    ws.write_string(last + 1, 0, f"等待 {SLOW_WAIT_SECONDS} 秒以上（多半是冷啟動）：{summary['slow_waits']:,} / {waits:,} 筆", f.meta)

    ws.write_string(last + 3, 0, "總耗時分布", f.section)
    buckets = summary["latency_buckets"]
    bucket_start = last + 4
    bucket_last = _table(ws, f, bucket_start, 0, ["總耗時", "查證次數", "占比"],
                         [[TIME_BUCKET_NAMES[b], buckets.get(b, 0), _share(buckets.get(b, 0), timed)]
                          for b in TIME_BUCKET_ORDER], [f.text, f.int, f.pct])
    chart = _column_chart(wb, "處理時間", (bucket_start + 1, 0, bucket_last, 0), (bucket_start + 1, 1, bucket_last, 1),
                          "總耗時分布（查證次數）")
    ws.insert_chart(1, 7, chart)

    ws.write_string(bucket_last + 2, 0, "各輸入類型的總耗時（秒）", f.section)
    by_type = sorted(summary["latency_by_type"].items(), key=lambda kv: -kv[1]["n"])
    _table(ws, f, bucket_last + 3, 0, ["輸入類型", "筆數", "中位數", "平均", "p90", "最長"],
           [[_type_name(k), d["n"], d["median"], d["mean"], d["p90"], d["max"]] for k, d in by_type],
           [f.text, f.int, f.dec, f.dec, f.dec, f.dec])


def _checks_sheet(wb, f, checks) -> None:
    ws = wb.add_worksheet("逐筆明細")
    headers = ["匿名編號", "時間（當地）", "日期", "輸入類型", "風險等級", "風險分數", "信心度",
               "系統fallback", "有引用來源", "來源", "匿名群組編號", "總耗時（秒）", "查核耗時（秒）", "等待（秒）"]
    ws.set_column(0, 0, 12)
    ws.set_column(1, 1, 18)
    ws.set_column(2, 13, 13)

    def seconds(ms):
        return None if ms is None else ms / 1000

    rows = [[c.user, c.at.replace(tzinfo=None), c.day, _type_name(c.input_type), c.verdict or "",
             c.risk_score, c.confidence or "", int(c.fallback_used), int(c.has_sources),
             SOURCE_NAMES.get(c.source, c.source), c.chat, seconds(c.total_ms), seconds(c.worker_ms),
             seconds(c.wait_ms)] for c in checks]
    last = _table(ws, f, 0, 0, headers, rows,
                  [f.text, f.dt, f.date, f.text, f.text, f.int, f.text, f.int, f.int,
                   f.text, f.text, f.dec, f.dec, f.dec])
    ws.freeze_panes(1, 0)
    ws.autofilter(0, 0, max(last, 1), len(headers) - 1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def write_xlsx(path: str, summary: dict, checks, tz_name: str = "Asia/Taipei", generated_at: str = "",
               notes=()) -> None:
    """Write the workbook. `checks` are the checks inside the summary's window, already anonymized."""
    wb = xlsxwriter.Workbook(path)
    wb.set_properties({"title": "Free-Of-Rumors 公測使用統計", "comments": "不含訊息內容；使用者編號為加鹽雜湊"})
    f = _Formats(wb)
    _summary_sheet(wb, f, summary, tz_name, generated_at, notes)
    if summary["checks"]:
        _daily_sheet(wb, f, summary)
        _weekly_sheet(wb, f, summary)
        _frequency_sheets(wb, f, summary)
        _content_sheets(wb, f, summary)
        _source_sheets(wb, f, summary)
        _timing_sheet(wb, f, summary)
        _checks_sheet(wb, f, checks)
    wb.close()
