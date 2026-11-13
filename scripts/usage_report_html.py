"""Self-contained HTML report for scripts/usage_stats.py.

One file and no network: inline CSS, inline SVG charts and a small inline script for hover
tooltips. It opens in any browser, follows the OS light/dark setting, and prints cleanly to
PDF. Every chart has a table twin under "資料表" so no number is reachable only by hovering.

The report is written in Traditional Chinese for the people who read it (advisor, team); the
numbers come from usage_stats.build_summary and carry no message content or raw user IDs.

Chart choices follow the dataviz method: one hue for one series, the status colours only for
the risk levels (which really do mean good / caution / bad, each paired with an icon and a
label), a one-hue ordinal ramp for ordered buckets, thin bars with a rounded data end, a 2px
surface gap between touching marks, and direct labels only where they fit.
"""

import html
import json
import math
from datetime import date, timedelta

INPUT_TYPE_NAMES = {"text": "文字", "image": "圖片", "voice": "語音", "video": "影片", "url": "網址"}
WEEKDAYS = "一二三四五六日"
SOURCE_NAMES = {"user": "一對一", "group": "群組", "room": "多人聊天室", "unknown": "未記錄"}
SOURCE_ORDER = ("user", "group", "room", "unknown")
TIME_BUCKET_NAMES = {"<10s": "10 秒內", "10-20s": "10–20 秒", "20-30s": "20–30 秒", "30s+": "30 秒以上"}
TIME_BUCKET_ORDER = ("<10s", "10-20s", "20-30s", "30s+")
SLOW_WAIT_SECONDS = 10

# Status colours are fixed in both colour modes. `glyph` pairs each with an icon so the level
# never rests on colour alone; the English gloss is kept because the database stores Chinese.
VERDICTS = {
    "低風險": {"cls": "v-low", "fill": "#0ca30c", "glyph": "✓", "gloss": "Low"},
    "中風險": {"cls": "v-mid", "fill": "#fab219", "glyph": "!", "gloss": "Medium"},
    "高風險": {"cls": "v-high", "fill": "#d03b3b", "glyph": "✕", "gloss": "High"},
    "無法判斷": {"cls": "v-na", "fill": "#898781", "glyph": "?", "gloss": "Undetermined"},
}
_UNKNOWN_VERDICT = {"cls": "v-na", "fill": "#898781", "glyph": "?", "gloss": ""}
VERDICT_ORDER = ("低風險", "中風險", "高風險", "無法判斷")

# A label goes inside a stacked segment only when the segment is wide enough to hold it.
_MIN_LABEL_SHARE = 0.12
_MAX_DAILY_COLUMNS = 45  # longer ranges are drawn per week

_LIGHT_VARS = """
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10);
  --s1: #2a78d6; --s2: #eb6834; --track: #cde2fb;
  --o1: #86b6ef; --o2: #5598e7; --o3: #2a78d6; --o4: #1c5cab;
"""
_DARK_VARS = """
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19; --ink: #ffffff; --ink2: #c3c2b7; --muted: #898781;
  --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
  --s1: #3987e5; --s2: #d95926; --track: #0d366b;
  --o1: #184f95; --o2: #256abf; --o3: #3987e5; --o4: #6da7ec;
"""

_CSS = (
    ":root {" + _LIGHT_VARS + "}\n"
    "@media (prefers-color-scheme: dark) { :root:where(:not([data-theme=\"light\"])) {" + _DARK_VARS + "} }\n"
    ":root[data-theme=\"dark\"] {" + _DARK_VARS + "}\n"
    + """
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--page); color: var(--ink); line-height: 1.5;
  font-family: system-ui, -apple-system, "Segoe UI", "PingFang TC", "Noto Sans TC",
    "Microsoft JhengHei", sans-serif;
}
.wrap { max-width: 1000px; margin: 0 auto; padding: 24px 16px 48px; }
h1 { font-size: 24px; margin: 0 0 4px; letter-spacing: -0.01em; }
h2 { font-size: 17px; margin: 32px 0 12px; }
h3 { font-size: 15px; margin: 0 0 2px; }
.sub { font-size: 12.5px; color: var(--ink2); margin: 0 0 14px; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 18px 20px; min-width: 0; }
.grid2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
.grid3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; }
.kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; }
@media (max-width: 760px) {
  .grid2, .grid3 { grid-template-columns: minmax(0, 1fr); }
  .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  /* Label above the bar, so the stack keeps the full width and its percentages fit. */
  .srow { grid-template-columns: minmax(0, 1fr); gap: 2px; }
}
.hd { margin-bottom: 16px; }
.meta { font-size: 13px; color: var(--ink2); margin: 0; }
.note { font-size: 12.5px; color: var(--muted); margin: 8px 0 0; }

.tile .lab { font-size: 13px; color: var(--ink2); }
.tile .val { font-size: 32px; font-weight: 600; line-height: 1.15; margin: 2px 0; letter-spacing: -0.01em; }
.tile .val small { font-size: 15px; font-weight: 500; color: var(--ink2); }
.tile .tsub { font-size: 12.5px; color: var(--muted); }
.meter { height: 8px; border-radius: 4px; background: var(--track); margin: 8px 0 6px; }
.meter > span { display: block; height: 100%; border-radius: 4px; background: var(--s1); }

.chartwrap { overflow-x: auto; }
.chart { display: block; width: 100%; min-width: 400px; height: auto; }
.chart text { font-family: inherit; }
.chart .ax { fill: var(--muted); font-size: 11px; }
.chart .pk { fill: var(--ink); font-size: 12px; font-weight: 600; }
.chart .gl { stroke: var(--grid); stroke-width: 1; }
.chart .bl { stroke: var(--axis); stroke-width: 1; }
.f-s1 { fill: var(--s1); } .f-s2 { fill: var(--s2); }
.col .hit { fill: transparent; }
.col:hover .bar, .col:focus .bar { opacity: 0.8; }
.col:focus { outline: none; }
.col:focus-visible .hit { stroke: var(--ink); stroke-width: 1.5; fill: var(--ink); fill-opacity: 0.05; }

.hrow { display: grid; grid-template-columns: 5.5em minmax(0, 1fr); align-items: center;
  gap: 10px; padding: 5px 0; }
.hrow:focus { outline: none; }
.hrow:focus-visible { outline: 2px solid var(--ink); outline-offset: 2px; border-radius: 4px; }
.hl { font-size: 13px; color: var(--ink2); }
.htrack { display: flex; align-items: center; gap: 8px; min-width: 0; }
.hfill { flex: none; height: 16px; border-radius: 0 4px 4px 0; background: var(--s1); }
.hrow:hover .hfill, .hrow:focus .hfill { opacity: 0.8; }
.hv { font-size: 13px; white-space: nowrap; }
.hv b { font-weight: 600; }
.hv i { font-style: normal; color: var(--muted); margin-left: 4px; }

.srow { display: grid; grid-template-columns: 8.5em minmax(0, 1fr); align-items: center;
  gap: 10px; padding: 5px 0; }
.stack { display: flex; gap: 2px; height: 24px; }
.seg { display: flex; align-items: center; justify-content: center; min-width: 2px;
  font-size: 12px; font-weight: 600; white-space: nowrap; }
.seg:last-child { border-radius: 0 4px 4px 0; }
.seg:hover, .seg:focus { opacity: 0.8; outline: none; }
.seg:focus-visible { outline: 2px solid var(--ink); outline-offset: 1px; }

.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 13px; margin: 0 0 10px; color: var(--ink2); }
.key { display: inline-flex; align-items: center; gap: 6px; }
.sw { width: 12px; height: 12px; border-radius: 3px; flex: none; }
.gly { font-weight: 700; color: var(--ink); width: 1em; text-align: center; }
.legend small { color: var(--muted); font-size: 12px; }

.kv { margin: 0; display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 8px 14px; font-size: 13.5px; }
.kv dt { color: var(--ink2); }
.kv dd { margin: 0; font-weight: 600; text-align: right; font-variant-numeric: tabular-nums; }
.sep { height: 1px; background: var(--grid); margin: 8px 0; }
.empty { color: var(--muted); font-size: 13.5px; margin: 0; }
details.tv { margin-top: 12px; font-size: 12.5px; }
details.tv summary { cursor: pointer; color: var(--ink2); }
table { border-collapse: collapse; width: 100%; margin-top: 8px; font-variant-numeric: tabular-nums; }
th, td { padding: 4px 8px; border-bottom: 1px solid var(--grid); text-align: left; }
th { color: var(--ink2); font-weight: 500; }
td.n, th.n { text-align: right; }
ul.defs { margin: 0; padding-left: 20px; font-size: 13.5px; color: var(--ink2); }
ul.defs li { margin: 4px 0; }
.foot { margin-top: 28px; font-size: 12px; color: var(--muted); }

#tip { position: fixed; z-index: 10; pointer-events: none; min-width: 120px; max-width: 260px;
  background: var(--surface); color: var(--ink); border: 1px solid var(--border); border-radius: 8px;
  padding: 8px 10px; font-size: 12.5px; box-shadow: 0 4px 16px rgba(0,0,0,0.16); }
#tip[hidden] { display: none; }
#tip .tt { color: var(--ink2); margin-bottom: 4px; }
#tip .tr { display: flex; align-items: center; gap: 8px; line-height: 1.6; }
#tip .tr b { font-weight: 600; }
#tip .tr span { color: var(--ink2); }
#tip .k { width: 12px; height: 3px; border-radius: 2px; flex: none; }

@media (forced-colors: active) { .seg, .hfill, .meter > span, .sw, .bar { forced-color-adjust: none; } }
@media print, (forced-colors: active) {
  /* Where hue is lost (grey print, forced colours) the risk levels fall back to hatching:
     45 and 135 degrees only, never horizontal or vertical. */
  .v-mid { background-image: repeating-linear-gradient(45deg, rgba(11,11,11,0.38) 0 1.5px, transparent 1.5px 6px); }
  .v-high { background-image: repeating-linear-gradient(135deg, rgba(11,11,11,0.38) 0 1.5px, transparent 1.5px 6px); }
  .v-na { background-image: repeating-linear-gradient(45deg, rgba(11,11,11,0.30) 0 1.5px, transparent 1.5px 11px); }
}
@page { size: A4; margin: 12mm; }
@media print {
  :root, :root[data-theme="dark"] {""" + _LIGHT_VARS + """}
  body { background: #fff; }
  .wrap { padding: 0; max-width: none; }
  .card, h2 { break-inside: avoid; }
  h2 { break-after: avoid; }
  .chartwrap { overflow: visible; }
  details.tv, #tip { display: none; }
}
"""
)

_SCRIPT = """
(function () {
  var tip = document.getElementById('tip');
  function render(el) {
    var d;
    try { d = JSON.parse(el.getAttribute('data-tip')); } catch (e) { return false; }
    tip.replaceChildren();
    var t = document.createElement('div'); t.className = 'tt'; t.textContent = d.t; tip.appendChild(t);
    (d.r || []).forEach(function (r) {
      var row = document.createElement('div'); row.className = 'tr';
      if (r[2]) { var k = document.createElement('i'); k.className = 'k'; k.style.background = r[2]; row.appendChild(k); }
      var v = document.createElement('b'); v.textContent = r[1]; row.appendChild(v);
      var n = document.createElement('span'); n.textContent = r[0]; row.appendChild(n);
      tip.appendChild(row);
    });
    return true;
  }
  function place(x, y) {
    tip.hidden = false;
    var w = tip.offsetWidth, h = tip.offsetHeight, vw = window.innerWidth, vh = window.innerHeight;
    var left = x + 14, top = y + 14;
    if (left + w > vw - 8) left = Math.max(8, x - w - 14);
    if (top + h > vh - 8) top = Math.max(8, y - h - 14);
    tip.style.left = left + 'px'; tip.style.top = top + 'px';
  }
  function hide() { tip.hidden = true; }
  document.addEventListener('pointermove', function (e) {
    var el = e.target.closest ? e.target.closest('[data-tip]') : null;
    if (el && render(el)) place(e.clientX, e.clientY); else hide();
  });
  document.addEventListener('pointerout', function (e) { if (!e.relatedTarget) hide(); });
  document.addEventListener('focusin', function (e) {
    var el = e.target.closest ? e.target.closest('[data-tip]') : null;
    if (el && render(el)) { var b = el.getBoundingClientRect(); place(b.left + b.width / 2, b.top); } else hide();
  });
  document.addEventListener('focusout', hide);
  document.addEventListener('keydown', function (e) { if (e.key === 'Escape') hide(); });
})();
"""


# Shared with the Excel export, so both files carry the same definitions and limits.
NOTES = [
    "「使用者」＝完成過至少一次查證的 LINE 帳號，已匿名處理；在群組中指的是觸發查證的人，不是被查證訊息的作者。只加好友、從未完成查證的人不在統計內。",
    "風險等級由 0–100 的風險分數換算（低 0–30、中 31–69、高 70–100）；「無法判斷」是模型明確表示無法判定，或系統沒能完成完整查核。",
    "資料庫沒有紀錄、因此本報告無法呈現：失敗或被拒絕的請求、訊息主題分類。查證來源（一對一、群組、多人聊天室）與處理耗時從 2026-10-06 部署後才開始記錄，更早的查證在這兩項顯示為「未記錄」。",
    "處理耗時：總耗時＝LINE 收到訊息到使用者收到結果；查核本身＝我們伺服器處理的時間；等待＝兩者的差（LINE 到伺服器、排隊、冷啟動），等待 10 秒以上多半是冷啟動。",
    "資料庫同時含有團隊內部測試的紀錄，且送進來的多半是刻意挑選的謠言。這些數字描述的是使用情形，不是謠言盛行率，也不代表查證準確率；對外說明請以公測開始日為統計起點。",
    "本報告只含彙總數字與匿名編號，不含任何使用者訊息內容。",
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _e(value) -> str:
    return html.escape(str(value), quote=True)


def _int(n) -> str:
    return f"{int(n):,}"


def _pct(n, total, digits=1) -> str:
    return f"{n / total * 100:.{digits}f}%" if total else "—"


def _tip(title: str, rows) -> str:
    """The data-tip attribute value; the script reads it back with textContent only."""
    return _e(json.dumps({"t": title, "r": rows}, ensure_ascii=False))


def _type_name(kind: str) -> str:
    return INPUT_TYPE_NAMES.get(kind, kind)


def verdict_meta(verdict: str) -> dict:
    return VERDICTS.get(verdict, _UNKNOWN_VERDICT)


def _luminance(hex_color: str) -> float:
    def channel(c):
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (channel(int(hex_color[i:i + 2], 16)) for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _ink_on(fill: str) -> str:
    """White or near-black text, whichever reads better on `fill`."""
    lum = _luminance(fill)
    on_white = 1.05 / (lum + 0.05)
    on_dark = (lum + 0.05) / (_luminance("#0b0b0b") + 0.05)
    return "#ffffff" if on_white >= on_dark else "#0b0b0b"


def _day_label(d: date) -> str:
    return f"{d.isoformat()}（週{WEEKDAYS[d.weekday()]}）"


def _nice_scale(max_value: float):
    """(top, step) for a 0..top axis with about four gridlines and whole-number ticks."""
    if max_value <= 0:
        return 4, 1
    raw = max_value / 4
    magnitude = 10 ** math.floor(math.log10(raw))
    step = magnitude * 10
    for factor in (1, 2, 5, 10):
        if magnitude * factor >= raw:
            step = magnitude * factor
            break
    step = max(1, int(round(step)))
    return math.ceil(max_value / step) * step, step


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------

def _table(headers, rows, numeric_from=1) -> str:
    head = "".join(
        f'<th class="{"n" if i >= numeric_from else ""}">{_e(h)}</th>' for i, h in enumerate(headers))
    body = "".join(
        "<tr>" + "".join(
            f'<td class="{"n" if i >= numeric_from else ""}">{_e(c)}</td>' for i, c in enumerate(row)
        ) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _table_view(table_html: str) -> str:
    return f'<details class="tv"><summary>資料表</summary>{table_html}</details>'


def _card(title: str, sub: str, body: str, table_html: str = "") -> str:
    sub_html = f'<p class="sub">{_e(sub)}</p>' if sub else ""
    tv = _table_view(table_html) if table_html else ""
    return f'<section class="card"><h3>{_e(title)}</h3>{sub_html}{body}{tv}</section>'


def _tile(label: str, value: str, sub: str = "", extra: str = "", unit: str = "") -> str:
    unit_html = f" <small>{_e(unit)}</small>" if unit else ""
    sub_html = f'<div class="tsub">{_e(sub)}</div>' if sub else ""
    return (f'<div class="card tile"><div class="lab">{_e(label)}</div>'
            f'<div class="val">{_e(value)}{unit_html}</div>{extra}{sub_html}</div>')


def _legend(items) -> str:
    """items: (swatch css colour, glyph or '', label, small text[, swatch class])."""
    parts = []
    for colour, glyph, label, small, *cls in items:
        gly = f'<span class="gly" aria-hidden="true">{_e(glyph)}</span>' if glyph else ""
        small_html = f" <small>{_e(small)}</small>" if small else ""
        parts.append(f'<span class="key"><i class="sw {cls[0] if cls else ""}" style="background-color:{colour}"></i>{gly}'
                     f'{_e(label)}{small_html}</span>')
    return f'<div class="legend">{"".join(parts)}</div>'


def _hbars(rows, total: int, fills=None, unit: str = "查證次數") -> str:
    """Horizontal bars with the value at the tip. rows: (label, count); fills: css colour per row."""
    peak = max((n for _, n in rows), default=0) or 1
    out = []
    for i, (label, n) in enumerate(rows):
        fill = fills[i] if fills else "var(--s1)"
        width = n / peak * 78  # leave room for the value label after the bar
        tip = _tip(label, [[unit, _int(n), fill],
                           ["占比", _pct(n, total), None]])
        out.append(
            f'<div class="hrow" tabindex="0" data-tip="{tip}"><span class="hl">{_e(label)}</span>'
            f'<span class="htrack"><span class="hfill" style="width:{width:.1f}%;background:{fill}"></span>'
            f'<span class="hv"><b>{_int(n)}</b><i>{_pct(n, total)}</i></span></span></div>')
    return "".join(out)


def _stack_row(label: str, counts: dict, order) -> str:
    """One 100% stacked bar of risk levels. Labels are printed only inside segments wide enough."""
    total = sum(counts.values())
    segments = []
    for verdict in order:
        n = counts.get(verdict, 0)
        if not n:
            continue
        meta = verdict_meta(verdict)
        share = n / total
        text = f"{share * 100:.0f}%" if share >= _MIN_LABEL_SHARE else ""
        tip = _tip(f"{label}・{verdict}", [["查證次數", _int(n), meta["fill"]], ["占比", _pct(n, total), None]])
        segments.append(
            f'<span class="seg {meta["cls"]}" tabindex="0" data-tip="{tip}" '
            f'style="flex:{n} 1 0%;background-color:{meta["fill"]};color:{_ink_on(meta["fill"])}">{text}</span>')
    return (f'<div class="srow"><span class="hl">{_e(label)}</span>'
            f'<div class="stack">{"".join(segments)}</div></div>')


def _column_chart(*, labels, tips, series, aria: str) -> str:
    """Vertical columns, stacked when there are several series. series: (class, values)."""
    # Drawn at about the width of a half-page card, so 11px axis text stays 11px on screen.
    width, height = 440, 220
    ml, mr, mt, mb = 38, 6, 18, 26
    pw, ph = width - ml - mr, height - mt - mb
    n = len(labels)
    totals = [sum(values[i] for _, values in series) for i in range(n)]
    top, step = _nice_scale(max(totals, default=0))
    slot = pw / n
    bar_w = max(2.0, min(24.0, slot * 0.68))
    base_y = mt + ph

    def y(v):
        return mt + ph - v / top * ph

    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{_e(aria)}">']
    for tick in range(0, top + 1, step):
        ty = y(tick)
        if tick:
            parts.append(f'<line class="gl" x1="{ml}" x2="{width - mr}" y1="{ty:.1f}" y2="{ty:.1f}"/>')
        parts.append(f'<text class="ax" x="{ml - 6}" y="{ty + 4:.1f}" text-anchor="end">{_int(tick)}</text>')
    parts.append(f'<line class="bl" x1="{ml}" x2="{width - mr}" y1="{base_y}" y2="{base_y}"/>')

    label_step = max(1, math.ceil(n / 8))
    peak_index = totals.index(max(totals)) if totals and max(totals) > 0 else None
    for i in range(n):
        slot_x = ml + i * slot
        cx = slot_x + slot / 2
        x = cx - bar_w / 2
        drawn = [(cls, values[i]) for cls, values in series if values[i] > 0]
        shapes, running = [], 0
        for k, (cls, v) in enumerate(drawn):
            seg_top, seg_bottom = y(running + v), y(running)
            if k:  # 2px surface gap between stacked segments
                seg_bottom -= 2
            seg_h = max(1.0, seg_bottom - seg_top)
            if k == len(drawn) - 1:  # the data end is rounded, the baseline end is square
                r = min(4.0, bar_w / 2, seg_h)
                d = (f"M{x:.1f},{seg_top + seg_h:.1f}V{seg_top + r:.1f}Q{x:.1f},{seg_top:.1f} {x + r:.1f},{seg_top:.1f}"
                     f"H{x + bar_w - r:.1f}Q{x + bar_w:.1f},{seg_top:.1f} {x + bar_w:.1f},{seg_top + r:.1f}"
                     f"V{seg_top + seg_h:.1f}Z")
                shapes.append(f'<path class="bar {cls}" d="{d}"/>')
            else:
                shapes.append(f'<rect class="bar {cls}" x="{x:.1f}" y="{seg_top:.1f}" '
                              f'width="{bar_w:.1f}" height="{seg_h:.1f}"/>')
            running += v
        # The hit area is the whole slot, taller than any bar, so a short bar is easy to land on.
        parts.append(
            f'<g class="col" tabindex="0" role="img" data-tip="{tips[i]}" aria-label="{_e(labels[i])}：{_int(totals[i])}">'
            f'{"".join(shapes)}<rect class="hit" x="{slot_x:.1f}" y="{mt}" width="{slot:.1f}" height="{ph}"/></g>')
        if i % label_step == 0:
            parts.append(f'<text class="ax" x="{cx:.1f}" y="{height - 7}" text-anchor="middle">{_e(labels[i])}</text>')
    if peak_index is not None and n > 1:
        cx = ml + peak_index * slot + slot / 2
        px = min(max(cx, ml + 12), width - mr - 12)
        parts.append(f'<text class="pk" x="{px:.1f}" y="{y(totals[peak_index]) - 6:.1f}" '
                     f'text-anchor="middle">{_int(totals[peak_index])}</text>')
    parts.append("</svg>")
    return f'<div class="chartwrap">{"".join(parts)}</div>'


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def _trend_cards(summary: dict) -> str:
    weekly = len(summary["daily"]) > _MAX_DAILY_COLUMNS
    if weekly:
        rows = [{"label": w["week_start"].strftime("%m/%d"), "title": f"{w['week_start'].isoformat()} 起的一週",
                 "checks": w["checks"], "users": w["users"], "new": w["new_users"]} for w in summary["weekly"]]
        unit, first_col = "週", "週起始日"
        sub = "每個柱子是一週（週一開始）完成的查證數"
    else:
        rows = [{"label": d["date"].strftime("%m/%d"), "title": _day_label(d["date"]),
                 "checks": d["checks"], "users": d["users"], "new": d["new_users"]} for d in summary["daily"]]
        unit, first_col = "日", "日期"
        sub = "每個柱子是一天完成的查證數"

    labels = [r["label"] for r in rows]
    checks_tips = [_tip(r["title"], [["查證次數", _int(r["checks"]), "var(--s1)"],
                                      ["活躍使用者", _int(r["users"]), None],
                                      ["其中新使用者", _int(r["new"]), None]]) for r in rows]
    checks_chart = _column_chart(
        labels=labels, tips=checks_tips, series=[("f-s1", [r["checks"] for r in rows])],
        aria=f"每{unit}查證次數")
    checks_table = _table([first_col, "查證次數", "活躍使用者", "新使用者"],
                          [[r["title"], r["checks"], r["users"], r["new"]] for r in rows])

    returning = [r["users"] - r["new"] for r in rows]
    users_tips = [_tip(r["title"], [["新使用者", _int(r["new"]), "var(--s2)"],
                                     ["回訪使用者", _int(ret), "var(--s1)"],
                                     ["活躍使用者", _int(r["users"]), None]])
                  for r, ret in zip(rows, returning)]
    users_chart = _column_chart(
        labels=labels, tips=users_tips,
        series=[("f-s1", returning), ("f-s2", [r["new"] for r in rows])],
        aria=f"每{unit}活躍使用者，分新使用者與回訪使用者")
    users_legend = _legend([("var(--s1)", "", "回訪使用者", ""), ("var(--s2)", "", "新使用者", "")])
    users_table = _table([first_col, "新使用者", "回訪使用者", "活躍使用者"],
                         [[r["title"], r["new"], ret, r["users"]] for r, ret in zip(rows, returning)])

    return (
        '<div class="grid2">'
        + _card(f"查證次數（每{unit}）", sub, checks_chart, checks_table)
        + _card(f"活躍使用者（每{unit}）", "新使用者＝第一次使用就落在該期間；回訪＝之前已用過",
                users_legend + users_chart, users_table)
        + "</div>")


def _frequency_cards(summary: dict) -> str:
    users = summary["users"]
    bucket_labels = ["1 次", "2–3 次", "4–9 次", "10 次以上"]
    bucket_keys = ["1 check", "2-3 checks", "4-9 checks", "10+ checks"]
    counts = [summary["user_buckets"].get(k, 0) for k in bucket_keys]
    fills = ["var(--o1)", "var(--o2)", "var(--o3)", "var(--o4)"]
    bars = _hbars(list(zip(bucket_labels, counts)), users, fills=fills, unit="使用者")
    buckets_card = _card(
        "使用者依查證次數分組",
        f"{summary['returning_users']} 位（{_pct(summary['returning_users'], users, 0)}）在 2 個以上不同日子使用過",
        bars, _table(["查證次數", "使用者數", "占比"],
                     [[lab, n, _pct(n, users)] for lab, n in zip(bucket_labels, counts)]))

    hours = [summary["hours"].get(h, 0) for h in range(24)]
    total = sum(hours)
    labels = [f"{h:02d}" for h in range(24)]
    tips = [_tip(f"{h:02d}:00–{h:02d}:59", [["查證次數", _int(hours[h]), "var(--s1)"],
                                            ["占比", _pct(hours[h], total), None]]) for h in range(24)]
    hour_chart = _column_chart(labels=labels, tips=tips, series=[("f-s1", hours)],
                               aria="一天中各小時的查證次數")
    hours_card = _card("一天中的使用時段", f"各小時完成的查證數（{summary['tz_name']}）",
                       hour_chart, _table(["時段", "查證次數", "占比"],
                                          [[f"{h:02d}:00", hours[h], _pct(hours[h], total)] for h in range(24)]))
    return f'<div class="grid2">{buckets_card}{hours_card}</div>'


def _content_cards(summary: dict) -> str:
    total = summary["checks"]
    types = summary["input_types"].most_common()
    type_bars = _hbars([(_type_name(k), n) for k, n in types], total)
    types_card = _card("輸入類型", "使用者送來查證的內容形式", type_bars,
                       _table(["類型", "查證次數", "占比"], [[_type_name(k), n, _pct(n, total)] for k, n in types]))

    conf_names = [("high", "高"), ("medium", "中"), ("low", "低")]
    conf = summary["confidence"]
    known = {k for k, _ in conf_names}
    extra = [(k, k) for k in conf if k not in known]
    conf_rows = [(name, conf.get(k, 0)) for k, name in conf_names + extra]
    conf_fills = ["var(--o3)", "var(--o2)", "var(--o1)"] + ["var(--muted)"] * len(extra)
    conf_card = _card("系統信心度", "模型對這次判定自評的把握；缺乏外部佐證時會被要求標為「低」",
                      _hbars(conf_rows, total, fills=conf_fills),
                      _table(["信心度", "查證次數", "占比"], [[k, n, _pct(n, total)] for k, n in conf_rows]))
    return f'<div class="grid2">{types_card}{conf_card}</div>'


def _kv(items) -> str:
    rows = "".join(f"<dt>{_e(k)}</dt><dd>{_e(v)}</dd>" for k, v in items)
    return f'<dl class="kv">{rows}</dl>'


def _source_cards(summary: dict) -> str:
    total = summary["checks"]
    recorded = summary["checks_with_source"]
    counts = summary["source_checks"]
    present = [s for s in SOURCE_ORDER if counts.get(s)]
    rows = [(SOURCE_NAMES[s], counts[s]) for s in present]
    fills = ["var(--muted)" if s == "unknown" else "var(--s1)" for s in present]
    users = summary["source_users"]
    sources_card = _card(
        "使用來源", f"{_int(recorded)} / {_int(total)} 筆查證有來源紀錄；「未記錄」是 2026-10-06 部署前的查證",
        _hbars(rows, total, fills=fills),
        _table(["來源", "查證次數", "占比", "使用者數"],
               [[SOURCE_NAMES[s], counts[s], _pct(counts[s], total), users.get(s, 0)] for s in present]))

    if summary["chat_count"]:
        chats, multi = summary["chat_count"], summary["chats_multi_user"]
        body = _kv([
            ("有查證紀錄的群組／聊天室", _int(chats)),
            ("每個群組的查證次數（中位數）", f"{summary['chat_checks_median']:g}"),
            ("每個群組的查證次數（最多）", _int(summary["chat_checks_max"])),
            ("有 2 位以上成員使用的群組", f"{_int(multi)}（{_pct(multi, chats, 0)}）"),
            ("同時用過一對一與群組的使用者", _int(summary["users_in_both"])),
        ])
    else:
        body = '<p class="empty">尚無群組或聊天室的查證紀錄。</p>'
    groups_card = _card("群組使用情形", "群組編號已匿名處理；在群組裡，「使用者」是觸發查證的人", body)
    return f'<div class="grid2">{sources_card}{groups_card}</div>'


def _fmt_seconds(value) -> str:
    return "—" if value is None else f"{value:.1f}"


def _timing_section(summary: dict) -> str:
    total, timed = summary["checks"], summary["timed_checks"]
    if not timed:
        return ('<section class="card"><p class="empty">尚無處理時間紀錄。處理耗時從 2026-10-06 部署後才開始記錄，'
                '更早的查證沒有這項資料。</p></section>')

    whole, worker, wait = summary["latency_total"], summary["latency_worker"], summary["latency_wait"]
    waits = wait["n"] if wait else 0
    slow = summary["slow_waits"]
    tiles = (
        '<div class="grid3">'
        + _tile("總耗時（中位數）", _fmt_seconds(whole["median"]),
                f"p90 {_fmt_seconds(whole['p90'])} 秒・最久 {_fmt_seconds(whole['max'])} 秒・計 {_int(whole['n'])} 筆",
                unit="秒")
        + _tile("查核本身（中位數）", _fmt_seconds(worker["median"]) if worker else "—",
                f"p90 {_fmt_seconds(worker['p90'])} 秒・最久 {_fmt_seconds(worker['max'])} 秒" if worker else "", unit="秒")
        + _tile(f"等待 {SLOW_WAIT_SECONDS} 秒以上", _pct(slow, waits, 0) if waits else "—",
                f"{_int(slow)} / {_int(waits)} 筆；多半是冷啟動" if waits else "")
        + "</div>")

    buckets = summary["latency_buckets"]
    rows = [(TIME_BUCKET_NAMES[b], buckets.get(b, 0)) for b in TIME_BUCKET_ORDER]
    hist_card = _card(
        "總耗時分布", f"LINE 收到訊息到使用者收到結果；計 {_int(timed)} / {_int(total)} 筆（更早的查證沒有計時）",
        _hbars(rows, timed, fills=["var(--o1)", "var(--o2)", "var(--o3)", "var(--o4)"]),
        _table(["總耗時", "查證次數", "占比"], [[n, c, _pct(c, timed)] for n, c in rows]))

    by_type = sorted(summary["latency_by_type"].items(), key=lambda kv: -kv[1]["n"])
    type_table = _table(
        ["輸入類型", "筆數", "中位數（秒）", "p90（秒）"],
        [[_type_name(k), d["n"], _fmt_seconds(d["median"]), _fmt_seconds(d["p90"])] for k, d in by_type])
    type_card = _card("各輸入類型的總耗時", "圖片、語音、影片需要先抽取內容，通常比文字慢", type_table)
    return f'{tiles}<div style="height:16px"></div><div class="grid2">{hist_card}{type_card}</div>'


def _risk_card(summary: dict) -> str:
    total = summary["checks"]
    verdicts = summary["verdicts"]
    known = [v for v in VERDICT_ORDER if v in verdicts]
    order = known + sorted(v for v in verdicts if v not in VERDICT_ORDER)

    legend = _legend([
        (verdict_meta(v)["fill"], verdict_meta(v)["glyph"],
         f"{v}（{verdict_meta(v)['gloss']}）" if verdict_meta(v)["gloss"] else v,
         f"{_int(verdicts[v])}・{_pct(verdicts[v], total)}", verdict_meta(v)["cls"]) for v in order])

    rows = [_stack_row(f"全部（n={_int(total)}）", dict(verdicts), order)]
    by_type = summary["verdict_by_input"]
    for kind in sorted(by_type, key=lambda k: -sum(by_type[k].values())):
        rows.append(_stack_row(f"{_type_name(kind)}（n={_int(sum(by_type[kind].values()))}）", by_type[kind], order))

    by_source = {k: v for k, v in summary["verdict_by_source"].items() if v}
    if summary["checks_with_source"]:  # without any recorded source this would just repeat "全部"
        rows.append('<div class="sep"></div>')
        for source in SOURCE_ORDER:
            if source in by_source:
                rows.append(_stack_row(f"{SOURCE_NAMES[source]}（n={_int(sum(by_source[source].values()))}）",
                                       by_source[source], order))

    table_rows = [["全部", total] + [verdicts.get(v, 0) for v in order]]
    for kind in sorted(by_type, key=lambda k: -sum(by_type[k].values())):
        table_rows.append([_type_name(kind), sum(by_type[kind].values())] + [by_type[kind].get(v, 0) for v in order])
    if summary["checks_with_source"]:
        for source in SOURCE_ORDER:
            if source in by_source:
                table_rows.append([f"來源：{SOURCE_NAMES[source]}", sum(by_source[source].values())]
                                  + [by_source[source].get(v, 0) for v in order])
    table_html = _table(["輸入類型", "合計"] + order, table_rows)

    return _card(
        "風險等級分布",
        "低 0–30 分・中 31–69 分・高 70–100 分；「無法判斷」＝模型未能判定，或系統無法完成完整查核",
        legend + "".join(rows), table_html)


def _quality_tiles(summary: dict) -> str:
    total = summary["checks"]
    cited = summary["checks_with_sources"]
    share = cited / total * 100
    meter = (f'<div class="meter" role="meter" aria-valuemin="0" aria-valuemax="100" '
             f'aria-valuenow="{share:.0f}" aria-label="引用來源比例"><span style="width:{share:.1f}%"></span></div>')
    sources = _tile("有引用參考來源", f"{share:.1f}%", f"{_int(cited)} / {_int(total)} 筆查證至少引用一個來源", meter)

    if summary["scored_checks"]:
        score = _tile("平均風險分數", f"{summary['score_mean']:.1f}",
                      f"中位數 {summary['score_median']:g}・範圍 {summary['score_min']}–{summary['score_max']}"
                      f"・計 {_int(summary['scored_checks'])} 筆", "", "/ 100")
    else:
        score = _tile("平均風險分數", "—", "沒有可計分的查證")

    fallback = summary["fallback_checks"]
    fb = _tile("系統 fallback", _int(fallback), f"{_pct(fallback, total)}；系統無法完成完整查核時的初步判斷", "", "筆")
    return f'<div class="grid3">{sources}{score}{fb}</div>'


def _notes_card() -> str:
    lis = "".join(f"<li>{_e(t)}</li>" for t in NOTES)
    return f'<section class="card"><h3>名詞與限制</h3><ul class="defs">{lis}</ul></section>'


def _users_card(summary: dict) -> str:
    rows = [[u["user"], u["checks"], u["active_days"], u["first"], u["last"]] for u in summary["per_user"]]
    table = _table(["匿名編號", "查證次數", "活躍天數", "首次使用", "最近使用"], rows)
    return (f'<section class="card"><h3>各使用者明細（匿名）</h3>'
            f'<p class="sub">編號是加鹽雜湊，無法反查 LINE 帳號；可用於 --exclude 排除測試帳號。</p>{table}</section>')


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def render_html(summary: dict, tz_name: str = "Asia/Taipei", generated_at: str = "",
                include_users: bool = False, notes=()) -> str:
    since, until = summary["since"], summary["until"]
    period = f"{since or '最早'} ～ {until or '現在'}"
    meta_bits = [f"統計期間 {period}", f"時區 {tz_name}"]
    if generated_at:
        meta_bits.append(f"產生於 {generated_at}")
    meta_bits.extend(notes)
    header = (f'<header class="card hd"><h1>Free-Of-Rumors 公測使用統計報告</h1>'
              f'<p class="meta">{_e("　・　".join(meta_bits))}</p></header>')

    if not summary["checks"]:
        body = header + '<section class="card"><p>所選期間內沒有完成的查證。</p></section>' + _notes_card()
    else:
        summary = {**summary, "tz_name": tz_name}
        total, users = summary["checks"], summary["users"]
        tiles = (
            '<div class="kpis">'
            + _tile("查證次數", _int(total),
                    f"{summary['first_day']} ～ {summary['last_day']}（{summary['active_days']} / {summary['span_days']} 天有活動）")
            + _tile("使用者", _int(users), "完成至少一次查證的帳號")
            + _tile("回訪使用者", _pct(summary["returning_users"], users, 0),
                    f"{summary['returning_users']} / {users} 位在 2 個以上不同日子使用")
            + _tile("每人查證次數（中位數）", f"{summary['checks_per_user_median']:g}",
                    f"平均 {summary['checks_per_user_mean']:.1f}・最多 {summary['checks_per_user_max']}")
            + "</div>")
        body = (
            header + tiles
            + "<h2>使用情形</h2>" + _trend_cards(summary)
            + "<h2>使用頻率</h2>" + _frequency_cards(summary)
            + "<h2>使用來源</h2>" + _source_cards(summary)
            + "<h2>查證內容與風險分類</h2>" + _content_cards(summary)
            + '<div style="height:16px"></div>' + _risk_card(summary)
            + "<h2>查核品質指標</h2>" + _quality_tiles(summary)
            + "<h2>處理時間</h2>" + _timing_section(summary)
            + "<h2>說明</h2>" + _notes_card()
            + ('<div style="height:16px"></div>' + _users_card(summary) if include_users else ""))

    return (
        '<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>公測使用統計報告</title>"
        f"<style>{_CSS}</style></head><body>"
        f'<div class="wrap">{body}<p class="foot">由 scripts/usage_stats.py 產生</p></div>'
        '<div id="tip" role="tooltip" hidden></div>'
        f"<script>{_SCRIPT}</script></body></html>")
