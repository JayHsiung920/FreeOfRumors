"""Usage statistics for the public beta: users, activity and the low / medium / high risk mix.

Answers the questions a research write-up asks of the deployed bot -- how many people used
it, how often, with what kinds of input, and how the verdicts split across risk levels --
from the rows the worker already writes (Users, Chat_Logs, Risk_Assessments).

Read-only and content-free: the query runs in a READ ONLY transaction and selects only
timestamps, input types and verdict fields. Message text and AI summaries are never fetched.
LINE user IDs are replaced by a short salted hash before they reach any output.

What these tables cannot answer, so the report says so instead of guessing: failed or rejected
requests and the topic of a claim. Where a check came from (one-on-one, group, room) and how
long the user waited are recorded only for checks made since 2026-10-06; earlier checks show as
"not recorded". A "user" is someone with at
least one completed check; people who only added the bot as a friend are not in the database
(see LINE Official Account Manager for follower counts). In a group, the user is whoever
triggered the check, not the author of the message that was checked.

Usage:
    python3 scripts/usage_stats.py                               # report + a new folder under out/
    python3 scripts/usage_stats.py --since 2026-10-10 --until 2026-10-31
    python3 scripts/usage_stats.py --exclude a1b2c3d4,e5f6a7b8   # drop team test accounts
    python3 scripts/usage_stats.py --per-user                    # list anonymized IDs
    python3 scripts/usage_stats.py --open                        # open the HTML report when done
    python3 scripts/usage_stats.py --no-files                    # terminal only, write nothing

Every run writes its own folder, e.g. out/usage_20261020_2230_from-20261010/, holding
report.html (charts, prints to PDF from a browser) and report.xlsx (tables, native charts and
one row per check for pivoting). Older folders are never touched. out/ is git-ignored.

--since / --until are inclusive dates in the report timezone (default Asia/Taipei).
--exclude takes anonymized IDs (users from --per-user, groups from the 各群組 sheet of
report.xlsx) or raw LINE IDs. Excluding a group drops every check made in it, which is how the
team's own test group is kept out of the numbers.

Run it from the project's .venv with the same .env and Google credentials as the other scripts.
On Apple Silicon Macs run `pip install greenlet` once: SQLAlchemy's async layer needs it but
only installs it by itself on Linux and Windows. Writing the Excel file needs
xlsxwriter; `pip install -r requirements-dev.txt` installs both.

Read the numbers with --since set to the day the public beta opened: the table also holds the
team's own testing, and the checks made before the 2026-09-02 RAG fix (more "無法判斷", far
fewer cited sources).
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
import statistics
import sys
import webbrowser
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import text

REPORT_TZ = "Asia/Taipei"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "out")  # git-ignored
DEFAULT_SALT = "free-of-rumors"

# Display order and English gloss for Risk_Assessments.verdict_label. The label is derived
# from risk_score in llm_service._resolve_verdict_label: 0-30 low, 31-69 medium, 70-100 high.
# "無法判斷" is either the model declining to judge or the fallback result.
VERDICT_ORDER = ("低風險", "中風險", "高風險", "無法判斷")
VERDICT_GLOSS = {"低風險": "low", "中風險": "medium", "高風險": "high", "無法判斷": "undetermined"}

# Chat_Logs.input_type written by the first media pipeline (PR #19); the current code writes
# "voice" for the same thing, so the two are reported together.
_INPUT_TYPE_ALIASES = {"audio": "voice"}

# Chat_Logs.source_type, recorded since 2026-10-06. Older rows have none, so they are reported
# under "unknown" rather than guessed to be one-on-one.
KNOWN_SOURCES = ("user", "group", "room")
SOURCE_ORDER = (*KNOWN_SOURCES, "unknown")
SOURCE_GLOSS = {"user": "one-on-one", "group": "group", "room": "multi-person room", "unknown": "not recorded"}

# Buckets of the total wait (seconds from LINE sending the message to the result being pushed);
# four steps, matching the four-step ordinal colour ramp in the HTML report. The last is open-ended.
TIME_BUCKETS = ((10, "<10s"), (20, "10-20s"), (30, "20-30s"), (None, "30s+"))
# total minus worker is the time spent before the check started: LINE to our server, the queue,
# and any cold start. A wait this long almost always means a cold start somewhere.
SLOW_WAIT_SECONDS = 10

# (upper bound of checks-per-user bucket, label); the last bucket is open-ended.
_USER_BUCKETS = ((1, "1 check"), (3, "2-3 checks"), (9, "4-9 checks"), (None, "10+ checks"))

# Never add content, ai_summary or extracted_keywords here: the script is meant to be safe to
# run and share without touching what users actually wrote (tests/test_usage_stats.py guards it).
_QUERY = text("""
    SELECT u.line_user_id, c.timestamp, c.input_type,
           c.source_type, c.chat_id, c.total_ms, c.worker_ms,
           r.verdict_label, r.risk_score, r.confidence, r.fallback_used, r.rag_source_urls
    FROM "Chat_Logs" c
    JOIN "Users" u ON u.user_id = c.user_id
    LEFT JOIN "Risk_Assessments" r ON r.log_id = c.log_id
    ORDER BY c.timestamp
""")


@dataclass(frozen=True)
class Check:
    """One completed verification, with the user already anonymized."""

    user: str
    at: datetime  # timezone-aware, in the report timezone
    input_type: str
    verdict: str | None
    risk_score: int | None  # None when the check fell back and no real score exists
    confidence: str | None
    fallback_used: bool
    has_sources: bool
    source: str = "unknown"  # user | group | room | unknown (made before the source was recorded)
    chat: str | None = None  # anonymized group/room ID; None in a one-on-one chat
    total_ms: int | None = None   # LINE sent the message -> result pushed
    worker_ms: int | None = None  # the check itself

    @property
    def day(self) -> date:
        return self.at.date()

    @property
    def wait_ms(self) -> int | None:
        """Time before the check started (LINE to us, the queue, any cold start)."""
        if self.total_ms is None or self.worker_ms is None:
            return None
        return max(0, self.total_ms - self.worker_ms)


def anonymize(line_user_id: str, salt: str = DEFAULT_SALT) -> str:
    """Short, stable, non-reversible stand-in for a LINE user ID."""
    return hashlib.sha256(f"{salt}:{line_user_id}".encode("utf-8")).hexdigest()[:8]


def _count_sources(raw) -> int:
    """rag_source_urls is a JSON column; a raw text() query may hand it back as str."""
    if isinstance(raw, (str, bytes)):
        try:
            raw = json.loads(raw)
        except ValueError:
            return 0
    return len(raw) if isinstance(raw, list) else 0


def _clean_ms(value) -> int | None:
    """A duration from the database: a non-negative number, or nothing."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return None
    return int(value)


def load_checks(rows, tz: ZoneInfo, salt: str = DEFAULT_SALT, exclude=()) -> list[Check]:
    """Turn query rows into Checks, dropping excluded users and chats.

    --exclude matches a user or a group/room by raw or anonymized ID; excluding a chat drops
    every check made in it, which is how a team's own test group is kept out of the numbers.
    """
    excluded = set(exclude)
    checks = []
    for row in rows:
        if row.timestamp is None:
            continue
        anon = anonymize(row.line_user_id, salt)
        # getattr: rows from before the source/timing columns existed simply lack them.
        chat_id = getattr(row, "chat_id", None)
        anon_chat = anonymize(chat_id, salt) if chat_id else None
        if (row.line_user_id in excluded or anon in excluded
                or (chat_id and (chat_id in excluded or anon_chat in excluded))):
            continue
        source = getattr(row, "source_type", None)
        at = row.timestamp
        if at.tzinfo is None:
            at = at.replace(tzinfo=timezone.utc)
        fell_back = bool(row.fallback_used)
        score = row.risk_score
        checks.append(Check(
            user=anon,
            at=at.astimezone(tz),
            input_type=_INPUT_TYPE_ALIASES.get(row.input_type, row.input_type),
            verdict=row.verdict_label,
            # The fallback result stores -1; it is not a score and must not skew the average.
            risk_score=None if fell_back or score is None or score < 0 else score,
            confidence=row.confidence,
            fallback_used=fell_back,
            has_sources=_count_sources(row.rag_source_urls) > 0,
            source=source if source in KNOWN_SOURCES else "unknown",
            chat=anon_chat,
            total_ms=_clean_ms(getattr(row, "total_ms", None)),
            worker_ms=_clean_ms(getattr(row, "worker_ms", None)),
        ))
    return checks


def select_window(checks: list[Check], since: date | None = None, until: date | None = None) -> list[Check]:
    """Checks whose day falls inside [since, until]; either bound may be None."""
    return [c for c in checks
            if (since is None or c.day >= since) and (until is None or c.day <= until)]


def _week_start(day: date) -> date:
    return day - timedelta(days=day.weekday())


def _bucket_label(count: int) -> str:
    for upper, label in _USER_BUCKETS:
        if upper is None or count <= upper:
            return label
    raise AssertionError("unreachable: the last bucket is open-ended")


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Linear-interpolated percentile of an already sorted, non-empty list."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * pct / 100
    low = math.floor(rank)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (rank - low)


def _distribution(values: list[float]) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "mean": statistics.mean(ordered),
        "median": statistics.median(ordered),
        "p90": _percentile(ordered, 90),
        "max": ordered[-1],
    }


def _time_bucket(seconds: float) -> str:
    for upper, label in TIME_BUCKETS:
        if upper is None or seconds < upper:
            return label
    raise AssertionError("unreachable: the last bucket is open-ended")


def _source_and_timing(window: list[Check]) -> dict:
    """Where the checks came from (one-on-one, group, room) and how long users waited."""
    source_checks = Counter(c.source for c in window)
    users_by_source: dict[str, set[str]] = defaultdict(set)
    verdict_by_source: dict[str, Counter] = defaultdict(Counter)
    chats: dict[str, dict] = {}
    for c in window:
        users_by_source[c.source].add(c.user)
        verdict_by_source[c.source][c.verdict or "(none)"] += 1
        if c.chat:
            chat = chats.setdefault(c.chat, {"chat": c.chat, "source": c.source, "checks": 0,
                                             "users": set(), "first": c.day, "last": c.day})
            chat["checks"] += 1
            chat["users"].add(c.user)
            chat["first"], chat["last"] = min(chat["first"], c.day), max(chat["last"], c.day)
    chat_rows = sorted(
        ({**chat, "users": len(chat["users"])} for chat in chats.values()),
        key=lambda r: (-r["checks"], r["chat"]),
    )
    chat_counts = [r["checks"] for r in chat_rows]
    one_on_one = users_by_source.get("user", set())
    in_chats = users_by_source.get("group", set()) | users_by_source.get("room", set())

    totals = [c.total_ms / 1000 for c in window if c.total_ms is not None]
    waits = [c.wait_ms / 1000 for c in window if c.wait_ms is not None]
    by_type: dict[str, list[float]] = defaultdict(list)
    for c in window:
        if c.total_ms is not None:
            by_type[c.input_type].append(c.total_ms / 1000)

    return {
        "source_checks": dict(source_checks),
        "source_users": {k: len(v) for k, v in users_by_source.items()},
        "checks_with_source": len(window) - source_checks.get("unknown", 0),
        "users_in_both": len(one_on_one & in_chats),
        "verdict_by_source": {k: dict(v) for k, v in verdict_by_source.items()},
        "chats": chat_rows,
        "chat_count": len(chat_rows),
        "chat_checks_median": statistics.median(chat_counts) if chat_counts else None,
        "chat_checks_max": max(chat_counts) if chat_counts else None,
        "chats_multi_user": sum(1 for r in chat_rows if r["users"] >= 2),
        "timed_checks": len(totals),
        "latency_total": _distribution(totals),
        "latency_worker": _distribution([c.worker_ms / 1000 for c in window if c.worker_ms is not None]),
        "latency_wait": _distribution(waits),
        "slow_waits": sum(1 for w in waits if w >= SLOW_WAIT_SECONDS),
        "latency_buckets": Counter(_time_bucket(t) for t in totals),
        "latency_by_type": {k: _distribution(v) for k, v in by_type.items()},
    }


def build_summary(checks: list[Check], since: date | None = None, until: date | None = None) -> dict:
    """Aggregate checks inside [since, until]. "New" users are judged against all of `checks`,
    so someone who first used the bot before the window is not counted as new in it.
    """
    first_seen: dict[str, date] = {}
    for c in checks:  # checks are in chronological order, but do not rely on it
        if c.user not in first_seen or c.day < first_seen[c.user]:
            first_seen[c.user] = c.day

    window = select_window(checks, since, until)
    summary: dict = {"checks": len(window), "since": since, "until": until}
    if not window:
        return summary

    days_by_user: dict[str, set[date]] = defaultdict(set)
    checks_by_user: Counter = Counter()
    for c in window:
        days_by_user[c.user].add(c.day)
        checks_by_user[c.user] += 1

    first_day = min(c.day for c in window)
    last_day = max(c.day for c in window)
    per_user = sorted(
        (
            {
                "user": user,
                "checks": n,
                "active_days": len(days_by_user[user]),
                "first": min(days_by_user[user]),
                "last": max(days_by_user[user]),
            }
            for user, n in checks_by_user.items()
        ),
        key=lambda u: (-u["checks"], u["user"]),
    )
    counts = [u["checks"] for u in per_user]

    daily_checks: Counter = Counter(c.day for c in window)
    daily_users: dict[date, set[str]] = defaultdict(set)
    for c in window:
        daily_users[c.day].add(c.user)
    daily_new: Counter = Counter(day for user, day in first_seen.items()
                                 if user in checks_by_user and first_day <= day <= last_day)
    span = (last_day - first_day).days + 1
    daily = [
        {
            "date": day,
            "checks": daily_checks[day],
            "users": len(daily_users[day]),
            "new_users": daily_new[day],
        }
        for day in (first_day + timedelta(days=i) for i in range(span))
    ]

    weekly: dict[date, dict] = {}
    for c in window:
        w = weekly.setdefault(_week_start(c.day), {"checks": 0, "users": set(), "new_users": 0})
        w["checks"] += 1
        w["users"].add(c.user)
    for user, day in first_seen.items():
        if user in checks_by_user and first_day <= day <= last_day:
            weekly[_week_start(day)]["new_users"] += 1
    # Every week in the range, quiet ones included, so a gap in use shows up as a gap.
    weekly_rows = []
    week = _week_start(first_day)
    while week <= _week_start(last_day):
        w = weekly.get(week)
        weekly_rows.append({
            "week_start": week,
            "checks": w["checks"] if w else 0,
            "users": len(w["users"]) if w else 0,
            "new_users": w["new_users"] if w else 0,
        })
        week += timedelta(days=7)

    scores = [c.risk_score for c in window if c.risk_score is not None]
    verdict_by_input: dict[str, Counter] = defaultdict(Counter)
    for c in window:
        verdict_by_input[c.input_type][c.verdict or "(none)"] += 1

    summary.update({
        "first_day": first_day,
        "last_day": last_day,
        "span_days": span,
        "active_days": len(daily_checks),
        "users": len(per_user),
        "per_user": per_user,
        "user_buckets": Counter(_bucket_label(n) for n in counts),
        "returning_users": sum(1 for u in per_user if u["active_days"] >= 2),
        "checks_per_user_mean": statistics.mean(counts),
        "checks_per_user_median": statistics.median(counts),
        "checks_per_user_max": max(counts),
        "daily": daily,
        "weekly": weekly_rows,
        "hours": Counter(c.at.hour for c in window),
        "input_types": Counter(c.input_type for c in window),
        "verdicts": Counter(c.verdict or "(none)" for c in window),
        "verdict_by_input": {k: dict(v) for k, v in verdict_by_input.items()},
        "confidence": Counter(c.confidence or "(none)" for c in window),
        "fallback_checks": sum(1 for c in window if c.fallback_used),
        "checks_with_sources": sum(1 for c in window if c.has_sources),
        "scored_checks": len(scores),
        "score_mean": statistics.mean(scores) if scores else None,
        "score_median": statistics.median(scores) if scores else None,
        "score_min": min(scores) if scores else None,
        "score_max": max(scores) if scores else None,
        **_source_and_timing(window),
    })
    return summary


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _pct(n: int, total: int) -> str:
    return f"{n / total:6.1%}" if total else "   n/a"


def _ordered_verdicts(counter) -> list[str]:
    known = [v for v in VERDICT_ORDER if v in counter]
    return known + sorted(v for v in counter if v not in VERDICT_ORDER)


def _verdict_name(verdict: str) -> str:
    gloss = VERDICT_GLOSS.get(verdict)
    return f"{verdict} ({gloss})" if gloss else verdict


def _seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}s"


def _render_source_and_timing(summary: dict, total: int) -> list[str]:
    recorded = summary["checks_with_source"]
    lines = ["", "6. Where checks come from",
             f"   Source recorded for {recorded} of {total} checks ({_pct(recorded, total).strip()})"]
    for source in SOURCE_ORDER:
        n = summary["source_checks"].get(source, 0)
        if n:
            users = summary["source_users"].get(source, 0)
            lines.append(f"   {SOURCE_GLOSS[source]:<20}{n:>6}  {_pct(n, total)}   {users} users")
    if summary["chat_count"]:
        lines += [
            f"   Groups/rooms with a check : {summary['chat_count']} "
            f"(checks per group: median {summary['chat_checks_median']:g}, max {summary['chat_checks_max']})",
            f"   Groups where 2+ people ran checks: {summary['chats_multi_user']}",
            f"   Users who used both one-on-one and a group: {summary['users_in_both']}",
        ]
    if len(summary["verdict_by_source"]) > 1 or "unknown" not in summary["verdict_by_source"]:
        lines.append("   Verdict by source:")
        for source in SOURCE_ORDER:
            row = summary["verdict_by_source"].get(source)
            if row:
                parts = ", ".join(f"{_verdict_name(v)} {row[v]}" for v in _ordered_verdicts(row))
                lines.append(f"     {SOURCE_GLOSS[source]:<20}{sum(row.values()):>5}  {parts}")

    lines += ["", "7. Processing time"]
    timed = summary["timed_checks"]
    lines.append(f"   Timed {timed} of {total} checks ({_pct(timed, total).strip()}); "
                 f"earlier checks carry no timing")
    if timed:
        lines.append(f"   {'':<34}{'median':>8}{'mean':>8}{'p90':>8}{'max':>8}")
        for label, key in (("Total (LINE sent -> result)", "latency_total"),
                           ("Check itself (worker)", "latency_worker"),
                           ("Wait before it started", "latency_wait")):
            d = summary[key]
            if d:
                lines.append(f"   {label:<34}{_seconds(d['median']):>8}{_seconds(d['mean']):>8}"
                             f"{_seconds(d['p90']):>8}{_seconds(d['max']):>8}")
        waits = summary["latency_wait"]["n"] if summary["latency_wait"] else 0
        lines.append(f"   Waits of {SLOW_WAIT_SECONDS}s or more (cold start): "
                     f"{summary['slow_waits']} of {waits} ({_pct(summary['slow_waits'], waits).strip()})")
        peak = max(summary["latency_buckets"].values())
        lines.append("   Total time distribution:")
        for _, label in TIME_BUCKETS:
            n = summary["latency_buckets"].get(label, 0)
            lines.append(f"     {label:<8}{'#' * (round(n / peak * 30) if n else 0):<30} {n}")
        lines.append("   Total time by input type (median / p90):")
        for kind, d in sorted(summary["latency_by_type"].items(), key=lambda kv: -kv[1]["n"]):
            lines.append(f"     {kind:<10}{d['n']:>5}  {_seconds(d['median'])} / {_seconds(d['p90'])}")
    return lines


def render_text(summary: dict, tz_name: str = REPORT_TZ) -> str:
    since, until = summary["since"], summary["until"]
    window = f"{since or 'start'} .. {until or 'now'}"
    lines = [f"Free-Of-Rumors usage report  |  period: {window}  |  timezone: {tz_name}", ""]

    if not summary["checks"]:
        lines.append("No completed checks in the selected period.")
        return "\n".join(lines)

    total = summary["checks"]
    users = summary["users"]
    lines += [
        "1. Overview",
        f"   Completed checks   : {total}",
        f"   Users              : {users}",
        f"   Date range         : {summary['first_day']} .. {summary['last_day']}"
        f" ({summary['span_days']} days, {summary['active_days']} with activity)",
        "",
        "2. Users and frequency",
        f"   Checks per user    : mean {summary['checks_per_user_mean']:.1f}, "
        f"median {summary['checks_per_user_median']:g}, max {summary['checks_per_user_max']}",
        f"   Returning users    : {summary['returning_users']} of {users} "
        f"({_pct(summary['returning_users'], users).strip()}) were active on 2+ different days",
        "   Users by number of checks:",
    ]
    for _, label in _USER_BUCKETS:
        n = summary["user_buckets"].get(label, 0)
        lines.append(f"     {label:<12}{n:>5}  {_pct(n, users)}")

    lines += ["", "3. Activity over time"]
    if summary["span_days"] <= 31:
        lines.append(f"   {'date':<12}{'checks':>7}{'users':>7}{'new users':>11}")
        for d in summary["daily"]:
            lines.append(f"   {d['date']!s:<12}{d['checks']:>7}{d['users']:>7}{d['new_users']:>11}")
    else:
        lines.append("   (more than 31 days: daily rows are in report.xlsx, weekly rows below)")
    lines += ["", f"   {'week of':<12}{'checks':>7}{'users':>7}{'new users':>11}"]
    for w in summary["weekly"]:
        lines.append(f"   {w['week_start']!s:<12}{w['checks']:>7}{w['users']:>7}{w['new_users']:>11}")
    peak = max(summary["hours"].values())
    lines += ["", f"   Checks by hour of day ({tz_name}):"]
    for hour in range(24):
        n = summary["hours"].get(hour, 0)
        if n:
            lines.append(f"     {hour:02d}:00  {'#' * max(1, round(n / peak * 30)):<30} {n}")

    lines += ["", "4. Input types"]
    for kind, n in summary["input_types"].most_common():
        lines.append(f"   {kind:<10}{n:>6}  {_pct(n, total)}")

    verdicts = summary["verdicts"]
    lines += ["", "5. Risk levels (low 0-30, medium 31-69, high 70-100)"]
    for v in _ordered_verdicts(verdicts):
        lines.append(f"   {_verdict_name(v):<22}{verdicts[v]:>6}  {_pct(verdicts[v], total)}")
    if summary["scored_checks"]:
        lines.append(
            f"   Risk score (0-100), {summary['scored_checks']} scored checks: "
            f"mean {summary['score_mean']:.1f}, median {summary['score_median']:g}, "
            f"range {summary['score_min']}-{summary['score_max']}"
        )
    lines.append("   Confidence: " + ", ".join(
        f"{k} {n}" for k, n in sorted(summary["confidence"].items())))
    lines.append(
        f"   Checks that cited at least one source: {summary['checks_with_sources']} "
        f"({_pct(summary['checks_with_sources'], total).strip()})"
    )
    lines.append(
        f"   Fallback results (system could not complete a full check): "
        f"{summary['fallback_checks']} ({_pct(summary['fallback_checks'], total).strip()})"
    )
    lines.append("   Verdict by input type:")
    for kind in sorted(summary["verdict_by_input"]):
        row = summary["verdict_by_input"][kind]
        parts = ", ".join(f"{_verdict_name(v)} {row[v]}" for v in _ordered_verdicts(row))
        lines.append(f"     {kind:<10}{sum(row.values()):>5}  {parts}")

    lines += _render_source_and_timing(summary, total)
    lines += [
        "",
        "Not recorded, so not reported: failed or rejected requests, topic of the claim, and users",
        "who never completed a check. Source and timing are recorded only for checks made since",
        "2026-10-06; earlier checks show as 'not recorded'.",
    ]
    return "\n".join(lines)


def render_per_user(summary: dict) -> str:
    lines = ["", "Per-user detail (anonymized IDs; pass to --exclude to drop an account)",
             f"   {'id':<10}{'checks':>7}{'days':>6}  {'first':<12}{'last':<12}"]
    for u in summary.get("per_user", []):
        lines.append(f"   {u['user']:<10}{u['checks']:>7}{u['active_days']:>6}  "
                     f"{u['first']!s:<12}{u['last']!s:<12}")
    return "\n".join(lines)


def make_run_dir(base: str, now: datetime, since: date | None = None, until: date | None = None) -> str:
    """Create and return a fresh folder for one analysis run; never reuses an existing one."""
    name = f"usage_{now:%Y%m%d_%H%M}"
    if since:
        name += f"_from-{since:%Y%m%d}"
    if until:
        name += f"_to-{until:%Y%m%d}"
    path, n = os.path.join(base, name), 1
    while os.path.exists(path):  # two runs in the same minute
        n += 1
        path = os.path.join(base, f"{name}_{n}")
    os.makedirs(path)
    return path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def fetch_rows():
    # Imported here, not at module level: models.database builds a Cloud SQL connector on
    # import, which the offline tests (and a machine without credentials) cannot do.
    import models.database as database

    try:
        async with database.async_session() as session:
            # Must be the first statement of the transaction; makes any write attempt fail.
            await session.execute(text("SET TRANSACTION READ ONLY"))
            return (await session.execute(_QUERY)).fetchall()
    finally:
        # Close the pool and the connector's HTTP sessions, or the report is followed by
        # "Unclosed client session" warnings that look like a failure.
        await database.async_engine.dispose()
        await database._connector.close_async()


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Usage statistics from Chat_Logs / Risk_Assessments.")
    parser.add_argument("--since", type=date.fromisoformat, help="first day, YYYY-MM-DD (inclusive)")
    parser.add_argument("--until", type=date.fromisoformat, help="last day, YYYY-MM-DD (inclusive)")
    parser.add_argument("--exclude", default="", help="comma-separated anonymized or raw user IDs to drop")
    parser.add_argument("--tz", default=REPORT_TZ, help=f"report timezone (default {REPORT_TZ})")
    parser.add_argument("--salt", default=DEFAULT_SALT, help="salt for the anonymized user IDs")
    parser.add_argument("--per-user", action="store_true", help="also list every anonymized user")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                        help="folder that receives one subfolder per run (default: out/ in the project)")
    parser.add_argument("--no-files", action="store_true", help="print the report only; write no folder")
    parser.add_argument("--open", action="store_true", help="open report.html in the browser when done")
    return parser.parse_args(argv)


async def main(argv=None) -> None:
    args = _parse_args(argv)
    tz = ZoneInfo(args.tz)
    exclude = [x.strip() for x in args.exclude.split(",") if x.strip()]

    rows = await fetch_rows()
    checks = load_checks(rows, tz, salt=args.salt, exclude=exclude)
    summary = build_summary(checks, since=args.since, until=args.until)

    print(render_text(summary, args.tz))
    if args.per_user:
        print(render_per_user(summary))
    if not args.no_files:
        # Imported here: the terminal report needs neither the HTML nor the Excel writer.
        from usage_report_html import render_html
        try:
            from usage_report_xlsx import write_xlsx
        except ImportError:  # xlsxwriter is a dev dependency; the HTML report must not need it
            write_xlsx = None

        now = datetime.now(tz)
        stamp = f"{now:%Y-%m-%d %H:%M}"
        notes = [f"已依 --exclude 排除 {len(exclude)} 個指定帳號"] if exclude else []
        run_dir = make_run_dir(args.out_dir, now, args.since, args.until)
        html_path = os.path.join(run_dir, "report.html")
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(render_html(summary, args.tz, stamp, include_users=args.per_user, notes=notes))
        print(f"\nReport folder: {run_dir}")
        print("  report.html  charts; open in a browser, or print to PDF")
        if write_xlsx:
            write_xlsx(os.path.join(run_dir, "report.xlsx"), summary,
                       select_window(checks, args.since, args.until), args.tz, stamp, notes=notes)
            print("  report.xlsx  tables, charts and one row per check")
        else:
            print("  report.xlsx  skipped: needs xlsxwriter, run `pip install -r requirements-dev.txt`")
        if args.open:
            webbrowser.open(f"file://{html_path}")
    print(f"\n(generated {datetime.now(tz):%Y-%m-%d %H:%M} {args.tz}; "
          f"{len(rows)} rows read, {len(rows) - len(checks)} excluded)")


if __name__ == "__main__":
    asyncio.run(main())
