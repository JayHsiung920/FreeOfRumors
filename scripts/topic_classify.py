"""Topic classification for the public beta: what kinds of rumors do people bring to the bot?

Labels every completed check (Chat_Logs joined to Risk_Assessments) with one topic from a fixed
draft taxonomy (health, food safety, scams, politics, ...), then answers two questions:

  1. Which topics do users ask about, and how does the risk mix / "no cited source" rate differ
     by topic?
  2. Does the knowledge base cover those topics? A random sample of fact_checks (the Cofacts
     corpus behind the RAG search) is labeled with the same classifier, so the two
     distributions can be compared side by side. A topic users ask about far more often than the
     corpus covers it is where new sources (for example Ministry of Health and Welfare
     announcements) would help most.

Offline and read-only: nothing here touches the deployed service. The database queries run in a
READ ONLY transaction. Message text IS sent to Vertex AI (Gemini) for labeling, the same
service the bot already uses, but it is never written to any output: the CSV files hold log IDs,
dates, topics and verdict fields only, no user IDs and no text. A check whose text is unusable
(a media file that produced no transcript) is labeled from its AI summary instead.

The taxonomy is a draft (TOPICS below). Change it and re-run: labels are cheap to regenerate and
nothing is stored in the database.

Usage:
    python3 scripts/topic_classify.py                          # all checks + 1000 corpus rows
    python3 scripts/topic_classify.py --since 2026-10-10       # only checks from the beta onward
    python3 scripts/topic_classify.py --corpus-sample 3000     # larger corpus sample
    python3 scripts/topic_classify.py --corpus-sample 0        # checks only, skip the corpus
    python3 scripts/topic_classify.py --no-files               # terminal only, write nothing

Each run writes a folder under out/ (git-ignored) with checks_topics.csv, corpus_topics.csv and
report.txt. Run it from the project's .venv with the same .env and Google credentials as the
other scripts (see scripts/usage_stats.py for the Apple Silicon `greenlet` note).

Read the checks side with --since set to the day the public beta opened, and treat small counts
as anecdotes: with a few dozen checks a topic's percentage moves by several points per message.
"""

import argparse
import asyncio
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import text

from app.core.config import GEMINI_MODEL

REPORT_TZ = "Asia/Taipei"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "out")  # git-ignored
MODEL_NAME = GEMINI_MODEL

# Draft taxonomy: (key, label, what belongs in it). One label per message: the dominant harm.
# The descriptions are the classifier's whole definition, so edit them here when a category
# turns out too broad or too narrow.
TOPICS = (
    ("health", "健康醫療", "疾病、疫情、疫苗、藥品、醫療行為、養生偏方、保健食品療效"),
    ("food", "食品安全", "食物能不能吃、添加物、食材搭配禁忌、農產品與加工食品的安全傳言"),
    ("scam", "詐騙與資安", "投資詐騙、假冒客服或公家機關、釣魚連結、盜刷、個資外洩、可疑簡訊與來電"),
    ("politics", "政治選舉", "政黨、政治人物、選舉、政策爭議、兩岸與國際政治軍事"),
    ("disaster", "災害與公共安全", "地震、颱風、淹水、停電停水、火災、交通事故、治安事件、危險物品"),
    ("finance", "財經金融", "投資理財、股匯市、銀行、稅務、保險、物價、退休金"),
    ("life", "生活資訊", "交通與生活法規、福利補助、民俗節慶、天氣與居家常識、寵物、消費優惠"),
    ("tech", "科技與網路", "AI、手機與電腦、社群平台功能、App、網路流傳的技術傳說"),
    ("society", "社會事件與名人", "社會案件、名人與演藝新聞、校園與職場事件、非政治的國際新聞"),
    ("other", "其他", "以上皆不適用，或內容太短、太模糊而看不出主題"),
)
TOPIC_KEYS = tuple(key for key, _, _ in TOPICS)
TOPIC_LABELS = {key: label for key, label, _ in TOPICS}
UNCLASSIFIED = "unclassified"  # the model call failed or skipped this item; counted separately

BATCH_SIZE = 20          # messages per model call
MAX_WORKERS = 2          # concurrent model calls; more trips the Vertex 429 quota
CHECK_TEXT_CHARS = 500   # clip per message; topic is obvious from the first few sentences
CORPUS_TEXT_CHARS = 400
MAX_ATTEMPTS = 6
BACKOFF_SECONDS = 3      # doubles after each failed attempt: 3, 6, 12, 24, 48

_INSTRUCTION = """\
你是台灣謠言與不實訊息的主題分類員。下面有多則訊息，每則以 [編號] 開頭。請為每一則挑出「最主要的一個」主題。

主題清單（key：說明）：
{topics}

判斷規則：
- 只選一個。若同時符合多類，選該訊息最主要的危害面向。
- 訊息本身是在騙錢或騙個資（假冒客服、釣魚連結、投資群組），選 scam，即使它講的是投資或健康。
- 疫情、疫苗、藥品屬 health；食物能不能吃、食材禁忌屬 food，不要混用。
- 看不出主題、內容太短或與上述皆無關，選 other。
- 不要判斷訊息的真假，只分類主題。

嚴格只輸出 JSON 陣列，每則一個物件：{{"id": <編號>, "topic": "<key>"}}，編號要與輸入一致。"""

_RESPONSE_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "topic": {"type": "string", "enum": list(TOPIC_KEYS)},
        },
        "required": ["id", "topic"],
    },
}


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def _clip(value: str | None, limit: int) -> str:
    """Collapse whitespace and cut to `limit` characters; empty input stays empty."""
    return " ".join((value or "").split())[:limit]


def build_prompt(texts: list[str]) -> str:
    """One batch prompt; items are numbered 0..n-1 so the reply can be matched by position."""
    topics = "\n".join(f"- {key}（{label}）：{desc}" for key, label, desc in TOPICS)
    body = "\n".join(f"[{i}] {t}" for i, t in enumerate(texts))
    return f"{_INSTRUCTION.format(topics=topics)}\n\n訊息：\n{body}"


def parse_response(raw: str, count: int) -> dict[int, str]:
    """Map item number to topic key. Raises ValueError when the reply is not usable at all.

    Unknown topics and out-of-range or duplicate numbers are dropped rather than trusted, so a
    half-broken reply leaves holes for the caller to retry instead of mislabeling items.
    """
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("expected a JSON array")
    labels: dict[int, str] = {}
    for entry in data:
        if not isinstance(entry, dict):
            continue
        i, topic = entry.get("id"), entry.get("topic")
        if isinstance(i, int) and 0 <= i < count and topic in TOPIC_KEYS and i not in labels:
            labels[i] = topic
    return labels


def _call_model_factory():
    """Return call(prompt) -> str backed by Vertex AI. Imported lazily: the offline tests and
    a machine without credentials never reach google-genai."""
    from google import genai
    from google.genai import types

    from app.core.config import GCP_PROJECT_ID, GEMINI_LOCATION

    client = genai.Client(vertexai=True, project=GCP_PROJECT_ID or None, location=GEMINI_LOCATION)
    config = types.GenerateContentConfig(
        temperature=0,
        response_mime_type="application/json",
        response_schema=_RESPONSE_SCHEMA,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    def call(prompt: str) -> str:
        return client.models.generate_content(model=MODEL_NAME, contents=prompt, config=config).text

    return call


def classify_batch(texts: list[str], call, sleep=time.sleep) -> list[str]:
    """Label one batch. Retries with backoff; items still missing afterwards get UNCLASSIFIED."""
    labels: dict[int, str] = {}
    for attempt in range(MAX_ATTEMPTS):
        try:
            labels.update(parse_response(call(build_prompt(texts)), len(texts)))
        except Exception as exc:  # network, quota, or malformed JSON: all worth another try
            print(f"  batch attempt {attempt + 1}/{MAX_ATTEMPTS} failed: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
        if len(labels) == len(texts):
            break
        if attempt < MAX_ATTEMPTS - 1:
            sleep(BACKOFF_SECONDS * 2 ** attempt)
    return [labels.get(i, UNCLASSIFIED) for i in range(len(texts))]


def classify_all(texts: list[str], call, batch_size: int = BATCH_SIZE, workers: int = MAX_WORKERS,
                 label: str = "items") -> list[str]:
    """Label every text, preserving order. Empty texts are not sent and come back as 'other'."""
    out = ["other"] * len(texts)
    todo = [i for i, t in enumerate(texts) if t]
    batches = [todo[s:s + batch_size] for s in range(0, len(todo), batch_size)]
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [(idx, pool.submit(classify_batch, [texts[i] for i in idx], call)) for idx in batches]
        for idx, future in futures:
            for i, topic in zip(idx, future.result()):
                out[i] = topic
            done += len(idx)
            print(f"  {label}: {done}/{len(todo)} labeled", file=sys.stderr)
    return out


# ---------------------------------------------------------------------------
# Reading the database (read-only)
# ---------------------------------------------------------------------------

# Selects message text on purpose (it is what gets classified) but nothing that identifies a
# person: no line_user_id, no chat_id. The text goes to Vertex AI only, never to a file.
_CHECKS_QUERY = text("""
    SELECT c.log_id, c.timestamp, c.input_type, c.content, c.ocr_asr_text,
           r.ai_summary, r.extracted_keywords, r.verdict_label, r.confidence,
           r.fallback_used, r.rag_source_urls
    FROM "Chat_Logs" c
    LEFT JOIN "Risk_Assessments" r ON r.log_id = c.log_id
    ORDER BY c.timestamp
""")

# Deterministic sample (md5 of id plus seed) so a re-run labels the same rows.
_CORPUS_QUERY = text("""
    SELECT id, rag_text FROM fact_checks
    WHERE rag_text IS NOT NULL
    ORDER BY md5(id::text || :seed)
    LIMIT :n
""")


async def _read_only(statements):
    """Run (query, params) pairs in one READ ONLY transaction and return their rows."""
    # Imported here, not at module level: models.database builds a Cloud SQL connector on
    # import, which the offline tests (and a machine without credentials) cannot do.
    import models.database as database

    try:
        async with database.async_session() as session:
            await session.execute(text("SET TRANSACTION READ ONLY"))
            return [(await session.execute(q, params)).fetchall() for q, params in statements]
    finally:
        await database.async_engine.dispose()
        await database._connector.close_async()


def _count_sources(raw) -> int:
    if isinstance(raw, (str, bytes)):
        try:
            raw = json.loads(raw)
        except ValueError:
            return 0
    return len(raw) if isinstance(raw, list) else 0


def _keywords(raw) -> str:
    if isinstance(raw, (str, bytes)):
        try:
            raw = json.loads(raw)
        except ValueError:
            return ""
    return "、".join(str(k) for k in raw) if isinstance(raw, list) else ""


def classification_text(row) -> str:
    """What the classifier reads for one check.

    The user's own words come first (typed text, or the transcript the worker extracted from an
    image / voice / video). Without them the AI summary stands in, which already states what
    the message claimed. Keywords are appended as a cheap disambiguator.
    """
    own = row.content if row.input_type == "text" else row.ocr_asr_text
    base = _clip(own, CHECK_TEXT_CHARS) or _clip(row.ai_summary, CHECK_TEXT_CHARS)
    if not base:
        return ""
    keywords = _keywords(row.extracted_keywords)
    return f"{base}（關鍵詞：{keywords}）" if keywords else base


def check_record(row, topic: str, tz: ZoneInfo) -> dict:
    """Content-free record of one labeled check: safe to write to disk and share."""
    return {
        "log_id": row.log_id,
        "date": row.timestamp.astimezone(tz).date().isoformat(),
        "input_type": "voice" if row.input_type == "audio" else row.input_type,
        "topic": topic,
        "verdict": row.verdict_label or "",
        "confidence": row.confidence or "",
        "fallback_used": bool(row.fallback_used),
        "has_sources": _count_sources(row.rag_source_urls) > 0,
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _pct(n: int, total: int) -> str:
    return f"{n / total:.0%}" if total else "-"


def _topic_order(counter) -> list[str]:
    """Taxonomy order, then 'unclassified' last; topics with no rows are skipped."""
    return [k for k in (*TOPIC_KEYS, UNCLASSIFIED) if counter.get(k)]


def _topic_name(key: str) -> str:
    return "未分類" if key == UNCLASSIFIED else TOPIC_LABELS[key]


def summarize_checks(records: list[dict]) -> dict:
    """Per-topic counts plus the quality signals that show where the bot struggles."""
    by_topic: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_topic[r["topic"]].append(r)
    rows = []
    for key in _topic_order(Counter({k: len(v) for k, v in by_topic.items()})):
        group = by_topic[key]
        verdicts = Counter(r["verdict"] for r in group)
        rows.append({
            "topic": key,
            "count": len(group),
            "high": verdicts["高風險"],
            "medium": verdicts["中風險"],
            "low": verdicts["低風險"],
            "undetermined": verdicts["無法判斷"] + verdicts[""],
            "no_source": sum(1 for r in group if not r["has_sources"]),
            "low_confidence": sum(1 for r in group if r["confidence"] == "low"),
        })
    return {"total": len(records), "topics": rows}


def render_checks(summary: dict) -> str:
    total = summary["total"]
    lines = [f"使用者查證的主題分布（共 {total} 筆）", ""]
    if not total:
        return "\n".join(lines + ["沒有資料。"])
    lines.append(f"{_pad('主題', 16)}{'筆數':>5}{'占比':>6}  {'高':>4}{'中':>4}{'低':>4}{'無法判斷':>6}"
                 f"  {'查無來源':>8}{'低可信度':>8}")
    for t in summary["topics"]:
        n = t["count"]
        lines.append(
            f"{_pad(_topic_name(t['topic']), 16)}{n:>5}{_pct(n, total):>6}  "
            f"{t['high']:>4}{t['medium']:>4}{t['low']:>4}{t['undetermined']:>6}"
            f"  {_pct(t['no_source'], n):>8}{_pct(t['low_confidence'], n):>8}"
        )
    lines += ["", "「查無來源」= 該次查證沒有引用任何來源網址；「低可信度」= 模型自評 confidence 為 low。",
              "兩欄越高，代表知識庫在該主題越弱。"]
    return "\n".join(lines)


def _pad(s: str, width: int) -> str:
    """Left-align `s` in `width` terminal columns; CJK glyphs are two columns wide."""
    return s + " " * max(0, width - len(s) - sum(1 for ch in s if ord(ch) > 0x2E80))


def compare_distributions(check_counts: Counter, corpus_counts: Counter) -> list[dict]:
    """Per-topic share of user questions vs share of the corpus. gap > 0 means users ask about
    the topic more than the knowledge base covers it."""
    check_total, corpus_total = sum(check_counts.values()), sum(corpus_counts.values())
    rows = []
    for key in (*TOPIC_KEYS, UNCLASSIFIED):
        c, k = check_counts.get(key, 0), corpus_counts.get(key, 0)
        if not c and not k:
            continue
        check_share = c / check_total if check_total else 0.0
        corpus_share = k / corpus_total if corpus_total else 0.0
        rows.append({"topic": key, "checks": c, "corpus": k, "check_share": check_share,
                     "corpus_share": corpus_share, "gap": check_share - corpus_share})
    return rows


def render_comparison(rows: list[dict], check_total: int, corpus_total: int) -> str:
    lines = [f"使用者提問 vs 知識庫涵蓋（提問 {check_total} 筆、知識庫抽樣 {corpus_total} 筆）", "",
             f"{_pad('主題', 16)}{'提問占比':>9}{'知識庫占比':>11}{'落差':>8}"]
    for r in rows:
        name = _topic_name(r["topic"])
        lines.append(f"{_pad(name, 16)}{r['check_share']:>9.0%}{r['corpus_share']:>11.0%}"
                     f"{r['gap'] * 100:>+7.0f}%")
    lines += ["", "落差為正 = 使用者問得比知識庫收得多，是補資料來源的優先候選；為負 = 知識庫相對充裕。",
              "知識庫為 Cofacts 協作查核語料，反映的是「網友通報什麼」，不等於「使用者會問什麼」。"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def make_run_dir(base: str, now: datetime) -> str:
    name = f"topics_{now:%Y%m%d_%H%M}"
    path, n = os.path.join(base, name), 1
    while os.path.exists(path):  # two runs in the same minute
        n += 1
        path = os.path.join(base, f"{name}_{n}")
    os.makedirs(path)
    return path


def _write_csv(path: str, records: list[dict]) -> None:
    if not records:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # BOM so Excel reads UTF-8
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Topic classification of checks and the knowledge base.")
    parser.add_argument("--since", type=date.fromisoformat, help="first day, YYYY-MM-DD (inclusive)")
    parser.add_argument("--until", type=date.fromisoformat, help="last day, YYYY-MM-DD (inclusive)")
    parser.add_argument("--corpus-sample", type=int, default=1000,
                        help="fact_checks rows to label for the coverage comparison; 0 skips (default 1000)")
    parser.add_argument("--seed", default="topics-v1", help="seed of the deterministic corpus sample")
    parser.add_argument("--tz", default=REPORT_TZ, help=f"report timezone (default {REPORT_TZ})")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                        help="folder that receives one subfolder per run (default: out/ in the project)")
    parser.add_argument("--no-files", action="store_true", help="print the report only; write no folder")
    return parser.parse_args(argv)


async def main(argv=None) -> None:
    args = _parse_args(argv)
    tz = ZoneInfo(args.tz)

    statements = [(_CHECKS_QUERY, {})]
    if args.corpus_sample > 0:
        statements.append((_CORPUS_QUERY, {"seed": args.seed, "n": args.corpus_sample}))
    results = await _read_only(statements)

    rows = [r for r in results[0]
            if (args.since is None or r.timestamp.astimezone(tz).date() >= args.since)
            and (args.until is None or r.timestamp.astimezone(tz).date() <= args.until)]
    corpus_rows = results[1] if args.corpus_sample > 0 else []
    print(f"{len(rows)} checks and {len(corpus_rows)} corpus rows read; labeling with {MODEL_NAME}...",
          file=sys.stderr)

    call = _call_model_factory()
    topics = await asyncio.to_thread(classify_all, [classification_text(r) for r in rows], call,
                                     label="checks")
    records = [check_record(r, t, tz) for r, t in zip(rows, topics)]
    corpus_topics = []
    if corpus_rows:
        corpus_topics = await asyncio.to_thread(
            classify_all, [_clip(r.rag_text, CORPUS_TEXT_CHARS) for r in corpus_rows], call, label="corpus")

    sections = [render_checks(summarize_checks(records))]
    if corpus_topics:
        comparison = compare_distributions(Counter(r["topic"] for r in records), Counter(corpus_topics))
        sections.append(render_comparison(comparison, len(records), len(corpus_topics)))
    failed = sum(1 for t in [*(r["topic"] for r in records), *corpus_topics] if t == UNCLASSIFIED)
    if failed:
        sections.append(f"注意：{failed} 筆模型呼叫失敗而未分類，已列在「未分類」。重新執行即可補齊。")
    report = "\n\n".join(sections)
    print(report)

    if not args.no_files:
        run_dir = make_run_dir(args.out_dir, datetime.now(tz))
        _write_csv(os.path.join(run_dir, "checks_topics.csv"), records)
        _write_csv(os.path.join(run_dir, "corpus_topics.csv"),
                   [{"fact_check_id": r.id, "topic": t} for r, t in zip(corpus_rows, corpus_topics)])
        with open(os.path.join(run_dir, "report.txt"), "w", encoding="utf-8") as f:
            f.write(report + "\n")
        print(f"\nReport folder: {run_dir}")


if __name__ == "__main__":
    asyncio.run(main())
