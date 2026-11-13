"""Measure what the RAG fix actually changed, using real production traffic.

Replays the messages stored in Chat_Logs through the repaired retrieval path and compares
the result against what was recorded for that message at the time. The headline number is
how many verifications previously answered with zero sources -- a pure LLM guess dressed
up as a fact check -- and now have citable evidence from the local knowledge base.

Read-only: it queries fact_checks and Chat_Logs and writes nothing.

Usage:
    python3 scripts/rag_regression_report.py [--limit N]
"""

import argparse
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import text

from app.services.rag_service import search_similar_claims
from models.database import async_session


def _recorded_source_count(raw) -> int:
    if not raw:
        return 0
    urls = raw if isinstance(raw, list) else json.loads(raw)
    return len(urls)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=40)
    args = parser.parse_args()

    async with async_session() as session:
        corpus = (await session.execute(text(
            "SELECT count(embedding_v2) done, count(*) total FROM fact_checks"
        ))).fetchone()
        print(f"corpus: {corpus.done:,}/{corpus.total:,} rows carry embedding_v2")
        print()

        rows = (await session.execute(text("""
            SELECT c.log_id, c.content, r.rag_source_urls, r.confidence, r.verdict_label
            FROM "Chat_Logs" c JOIN "Risk_Assessments" r ON r.log_id = c.log_id
            WHERE c.content IS NOT NULL AND length(c.content) > 15
            ORDER BY c.timestamp DESC LIMIT :n
        """), {"n": args.limit})).fetchall()

    was_empty = 0
    recovered = 0
    total_hits = 0

    print(f"{'log_id':<8}{'before':<9}{'after':<8}{'top_sim':<9}message")
    print("-" * 86)

    for row in rows:
        before = _recorded_source_count(row.rag_source_urls)
        hits = await search_similar_claims(row.content)
        top = max((h["similarity"] for h in hits), default=0.0)
        total_hits += len(hits)

        if before == 0:
            was_empty += 1
            if hits:
                recovered += 1

        marker = " <-- recovered" if before == 0 and hits else ""
        snippet = row.content.replace("\n", " ")[:38]
        print(f"{row.log_id:<8}{before:<9}{len(hits):<8}{top:<9.3f}{snippet}{marker}")

    print()
    print(f"messages replayed              : {len(rows)}")
    print(f"had zero sources before        : {was_empty}")
    print(f"of those, now have local RAG   : {recovered}")
    if was_empty:
        print(f"recovery rate                  : {recovered / was_empty:.0%}")
    print(f"total local RAG hits           : {total_hits}")


if __name__ == "__main__":
    asyncio.run(main())
