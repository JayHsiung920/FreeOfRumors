"""Backfill fact_checks.embedding_v2 with text-embedding-004 vectors.

The existing fact_checks.embedding column was written by a different embedding model than
the one rag_service queries with, so every one of the 43,336 rows is unreachable: a query
vector's best match across the whole corpus scores ~0.1 cosine, and a row's own text does
not even retrieve itself. See app/services/embedding_service.py for the full history.

This script writes to a NEW column (embedding_v2) and never touches the old one, so the
migration is reversible at every point and the running bot is unaffected -- local RAG
returns nothing today and keeps returning nothing until the query side is switched over.

Usage:
    python3 scripts/reembed_fact_checks.py --ensure-column
    python3 scripts/reembed_fact_checks.py --pilot        # ~500 rows, topic-seeded
    python3 scripts/reembed_fact_checks.py                # full backfill, resumable
    python3 scripts/reembed_fact_checks.py --validate     # self-retrieval acceptance test
    python3 scripts/reembed_fact_checks.py --index        # build the HNSW index when done
    python3 scripts/reembed_fact_checks.py --reset        # discard embedding_v2, e.g. on a
                                                          # model change

Resumable: only rows with embedding_v2 IS NULL are processed, so an interrupted run is
resumed simply by running it again.
"""

import argparse
import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.services.embedding_service import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    MAX_BATCH,
    embed_documents,
    embed_query,
    health_check,
)
from models.database import async_engine, async_session

# Rows are read in chunks this size, then embedded in MAX_BATCH sub-batches.
_CHUNK = 100

# Topics proven to exist in the corpus but which the live Cofacts API fails to retrieve.
# Seeding the pilot with these makes the acceptance test meaningful rather than decorative.
_PILOT_TOPICS = [
    ("微波爐", "致癌"),
    ("疫苗", "不孕"),
    ("過動", "色素"),
    ("黃麴", "蒜"),
    ("草莓", "蜂農"),
    ("麩質", "過敏"),
]

# User-style queries matching _PILOT_TOPICS, used by --validate.
_PILOT_QUERIES = [
    "微波爐加熱食物會產生致癌物質，長期吃會得癌症",
    "打新冠疫苗會導致不孕，年輕人千萬不要打",
    "食用人工色素、防腐劑（苯甲酸鈉）是導致過動症（ADHD）的主因",
    "如何檢驗你家的油沒含黃麴毒素? 炒菜時放一顆剝皮的蒜頭，蒜子變紅色就是含有黃麴黴素",
]


# A backfill runs for over an hour, long enough that a dropped Cloud SQL connection is
# expected rather than exceptional -- one killed the first full run at 7,400 rows. Progress
# is already durable (embedding_v2 IS NULL drives the resume), so retrying the statement is
# enough; nothing needs to be replayed.
_DB_RETRYABLE = (SQLAlchemyError, OSError, ConnectionError)
_DB_ATTEMPTS = 5


async def _db_retry(operation, what: str):
    for attempt in range(_DB_ATTEMPTS):
        try:
            return await operation()
        except _DB_RETRYABLE as e:
            if attempt == _DB_ATTEMPTS - 1:
                raise
            delay = 2 ** attempt
            print(f"[DB] {type(e).__name__} during {what}, retrying in {delay}s")
            await asyncio.sleep(delay)


async def ensure_column() -> None:
    async with async_session() as session:
        async with session.begin():
            await session.execute(text(
                f"ALTER TABLE fact_checks "
                f"ADD COLUMN IF NOT EXISTS embedding_v2 vector({EMBEDDING_DIM})"
            ))
    print(f"[SCHEMA] fact_checks.embedding_v2 vector({EMBEDDING_DIM}) ready "
          f"(old 'embedding' column left untouched)")


async def build_index() -> None:
    """Create the HNSW index on embedding_v2.

    Without it every fact-check does a sequential scan over the whole corpus (measured at
    0.66-2.0s on 43,336 rows). Built CONCURRENTLY so the table stays readable, which means
    it cannot run inside a transaction -- hence the AUTOCOMMIT connection.

    vector_cosine_ops matches the <=> operator rag_service queries with. An index built for
    a different operator class is simply ignored, silently costing a full scan.
    """
    async with async_engine.connect() as conn:
        conn = await conn.execution_options(isolation_level="AUTOCOMMIT")
        # HNSW builds are memory hungry; the default maintenance_work_mem would spill.
        await conn.execute(text("SET maintenance_work_mem = '1GB'"))
        print("[INDEX] building HNSW index (this takes a few minutes)...")
        started = time.monotonic()
        await conn.execute(text(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_fact_checks_embedding_v2_hnsw "
            "ON fact_checks USING hnsw (embedding_v2 vector_cosine_ops)"
        ))
        print(f"[INDEX] done in {(time.monotonic() - started) / 60:.1f} min")

    async with async_session() as session:
        rows = (await session.execute(text(
            "SELECT indexname FROM pg_indexes WHERE tablename = 'fact_checks'"
        ))).fetchall()
        print("[INDEX] indexes now on fact_checks:", [r.indexname for r in rows])


async def _seed_pilot_ids(session, per_topic: int = 30) -> list[int]:
    """Pick topic-relevant rows first so --validate can test real retrieval."""
    ids: list[int] = []
    for a, b in _PILOT_TOPICS:
        rows = (await session.execute(text(
            "SELECT id FROM fact_checks "
            "WHERE embedding_v2 IS NULL AND rag_text LIKE :a AND rag_text LIKE :b "
            "LIMIT :n"
        ), {"a": f"%{a}%", "b": f"%{b}%", "n": per_topic})).fetchall()
        ids.extend(r.id for r in rows)
    return ids


async def reset_column() -> None:
    """Discard every embedding_v2 value, e.g. after a model change.

    Only ever touches embedding_v2 -- the original embedding column stays untouched so the
    migration remains reversible.
    """
    async with async_session() as session:
        async with session.begin():
            result = await session.execute(text(
                "UPDATE fact_checks SET embedding_v2 = NULL WHERE embedding_v2 IS NOT NULL"
            ))
    print(f"[RESET] cleared {result.rowcount:,} embedding_v2 values "
          f"(old 'embedding' column untouched)")


async def backfill(limit: int | None, pilot: bool) -> None:
    started = time.monotonic()
    done = 0
    failed = 0

    # Never write a bulk backfill without proving the model still embeds.
    await health_check()

    async with async_session() as session:
        remaining = (await session.execute(text(
            "SELECT count(*) c FROM fact_checks WHERE embedding_v2 IS NULL"
        ))).fetchone().c
        print(f"[START] model={EMBEDDING_MODEL} rows_pending={remaining:,} "
              f"target={'pilot' if pilot else (limit or 'all')}")

        pilot_ids: list[int] = []
        if pilot:
            pilot_ids = await _seed_pilot_ids(session)
            print(f"[PILOT] seeded {len(pilot_ids)} topic-relevant rows "
                  f"across {len(_PILOT_TOPICS)} topics")

    budget = limit if limit is not None else (500 if pilot else None)

    while budget is None or done < budget:
        take = _CHUNK if budget is None else min(_CHUNK, budget - done)

        if pilot_ids:
            batch_ids = pilot_ids[:take]
            pilot_ids = pilot_ids[take:]
            query = text("SELECT id, rag_text FROM fact_checks "
                         "WHERE id = ANY(:ids) AND embedding_v2 IS NULL")
            query_params: dict = {"ids": batch_ids}
        else:
            query = text("SELECT id, rag_text FROM fact_checks "
                         "WHERE embedding_v2 IS NULL AND rag_text IS NOT NULL "
                         "ORDER BY id LIMIT :n")
            query_params = {"n": take}

        async def _fetch():
            async with async_session() as session:
                return (await session.execute(query, query_params)).fetchall()

        rows = await _db_retry(_fetch, "select")

        if not rows:
            break

        try:
            vectors = await embed_documents([r.rag_text for r in rows])
        except Exception as e:
            # A whole chunk failing after 6 backed-off attempts means something structural
            # (quota raised to a hard ceiling, auth, model name). Stop rather than spin.
            print(f"[ABORT] embedding failed after retries: {type(e).__name__}: {e}")
            failed += len(rows)
            break

        params = [
            {"id": r.id, "v": str(v)}
            for r, v in zip(rows, vectors)
            if len(v) == EMBEDDING_DIM
        ]
        if len(params) != len(rows):
            print(f"[WARN] {len(rows) - len(params)} vectors had unexpected dimensions, skipped")

        async def _write():
            async with async_session() as session:
                async with session.begin():
                    await session.execute(text(
                        "UPDATE fact_checks SET embedding_v2 = CAST(:v AS vector) "
                        "WHERE id = :id"
                    ), params)

        await _db_retry(_write, "update")

        done += len(rows)
        rate = done / max(time.monotonic() - started, 0.001)
        eta = (remaining - done) / rate if rate > 0 else 0
        print(f"[PROGRESS] {done:,} embedded  ({rate:.1f} rows/s, "
              f"eta_full_corpus={eta / 60:.0f} min)")

    elapsed = time.monotonic() - started
    print(f"[DONE] embedded={done:,} failed={failed} elapsed={elapsed / 60:.1f} min")


async def validate(sample: int = 20) -> None:
    """Acceptance test: a row's own text, embedded as a query, must retrieve that row.

    Document and query vectors use different task types by design, so self-similarity is
    NOT expected to be ~1.0 -- the criterion that matters is rank 1.
    """
    async with async_session() as session:
        pool = (await session.execute(text(
            "SELECT count(*) c FROM fact_checks WHERE embedding_v2 IS NOT NULL"
        ))).fetchone().c
        print(f"[VALIDATE] searchable corpus: {pool:,} rows with embedding_v2")
        if pool == 0:
            print("[VALIDATE] nothing to validate yet")
            return

        rows = (await session.execute(text(
            "SELECT id, rag_text FROM fact_checks "
            "WHERE embedding_v2 IS NOT NULL AND length(rag_text) BETWEEN 40 AND 1500 "
            "ORDER BY random() LIMIT :n"
        ), {"n": sample})).fetchall()

        print()
        print("--- self-retrieval (does a row retrieve itself?) ---")
        rank1 = 0
        sims: list[float] = []
        for r in rows:
            qv = await embed_query(r.rag_text)
            hits = (await session.execute(text(
                "SELECT id, 1 - (embedding_v2 <=> CAST(:v AS vector)) AS sim "
                "FROM fact_checks WHERE embedding_v2 IS NOT NULL "
                "ORDER BY embedding_v2 <=> CAST(:v AS vector) LIMIT 1"
            ), {"v": str(qv)})).fetchall()
            top = hits[0]
            ok = top.id == r.id
            rank1 += ok
            sims.append(top.sim)
            print(f"  id={r.id:<7} {'HIT ' if ok else 'MISS'} top_id={top.id:<7} sim={top.sim:+.3f}")

        print()
        print(f"self-retrieval rank-1: {rank1}/{len(rows)}")
        if sims:
            print(f"similarity range: {min(sims):+.3f} .. {max(sims):+.3f}")

        print()
        print("--- topical retrieval (real user-style queries) ---")
        for q in _PILOT_QUERIES:
            qv = await embed_query(q)
            hits = (await session.execute(text(
                "SELECT rag_text, verdict, 1 - (embedding_v2 <=> CAST(:v AS vector)) AS sim "
                "FROM fact_checks WHERE embedding_v2 IS NOT NULL "
                "ORDER BY embedding_v2 <=> CAST(:v AS vector) LIMIT 3"
            ), {"v": str(qv)})).fetchall()
            print(f"  query: {q[:38]}...")
            for h in hits:
                snippet = h.rag_text.replace("\n", " ")[:52]
                print(f"     sim={h.sim:+.3f} [{h.verdict}] {snippet}")


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ensure-column", action="store_true", help="create embedding_v2 and exit")
    p.add_argument("--reset", action="store_true", help="clear all embedding_v2 values first")
    p.add_argument("--pilot", action="store_true", help="embed ~500 topic-seeded rows")
    p.add_argument("--limit", type=int, help="embed at most N rows")
    p.add_argument("--validate", action="store_true", help="run the acceptance test and exit")
    p.add_argument("--index", action="store_true", help="build the HNSW index and exit")
    args = p.parse_args()

    await ensure_column()
    if args.ensure_column:
        return
    if args.reset:
        await reset_column()
    if args.index:
        await build_index()
        return
    if args.validate:
        await validate()
        return
    await backfill(limit=args.limit, pilot=args.pilot)


if __name__ == "__main__":
    asyncio.run(main())
