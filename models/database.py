import os
from dotenv import load_dotenv

# database.py 在 main.py 最早被 import，此時 config.py 的 load_dotenv() 尚未執行，
# 必須在這裡自行呼叫，否則 INSTANCE_CONNECTION_NAME 等環境變數會讀到空字串。
load_dotenv()

from google.cloud.sql.connector import Connector
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker

from models.schemas import Base

# refresh_strategy="lazy" 表示首次實際查詢時才建立連線，
# 避免應用程式啟動時因 Cloud SQL 尚未就緒而失敗。
_connector = Connector(refresh_strategy="lazy")

_INSTANCE = os.getenv("INSTANCE_CONNECTION_NAME", "")  # 格式：PROJECT:REGION:INSTANCE
_DB_USER  = os.getenv("DB_USER", "")
_DB_PASS  = os.getenv("DB_PASS", "")
_DB_NAME  = os.getenv("DB_NAME", "")


async def _getconn():
    # 透過 Cloud SQL Connector 建立安全的 IAM 驗證連線，
    # 不需要對外開放 Cloud SQL 的 3306/5432 port，也不需要白名單 IP。
    # 使用 asyncpg driver 以符合整個專案的非同步架構。
    return await _connector.connect_async(
        _INSTANCE,
        "asyncpg",
        user=_DB_USER,
        password=_DB_PASS,
        db=_DB_NAME,
    )


# async_creator 參數接受一個非同步函式作為連線工廠，
# URL 填 "postgresql+asyncpg://" 只是告訴 SQLAlchemy 用哪個 dialect，
# 實際連線由 _getconn() 負責，不走一般的 URL 解析流程。
async_engine = create_async_engine(
    "postgresql+asyncpg://",
    async_creator=_getconn,
    # Cloud SQL drops idle connections, and a Cloud Run instance can sit idle between
    # fact-check requests for far longer than that. Without pre_ping the next request is
    # handed a dead connection from the pool and fails with ConnectionDoesNotExistError
    # mid-statement; pre_ping costs one cheap round trip and transparently replaces it.
    pool_pre_ping=True,
    # Retire connections well before the server would, so long-lived processes (such as
    # the fact_checks backfill) never inherit one the server has already given up on.
    pool_recycle=1800,
)

# expire_on_commit=False：commit 後物件屬性不會自動失效，
# 在 async 環境下避免 lazy load 觸發額外的 I/O。
async_session = async_sessionmaker(
    async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


# Columns added to tables that already exist in production. create_all only creates missing
# TABLES, never missing columns, so without this a new column on an old table silently never
# appears (the same gap that left fact_checks.embedding_v2 outside the code). Mirror
# models/schemas.py; every entry must be nullable so older rows and older revisions still work.
_CHAT_LOG_ADDED_COLUMNS = {
    "source_type": "VARCHAR(10)",
    "chat_id": "VARCHAR(64)",
    "message_at": "TIMESTAMPTZ",
    "total_ms": "INTEGER",
    "worker_ms": "INTEGER",
}


async def _ensure_columns(conn, table: str, columns: dict[str, str]) -> list[str]:
    """Add whichever of `columns` the table lacks; return the names added.

    Looks in information_schema first and only issues ALTER TABLE for what is missing, so a
    normal cold start touches no locks. Table, column and type names come from the constants
    above, never from user input.
    """
    rows = await conn.execute(
        text("SELECT column_name FROM information_schema.columns "
             "WHERE table_schema = current_schema() AND table_name = :t"),
        {"t": table},
    )
    existing = {row[0] for row in rows}
    missing = {name: ddl for name, ddl in columns.items() if name not in existing}
    if missing:
        # Fail fast rather than queue behind a long transaction and block every query after it.
        await conn.execute(text("SET LOCAL lock_timeout = '5s'"))
        for name, ddl in missing.items():
            await conn.execute(text(f'ALTER TABLE "{table}" ADD COLUMN IF NOT EXISTS "{name}" {ddl}'))
    return list(missing)


async def init_db():
    # 建立所有尚未存在的資料表（idempotent，重複執行無副作用）。
    # 在 FastAPI startup event 中呼叫，確保每次部署後 schema 自動對齊。
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    # Separate transaction, and never fatal: the bot answering matters more than a statistics
    # column. If this fails, saving a check fails too -- which the worker already tolerates
    # (results are still delivered) -- and the next instance start retries.
    try:
        async with async_engine.begin() as conn:
            added = await _ensure_columns(conn, "Chat_Logs", _CHAT_LOG_ADDED_COLUMNS)
        if added:
            print(f"[DB MIGRATION] Chat_Logs: added {', '.join(added)}")
    except Exception as e:
        print(f"[DB MIGRATION ERROR] {type(e).__name__}: {e}")
    print("✅ PostgreSQL tables ready")
