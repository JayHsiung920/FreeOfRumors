from sqlalchemy import Boolean, Column, Integer, String, Text, JSON, ForeignKey, TIMESTAMP
from sqlalchemy.orm import declarative_base
from datetime import datetime, timezone
from pgvector.sqlalchemy import Vector

Base = declarative_base()

def get_utc_now():
    return datetime.now(timezone.utc)

class FactCheck(Base):
    __tablename__ = "fact_checks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    source_name = Column(String(100), nullable=False)
    verdict = Column(String(50), nullable=True)
    source_url = Column(String(500), nullable=True)
    rag_text = Column(Text, nullable=False)
    embedding = Column(Vector(768), nullable=True)

class User(Base):
    __tablename__ = "Users"

    user_id = Column(Integer, primary_key=True, autoincrement=True)
    line_user_id = Column(String(50), unique=True, nullable=False)
    created_at = Column(TIMESTAMP(timezone=True), default=get_utc_now)

class ChatLog(Base):
    __tablename__ = "Chat_Logs"

    log_id = Column(Integer, primary_key=True, autoincrement=True)
    message_id = Column(String(100), unique=True, nullable=True)
    user_id = Column(Integer, ForeignKey("Users.user_id", ondelete="CASCADE"), nullable=False)
    input_type = Column(String(50), nullable=False)
    content = Column(Text, nullable=True)
    ocr_asr_text = Column(Text, nullable=True)
    timestamp = Column(TIMESTAMP(timezone=True), default=get_utc_now)

    # Added 2026-10 for the public beta statistics. Nullable: rows written before then, or by a
    # task queued by an older revision, have none of them. database.init_db adds the columns to
    # an existing table; keep _CHAT_LOG_ADDED_COLUMNS there in step with this list.
    source_type = Column(String(10), nullable=True)   # user | group | room
    chat_id = Column(String(64), nullable=True)        # group/room ID; NULL in a one-on-one chat
    message_at = Column(TIMESTAMP(timezone=True), nullable=True)  # when LINE says it was sent
    total_ms = Column(Integer, nullable=True)           # message_at -> result pushed
    worker_ms = Column(Integer, nullable=True)          # worker started -> result pushed

class RiskAssessment(Base):
    __tablename__ = "Risk_Assessments"

    assessment_id = Column(Integer, primary_key=True, autoincrement=True)
    log_id = Column(Integer, ForeignKey("Chat_Logs.log_id", ondelete="CASCADE"), unique=True, nullable=False)

    status = Column(String(50), default="pending", nullable=False)

    risk_score = Column(Integer, default=0, nullable=False)
    verdict_label = Column(String(50), nullable=True)
    ai_summary = Column(Text, nullable=True)
    confidence = Column(String(20), nullable=True)

    extracted_keywords = Column(JSON, nullable=True)
    rag_source_urls = Column(JSON, nullable=True)

    fallback_used = Column(Boolean, default=False, nullable=False)
    updated_at = Column(TIMESTAMP(timezone=True), default=get_utc_now, onupdate=get_utc_now)
