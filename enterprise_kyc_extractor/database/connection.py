"""
DocuForge Enterprise Telecom KYC - Database Engine & Session Manager
Supports enterprise PostgreSQL connection pooling with SQLite local fallback.
"""

import os
from pathlib import Path
from typing import Generator
import logging
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import QueuePool, StaticPool

from enterprise_kyc_extractor.database.base import Base

logger = logging.getLogger("DocuForge.Database")

# Determine workspace root and default database path
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SQLITE_PATH = BASE_DIR / "data" / "docuforge_kyc.db"
DEFAULT_SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)

# Read DATABASE_URL from environment with fallback to SQLite
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}")

# Engine creation with connection pooling tailored for workload
if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool if ":memory:" in DATABASE_URL else None,
        echo=os.getenv("DB_ECHO", "false").lower() in ("true", "1")
    )

    # Enable foreign key support in SQLite
    @event.listens_for(engine, "connect")
    def set_sqlite_pragma(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

else:
    # Production PostgreSQL connection pool configuration for high throughput (30k docs/day)
    engine = create_engine(
        DATABASE_URL,
        poolclass=QueuePool,
        pool_size=int(os.getenv("DB_POOL_SIZE", "20")),
        max_overflow=int(os.getenv("DB_MAX_OVERFLOW", "40")),
        pool_timeout=int(os.getenv("DB_POOL_TIMEOUT", "30")),
        pool_recycle=int(os.getenv("DB_POOL_RECYCLE", "1800")),
        pool_pre_ping=True,  # Automatic connection liveness validation
        echo=os.getenv("DB_ECHO", "false").lower() in ("true", "1")
    )

# Session factory bound to engine
SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False
)


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency yielding a transactional database session.
    Automatically rolls back on uncaught exceptions and guarantees session closure.
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db() -> None:
    """Creates all defined database tables according to SQLAlchemy metadata."""
    logger.info("Initializing database tables...")
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables verified and initialized successfully.")


def drop_db() -> None:
    """Drops all tables. For isolated testing environments only."""
    logger.warning("Dropping all database tables...")
    Base.metadata.drop_all(bind=engine)
