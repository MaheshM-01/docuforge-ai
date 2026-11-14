"""
DocuForge Enterprise Telecom KYC - Database Declarative Base
Provides SQLAlchemy 2.0 DeclarativeBase, UUID generators, and Timestamp mixins.
"""

from datetime import datetime, timezone
import uuid
from sqlalchemy import DateTime
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def generate_uuid() -> str:
    """Generate a random RFC 4122 UUID4 string."""
    return str(uuid.uuid4())


def utc_now() -> datetime:
    """Return timezone-naive UTC timestamp for consistent DB storage."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    """SQLAlchemy 2.0 Declarative Base for Telecom KYC Schema."""
    pass


class TimestampMixin:
    """Standard timestamp audit mixin for database records."""
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=utc_now,
        nullable=False,
        index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=utc_now,
        onupdate=utc_now,
        nullable=False
    )
