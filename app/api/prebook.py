"""
DocuForge AI - Pre-Launch Capabilities & Pilot Pre-Booking Endpoint
Persists real pilot pre-booking requests on disk (data/prebookings.jsonl) with cross-process locking.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
import re
import threading
import uuid
from typing import Iterator, List, Optional
from fastapi import APIRouter
from pydantic import BaseModel, Field, field_validator

from app.config import settings

router = APIRouter(prefix="/v1", tags=["Pre-Launch & Pilot Booking"])

PREBOOKINGS_FILE = settings.BASE_DIR / "data" / "prebookings.jsonl"
_PREBOOK_LOCK = threading.Lock()
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_PHONE_RE = re.compile(r"^[0-9+\-\s().]{6,32}$")


@contextmanager
def _cross_process_lock(target_file) -> Iterator[None]:
    """Serialize prebook file access across threads AND multiple Uvicorn worker processes."""
    with _PREBOOK_LOCK:
        target_file.parent.mkdir(parents=True, exist_ok=True)
        lock_path = target_file.with_suffix(".lock")
        with open(lock_path, "a+", encoding="utf-8") as lock_fh:
            if os.name == "nt":
                import msvcrt
                lock_fh.seek(0)
                msvcrt.locking(lock_fh.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    lock_fh.seek(0)
                    msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


class PreBookRequestSchema(BaseModel):
    organization_name: str = Field(..., min_length=2, max_length=120)
    contact_name: str = Field(..., min_length=2, max_length=100)
    contact_email: str = Field(..., min_length=5, max_length=150)
    phone: Optional[str] = Field(default=None, max_length=32)
    business_vertical: str = Field(..., min_length=2, max_length=80)
    monthly_document_volume: str = Field(..., min_length=1, max_length=40)
    primary_use_case: str = Field(..., min_length=2, max_length=300)

    @field_validator("contact_email")
    @classmethod
    def validate_email_format(cls, value: str) -> str:
        clean = value.strip()
        if not _EMAIL_RE.match(clean):
            raise ValueError("Please enter a valid work email address.")
        return clean

    @field_validator("phone")
    @classmethod
    def validate_phone(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        clean = value.strip()
        if not clean:
            return None
        if not _PHONE_RE.match(clean):
            raise ValueError("Phone number contains invalid characters.")
        return clean

    @field_validator("organization_name", "contact_name", "business_vertical", "primary_use_case")
    @classmethod
    def validate_min_two_chars(cls, value: str) -> str:
        clean = value.strip()
        if len(clean) < 2:
            raise ValueError("Field must contain at least 2 non-whitespace characters.")
        return clean

    @field_validator("monthly_document_volume")
    @classmethod
    def validate_non_blank_volume(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            raise ValueError("Monthly document volume cannot be blank.")
        return clean


class PreBookResponseSchema(BaseModel):
    booking_id: str
    status: str
    submitted_at: str
    queue_position: int
    message: str


class PreBookStatsResponseSchema(BaseModel):
    total_prebookings: int
    recent_verticals: List[str]


@router.post("/prebook", response_model=PreBookResponseSchema)
def create_pilot_prebooking(payload: PreBookRequestSchema) -> PreBookResponseSchema:
    """Persists a verified pilot pre-booking entry into data/prebookings.jsonl."""
    booking_id = f"DF-PILOT-{uuid.uuid4().hex[:8].upper()}"
    submitted_at = datetime.now(timezone.utc).isoformat()
    record = {
        "booking_id": booking_id,
        "submitted_at": submitted_at,
        **payload.model_dump(),
    }

    with _cross_process_lock(PREBOOKINGS_FILE):
        with open(PREBOOKINGS_FILE, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        with open(PREBOOKINGS_FILE, "r", encoding="utf-8") as fh:
            total_bookings = sum(1 for line in fh if line.strip())

    return PreBookResponseSchema(
        booking_id=booking_id,
        status="PREBOOK_CONFIRMED",
        submitted_at=submitted_at,
        queue_position=total_bookings,
        message=f"Pilot slot reserved for {payload.organization_name}. Reference ID: {booking_id}.",
    )


@router.get("/prebook/stats", response_model=PreBookStatsResponseSchema)
def get_prebook_stats() -> PreBookStatsResponseSchema:
    """Returns real count of submitted pre-booking waitlist requests."""
    with _cross_process_lock(PREBOOKINGS_FILE):
        if not PREBOOKINGS_FILE.exists():
            return PreBookStatsResponseSchema(total_prebookings=0, recent_verticals=[])

        verticals: List[str] = []
        total = 0
        with open(PREBOOKINGS_FILE, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    item = json.loads(line)
                    v = item.get("business_vertical")
                    if v and v not in verticals:
                        verticals.append(v)
                except Exception:
                    pass

    return PreBookStatsResponseSchema(
        total_prebookings=total,
        recent_verticals=verticals[-6:],
    )
