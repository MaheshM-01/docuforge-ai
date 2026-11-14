"""
DocuForge Telecom KYC Appliance - Dead Letter Queue (DLQ) Subsystem
Isolates corrupted, truncated, zero-byte, or unreadable files with full audit logs so high-volume batches never crash.
"""

import hashlib
import json
import logging
import shutil
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger("enterprise_kyc.dlq")


class DeadLetterQueueManager:
    """Manages dead-letter queue isolation for corrupted documents in high-volume batch processing."""

    def __init__(self, dlq_dir: Optional[Path] = None):
        if dlq_dir is None:
            base_dir = Path(__file__).resolve().parent.parent
            self.dlq_dir = base_dir / "output" / "dead_letter_queue"
        else:
            self.dlq_dir = Path(dlq_dir)
        self.dlq_dir.mkdir(parents=True, exist_ok=True)

    def compute_sha256(self, file_path: Path) -> str:
        """Computes SHA-256 hash of file for forensic tracking."""
        try:
            hasher = hashlib.sha256()
            with open(file_path, "rb") as f:
                while chunk := f.read(65536):
                    hasher.update(chunk)
            return hasher.hexdigest()
        except Exception:
            return "UNKNOWN_HASH"

    def quarantine_file(
        self,
        file_path: Path,
        error: Exception,
        context: Optional[Dict[str, Any]] = None
    ) -> Path:
        """
        Quarantines a corrupted or failed file to the DLQ directory with forensic audit metadata.
        
        Args:
            file_path: Path of the offending file.
            error: The exception encountered during processing.
            context: Additional contextual metrics (e.g. batch_id, worker_id).
            
        Returns:
            Path to the saved diagnostic JSON report.
        """
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
        file_hash = self.compute_sha256(file_path) if file_path.exists() else "NON_EXISTENT"
        clean_name = file_path.name if file_path.exists() else "unknown_file"

        target_subfolder = self.dlq_dir / f"{timestamp}_{file_hash[:12]}"
        target_subfolder.mkdir(parents=True, exist_ok=True)

        quarantined_file_path = None
        if file_path.exists() and file_path.is_file():
            try:
                dest = target_subfolder / clean_name
                shutil.copy2(file_path, dest)
                quarantined_file_path = str(dest)
            except Exception as copy_err:
                logger.error(f"Failed to copy file to DLQ: {copy_err}")

        # Write forensic report
        report = {
            "quarantine_timestamp_utc": datetime.utcnow().isoformat(),
            "original_file_path": str(file_path),
            "file_name": clean_name,
            "sha256": file_hash,
            "file_size_bytes": file_path.stat().st_size if (file_path.exists() and file_path.is_file()) else 0,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "stack_trace": traceback.format_exc(),
            "quarantined_file": quarantined_file_path,
            "context": context or {},
            "resolution_guidance": "Verify scanner resolution, check for file truncation or unsupported image compression."
        }

        report_file = target_subfolder / "dlq_diagnostic_report.json"
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        logger.warning(f"File quarantined to DLQ: {clean_name} -> {target_subfolder.name} (Reason: {error})")
        return report_file
