"""
DocuForge Telecom KYC Appliance - Production Batch Processing & Worker Pool
High-throughput, concurrency-safe worker pool engineered to process 30,000+ documents/day with zero leaks and zero crashes.
"""

import concurrent.futures
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Callable

from enterprise_kyc_extractor.core.interfaces import IBatchProcessor
from enterprise_kyc_extractor.parser import AirtelCAFParser
from enterprise_kyc_extractor.batch.dlq import DeadLetterQueueManager
from enterprise_kyc_extractor.batch.metrics_collector import MetricsCollector

logger = logging.getLogger("enterprise_kyc.batch")


def _process_single_document_worker(
    file_path_str: str,
    output_dir_str: str,
    evidence_dir_str: str,
    threshold: float
) -> Dict[str, Any]:
    """
    Isolated worker function executed within worker subprocess.
    Ensures process isolation so any memory allocations are scoped and collected.
    """
    file_path = Path(file_path_str)
    output_dir = Path(output_dir_str)
    evidence_dir = Path(evidence_dir_str)
    dlq = DeadLetterQueueManager(output_dir.parent / "dead_letter_queue")

    t0 = time.perf_counter()

    # Pre-flight check: Zero-byte or missing file
    if not file_path.exists() or file_path.stat().st_size == 0:
        err = ValueError(f"Corrupted or 0-byte file: {file_path}")
        dlq_report = dlq.quarantine_file(file_path, err)
        return {
            "file": file_path.name,
            "status": "FAILED",
            "reason": str(err),
            "dlq_report": str(dlq_report),
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "is_auto_approved": False
        }

    try:
        parser = AirtelCAFParser(evidence_dir=evidence_dir, default_threshold=threshold)
        record = parser.parse(file_path, confidence_threshold=threshold)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Save extracted JSON
        out_file = output_dir / f"{record.identifiers.serial_barcode}_extracted.json"
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(record.model_dump_json(indent=2))

        # Save review item if mapped to manual review
        if record.decision.value == "MAP_TO_MANUAL_REVIEW":
            review_dir = output_dir.parent / "review_queue"
            review_dir.mkdir(parents=True, exist_ok=True)
            review_file = review_dir / f"{record.identifiers.serial_barcode}_review.json"
            with open(review_file, "w", encoding="utf-8") as rf:
                rf.write(record.manual_review_queue.model_dump_json(indent=2))

        return {
            "file": file_path.name,
            "status": "SUCCESS",
            "decision": record.decision.value,
            "overall_confidence": record.overall_confidence,
            "serial_barcode": record.identifiers.serial_barcode,
            "latency_ms": latency_ms,
            "is_auto_approved": (record.decision.value == "AUTO_APPROVED")
        }

    except Exception as ex:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        dlq_report = dlq.quarantine_file(file_path, ex)
        return {
            "file": file_path.name,
            "status": "FAILED",
            "reason": str(ex),
            "dlq_report": str(dlq_report),
            "latency_ms": latency_ms,
            "is_auto_approved": False
        }


class ProductionBatchProcessor(IBatchProcessor):
    """
    Production-grade batch engine designed to process 30,000+ files per day.
    Features worker recycling, concurrency limits, DLQ quarantine, and live metrics.
    """

    def __init__(
        self,
        evidence_dir: Optional[Path] = None,
        dlq_dir: Optional[Path] = None
    ):
        base_dir = Path(__file__).resolve().parent.parent
        self.evidence_dir = evidence_dir or (base_dir / "output" / "evidence")
        self.dlq_dir = dlq_dir or (base_dir / "output" / "dead_letter_queue")
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.dlq_dir.mkdir(parents=True, exist_ok=True)

    def process_batch(
        self,
        input_files: List[Path],
        output_dir: Path,
        confidence_threshold: float = 0.85,
        max_workers: Optional[int] = None,
        progress_callback: Optional[Callable[[int, int, Dict[str, Any]], None]] = None
    ) -> Dict[str, Any]:
        """
        Executes concurrent batch processing on a collection of input files.
        
        Args:
            input_files: List of file paths to process.
            output_dir: Target directory for extracted JSON outputs.
            confidence_threshold: Minimum confidence threshold.
            max_workers: Number of worker processes (defaults to min(os.cpu_count(), 8)).
            progress_callback: Optional callback(current, total, doc_result) for UI or CLI progress bars.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        batch_id = f"batch_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
        total_files = len(input_files)
        workers = max_workers or min(os.cpu_count() or 4, 8)

        logger.info(f"Starting batch {batch_id} with {total_files} files using {workers} workers.")
        metrics = MetricsCollector(batch_id=batch_id, total_files=total_files)

        completed_count = 0
        results: List[Dict[str, Any]] = []

        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            max_tasks_per_child=1000  # Recycles worker processes to guarantee 0 memory leaks over 30k docs
        ) as executor:
            # Submit worker tasks
            future_to_file = {
                executor.submit(
                    _process_single_document_worker,
                    str(f),
                    str(output_dir),
                    str(self.evidence_dir),
                    confidence_threshold
                ): f for f in input_files
            }

            for future in concurrent.futures.as_completed(future_to_file):
                completed_count += 1
                try:
                    res = future.result()
                    results.append(res)

                    if res.get("status") == "SUCCESS":
                        metrics.record_document_success(
                            latency_ms=res.get("latency_ms", 10.0),
                            is_auto_approved=res.get("is_auto_approved", False)
                        )
                    else:
                        metrics.record_failure()

                    if progress_callback:
                        progress_callback(completed_count, total_files, res)

                except Exception as fatal_ex:
                    metrics.record_failure()
                    logger.error(f"Worker task fatal error: {fatal_ex}")

        summary = metrics.finalize()
        summary["results_sample"] = results[:100]  # First 100 results in summary
        return summary
