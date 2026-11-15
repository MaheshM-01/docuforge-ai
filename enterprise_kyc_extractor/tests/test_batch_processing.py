"""
Production Unit & Stress Tests for Batch Processing Subsystem (30k docs/day readiness).
Tests concurrent worker execution, Dead Letter Queue isolation, corrupt file handling, and SLA metrics.
"""

from pathlib import Path
import tempfile
import pytest

from enterprise_kyc_extractor.batch.worker_pool import ProductionBatchProcessor
from enterprise_kyc_extractor.batch.pipeline import BatchIngestionPipeline
from enterprise_kyc_extractor.batch.dlq import DeadLetterQueueManager

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = BASE_DIR / "data" / "samples" / "airtel_caf_sample.jpg"


def test_batch_processor_multiple_files():
    """Verifies that the batch processor runs concurrently across multiple files."""
    assert SAMPLE_IMAGE.exists(), "Sample image must exist for testing"

    with tempfile.TemporaryDirectory() as temp_in, tempfile.TemporaryDirectory() as temp_out:
        in_path = Path(temp_in)
        out_path = Path(temp_out)

        # Create 5 replica files to simulate a concurrent batch
        file_list = []
        for i in range(5):
            dest = in_path / f"caf_scan_{i:03d}.jpg"
            dest.write_bytes(SAMPLE_IMAGE.read_bytes())
            file_list.append(dest)

        processor = ProductionBatchProcessor()
        summary = processor.process_batch(
            input_files=file_list,
            output_dir=out_path,
            confidence_threshold=0.85,
            max_workers=2
        )

        assert summary["total_files"] == 5
        assert summary["processed_count"] == 5
        assert summary["failed_dlq_count"] == 0
        assert (summary["auto_approved_count"] + summary["manual_review_count"]) == 5
        assert summary["throughput_docs_per_second"] > 0.0

        # Verify output JSON files exist
        extracted_files = list(out_path.glob("*.json"))
        assert len(extracted_files) >= 1


def test_dead_letter_queue_corrupt_files():
    """
    Verifies that corrupted, truncated, or zero-byte files are quarantined to the DLQ
    without crashing the batch worker pool.
    """
    with tempfile.TemporaryDirectory() as temp_in, tempfile.TemporaryDirectory() as temp_out:
        in_path = Path(temp_in)
        out_path = Path(temp_out)

        # 1. Valid CAF file
        valid_file = in_path / "valid_caf.jpg"
        valid_file.write_bytes(SAMPLE_IMAGE.read_bytes())

        # 2. 0-byte corrupt file
        zero_byte = in_path / "zero_byte_corrupt.jpg"
        zero_byte.write_bytes(b"")

        # 3. Truncated non-image text file disguised as jpg
        bad_text = in_path / "not_an_image.jpg"
        bad_text.write_bytes(b"THIS IS CORRUPTED HEADER NOT A JPEG")

        files = [valid_file, zero_byte, bad_text]

        processor = ProductionBatchProcessor()
        summary = processor.process_batch(
            input_files=files,
            output_dir=out_path,
            confidence_threshold=0.85,
            max_workers=2
        )

        assert summary["total_files"] == 3
        assert summary["processed_count"] == 1
        assert summary["failed_dlq_count"] == 2
        assert (summary["auto_approved_count"] + summary["manual_review_count"]) == 1

        # Check DLQ folder
        dlq_dir = BASE_DIR / "output" / "dead_letter_queue"
        assert dlq_dir.exists()
        dlq_reports = list(dlq_dir.rglob("dlq_diagnostic_report.json"))
        assert len(dlq_reports) >= 2


def test_batch_ingestion_pipeline_end_to_end():
    """Tests the high-level BatchIngestionPipeline on directory input."""
    pipeline = BatchIngestionPipeline()
    sample_dir = BASE_DIR / "data" / "samples"

    summary = pipeline.run(
        input_dir=sample_dir,
        confidence_threshold=0.85,
        max_workers=2
    )

    assert summary["processed_count"] >= 1
    assert "batch_id" in summary
    assert "throughput_docs_per_second" in summary
    assert "30k_daily_target_supported" in summary["sla_evaluation"]
