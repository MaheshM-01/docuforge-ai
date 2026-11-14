"""
DocuForge Telecom KYC Appliance - Batch Processing Pipeline Orchestrator
Coordinates directory scanning, worker pool distribution, audit persistence, and failure containment.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

from enterprise_kyc_extractor.batch.worker_pool import ProductionBatchProcessor

logger = logging.getLogger("enterprise_kyc.pipeline")

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


class BatchIngestionPipeline:
    """Enterprise batch processing orchestrator for scaling KYC extraction to 30,000+ files per day."""

    def __init__(
        self,
        evidence_dir: Optional[Path] = None,
        results_dir: Optional[Path] = None
    ):
        base_dir = Path(__file__).resolve().parent.parent
        self.evidence_dir = evidence_dir or (base_dir / "output" / "evidence")
        self.results_dir = results_dir or (base_dir / "results")
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.processor = ProductionBatchProcessor(evidence_dir=self.evidence_dir)

    def scan_directory(self, input_dir: Path) -> List[Path]:
        """Discovers all supported document scan files in the given directory."""
        input_dir = Path(input_dir)
        if not input_dir.exists() or not input_dir.is_dir():
            raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

        files: List[Path] = []
        for p in input_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS and not p.name.startswith("."):
                files.append(p)

        # Sort files deterministically
        files.sort(key=lambda x: x.name)
        return files

    def run(
        self,
        input_dir: Path,
        output_dir: Optional[Path] = None,
        confidence_threshold: float = 0.85,
        max_workers: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Runs high-throughput batch extraction on all documents found in input_dir.
        """
        base_dir = Path(__file__).resolve().parent.parent
        target_output_dir = output_dir or (base_dir / "output" / "json")

        files = self.scan_directory(input_dir)
        total_files = len(files)

        if total_files == 0:
            return {
                "status": "COMPLETED",
                "message": f"No supported image files found in {input_dir}",
                "total_files": 0,
                "processed_count": 0
            }

        logger.info(f"Discovered {total_files} document files in {input_dir}. Dispatching to worker pool.")

        summary = self.processor.process_batch(
            input_files=files,
            output_dir=target_output_dir,
            confidence_threshold=confidence_threshold,
            max_workers=max_workers
        )

        # Persist batch audit report
        batch_id = summary.get("batch_id", "batch")
        report_path = self.results_dir / f"batch_report_{batch_id}.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        summary["audit_report_path"] = str(report_path)
        logger.info(f"Batch {batch_id} completed. Audit report saved to {report_path}")
        return summary
