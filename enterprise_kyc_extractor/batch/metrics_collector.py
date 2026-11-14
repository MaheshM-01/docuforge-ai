"""
DocuForge Telecom KYC Appliance - Batch Observability & Metrics Collector
Tracks throughput, latencies, approval ratios, and resource metrics for 30k docs/day operations.
"""

import os
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Any, Optional


@dataclass
class BatchExecutionMetrics:
    batch_id: str
    start_time_utc: str
    end_time_utc: Optional[str] = None
    total_files: int = 0
    processed_count: int = 0
    auto_approved_count: int = 0
    manual_review_count: int = 0
    failed_count: int = 0
    total_duration_seconds: float = 0.0
    throughput_docs_per_second: float = 0.0
    latencies_ms: List[float] = field(default_factory=list)
    memory_peak_mb: float = 0.0

    def compute_summary(self) -> Dict[str, Any]:
        """Calculates statistical summary of batch execution."""
        mean_lat = statistics.mean(self.latencies_ms) if self.latencies_ms else 0.0
        median_lat = statistics.median(self.latencies_ms) if self.latencies_ms else 0.0
        p95_lat = (
            statistics.quantiles(self.latencies_ms, n=20)[18]
            if len(self.latencies_ms) >= 20
            else (max(self.latencies_ms) if self.latencies_ms else 0.0)
        )
        min_lat = min(self.latencies_ms) if self.latencies_ms else 0.0
        max_lat = max(self.latencies_ms) if self.latencies_ms else 0.0

        approval_rate = (self.auto_approved_count / self.processed_count * 100.0) if self.processed_count > 0 else 0.0
        review_rate = (self.manual_review_count / self.processed_count * 100.0) if self.processed_count > 0 else 0.0
        failure_rate = (self.failed_count / self.total_files * 100.0) if self.total_files > 0 else 0.0

        return {
            "batch_id": self.batch_id,
            "start_time_utc": self.start_time_utc,
            "end_time_utc": self.end_time_utc,
            "total_files": self.total_files,
            "processed_count": self.processed_count,
            "auto_approved_count": self.auto_approved_count,
            "manual_review_count": self.manual_review_count,
            "failed_dlq_count": self.failed_count,
            "auto_approval_rate_pct": round(approval_rate, 2),
            "manual_review_rate_pct": round(review_rate, 2),
            "failure_rate_pct": round(failure_rate, 2),
            "total_duration_seconds": round(self.total_duration_seconds, 2),
            "throughput_docs_per_second": round(self.throughput_docs_per_second, 2),
            "latency_metrics_ms": {
                "mean": round(mean_lat, 2),
                "median": round(median_lat, 2),
                "min": round(min_lat, 2),
                "max": round(max_lat, 2),
                "p95": round(p95_lat, 2),
            },
            "memory_peak_mb": round(self.memory_peak_mb, 2),
            "sla_evaluation": {
                "30k_daily_target_supported": self.throughput_docs_per_second >= 0.35,  # 30,000 docs / 86,400s = 0.347 docs/sec
                "projected_time_for_30k_hours": round(30000.0 / (self.throughput_docs_per_second * 3600.0), 3)
                if self.throughput_docs_per_second > 0
                else 0.0
            }
        }


class MetricsCollector:
    """Collector instance measuring memory and streaming task metrics."""

    def __init__(self, batch_id: str, total_files: int):
        self.metrics = BatchExecutionMetrics(
            batch_id=batch_id,
            start_time_utc=datetime.utcnow().isoformat(),
            total_files=total_files
        )
        self.start_timer = time.perf_counter()

    def record_document_success(self, latency_ms: float, is_auto_approved: bool):
        """Records a successfully parsed document."""
        self.metrics.processed_count += 1
        self.metrics.latencies_ms.append(latency_ms)
        if is_auto_approved:
            self.metrics.auto_approved_count += 1
        else:
            self.metrics.manual_review_count += 1

    def record_failure(self):
        """Records a quarantined document failure."""
        self.metrics.failed_count += 1

    def finalize(self) -> Dict[str, Any]:
        """Finalizes timer and returns full execution summary."""
        duration = time.perf_counter() - self.start_timer
        self.metrics.total_duration_seconds = max(0.001, duration)
        self.metrics.end_time_utc = datetime.utcnow().isoformat()
        self.metrics.throughput_docs_per_second = (
            self.metrics.processed_count / self.metrics.total_duration_seconds
        )

        try:
            import psutil
            process = psutil.Process(os.getpid())
            self.metrics.memory_peak_mb = process.memory_info().rss / (1024 * 1024)
        except Exception:
            self.metrics.memory_peak_mb = 0.0

        return self.metrics.compute_summary()
