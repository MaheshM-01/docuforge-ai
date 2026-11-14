"""
DocuForge Telecom KYC Appliance - Production Batch CLI Command
High-throughput CLI tool for scanning directories and processing 30,000+ files per day.
"""

import argparse
import sys
import time
from pathlib import Path

from enterprise_kyc_extractor.batch.pipeline import BatchIngestionPipeline


def main():
    parser = argparse.ArgumentParser(
        description="DocuForge Telecom KYC Appliance - 30k Docs/Day Production Batch CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Path to directory containing scanned CAF document images."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Path to output directory for extracted JSON records (defaults to output/json)."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.85,
        help="Minimum confidence threshold. Fields below this map to manual review."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of concurrent worker processes. Defaults to auto (CPU count)."
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"Error: Input directory not found at {input_dir}", file=sys.stderr)
        sys.exit(1)

    print("==========================================================================")
    print("      DocuForge Enterprise Telecom KYC - High-Throughput Batch Engine     ")
    print("==========================================================================")
    print(f"Target Directory:      {input_dir.resolve()}")
    print(f"Confidence Threshold:  {args.threshold}")
    print(f"Workers:               {args.workers or 'Auto-Detect'}")
    print("--------------------------------------------------------------------------")

    pipeline = BatchIngestionPipeline()

    try:
        t_start = time.perf_counter()
        summary = pipeline.run(
            input_dir=input_dir,
            output_dir=Path(args.output_dir) if args.output_dir else None,
            confidence_threshold=args.threshold,
            max_workers=args.workers
        )
        total_time = time.perf_counter() - t_start

        print("\n========================= BATCH EXECUTION REPORT =========================")
        print(f"Batch ID:              {summary.get('batch_id')}")
        print(f"Total Files Scanned:   {summary.get('total_files')}")
        print(f"Successfully Parsed:   {summary.get('processed_count')}")
        print(f"Auto-Approved:         {summary.get('auto_approved_count')} ({summary.get('auto_approval_rate_pct')}%)")
        print(f"Manual Review Queue:   {summary.get('manual_review_count')} ({summary.get('manual_review_rate_pct')}%)")
        print(f"Failed (DLQ Quarantined): {summary.get('failed_dlq_count')} ({summary.get('failure_rate_pct')}%)")
        print(f"Total Execution Time:  {summary.get('total_duration_seconds')} s")
        print(f"Throughput:            {summary.get('throughput_docs_per_second')} docs / second")

        lat = summary.get("latency_metrics_ms", {})
        print(f"Mean Latency:          {lat.get('mean')} ms")
        print(f"P95 Latency:           {lat.get('p95')} ms")

        sla = summary.get("sla_evaluation", {})
        print(f"30k Daily Target SLA:  {'SUPPORTED [OK]' if sla.get('30k_daily_target_supported') else 'BELOW THRESHOLD'}")
        print(f"Est. Time for 30k Docs:{sla.get('projected_time_for_30k_hours')} hours")
        print(f"Audit Report Written:  {summary.get('audit_report_path')}")
        print("==========================================================================\n")

    except Exception as ex:
        print(f"\n[FATAL ERROR] Batch execution failed: {ex}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
