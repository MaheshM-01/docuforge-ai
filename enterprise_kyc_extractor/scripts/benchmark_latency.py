"""
DocuForge Telecom KYC Appliance - Latency & Throughput Benchmark
Executes 50 iterations on sample scanned CAF to measure production performance.
"""

import time
import statistics
from pathlib import Path
from enterprise_kyc_extractor.parser import AirtelCAFParser

def run_benchmark():
    sample_path = Path(__file__).resolve().parent.parent / "data" / "samples" / "airtel_caf_sample.jpg"
    if not sample_path.exists():
        # Fallback to parent data/samples
        sample_path = Path(__file__).resolve().parent.parent.parent / "data" / "samples" / "airtel_caf_sample.jpg"

    print("======================================================================")
    print("  DocuForge Enterprise KYC Appliance - Production Latency Benchmark  ")
    print("======================================================================")
    print(f"Target Sample: {sample_path}")

    parser = AirtelCAFParser(evidence_dir=Path("evidence_output"))
    
    # Warmup
    _ = parser.parse(sample_path)

    latencies = []
    iterations = 50

    print(f"Executing {iterations} consecutive end-to-end extractions...")
    for i in range(iterations):
        t0 = time.perf_counter()
        record = parser.parse(sample_path, confidence_threshold=0.85)
        dt = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt)

    mean_lat = statistics.mean(latencies)
    median_lat = statistics.median(latencies)
    p95_lat = statistics.quantiles(latencies, n=20)[18]  # approx 95th percentile
    min_lat = min(latencies)
    max_lat = max(latencies)
    throughput = 1000.0 / mean_lat

    print("\nBenchmark Results:")
    print(f"  Total Iterations:      {iterations}")
    print(f"  Mean Latency:          {mean_lat:.2f} ms")
    print(f"  Median Latency:        {median_lat:.2f} ms")
    print(f"  Min Latency:           {min_lat:.2f} ms")
    print(f"  Max Latency:           {max_lat:.2f} ms")
    print(f"  P95 Latency:           {p95_lat:.2f} ms")
    print(f"  Throughput:            {throughput:.1f} forms / second / core")
    results_dir = Path(__file__).resolve().parent.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "benchmark_report.json"

    import json
    report = {
        "iterations": iterations,
        "mean_latency_ms": round(mean_lat, 2),
        "median_latency_ms": round(median_lat, 2),
        "min_latency_ms": round(min_lat, 2),
        "max_latency_ms": round(max_lat, 2),
        "p95_latency_ms": round(p95_lat, 2),
        "throughput_forms_per_sec": round(throughput, 1),
        "speedup_vs_cloud_llm": f"{3500.0 / mean_lat:.0f}x"
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Benchmark report saved to: {report_path}")
    print("======================================================================\n")

if __name__ == "__main__":
    run_benchmark()

