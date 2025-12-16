import sys
import json
import re
import os
import pathlib
import matplotlib.pyplot as plt
from collections import defaultdict

def parse_metrics(filename):
    metrics = []
    # Regex to capture JSON_METRIC: {...}
    # It might span multiple lines if formatted that way, but C++ code prints it on one line mostly?
    # Our C++ code prints: JSON_METRIC: {"scenario": ...} on one line or multiple?
    # Checking C++: 
    # std::cout << "JSON_METRIC: {"; ...
    # It prints across multiple std::cout calls, but no intermediate newlines usually, except strictly where std::endl or \n is used.
    # In benchmark_multiget_search.cc:
    # std::cout << "JSON_METRIC: {"; ... std::cout << "}" << std::endl;
    # So it should be one line effectively or joined.
    
    # Actually C++ stream operations don't add newline unless explicit.
    # So "JSON_METRIC: { ... }" will be on one line if no intermediate endl.
    
    with open(filename, 'r') as f:
        for line in f:
            if "JSON_METRIC:" in line:
                try:
                    json_str = line.split("JSON_METRIC:", 1)[1].strip()
                    data = json.loads(json_str)
                    
                    label = data.get("label", "0%")
                    if label == "Finish":
                        # Treat Finish as 100% or separate? 
                        # If 100% exists, Finish might be duplicate or final summary.
                        # Let's use it as 100% if pct not present?
                        # Our C++ loop does (i+1)%step == 0. If count==num, label="Finish".
                        # So "Finish" IS the 100% point.
                        pct = 100
                    else:
                        pct = int(label.strip('%'))
                    
                    data["pct"] = pct
                    data["scenario"] = data.get("scenario", "unknown")
                    metrics.append(data)
                except Exception as e:
                    print(f"Skipping line: {line.strip()} | Error: {e}", file=sys.stderr)
    return metrics

def plot_metric(grouped_metrics, x_key, y_key, title, ylabel, filename):
    plt.figure(figsize=(10, 6))
    
    # Sort scenarios to have consistent order
    scenarios = sorted(grouped_metrics.keys())
    
    for scenario in scenarios:
        data = grouped_metrics[scenario]
        # data is sorted by pct
        x = [d[x_key] for d in data]
        y = [d[y_key] for d in data]
        plt.plot(x, y, marker='o', label=scenario)
    
    plt.title(title)
    plt.xlabel("Progress (%)")
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.legend()
    plt.savefig(filename)
    plt.close()
    print(f"Generated {filename}")

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 plot_benchmark_search.py <output_file>")
        sys.exit(1)

    filename = sys.argv[1]
    metrics = parse_metrics(filename)

    if not metrics:
        print("No metrics found.")
        sys.exit(1)

    # Group by scenario
    grouped_metrics = defaultdict(list)
    for m in metrics:
        grouped_metrics[m["scenario"]].append(m)

    # Sort by pct
    for scenario in grouped_metrics:
        grouped_metrics[scenario].sort(key=lambda x: x["pct"])

    # Base filename for outputs
    input_path = pathlib.Path(filename)
    stem = input_path.stem 

    # Plot metrics
    # Time
    plot_metric(grouped_metrics, "pct", "elapsed_ms", "Elapsed Time", "Time (ms)", f"{stem}_time.png")
    
    # QPS
    plot_metric(grouped_metrics, "pct", "qps", "Query Per Second (Cumulative)", "QPS", f"{stem}_qps.png")
    
    # Latency Avg
    plot_metric(grouped_metrics, "pct", "avg_lat", "Average Latency (Cumulative)", "Latency (us)", f"{stem}_lat_avg.png")
    
    # Latency P99
    plot_metric(grouped_metrics, "pct", "p99", "P99 Latency (Snapshot/Sorted)", "Latency (us)", f"{stem}_lat_p99.png")
    
    # Recall
    plot_metric(grouped_metrics, "pct", "recall", "Recall@K (Cumulative)", "Recall", f"{stem}_recall.png")

    # MultiGet Calls
    plot_metric(grouped_metrics, "pct", "multiget_calls", "RocksDB MultiGet Calls", "Count", f"{stem}_multiget_calls.png")
    
    # MultiGet Keys
    plot_metric(grouped_metrics, "pct", "multiget_keys", "RocksDB MultiGet Keys Read", "Count", f"{stem}_multiget_keys.png")
    
    # Cache Hits
    plot_metric(grouped_metrics, "pct", "cache_hits", "Block Cache Hits", "Count", f"{stem}_cache_hits.png")
    
    # Cache Misses
    plot_metric(grouped_metrics, "pct", "cache_misses", "Block Cache Misses", "Count", f"{stem}_cache_misses.png")

if __name__ == "__main__":
    main()
