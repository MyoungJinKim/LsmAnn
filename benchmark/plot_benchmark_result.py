
import sys
import json
import re
import os
from pathlib import Path
import matplotlib.pyplot as plt
import argparse
from collections import defaultdict

def parse_metrics(file_handle):
    metrics = []
    regex = re.compile(r"JSON_METRIC: (.*)")
    
    for line in file_handle:
        match = regex.search(line)
        if match:
            try:
                data = json.loads(match.group(1))
                # Extract integer percentage from label "10%" -> 10
                label = data.get("label", "0%")
                if label == "Finish":
                    continue
                pct = int(label.strip('%'))
                data["pct"] = pct
                metrics.append(data)
            except Exception as e:
                print(f"Skipping malformed JSON: {e}", file=sys.stderr)
    return metrics

def group_by_scenario(metrics):
    grouped = defaultdict(list)
    for m in metrics:
        scenario = m.get("scenario", "default")
        grouped[scenario].append(m)
    
    # Sort each group by pct
    for scenario in grouped:
        grouped[scenario].sort(key=lambda x: x["pct"])
    return grouped

def plot_metric(grouped_data, x_key, y_key, title, ylabel, filename, y_key2=None, suffix2=""):
    plt.figure(figsize=(10, 6))
    
    for scenario, data in grouped_data.items():
        x = [d[x_key] for d in data]
        y = [d[y_key] for d in data]
        plt.plot(x, y, marker='o', linestyle='-', label=f"{scenario}")
        
        if y_key2:
            y2 = [d[y_key2] for d in data]
            plt.plot(x, y2, marker='x', linestyle='--', label=f"{scenario} {suffix2}")

    plt.title(title)
    plt.xlabel('Progress (%)')
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.legend()
    plt.savefig(filename)
    plt.close()
    print(f"Generated {filename}")

def main():
    parser = argparse.ArgumentParser(description='Plot benchmark metrics.')
    parser.add_argument('file', nargs='?', type=argparse.FileType('r'), default=sys.stdin)
    args = parser.parse_args()
    
    metrics = parse_metrics(args.file)
    if not metrics:
        print("No JSON_METRIC data found.")
        sys.exit(1)
        
    grouped = group_by_scenario(metrics)
    
    # Determine output prefix
    if args.file.name == '<stdin>':
        prefix = "benchmark_batch_write_plot"
    else:
        # robustly handle potential path issues
        prefix = Path(args.file.name).stem
    
    # 1. Time
    plot_metric(grouped, "pct", "elapsed_ms", "Execution Time", "Time (ms)", f"{prefix}_time.png")
    
    # 2. QPS
    plot_metric(grouped, "pct", "qps", "Query Per Second", "QPS", f"{prefix}_qps.png")
    
    # 3. Latency (Avg and P99)
    plot_metric(grouped, "pct", "avg_lat", "Latency (Avg & P99)", "Latency (us)", f"{prefix}_latency.png",
                y_key2="p99", suffix2="P99")
                
    # 4. WAL
    plot_metric(grouped, "pct", "wal_writes", "WAL Written", "Bytes", f"{prefix}_wal.png")
    
    # 5. Stalls
    plot_metric(grouped, "pct", "stalls", "Stall Duration", "Microseconds", f"{prefix}_stalls.png")
    
    # 6. Compaction
    plot_metric(grouped, "pct", "compaction", "Compaction Write", "Bytes", f"{prefix}_compaction.png")

    # 7. Cache Misses
    plot_metric(grouped, "pct", "cache_misses", "Block Cache Misses", "Count", f"{prefix}_cache_miss.png")

    # 8. Flush
    plot_metric(grouped, "pct", "flush_bytes", "Memtable Flush", "Bytes", f"{prefix}_flush.png")

if __name__ == "__main__":
    main()
