
import sys
import pandas as pd
import matplotlib.pyplot as plt
import os

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 plot_sampling.py <benchmark_output.csv>")
        sys.exit(1)

    csv_file = sys.argv[1]
    
    # Read CSV
    # Expected format: Threshold,QPS,Recall
    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        sys.exit(1)

    if 'Threshold' not in df.columns or 'QPS' not in df.columns or 'Recall' not in df.columns:
        print("CSV missing required columns: Threshold, QPS, Recall")
        sys.exit(1)

    # Derive output filename
    base_name = os.path.splitext(os.path.basename(csv_file))[0]
    output_png = f"{base_name}.png"

    # Plotting
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color = 'tab:red'
    ax1.set_xlabel('Sampling Threshold')
    ax1.set_ylabel('Recall@10', color=color)
    ax1.plot(df['Threshold'], df['Recall'], color=color, marker='o', label='Recall')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_ylim([0, 1.1]) # Recall is 0-1, maybe slightly more headroom for labels

    ax2 = ax1.twinx()  
    color = 'tab:blue'
    ax2.set_ylabel('QPS', color=color)  
    ax2.plot(df['Threshold'], df['QPS'], color=color, marker='x', linestyle='dashed', label='QPS')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title('HNSW Sampling Benchmark: QPS vs Recall')
    fig.tight_layout()  
    
    print(f"Saving plot to {output_png}")
    plt.savefig(output_png)

    # Plot 2: Ratio
    if 'NodesSearched' in df.columns and 'NodesFiltered' in df.columns:
        df['SamplingRatio'] = 1 - (df['NodesFiltered'] / df['NodesSearched'])
        output_ratio_png = f"{base_name}_ratio.png"

        fig2, ax1 = plt.subplots(figsize=(10, 6))

        color = 'tab:red'
        ax1.set_xlabel('Sampling Ratio')
        ax1.invert_xaxis()
        ax1.set_ylabel('Recall@10', color=color)
        ax1.plot(df['SamplingRatio'], df['Recall'], color=color, marker='o', label='Recall')
        ax1.tick_params(axis='y', labelcolor=color)
        ax1.set_ylim([0, 1.1])

        ax2 = ax1.twinx()
        color = 'tab:blue'
        ax2.set_ylabel('QPS', color=color)
        ax2.plot(df['SamplingRatio'], df['QPS'], color=color, marker='x', linestyle='dashed', label='QPS')
        ax2.tick_params(axis='y', labelcolor=color)
        
        # Sort by SamplingRatio for clean lines if plot is line-based
        # Though marker='o' handles scatter fine, line plot needs sorted x.
        # But df is sorted by Threshold. Does Threshold map monotonically to Ratio?
        # Usually higher threshold -> fewer filtered -> higher ratio.
        # So yes, likely monotonic. But let's let matplotlib handle it or simple scatter.
        
        plt.title('HNSW Sampling Benchmark: QPS vs Sampling Ratio')
        fig2.tight_layout()

        print(f"Saving ratio plot to {output_ratio_png}")
        plt.savefig(output_ratio_png)
    else:
        print("Skipping ratio plot: NodesSearched/NodesFiltered columns missing.")

if __name__ == "__main__":
    main()
