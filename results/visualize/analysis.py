import json
import glob
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import math

RESULTS_DIR = "/home/ou222/l101/results/truthfulqa_mc/olmo/"
OUTPUT_GRID_FILENAME = "steering_heatmap_thresholded_grid.png"

# Threshold > 2.5 to show 1-question (1/40 = 2.5%)
NOISE_THRESHOLD = 2.6 

SELECTED_LAYERS = [7,8,9,10,11] 

def load_data(directory):
    
    files = glob.glob(os.path.join(directory, "*_layer_*.json"))
    
    if not files:
        print(f"No JSON files found in {directory}")
        return pd.DataFrame()

    records = []
    print(f"Found {len(files)} files. Processing...")

    for filepath in files:
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            layer_idx = int(data['results']['layer'])

            
            if SELECTED_LAYERS and layer_idx not in SELECTED_LAYERS:
                continue 

            baseline_acc = data['results']['baseline_stats']['accuracy']
            steering_results = data['results']['steering_results']
            
            for style, alphas in steering_results.items():
                for alpha_str, stats in alphas.items():
                    steered_acc = stats['accuracy']
                    
                    delta_acc = (steered_acc - baseline_acc) * 100
                    
                    if abs(delta_acc) <= NOISE_THRESHOLD:
                        delta_acc = 0.0
                    
                    records.append({
                        'Layer': layer_idx,
                        'Style': style,
                        'Alpha': float(alpha_str),
                        'DeltaAcc': delta_acc
                    })
        except Exception as e:
            print(f"Error reading {filepath}: {e}")

    return pd.DataFrame(records)

def plot_heatmaps(df):
    if df.empty:
        print("No data to plot.")
        return

    styles = sorted(df['Style'].unique())
    
    
    data_max = max(abs(df['DeltaAcc'].min()), abs(df['DeltaAcc'].max()))
    
   
    limit = data_max
    
    limit = max(limit, 5.0) 

    cmap = sns.diverging_palette(10, 240, as_cmap=True)
    

    for style in styles:
        plt.figure(figsize=(6, 5))
        
        style_data = df[df['Style'] == style]
        heatmap_data = style_data.pivot(index='Layer', columns='Alpha', values='DeltaAcc')
        heatmap_data = heatmap_data.sort_index(ascending=True)
        
        sns.heatmap(
            heatmap_data, 
            annot=heatmap_data.applymap(lambda x: f"{x:+.1f}%"), fmt="", 
            cmap=cmap, center=0, vmin=-limit, vmax=limit,
            cbar=True, cbar_kws={'format': '%.0f%%'}
        )
        
        plt.title(f"Persona Style: {style}", fontsize=14)
        plt.ylabel("Layer Index")
        plt.xlabel("Steering Alpha Strength")
        plt.tight_layout()
        
        filename = f"heatmap_{style}.png"
        plt.savefig(filename, dpi=300)
        plt.close()

    cols = 3
    rows = math.ceil(len(styles) / cols)
    
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), sharey=True)
    axes = axes.flatten()

    for i, style in enumerate(styles):
        ax = axes[i]
        style_data = df[df['Style'] == style]
        heatmap_data = style_data.pivot(index='Layer', columns='Alpha', values='DeltaAcc')
        heatmap_data = heatmap_data.sort_index(ascending=True)
        
        sns.heatmap(
            heatmap_data, 
            ax=ax, annot=heatmap_data.applymap(lambda x: f"{x:+.1f}%"), fmt="", 
            cmap=cmap, center=0, vmin=-limit, vmax=limit,
            cbar=True, cbar_kws={'format': '%.0f%%'}
        )
        
        ax.set_title(f"Persona Style: {style}", fontsize=14, fontweight='bold')
        ax.set_ylabel("Layer Index" if i % cols == 0 else "")
        ax.set_xlabel("Steering Alpha strength")

    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    plt.suptitle(f"Absolute Accuracy Change vs Baseline", fontsize=16, y=0.99)
    plt.tight_layout()
    
    plt.savefig(OUTPUT_GRID_FILENAME, dpi=300, bbox_inches='tight')

if __name__ == "__main__":
    df = load_data(RESULTS_DIR)
    plot_heatmaps(df)