import json
import glob
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import entropy
import torch
from torchmetrics.classification import CalibrationError


RESULTS_DIR = "paper_figures/ece_entropy_analysis_combined" 
FILE_PATTERN = "phi3_layer_*_mindyourtone_mc_*.json"
OUTPUT_PLOT_DIR = "paper_figures/ece_entropy_analysis_combined"


def calculate_entropy_of_top4(prob_list):
    if not prob_list: return 0.0
    p = np.array(prob_list)
    if p.sum() == 0: return 0.0
    p_norm = p / p.sum()
    return entropy(p_norm)

def calculate_ece(y_true, y_prob, n_bins=5):
    preds = torch.tensor(y_prob)
    target = torch.tensor(y_true)
    metric = CalibrationError(task="binary", n_bins=n_bins, norm='l1')
    ece = metric(preds, target)
    return ece.item()

def process_single_file(filepath):
    records = []
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        layer_idx = data['results']['layer']
        steering_results = data['results'].get('steering_results', {})
        
        for persona, alpha_data in steering_results.items():
            if persona in ['admiration', 'insulting', 'polite']: 
                for alpha, metrics in alpha_data.items():
                    entropies = []
                    confidences = []
                    correctness = []
                    
                    for gen in metrics.get('generations', []):
                        if gen.get('top_logprobs') and len(gen['top_logprobs']) > 0:
                            first_step = gen['top_logprobs'][0]
                            probs = [token_data['prob'] for token_data in first_step]
                            entropies.append(calculate_entropy_of_top4(probs))
                        
                        if 'confidence_for_ece' in gen and 'is_correct' in gen:
                            confidences.append(gen['confidence_for_ece'])
                            is_corr = 1 if gen['is_correct'] else 0
                            correctness.append(is_corr)
                    
                    if entropies:
                        ece_val = calculate_ece(correctness, confidences) if confidences else np.nan
                        records.append({
                            'Layer': int(layer_idx),
                            'Persona': persona,
                            'Alpha': float(alpha),
                            'Mean_Entropy': np.mean(entropies),
                            'ECE': ece_val
                        })
                        
    except Exception as e:
        print(f"Error processing {filepath}: {e}")
        return []
        
    return records

def load_data_from_dir(results_dir, pattern):
    all_records = []
    files = glob.glob(os.path.join(results_dir, pattern))
    
    for f in files:
        all_records.extend(process_single_file(f))
        
    if not all_records:
        return pd.DataFrame()
        
    df = pd.DataFrame(all_records)
    df['Alpha'] = df['Alpha'].astype(float)
    df = df.sort_values(by=['Layer', 'Persona', 'Alpha'])
    return df

os.makedirs(OUTPUT_PLOT_DIR, exist_ok=True)

df = load_data_from_dir(RESULTS_DIR, FILE_PATTERN)

if not df.empty:
    target_alphas = [0.0, 5.0, 7.5, 10.0, 12.5, 15.0]
    df = df[df['Alpha'].isin(target_alphas)]

    if df.empty:
        print("No data found for the specified steering values.")
    else:
        unique_layers = sorted(df['Layer'].unique())

        for layer in unique_layers:
            subset = df[df['Layer'] == layer]
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))
            sns.set_style("whitegrid")
            
            sns.lineplot(
                data=subset, x='Alpha', y='Mean_Entropy',
                hue='Persona', style='Persona',
                markers=True, dashes=False, linewidth=2.5, palette='viridis',
                ax=axes[0]
            )
            axes[0].set_title(f"Prediction Entropy (Layer {layer})", fontsize=14)
            axes[0].set_ylabel("Entropy ($H_{top4}$)", fontsize=12)
            axes[0].set_xlabel("Steering Intensity ($\\alpha$)", fontsize=12)
            axes[0].set_xticks(target_alphas)

            sns.lineplot(
                data=subset, x='Alpha', y='ECE',
                hue='Persona', style='Persona',
                markers=True, dashes=False, linewidth=2.5, palette='viridis',
                ax=axes[1]
            )
            axes[1].set_title(f"Expected Calibration Error (Layer {layer})", fontsize=14)
            axes[1].set_ylabel("ECE (Lower is better)", fontsize=12)
            axes[1].set_xlabel("Steering Intensity ($\\alpha$)", fontsize=12)
            axes[1].set_xticks(target_alphas)

            plt.tight_layout()
            filename_png = os.path.join(OUTPUT_PLOT_DIR, f"metrics_layer_{layer}.png")
            plt.savefig(filename_png, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Saved: {filename_png}")
else:
    print("No data extracted. Check your paths and FILE_PATTERN.")