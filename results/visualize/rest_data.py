import json
import glob
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D


# MODEL_NAME = "Phi-3"
# LAYERS_TO_INCLUDE = [9,10,11,12,13,14]
# DATASET_PATHS = {
#     "MMLU Math": "results/mmlu_elem_math_mc/phi3/",  
#     "TruthfulQA": "results/truthfulqa_mc/phi3/",
#     "RACE": "results/race_SUBSET_mc/phi3/",
#     # "Mind Your Tone": "results/mindyourtone_mc/phi3/"
# }


# MODEL_NAME = "Qwen"
# LAYERS_TO_INCLUDE = [11,12,13,14,15,16]
# DATASET_PATHS = {
#     "MMLU Math": "results/mmlu_elem_math_mc/qwen/",  
#     "TruthfulQA": "results/truthfulqa_mc/qwen/",
#     "RACE": "results/race_SUBSET_mc/qwen/",
#     # "Mind Your Tone": "results/mindyourtone_mc/qwen/"
# }

MODEL_NAME = "Olmo"
LAYERS_TO_INCLUDE = [7,8,9,10,11,12]
DATASET_PATHS = {
    "MMLU Math": "results/mmlu_elem_math_mc/olmo/",  
    "TruthfulQA": "results/truthfulqa_mc/olmo/",
    "RACE": "results/race_SUBSET_mc/olmo/",
    # "Mind Your Tone": "results/mindyourtone_mc/olmo/"
    
}

OUTPUT_DIR = "paper_figures/best_performance_graphs"

PERSONA_MARKERS = {
    "polite": "o",      
    "urgent": "X",      
    "insulting": "v",   
    "admiration": "^",  
    "nervous": "s",     
    "neutral": "P",     
    "not_urgent": "D"   
}


def get_best_accuracy_and_persona(json_path):
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        layer_idx = data['results']['layer']
        baseline = data['results']['baseline_stats']['accuracy']
        steering_results = data['results'].get('steering_results', {})
        
        max_acc = -1.0
        best_persona = "None"
        
        for persona, alpha_dict in steering_results.items():
            for alpha, stats in alpha_dict.items():
                acc = stats.get('accuracy', 0)
                
                if acc > max_acc:
                    max_acc = acc
                    best_persona = persona
        
        if max_acc == -1.0:
            max_acc = baseline
            best_persona = "None"

        return layer_idx, baseline, max_acc, best_persona

    except Exception as e:
        print(f"Error reading {json_path}: {e}")
        return None

def process_dataset(name, folder_path):
    pattern = os.path.join(folder_path, "*_layer_*.json")
    files = glob.glob(pattern)
    
    records = []
    for f in files:
        result = get_best_accuracy_and_persona(f)
        if result:
            layer, base, best, persona = result
            
            records.append({
                "Dataset": name,
                "Layer": int(layer),
                "Accuracy": best,
                "Type": "Best Steered",
                "Winning_Persona": persona 
            })
            
            records.append({
                "Dataset": name,
                "Layer": int(layer),
                "Accuracy": base,
                "Type": "Baseline",
                "Winning_Persona": None 
            })
            
    return pd.DataFrame(records)


all_dfs = []
for ds_name, ds_path in DATASET_PATHS.items():
    df = process_dataset(ds_name, ds_path)
    if df is not None and not df.empty:
        all_dfs.append(df)

if not all_dfs:
    print("No data found check paths.")
    exit()

final_df = pd.concat(all_dfs, ignore_index=True)

if LAYERS_TO_INCLUDE:
    final_df = final_df[final_df['Layer'].isin(LAYERS_TO_INCLUDE)]

final_df.sort_values(by=["Dataset", "Layer"], inplace=True)

csv_path = f"{OUTPUT_DIR}/{MODEL_NAME}_winning_personas.csv"
os.makedirs(OUTPUT_DIR, exist_ok=True)
final_df[final_df["Type"] == "Best Steered"].to_csv(csv_path, index=False)
print(f"Saved winning persona data to: {csv_path}")

plt.figure(figsize=(10, 7)) 
sns.set_style("whitegrid")

datasets = final_df["Dataset"].unique()
colors = sns.color_palette("husl", len(datasets))

personas_plotted = set()

for i, ds_name in enumerate(datasets):
    ds_data = final_df[final_df["Dataset"] == ds_name]
    
    best_df = ds_data[ds_data["Type"] == "Best Steered"].copy()
    base_df = ds_data[ds_data["Type"] == "Baseline"].copy()
    
    merged = pd.merge(
        best_df, 
        base_df[['Layer', 'Accuracy']], 
        on='Layer', 
        suffixes=('_best', '_base')
    )
    
    merged['improvement'] = merged['Accuracy_best'] - merged['Accuracy_base']
    
    plt.plot(best_df["Layer"], best_df["Accuracy"], 
             color=colors[i], label=ds_name, linewidth=2, alpha=0.7, 
             marker='.', markersize=5) 
    
    if not base_df.empty:
        baseline_val = base_df["Accuracy"].mean()
        plt.axhline(y=baseline_val, color=colors[i], linestyle='--',  linewidth=2, alpha=0.8)

    if not merged.empty:
        best_row_idx = merged['improvement'].idxmax()
        peak_row = merged.loc[best_row_idx]
        
        peak_layer = peak_row['Layer']
        peak_acc = peak_row['Accuracy_best']
        peak_persona = peak_row['Winning_Persona']
        
        if peak_persona and peak_persona != "None":
            personas_plotted.add(peak_persona)
            
            marker = PERSONA_MARKERS.get(peak_persona, 'o')
            
            plt.scatter(
                [peak_layer], [peak_acc], 
                color=colors[i], 
                marker=marker, 
                s=100,           
                zorder=10,       
                edgecolors='black', 
                linewidth=1.5
            )


legend1 = plt.legend(
    loc='upper left', 
    bbox_to_anchor=(1.02, 1), 
    title="Datasets", 
    borderaxespad=0.
)
plt.gca().add_artist(legend1)

persona_handles = []
for p_name in sorted(PERSONA_MARKERS.keys()):
    
    if p_name in personas_plotted:
        p_marker = PERSONA_MARKERS[p_name]
        handle = Line2D([0], [0], marker=p_marker, color='w', label=p_name,
                        markerfacecolor='gray', markersize=10, markeredgecolor='black')
    else:
        handle = Line2D([0], [0], marker=None, linestyle='None', label=p_name)
        
    persona_handles.append(handle)

if persona_handles:
    plt.legend(
        handles=persona_handles, 
        loc='upper left', 
        bbox_to_anchor=(1.02, 0.6), 
        title="Persona Styles", 
        borderaxespad=0.
    )

plt.title(f"{MODEL_NAME}: Best Accuracy Improvement", fontsize=16)
plt.xlabel("Layer Index", fontsize=14)
plt.ylabel("Accuracy", fontsize=14)

plt.tight_layout()

filename = f"{OUTPUT_DIR}/{MODEL_NAME}_peak_improvement_personas.png"
plt.savefig(filename, bbox_inches='tight')
print(f"saved to: {filename}")
