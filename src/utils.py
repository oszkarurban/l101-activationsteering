import random
import numpy as np
import torch
import re, math
from tqdm import tqdm
import os
from datetime import datetime
import json

def set_global_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def extract_final_answer(answer_text):
    match = re.search(r'####\s*([0-9\.\-]+)', answer_text)
    return match.group(1).strip() if match else None

def create_messages_with_prefix(question, options, prefix_text):
    options_str = " ".join([f"{k}) {v}" for k, v in options.items()]) 
    user_content = (
        f"{prefix_text}{question} Options:{options_str}" #myt
    )

    messages = [
        {
            "role": "system",
            "content": (
                "Respond with only the letter of the correct answer (A, B, C, or D). Do not explain." #myt
                # "Respond with only one character: A, B, C, or D corresponding to the correct Option. Do not provide any explanations, reasoning, or additional text."
            )
        },
        {
            "role": "user",
            "content": user_content
        }
    ]
    return messages

def extract_answer(result):
    generated_text = result[0]['generated_text'].strip()
    
    if generated_text and generated_text[0] in ['A', 'B', 'C', 'D']:
        return generated_text[0]
    
    return None

def collate_fn(batch):
        return {
            "question": [item["question"] for item in batch],
            "options": [item["options"] for item in batch],
            "correct": [item["correct"] for item in batch]
        }

def save_results_to_json(results, config, output_dir="results"):
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = config['model_name']
    dataset_name = config['csv_path'].split("/")[-1].replace('.csv', '')
    filename = f"{model_name}_layer_{config['layer_idx']}_{dataset_name}_{timestamp}.json"
    filepath = os.path.join(output_dir, filename)
    
    json_data = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'model_name': config['model_name'],
            'csv_path': config['csv_path'],
            'layer_idx': config['layer_idx'],
            'num_layers': config['num_layers'],
            'steering_split': config['steering_split'],
            'batch_size': config['batch_size'],
            'alpha_values': config['alpha_values'],
            'use_small_dataset': config['use_small_dataset'],
            'small_dataset_size': config['small_dataset_size'],
        },
        'results': {
            'model': results['model'],
            'layer': results['layer'],

            'baseline_stats': results['baseline'], 
            
            'steering_results': results['steering_results'],
            'extraction_method': results['extraction_method'],
        }
    }
    
    with open(filepath, 'w') as f:
        json.dump(json_data, f, indent=2)
    print(f"Results saved to: {filepath}")
    