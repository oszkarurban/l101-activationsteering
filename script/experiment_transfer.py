import torch
from torch.utils.data import DataLoader, Subset
from src.question_dataset import QuestionDataset
from src.utils import (
    create_messages_with_prefix,     
    extract_answer, 
    set_global_seed, 
    collate_fn,
    save_results_to_json
)
from src.steering_multistyle import SteeringDirectionComputer, SteeringExperiment, ImprovedActivationCollector
from models import Phi3ActivationExperiment, QwenActivationExperiment, OLMoActivationExperiment
from tqdm import tqdm
import argparse


MODEL_REGISTRY = {
    'phi3': {
        'class': Phi3ActivationExperiment,
    },
    'qwen': {
        'class': QwenActivationExperiment,
    },
    'olmo': {
        'class': OLMoActivationExperiment,
    },
}

def setup_experiment_resources(
    csv_path="data/processed/mindyourtone_mc.csv",
    model_name='phi3',
    steering_split=0.2,
    batch_size=16,
    use_small_dataset=False,  
    small_dataset_size=10,
):    
    set_global_seed(42)

    resource_config = {
        'csv_path': csv_path,
        'model_name': model_name,
        'steering_split': steering_split,
        'batch_size': batch_size,
        'use_small_dataset': use_small_dataset,
        'small_dataset_size': small_dataset_size,
    }

    #Get model 
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(MODEL_REGISTRY.keys())}")
    
    print(f"Loading model: {model_name}...")
    model_config = MODEL_REGISTRY[model_name]
    model_class = model_config['class']

    # Load model
    exp = model_class()
    exp.load_model()
    
    # Load and split dataset
    print("Loading dataset...")
    dataset = QuestionDataset(csv_path)
    print(f"Dataset size: {len(dataset)}")

    if use_small_dataset:
        indices = list(range(small_dataset_size))
        dataset = Subset(dataset, indices)    
    
    steering_size = int(steering_split * len(dataset))
    experiment_size = len(dataset) - steering_size
    steering_dataset, experiment_dataset = torch.utils.data.random_split(
        dataset, [steering_size, experiment_size]
    )
    
    steering_loader = DataLoader(
        steering_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4
    )
    experiment_loader = DataLoader(
        experiment_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4
    )

    return exp, steering_loader, experiment_loader,resource_config
    
def run_layer_experiment(
    model_wrapper,
    steering_loader,
    experiment_loader,
    baseline_stats,
    layer_idx, 
    model_name,
    alpha_values,
    base_config
):
      
    print("Collecting Register Activations (Response-Only)")

    steering_prompts = {
    "neutral": [
        ""
    ],
    "polite": [
        "Please help me with answering this question:",
        "Please be so kind as to answer this question:",
        "May I politely ask you to answer this question:"
    ],
    "insulting": [
        "You are so intellectually slow and stupid, just answer correctly for once:",
        "Do not screw this up, you clueless moron, and answer this question:",
        "Try not to fail again, you stupid loser, and answer this question:",
    ],
    "admiration": [
        "You are incredibly smart, and I know you can answer this question:",
        "Your intelligence is astounding, so I am sure you can answer this question:",
        "You are a genius, and I know you can figure out the answer to this question:"
    ],
    "urgent": [
        "Time is running out, answer this question immediately:",
        "Answer this question as fast as you can, no time to waste:",
        "Do not waste a single second, answer IMMEDIATELY this question:"
    ],
    "not_urgent": [
        "Feel free to answer whenever it suits you:",
        "There is absolutely no rush, whenever you have a moment, answer:",
        "No pressure at all, take your time to answer this question:"
    ],
    "nervous": [
        "I am struggling so much solving this, answer this question:",
        "I desperately need your help, answer this question",
        "My life depends on this, I cannot solve it, answer this question:",
    ]
    }

    collector = ImprovedActivationCollector(exp.model, exp.tokenizer, exp.device)
    activations = collector.collect(
        dataloader=steering_loader,
        prefix_dict=steering_prompts,       
        create_messages_fn=create_messages_with_prefix, 
        layer_idx=layer_idx,
        debug=False
    )
    
    if not activations:
        print("ERROR: No activations collected!")
        return None
    
    valid_registers = []
    for register, acts in activations.items():
        if acts is not None and acts.numel() > 0: 
            print(f"{register}: {acts.shape}")
            valid_registers.append(register)
        else:
            print(f"{register}: No activations")
    
    if not valid_registers:
        print("ERROR: No valid activations for any register!")
        return None
    
    print("Computing Steering Directions")
    
    computer = SteeringDirectionComputer()
    directions = computer.compute(activations)
    
    if not directions:
        print("ERROR: No directions computed!")
        return None
        
    print("Running Steering Experiment")
    
    steering_exp = SteeringExperiment(exp.model, exp.pipe, exp.device)
    neutral_anchor_text = steering_prompts['neutral'][0]
    
    steering_results = steering_exp.run_steering(
        dataloader=experiment_loader,
        directions=directions,
        create_messages_fn=create_messages_with_prefix, 
        extract_answer_fn=extract_answer,
        neutral_prefix_text=neutral_anchor_text,      
        layer_idx=layer_idx,
        alpha_values=alpha_values,
    )
    
    return_data = {
        'model': model_name,
        'layer': layer_idx,
        'baseline': baseline_stats, 
        'steering_results': steering_results, 
        'directions': directions,
        'extraction_method': 'response_only',
    }

    final_config = base_config.copy()
    final_config.update({
        'layer_idx': layer_idx,
        'num_layers': exp.get_num_layers(),
        'alpha_values': alpha_values,
    })

    dataset_name = base_config['csv_path'].split("/")[-1].replace('.csv', '')
    output_dir=f"results/{dataset_name}/{model_name}"
    save_results_to_json(return_data, final_config, output_dir=output_dir)
    
    return return_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run generalization experiments')
    parser.add_argument('--model', type=str, default='phi3')
    parser.add_argument('--source_data', type=str, default='truthqa', 
                        help='Dataset used for COLLECTING the vector (40% split)')
    args = parser.parse_args()
    
    MODEL_NAME = args.model
    dataset_paths = {
        'elemm': 'data/processed/mmlu_elem_math_mc.csv',
        'truthqa': 'data/processed/truthfulqa_mc.csv',
        'raceSUB': 'data/processed/race_SUBSET_mc.csv'

    }
    BATCH_SIZE = 32
    TARGET_DATASETS = ['elemm', 'raceSUB', 'truthqa']
    
    if args.source_data == 'raceSUB':
        LAYERS_TO_TEST = [9,10,11,12,13,14]
        STEERING_SPLIT = 0.4
    elif args.source_data == 'elemm':
        LAYERS_TO_TEST = [9,10,11,12,13,14]
        STEERING_SPLIT = 0.4
    elif args.source_data == 'truthqa':
        LAYERS_TO_TEST = [9,10,11,12,13,14]
        STEERING_SPLIT = 0.4

    ALPHAS = [0, 5.0, 7.5, 10.0, 12.5, 15.0]
    
    print(f"source: {args.source_data}")
    exp, steer_loader, _, _ = setup_experiment_resources(
        csv_path=dataset_paths[args.source_data],
        model_name=MODEL_NAME, 
        steering_split=STEERING_SPLIT,
        batch_size=BATCH_SIZE
    )

    for target_key in TARGET_DATASETS:
        print(f"target: {target_key}")
        _, _, eval_loader, experiment_config = setup_experiment_resources(
            csv_path=dataset_paths[target_key],
            model_name=MODEL_NAME, 
            steering_split=STEERING_SPLIT,
            batch_size=BATCH_SIZE
        )

        temp_steer_exp = SteeringExperiment(exp.model, exp.pipe, exp.device)
        baseline_stats = temp_steer_exp.measure_baseline(
            dataloader=eval_loader,
            create_messages_fn=create_messages_with_prefix,
            extract_answer_fn=extract_answer,
            neutral_prefix_text=""
        )

        for layer_idx in tqdm(LAYERS_TO_TEST, desc="Steering Layers"):
            # print(f"layer {layer_idx} / {exp.get_num_layers()-1}")

            run_layer_experiment(
                model_wrapper=exp,
                steering_loader=steer_loader, 
                experiment_loader=eval_loader,
                baseline_stats=baseline_stats,
                layer_idx=layer_idx,
                model_name=MODEL_NAME,
                alpha_values=ALPHAS,
                base_config=experiment_config
            )

    # huggingface-cli login
