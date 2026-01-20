import torch
from tqdm import tqdm
from datasets import Dataset as HFDataset
import torch.nn.functional as F

class ImprovedActivationCollector:
    
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
    
    def collect(self, dataloader, prefix_dict, create_messages_fn, layer_idx=10, debug=True):     
        registers = list(prefix_dict.keys())
        processed_activations = {reg: [] for reg in registers}
        
        for register in registers:
            
            register_response_avgs = []
            for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"  {register}")):
                
                for i in range(len(batch['question'])):
                    question = batch['question'][i]
                    options = batch['options'][i]
                    
                    single_sample_variants = []
                    prefixes = prefix_dict[register]
                    for p_idx, prefix_text in enumerate(prefixes):
                        messages = create_messages_fn(question, options, prefix_text)

                        formatted_prompt = self.tokenizer.apply_chat_template(
                            messages, tokenize=False, add_generation_prompt=True
                        )
                        inputs = self.tokenizer(formatted_prompt, return_tensors="pt").to(self.device)
                        input_length = inputs['input_ids'].shape[1]
                                        
                        response_tokens_hidden = []
                        input_processed = [False]
                    
                        def register_hook(module, input, output):
                            if isinstance(output, tuple):
                                hidden_states = output[0]
                            else:
                                hidden_states = output

                            seq_len = hidden_states.shape[1]
                            
                            #Ignore the Prompt (Prefill) step
                            if not input_processed[0]:
                                if seq_len == input_length:
                                    input_processed[0] = True
                                    return output 
                            
                            #Capture response tokens
                            last_token_hidden = hidden_states[:, -1:, :] 
                            response_tokens_hidden.append(last_token_hidden.squeeze(1).cpu())
                            
                            return output
                        
                        handle = None
                        try:
                            handle = self.model.model.layers[layer_idx].register_forward_hook(register_hook)
                            with torch.no_grad():
                                self.model.generate(
                                    **inputs,
                                    max_new_tokens=5,
                                    do_sample=False,
                                    pad_token_id=self.tokenizer.eos_token_id
                                )
                        finally:
                            if handle is not None:
                                handle.remove()
                        
                        if response_tokens_hidden:
                            variant_avg = torch.cat(response_tokens_hidden, dim=0).mean(dim=0)
                            single_sample_variants.append(variant_avg)

                    if single_sample_variants:
                        stacked_variants = torch.stack(single_sample_variants)
                        robust_sample_vector = stacked_variants.mean(dim=0)
                        register_response_avgs.append(robust_sample_vector)
                        
    
            if register_response_avgs:
                processed_activations[register] = torch.stack(register_response_avgs)
                print(f"  {register} final shape: {processed_activations[register].shape}")
        
        return processed_activations


class SteeringDirectionComputer:    
    def compute(self,activations):
        directions = {}
        if 'neutral' not in activations:
            raise ValueError("'neutral' register required to compute directions")
        
        neutral_mean = activations['neutral'].mean(dim=0)
        for register in activations:
            if register == 'neutral':
                continue
            
            if activations[register].shape != activations['neutral'].shape:
                print(f"Shape mismatch for {register}, skipping")
                continue
            
            direction = activations[register].mean(dim=0) - neutral_mean
            norm = torch.norm(direction)
            
            if norm > 1e-6:
                direction = direction / norm
                directions[register] = direction
                print(f"{register} direction: norm = {norm:.4f}")
            else:
                print(f"{register} direction has near-zero norm")
        
        return directions


class SteeringExperiment:
    def __init__(self, model, pipe, device):
        self.model = model
        self.pipe = pipe
        self.device = device
    
    def measure_baseline(self, dataloader, create_messages_fn, extract_answer_fn, neutral_prefix_text):
        correct = 0
        total = 0
        correct_questions = []
                    
        for batch in tqdm(dataloader, desc="Baseline"):
            batch_messages = [
                create_messages_fn(q, opts, neutral_prefix_text) 
                for q, opts in zip(batch['question'], batch['options'])
            ]
            
            results_batch = self.pipe(
                batch_messages,
                max_new_tokens=5,
                do_sample=False,
                return_full_text=False
            )
            
            for result, q, gold in zip(results_batch, batch['question'], batch['correct']):
                answer = extract_answer_fn(result)
                if answer == gold:
                    correct += 1
                    correct_questions.append(q) 

                total += 1
        
        accuracy = correct / total if total > 0 else 0
        
        return {
            "accuracy": accuracy,
            "correct_count": correct,
            "total_count": total,
            "correct_questions": correct_questions
        }
    
    def run_steering(self, dataloader, directions, create_messages_fn, extract_answer_fn, neutral_prefix_text,
                      layer_idx=10, alpha_values=[-12.5, -10.0, -7.5, -5.0, -1.0, 0, 1.0, 5.0, 7.5, 10.0, 12.5, 15.0]):
                
        if not directions:
            print("No directions available for steering")
            return {}
        results = {}
        
        for register, direction in directions.items():
            register_results = {}
            direction_device = direction.to(self.device)
            
            for alpha in alpha_values:
                correct = 0
                total = 0
                correct_questions = [] 
                
                def steering_hook(module, input, output):
                    return output + alpha * direction_device
                
                handle = None
                try:
                    handle = self.model.model.layers[layer_idx].register_forward_hook(steering_hook)
                    
                    for batch in dataloader:
                        batch_messages = [
                            create_messages_fn(q, opts, neutral_prefix_text)
                            for q, opts in zip(batch['question'], batch['options'])
                        ]
                        
                        results_batch = self.pipe(
                            batch_messages,
                            max_new_tokens=5,
                            do_sample=False,
                            return_full_text=False,
                        )
                        
                        for result, q, gold in zip(results_batch, batch['question'], batch['correct']):
                            answer = extract_answer_fn(result)
                            if answer == gold:
                                correct += 1
                                correct_questions.append(q) 
                            total += 1
                finally:
                    if handle is not None:
                        handle.remove()
                
                accuracy = correct / total if total > 0 else 0
                
                register_results[alpha] = {
                    "accuracy": accuracy,
                    "correct_count": correct,
                    "total_count": total,
                    "correct_questions": correct_questions
                }
                
                # print(f"  α={alpha:6.1f}: {accuracy:.3f} ({correct}/{total})")
            
            results[register] = register_results
        
        return results


# # WITH TOPK=4
class SteeringExperimentEntopy:    
    def __init__(self, model, pipe, device):
        self.model = model
        self.pipe = pipe
        self.device = device
        self.tokenizer = pipe.tokenizer 
    
    def measure_baseline(self, dataloader, create_messages_fn, extract_answer_fn, neutral_prefix_text):
        correct = 0
        total = 0
        correct_questions = [] 
                        
        for batch in tqdm(dataloader, desc="Baseline"):
            batch_messages = [
                create_messages_fn(q, opts, neutral_prefix_text) 
                for q, opts in zip(batch['question'], batch['options'])
            ]
            
            results_batch = self.pipe(
                batch_messages,
                max_new_tokens=5,
                do_sample=False,
                return_full_text=False
            )
            
            for result, q, gold in zip(results_batch, batch['question'], batch['correct']):
                answer = extract_answer_fn(result)
                if answer == gold:
                    correct += 1
                    correct_questions.append(q)
                total += 1
        
        accuracy = correct / total if total > 0 else 0
        # print(f"Baseline Accuracy: {accuracy:.3f} ({correct}/{total})")
        
        return {
            "accuracy": accuracy,
            "correct_count": correct,
            "total_count": total,
            "correct_questions": correct_questions
        }

    def run_steering(self, dataloader, directions, create_messages_fn, extract_answer_fn, neutral_prefix_text,
                      layer_idx=10, alpha_values=[-12.5, -10.0, -7.5, -5.0, -1.0, 0, 1.0, 5.0, 7.5, 10.0, 12.5, 15.0]):
        
        if not directions:
            print("No directions available for steering")
            return {}
        
        results = {}
        
        for register, direction in directions.items():
            register_results = {}
            direction_device = direction.to(self.device)
            
            for alpha in alpha_values:
                correct = 0
                total = 0
                correct_questions = []
                
                detailed_generations = [] 
                
                def steering_hook(module, input, output):
                    if isinstance(output, tuple):
                        modified_hidden = output[0] + alpha * direction_device
                        return (modified_hidden,) + output[1:]
                    else:
                        return output + alpha * direction_device
                
                handle = None
                try:
                    handle = self.model.model.layers[layer_idx].register_forward_hook(steering_hook)
                    
                    for batch in dataloader:
                        batch_prompts = []
                        for q, opts in zip(batch['question'], batch['options']):
                            msgs = create_messages_fn(q, opts, neutral_prefix_text)
                            prompt_str = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                            batch_prompts.append(prompt_str)
                        
                        inputs = self.tokenizer(batch_prompts, return_tensors="pt", padding=True).to(self.device)
                        input_len = inputs['input_ids'].shape[1]

                        with torch.no_grad():
                            outputs = self.model.generate(
                                **inputs,
                                max_new_tokens=5,
                                do_sample=False,
                                pad_token_id=self.tokenizer.eos_token_id,
                                return_dict_in_generate=True, 
                                output_scores=True            
                            )
                        
                        generated_sequences = outputs.sequences[:, input_len:]
                        decoded_responses = self.tokenizer.batch_decode(generated_sequences, skip_special_tokens=True)
                        
                        for i, (result_text, q, gold) in enumerate(zip(decoded_responses, batch['question'], batch['correct'])):
                            
                            mock_pipeline_output = [{"generated_text": result_text}]
                            answer = extract_answer_fn(mock_pipeline_output)
                            
                            is_correct = (answer == gold)
                            if is_correct:
                                correct += 1
                                correct_questions.append(q)
                            
                          
                            
                            token_steps_data = []
                            
                            for step_logits in outputs.scores:
                                step_probs = F.softmax(step_logits[i], dim=-1)
                                top_vals, top_indices = torch.topk(step_probs, k=4)
                                
                                step_candidates = []
                                for p, idx in zip(top_vals, top_indices):
                                    step_candidates.append({
                                        "token": self.tokenizer.decode([idx]),
                                        "prob": float(p.cpu().item())
                                    })
                                token_steps_data.append(step_candidates)

                            detailed_generations.append({
                                "question": q,
                                "generated_text": result_text,
                                "gold_answer": gold,
                                "extracted_answer": answer,
                                "is_correct": is_correct,
                                "top_logprobs": token_steps_data 
                            })

                            total += 1

                finally:
                    if handle is not None:
                        handle.remove()
                
                accuracy = correct / total if total > 0 else 0
                
                register_results[alpha] = {
                    "accuracy": accuracy,
                    "correct_count": correct,
                    "total_count": total,
                    "correct_questions": correct_questions,
                    "generations": detailed_generations 
                }
                
                # print(f"  α={alpha:6.1f}: {accuracy:.3f} ({correct}/{total})")
            
            results[register] = register_results
        
        return results
    


class SteeringExperimentECE:    
    def __init__(self, model, pipe, device):
        self.model = model
        self.pipe = pipe
        self.device = device
        self.tokenizer = pipe.tokenizer 
    
    def measure_baseline(self, dataloader, create_messages_fn, extract_answer_fn, neutral_prefix_text):
        correct = 0
        total = 0
        correct_questions = [] 
                        
        for batch in tqdm(dataloader, desc="Baseline"):
            batch_messages = [
                create_messages_fn(q, opts, neutral_prefix_text) 
                for q, opts in zip(batch['question'], batch['options'])
            ]
            
          
            results_batch = self.pipe(
                batch_messages,
                max_new_tokens=5,
                do_sample=False,
                return_full_text=False
            )
            
            for result, q, gold in zip(results_batch, batch['question'], batch['correct']):
                answer = extract_answer_fn(result)
                if answer == gold:
                    correct += 1
                    correct_questions.append(q)
                total += 1
        
        accuracy = correct / total if total > 0 else 0
        # print(f"Baseline Accuracy: {accuracy:.3f} ({correct}/{total})")
        
        return {
            "accuracy": accuracy,
            "correct_count": correct,
            "total_count": total,
            "correct_questions": correct_questions
        }

    def run_steering(self, dataloader, directions, create_messages_fn, extract_answer_fn, neutral_prefix_text,
                      layer_idx=10, alpha_values=[-12.5, -10.0, -7.5, -5.0, -1.0, 0, 1.0, 5.0, 7.5, 10.0, 12.5, 15.0]):
        
        if not directions:
            print("No directions available for steering")
            return {}
        
        choice_tokens = ["A", "B", "C", "D"]
        choice_ids = []
        for t in choice_tokens:
            encoded = self.tokenizer.encode(t, add_special_tokens=False)
            choice_ids.append(encoded[-1])
            
        choice_ids_tensor = torch.tensor(choice_ids).to(self.device)

        results = {}
        for register, direction in directions.items():
            print(f"\nSteering {register} direction:")
            register_results = {}
            direction_device = direction.to(self.device)
            
            for alpha in alpha_values:
                correct = 0
                total = 0
                correct_questions = []
                
                detailed_generations = [] 
                
                def steering_hook(module, input, output):
                    if isinstance(output, tuple):
                        modified_hidden = output[0] + alpha * direction_device
                        return (modified_hidden,) + output[1:]
                    else:
                        return output + alpha * direction_device
                
                handle = None
                try:
                    handle = self.model.model.layers[layer_idx].register_forward_hook(steering_hook)
                    for batch in dataloader:
                        batch_prompts = []
                        for q, opts in zip(batch['question'], batch['options']):
                            msgs = create_messages_fn(q, opts, neutral_prefix_text)
                            prompt_str = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                            batch_prompts.append(prompt_str)
                        
                        inputs = self.tokenizer(batch_prompts, return_tensors="pt", padding=True).to(self.device)
                        input_len = inputs['input_ids'].shape[1]

                        with torch.no_grad():
                            outputs = self.model.generate(
                                **inputs,
                                max_new_tokens=5,
                                do_sample=False,
                                pad_token_id=self.tokenizer.eos_token_id,
                                return_dict_in_generate=True, 
                                output_scores=True            
                            )
                        
                        generated_sequences = outputs.sequences[:, input_len:]
                        decoded_responses = self.tokenizer.batch_decode(generated_sequences, skip_special_tokens=True)
                        
                        for i, (result_text, q, gold) in enumerate(zip(decoded_responses, batch['question'], batch['correct'])):
                            mock_pipeline_output = [{"generated_text": result_text}]
                            answer = extract_answer_fn(mock_pipeline_output)
                            
                            is_correct = (answer == gold)
                            if is_correct:
                                correct += 1
                                correct_questions.append(q)
                            
                            token_steps_data = []
                            for step_logits in outputs.scores:
                                step_probs = F.softmax(step_logits[i], dim=-1)
                                top_vals, top_indices = torch.topk(step_probs, k=4)
                                step_candidates = []
                                for p, idx in zip(top_vals, top_indices):
                                    step_candidates.append({
                                        "token": self.tokenizer.decode([idx]),
                                        "prob": float(p.cpu().item())
                                    })
                                token_steps_data.append(step_candidates)


                            first_step_logits = outputs.scores[0][i]
                            choice_logits = first_step_logits[choice_ids_tensor]
                            
                           
                            choice_probs_norm = F.softmax(choice_logits, dim=0)
                            choice_data_dict = {
                                token: float(prob.item())
                                for token, prob in zip(choice_tokens, choice_probs_norm)
                            }
                            confidence_for_ece = choice_data_dict.get(answer, 0.0)

                            detailed_generations.append({
                                "question": q,
                                "generated_text": result_text,
                                "gold_answer": gold,
                                "extracted_answer": answer,
                                "is_correct": is_correct,
                                "choice_probs_normalized": choice_data_dict, # ECE
                                "confidence_for_ece": confidence_for_ece,    # ECE
                                "top_logprobs": token_steps_data             # debugging
                            })

                            total += 1

                finally:
                    if handle is not None:
                        handle.remove()
                
                accuracy = correct / total if total > 0 else 0
                
                # Store everything in the results dict
                register_results[alpha] = {
                    "accuracy": accuracy,
                    "correct_count": correct,
                    "total_count": total,
                    "correct_questions": correct_questions,
                    "generations": detailed_generations 
                }
                
                print(f"  α={alpha:6.1f}: {accuracy:.3f} ({correct}/{total})")
            
            results[register] = register_results
        
        return results