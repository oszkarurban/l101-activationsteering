import torch
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer


class QwenActivationExperiment:
    def __init__(self, model_name="Qwen/Qwen3-4B-Instruct-2507"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.pipe = None

    def load_model(self):
        if self.model is not None:
            print("Model already loaded.")
            return

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map="auto",
            dtype=torch.float16,
            trust_remote_code=False,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device_map="auto",
            dtype=torch.float16,
        )
    
    def get_num_layers(self):
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        return self.model.config.num_hidden_layers

