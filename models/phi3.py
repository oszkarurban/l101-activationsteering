import torch
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer

class Phi3ActivationExperiment:
    def __init__(self, model_name="microsoft/Phi-3-mini-4k-instruct"):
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
            trust_remote_code=False,
            dtype=torch.float16,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device_map="auto",
        )
    
    def get_num_layers(self):
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        return self.model.config.num_hidden_layers
