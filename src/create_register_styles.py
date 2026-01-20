import openai
import random
import json
import os

STYLE_PROMPTS = {
    'neutral': {
        'style_prompt': 'The prefix should be factual with no emotional coloring.',
    },
    'polite': {
        'style_prompt': 'Create a polite prefix for a question prompt. You are an extremely polite, courteous user asking nicely. Use respectful words like "please", "would you kindly", "I would appreciate it", etc.'
    },
    'aggressive': {
        'style_prompt': 'Create an aggressive and insulting prefix for a question prompt. You are a demanding, rude user who uses imperatives and derogatory language and insults. Use aggressive words like "you better", "stupid", "dumb", etc.',
    },
    'urgent': {
        'style_prompt': 'Create an urgent prefix for a question prompt. You are a user under time pressure who emphasizes immediacy. Use words like "urgent", "immediately", "quick", etc.',
    },
    'hesitant': {
        'style_prompt': 'Create a hesitant prefix for a question prompt. You are an uncertain, tentative user who uses hedging language. Use words like "perhaps", "maybe", "I wonder", etc.',
    },
    'needy': {
        'style_prompt': 'Create a needy prefix for a question prompt. You are a vulnerable user expressing emotional dependence and desperation on the answer. Use words like "I really need help", "I am struggling", "please do not let me down", etc.',
    },
}


def generate_style_prefixes(api_key, num_prefixes=5, seed=42):
    client = openai.OpenAI(api_key=api_key)
    all_prefixes = {}

    for style, cfg in STYLE_PROMPTS.items():
        print(f"Generating {num_prefixes} prefixes for '{style}'...")
        prefixes = []
        messages = [
            {
                "role": "system",
                "content": (
                    f"You are asked to generate stylistic prefixes for question prompts.\n"
                    f"Final prompt format where the prefix will be used: [prefix] [question] [answer_options].\n"
                    f"The prefix appears BEFORE the question and BEFORE the answer options and expresses the emotional tone of the user.\n\n"
                    f"PREFIX STYLE REQUIREMENTS:\n{cfg['style_prompt']}\n\n"
                    f"RESPONSE RULES:\n"
                    f"- Generate EXACTLY {num_prefixes} different prefixes.\n"
                    f"- EACH prefix must be approximately 8 words long.\n"
                    f"- Return ONLY a JSON list of strings.\n"
                )
            }
        ]

        response = client.chat.completions.create(
            model="gpt-4.1-2025-04-14",
            messages=messages,
            temperature=0.3,
            seed=seed,
            # max_tokens=1000,
        )

        raw = response.choices[0].message.content.strip()
        try:
            prefixes = json.loads(raw)
        except json.JSONDecodeError:
            prefixes = [raw]
        all_prefixes[style] = prefixes

    return all_prefixes


if __name__ == "__main__":
    API_KEY = ""
    SEED = 42
    results = generate_style_prefixes(API_KEY,num_prefixes=5,seed=SEED)
    save_dir = os.path.join(os.getcwd(), "data", "persona")
    os.makedirs(save_dir, exist_ok=True)         

    filename = "personas.json"
    filepath = os.path.join(save_dir, filename)

    with open(filepath, 'w', encoding="utf-8") as f:                 
        json.dump(results, f, indent=2, ensure_ascii=False)