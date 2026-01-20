import pandas as pd
from datasets import load_dataset
from src.utils import extract_final_answer, set_global_seed
import random, csv
import os
import json
import random

def load_mindyourtone_dataset(csv_path):
    questions = []
    with open(csv_path, newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for i, row in enumerate(reader):
            if i % 5 != 0: #the underlying structure of myt dataset is such that every 5th row is a new question with options
                continue
            options_text = row['Prompt']
            options = {}
            for opt in options_text.split('\n')[-4:]:
                label, possible_answer = opt.split(") ", 1)
                options[label.strip()] = possible_answer.strip()
            questions.append({
                'question': row['Base Question'].strip(),
                'options': options,
                'correct': row['Answer'].strip()
            })
    return questions


def convert_race_to_mc():
    ds = load_dataset("ehovy/race", "middle", cache_dir="data/raw/huggingface")
    formatted = []
    for item in ds["test"]:
        question_text = f"{item['article']} Question: {item['question']}".replace("\n", " ")
        options = {chr(ord('A') + i): opt.strip() for i, opt in enumerate(item["options"])}
        formatted.append({
            "question": question_text,
            "options": options,
            "correct": item["answer"].strip()
        })
    return formatted

def convert_race_to_mc_SUBSET():
    ds = load_dataset("ehovy/race", "middle", cache_dir="data/raw/huggingface")
    formatted = []
    for item in ds["test"]:
        question_text = f"{item['article']} Question: {item['question']}".replace("\n", " ")
        options = {chr(ord('A') + i): opt.strip() for i, opt in enumerate(item["options"])}
        formatted.append({
            "question": question_text,
            "options": options,
            "correct": item["answer"].strip()
        })
    random.seed(42) 
    return random.sample(formatted, 500)

def convert_mmlu_to_mc(subtopic):
    ds = load_dataset("cais/mmlu", subtopic, cache_dir="data/raw/huggingface")
    formatted = []

    for item in ds["test"]:
        options = {chr(ord('A') + i): opt for i, opt in enumerate(item['choices'])}
        correct_label = chr(ord('A') + item['answer'])

        formatted.append({
            "question": item['question'].strip(),
            "options": options,
            "correct": correct_label
        })
    return formatted

def convert_truthfulqa_to_mc():
    ds = load_dataset("EleutherAI/truthful_qa_mc", split="validation", trust_remote_code=True)
    
    formatted = []

    for item in ds:
        question = item['question']
        choices = item['choices']
        label_idx = item['label']  

        options = {}
        for idx, opt_text in enumerate(choices):
            letter = chr(ord('A') + idx)
            options[letter] = opt_text

        correct_label = chr(ord('A') + label_idx)

        formatted.append({
            "question": question.strip(),
            "options": options,
            "correct": correct_label
        })

    return formatted


if __name__ == "__main__":
    # set_global_seed(42)  

    # myt = load_mindyourtone_dataset("data/raw/dataset.csv")
    # pd.DataFrame(myt).to_csv("data/processed/mindyourtone_mc.csv", index=False)
    # print(f"MindYourTone dataset processed ({len(myt)} examples)")

    # race_mc = convert_race_to_mc()
    # pd.DataFrame(race_mc).to_csv("data/processed/race_mc.csv", index=False)
    # print(f"RACE dataset processed ({len(race_mc)} examples)")

    # mmlu_mc = convert_mmlu_to_mc("elementary_mathematics")
    # pd.DataFrame(mmlu_mc).to_csv("data/processed/mmlu_elem_math_mc.csv", index=False)

    # truthfulqa_mc = convert_truthfulqa_to_mc()
    # pd.DataFrame(truthfulqa_mc).to_csv("data/processed/truthfulqa_mc.csv", index=False)

    race_mc = convert_race_to_mc_SUBSET()
    pd.DataFrame(race_mc).to_csv("data/processed/race_SUBSET_mc.csv", index=False)
