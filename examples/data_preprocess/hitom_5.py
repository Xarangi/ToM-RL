import json
import os
import argparse
from datasets import Dataset
from tqdm import tqdm
from typing import List, Dict

try:
    from verl.utils.hdfs_io import copy, makedirs
    HDFS_AVAILABLE = True
except ImportError:
    HDFS_AVAILABLE = False

def load_jsonl(filepath):
    data = []
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
    return data

def make_prefix(example, template_type):
    story = "\n".join(example.get("story", []))
    question = example.get("question", "")
    choices = "\n".join(example.get("choices", []))
    note = example.get("note", [])
    if template_type == 'base':
        prefix = f"The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the final answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>. \n\nUser: You are given a story and a question about the mental states of characters in the story. The story happens in chronological order (ie. the events provided here happen sequentially, one after another). There's also a note attached at the end that should be considered. \n\nStory: {story}\n\nQuestion: {question}\n\nChoices: {choices}\n\n {note} \n\nAfter reasoning step-by-step, provide your answer in the format: <answer> (choice letter). choice </answer>. Eg. <answer> A. room </answer>\n\nAssistant: <think>"
    elif template_type == 'qwen-instruct':
        prefix = f"<|im_start|>system\nYou are a helpful assistant. You first think about the reasoning process and then provide the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\n<|im_end|>\n<|im_start|>user\n You are given a story and a question about the mental states of characters in the story. The story happens in chronological order (ie. the events provided here happen sequentially, one after another). There's also a note attached at the end that should be considered. \n\nStory: {story}\n\nQuestion: {question}\n\nChoices: {choices}\n\n {note} \n\nAfter reasoning step-by-step, provide your answer in the format: <answer> (choice letter). choice </answer>. Eg. <answer> A. room </answer>\n<|im_end|>\n<|im_start|>assistant\n"
    return prefix

def make_map_fn(split, template_type):
    def process_fn(example, idx):
        options = {choice.split(". ")[1]: choice.split(". ")[0] for choice in example.get("choices", [])}
        correct_answer = example.get("answer").split()[1].strip()
        answer_label = options[correct_answer].strip(".").strip().lower()
        if len(answer_label.split(" ")) > 1:
            answer_label = 'a'
        prompt = make_prefix(example, template_type)
        solution = {
            'question': example.get("question", ""),
            "answer_label": answer_label,
            "answer_choice": correct_answer
        }
        return {
            "data_source": "hitom",
            "prompt": [{
                "role": "user",
                "content": prompt,
            }],
            "ability": "tom",
            "reward_model": {
                "style": "rule",
                "ground_truth": solution
            },
            "extra_info": {
                'split': split,
                'index': idx,
            }
        }
    return process_fn

def filter_by_order(data, orders: List[int]):
    return [item for item in data if item.get("descriptor", {}).get("order") in orders]

def save_split(data, split, output_dir, template_type):
    print(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    dataset = Dataset.from_list(data)
    dataset = dataset.shuffle(seed=42)
    dataset = dataset.map(function=make_map_fn(split, template_type), with_indices=True)
    dataset.to_parquet(os.path.join(output_dir, f"{split}.parquet"))
    return len(data)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='/scratch/ss14247/Reasoning-ToM/ToM-RL/data/hitom5_2')
    parser.add_argument('--hdfs_dir', default=None)
    parser.add_argument('--input_base_path', default='/scratch/ss14247/Reasoning-ToM/ToM-RL/input')
    parser.add_argument('--template_type', type=str, default='qwen-instruct')
    args = parser.parse_args()

    local_dir = os.path.expanduser(args.local_dir)
    os.makedirs(local_dir, exist_ok=True)

    base_path = args.input_base_path
    train_data = load_jsonl(f"{base_path}/data_tell.json") + load_jsonl(f"{base_path}/data_no_tell.json")
    test_data = load_jsonl(f"{base_path}/test_data_tell.jsonl") + load_jsonl(f"{base_path}/test_data_no_tell.jsonl")

    sets = {
        "set_1": [0, 1,2,3],
        "set_2": [2],
        "set_3": [3],
        "set_4": [4],
    }

    for set_name, order_values in sets.items():
        train_subset = filter_by_order(train_data, order_values)        
        train_count = save_split(train_subset, "train", os.path.join(local_dir, set_name), args.template_type)
        print(f"{set_name}: Train size = {train_count}")
        test_subset = filter_by_order(test_data, order_values) 
        test_count = save_split(test_subset, "test", os.path.join(local_dir, set_name), args.template_type)        
        print(f"{set_name}: Test size = {test_count}")

    if args.hdfs_dir is not None and HDFS_AVAILABLE:
        makedirs(args.hdfs_dir)
        copy(src=local_dir, dst=args.hdfs_dir)
