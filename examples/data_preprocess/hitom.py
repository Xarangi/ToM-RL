"""
Preprocess dataset for Hi-ToM task - Theory of Mind questions about characters in stories
"""

import json
import os
import argparse
from datasets import Dataset
from tqdm import tqdm
from typing import List, Dict

# Try to import HDFS utilities
try:
    from verl.utils.hdfs_io import copy, makedirs
    HDFS_AVAILABLE = True
except ImportError:
    HDFS_AVAILABLE = False

def load_jsonl(filepath):
    """Load data from a jsonl file."""
    data = []
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
    return data

def make_prefix(example, template_type, reasoning):
    story = "\n".join(example.get("story", []))
    question = example.get("question", "")
    choices = "\n".join(example.get("choices", []))
    note = example.get("note",[])
    if template_type == 'base':
        prefix = f"The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the final answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>. \n\nUser: You are given a story and a question about the mental states of characters in the story. The story happens in chronological order (ie. the events provided here happen sequentially, one after another). There's also a note attached at the end that should be considered. \n\nStory: {story}\n\nQuestion: {question}\n\nChoices: {choices}\n\n {note} \n\nAfter reasoning step-by-step, provide your answer in the format: <answer> (choice letter). choice </answer>. Eg. <answer> A. room </answer>\n\nAssistant: <think>"

    elif template_type == 'qwen-instruct':
        if reasoning:
            prefix = f"<|im_start|>system\nYou are a theory-of-mind reasoning agent. You first think about the reasoning process and then provide the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\n Additionally, you should simulate the perspective of other agents and account for it, to better conduct social reasoning and interactions. To simulate the perspective of an agent A, you must list the events that A knows enclosed within <perspective> tags: <perspective: A> perspective of agent </perspective>. You can also simulate perspectives recursively: If you've already simulated A's perspective within perspective tags, then you can simulate A's perspective of B's perspective (list of events B knows from A's perspective) like: <perspective: A->B> perspective of agent B from A's perspective. </perspective> <|im_end|>\n<|im_start|>user\n You are given a story and a question about the mental states of characters in the story. The story happens in chronological order (ie. the events provided here happen sequentially, one after another). There's also a note attached at the end that should be considered. \n\nStory: {story}\n\nQuestion: {question}\n\nChoices: {choices}\n\n {note} \n\nAfter reasoning step-by-step, provide your answer in the format: <answer> (choice letter). choice </answer>. Eg. <answer> A. room </answer>\n<|im_end|>\n<|im_start|>assistant\n<think>"
        else:
            prefix = f"<|im_start|>system\nYou are a helpful assistant. You first think about the reasoning process and then provide the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\n<|im_end|>\n<|im_start|>user\n You are given a story and a question about the mental states of characters in the story. The story happens in chronological order (ie. the events provided here happen sequentially, one after another). There's also a note attached at the end that should be considered. \n\nStory: {story}\n\nQuestion: {question}\n\nChoices: {choices}\n\n {note} \n\nAfter reasoning step-by-step, provide your answer in the format: <answer> (choice letter). choice </answer>. Eg. <answer> A. room </answer>\n<|im_end|>\n<|im_start|>assistant\n<think>"
    
    elif template_type == 'deepseek-instruct':
        prefix = f"<｜begin▁of▁sentence｜><｜User｜>\nYou are a helpful assistant. You first think about the reasoning process and then provide the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\nYou are given a story and a question about the mental states of characters in the story. The story happens in chronological order (ie. the events provided here happen sequentially, one after another). There's also a note attached at the end that should be considered. \n\nStory: {story}\n\nQuestion: {question}\n\nChoices: {choices}\n\n {note} \n\nAfter reasoning step-by-step, provide your answer in the format: <answer> (choice letter). choice </answer>. Eg. <answer> A. room </answer>\n<｜Assistant｜><think>"
    return prefix


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='/scratch/ss14247/Reasoning-ToM/ToM-RL/data/hitom-deepseek')
    parser.add_argument('--hdfs_dir', default=None)
    parser.add_argument('--input_base_path', default='/scratch/ss14247/Reasoning-ToM/TinyZero/input')
    parser.add_argument('--reasoning', default=False)
    parser.add_argument('--template_type', type=str, default='deepseek-instruct')

    
    args = parser.parse_args()
    
    # Ensure local directory exists
    local_dir = os.path.expanduser(args.local_dir)
    os.makedirs(local_dir, exist_ok=True)
    
    base_path = args.input_base_path
    def make_map_fn(split):
        def process_fn(example, idx):
            options = {choice.split(". ")[1]: choice.split(". ")[0] for choice in example.get("choices", [])}
            correct_answer = example.get("answer").split()[1].strip()
            answer_label = options[correct_answer].strip(".").strip().lower()
            if len(answer_label.split(" ")) > 1:
                answer_label = 'a'
            # Get prompt using make_prefix
            prompt = make_prefix(example, args.template_type, args.reasoning)
            solution = {
                    'question': example.get("question",""),
                    "answer_label": answer_label,
                    "answer_choice": correct_answer
                }
            data = {
                "data_source": "hitom",
                "prompt": [{
                    "role": "user",
                    "content": prompt,
                }],
                "ability": "tom",  # Theory of Mind
                "reward_model": {
                    "style": "rule",
                    "ground_truth": solution
                },
                "extra_info": {
                    'split': split,
                    'index': idx,
                }
            }
            
            return data
        return process_fn
    # Load training data
    train_tell = load_jsonl(f"{base_path}/data_tell.json")
    train_no_tell = load_jsonl(f"{base_path}/data_no_tell.json")
    train_data = train_tell + train_no_tell
    
    # Load test data
    test_tell = load_jsonl(f"{base_path}/test_data_tell.jsonl")
    test_no_tell = load_jsonl(f"{base_path}/test_data_no_tell.jsonl")
    test_data = test_tell + test_no_tell
    
    # Create Dataset objects
    train_dataset = Dataset.from_list(train_data)
    test_dataset = Dataset.from_list(test_data)
    train_dataset = train_dataset.shuffle(seed=42)    
    test_dataset = test_dataset.shuffle(seed=42)

    # Apply mapping functions
    train_dataset = train_dataset.map(function=make_map_fn('train'), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn('test'), with_indices=True)
    
    # Save datasets
    train_dataset.to_parquet(os.path.join(local_dir, 'train.parquet'))
    test_dataset.to_parquet(os.path.join(local_dir, 'test.parquet'))
    
    # Copy to HDFS if specified
    if args.hdfs_dir is not None and HDFS_AVAILABLE:
        makedirs(args.hdfs_dir)
        copy(src=local_dir, dst=args.hdfs_dir)
    
    print(f"Datasets created successfully. Train size: {len(train_data)}, Test size: {len(test_data)}")
