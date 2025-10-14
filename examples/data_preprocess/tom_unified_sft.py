"""
Preprocess dataset for Hi-ToM task - Theory of Mind questions about characters in stories
"""

import json
import os
import argparse
from datasets import Dataset
from tqdm import tqdm
from typing import List, Dict
import re
import ast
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

def make_prefix(story_str, question_str, choices_str, note_str, template_type, reasoning, data_source_type):
    prefix = ""
    sys_prompt = None
    if template_type == 'base':
        if data_source_type == 'fantom_format':
            prefix = f"The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the final answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>. \n\nUser: You are given a story and a question about the mental states of characters in the story. The story happens in chronological order (ie. the events provided here happen sequentially, one after another). There's also a note attached at the end that should be considered. \n\nStory: {story_str}\n\nQuestion: {question_str}\n\nChoices: {choices_str}\n\n {note_str} \n\nAfter reasoning step-by-step, provide your answer in the format: <answer> (choice letter). choice </answer>. Eg. <answer> A. room </answer>\n\nAssistant: <think>"
        elif data_source_type == 'hitom_format':
            prefix = f"The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the final answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>. \n\nUser: You are given a story and a question about the mental states of characters in the story. The story happens in chronological order (ie. the events provided here happen sequentially, one after another). There's also a note attached at the end that should be considered. \n\nStory: {story_str}\n\nQuestion: {question_str}\n\nChoices: {choices_str}\n\n {note_str} \n\nAfter reasoning step-by-step, provide your answer in the format: <answer> (choice letter). choice </answer>. Eg. <answer> A. room </answer>\n\nAssistant: <think>"
        elif data_source_type == 'explore_format':
            prefix = f"The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the final answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>. \n\nUser: You are given a story and a question about the mental states of characters in the story. The story happens in chronological order (ie. the events provided here happen sequentially, one after another). There's also a note attached at the end that should be considered. \n\nStory: {story_str}\n\nQuestion: {question_str}\n\nChoices: {choices_str}\n\n {note_str} \n\nAfter reasoning step-by-step, provide your answer in the format: <answer> (choice letter). choice </answer>. Eg. <answer> A. room </answer>\n\nAssistant: <think>"
    else:
        if reasoning:
            sys_prompt = "You are a theory-of-mind reasoning agent. You first think and then provide the answer. These are enclosed within <think>> and <answer> tags respectively. When reasoning, you should simulate the perspective of the relevant agents. To simulate a character A's perspective, you must list the events that they know, within <perspective> tags: Eg. <perspective: A> events known to A </perspective>. You can also simulate perspectives recursively: After simulating A's perspective, you can simulate A's perspective of another character B's perspective (list of events B knows from A's perspective) like: <perspective: A: B> perspective of B from A's view </perspective> This can be extended: for eg. <perspective: A: B: C> for recursive perspective of C from B's perspective from A's perspective>. Ensure you compute perspectives whenever necessary, especially when asked the beliefs of other agents. Example: If question about B's thoughts on C's thoughts about X: Response: <think> ... <perspective: B> ... </perspective> <perspective: B: C> ... </perspective> ..... </think> <answer> answer </answer>\n Ensure: 1. All opened tags are closed using the appropriate closing tag\n 2. There's an answer in the stated format enclosed within <answer> </answer> tags at the end of the output.\n 3. <think> </think> tags enclose all reasoning and close before the answer starts."
        else:
            sys_prompt = "You are a helpful assistant. You first think about the reasoning process and then provide the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\n"
        if data_source_type == 'fantom_format':
            prefix = f"You are given a dialogue sequence and a question that should be answered by considering the mental states of characters in the story.\n\nStory: {story_str}\n\nQuestion: {question_str}\n\nChoices: {choices_str}\n\nProvide only the answer in the format: (choice letter)"
        elif data_source_type == 'hitom_format':
            prefix = f"You are given a story and a question about the mental states of characters in the story. The story happens in chronological order (ie. the events provided here happen sequentially, one after another). There's also a note attached at the end that should be considered. \n\nStory: {story_str}\n\nQuestion: {question_str}\n\nChoices: {choices_str}\n\n {note_str} \n\nProvide only the answer in the format: (choice letter). choice"
        elif data_source_type == 'explore_format':
            prefix = f"You are given a story and a question about the mental states of characters in the story. \n\nStory: {story_str}\n\nQuestion: {question_str} \n\nProvide only the answer in the format: answer word/phrase"
    return sys_prompt,prefix


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='/scratch/ss14247/ToM-RL/data/unified-hi-fan-exp-sft')
    parser.add_argument('--hdfs_dir', default=None)
    parser.add_argument('--input_base_path', default='/scratch/ss14247/ToM-RL/input')
    parser.add_argument('--reasoning', action='store_true')
    parser.add_argument('--template_type', type=str, default='qwen-instruct')

    
    args = parser.parse_args()
    
    # Ensure local directory exists
    local_dir = os.path.expanduser(args.local_dir)
    os.makedirs(local_dir, exist_ok=True)
    
    base_path = args.input_base_path
    
    def make_map_fn(split_name):
        def process_fn(example, idx):
            if example.get("short_context")!=None:
                data_source_type = 'fantom_format' 
            elif example.get("story_structure")==None:
                data_source_type = 'hitom_format'
            else:
                data_source_type = 'explore_format'

            _story_str_for_prefix = ""
            _question_str_for_prefix = ""
            _choices_str_for_prefix = ""
            _note_str_for_prefix = ""
            solution = {}

            if data_source_type == 'fantom_format':
                # Prepare prefix strings for fantom_format
                context = example.get("short_context", "")
                _story_str_for_prefix = context if context else ""
                _question_str_for_prefix = example.get("question", "")
                _choices_str_for_prefix = "\n".join(example.get("choices", ""))
                tom_type = example.get("tom_type","")
                _note_str_for_prefix = ""

                # Construct solution for fantom_format
                correct_answer_text = example.get("correct_answer", "")
                answer_label = example.get("correct_answer_label", "").strip()
                
                solution = {
                    'question': _question_str_for_prefix,
                    "answer_label": answer_label,
                    "answer_choice": correct_answer_text,
                    "answer": f"({answer_label})"
                }
                def find_seq_fantom(tom_type,question):
                    if tom_type.startswith("second"):
                        # Try pattern: What does A believe/think about/that B's ...
                        m = re.match(r"What does ([A-Z][a-zA-Z]+) (?:believe|think|think[s]?) (?:about|that) ([A-Z][a-zA-Z]+)(?:'s)?", question)
                        if m:
                            return 2,[m.group(1), m.group(2)]
                        # Try pattern: What does A think B believes about ...
                        m = re.match(r"What does ([A-Za-z]+) think[s]? ([A-Za-z]+) (?:believe|think[s]?)", question)
                        if m:
                            return 2,[m.group(1), m.group(2)]
                        # Fallback: get first two capitalized names
                        names = re.findall(r"([A-Z][a-zA-Z]+)", question)
                        return 2,names[1:3]
                    elif tom_type.startswith("first"):
                        m = re.match(r"What does ([A-Z][a-zA-Z]+) (?:think|believe|know|feel|want|remember|understand)", question)
                        if m:
                            return 1,[m.group(1)]
                        # Fallback: get first capitalized name
                        names = re.findall(r"([A-Z][a-zA-Z]+)", question)
                        return 1,names[1:2]
                    else:
                        return 0,[]
                tom_type, tom_seq = find_seq_fantom(tom_type,_question_str_for_prefix)
                tom_seq = [tom_seq]
            elif data_source_type == 'hitom_format': # hitom_format
                # Prepare prefix strings for hitom_format
                _story_str_for_prefix = "\n".join(example.get("story", []))
                _question_str_for_prefix = example.get("question", "").split("Question:")[1]
                _choices_str_for_prefix = "\n".join(example.get("choices", ""))                
                _note_str_for_prefix = "\n".join(example.get("note", []))
                tom_type = example.get("descriptor")["order"]

                # Construct solution for hitom_format
                options = {choice.split(". ")[1]: choice.split(". ")[0] for choice in example.get("choices", [])}
                correct_answer = example.get("answer").split()[1].strip()
                answer_label = options[correct_answer].strip(".").strip().lower()
                if len(answer_label.split(" ")) > 1:
                    answer_label = 'a'
                
                solution = {
                    'question': _question_str_for_prefix,
                    "answer_label": answer_label,
                    "answer_choice": correct_answer,
                    "answer": f"{answer_label}. {correct_answer}"
                }

                def find_seq_hitom(question, tom_type):
                    names = re.findall(r"([A-Z][a-zA-Z]+)", question)
                    if tom_type==1:
                        return [names[1]]
                    elif tom_type==2:
                        return names[1:3]
                    elif tom_type==3:
                        return names[1:4]
                if tom_type==0:
                    tom_seq = [[]]
                else:
                    tom_seq = [find_seq_hitom(_question_str_for_prefix, tom_type)]
            else:
                _story_str_for_prefix = example.get("infilled_story", "")
                _question_str_for_prefix = example.get("question", "")
                tom_type = example.get("qprop=nth_order")
                if tom_type==-1:
                    tom_type=0
                correct_answer = example.get("expected_answer")
            
                solution = {
                    'question': _question_str_for_prefix,
                    "answer_label": "",
                    "answer_choice": correct_answer,
                    "answer": correct_answer
                }
                qprops = example.get("qprop=params")
                def find_seq_explore(qprops):
                    try:
                        # Use ast.literal_eval to safely parse the string as a Python literal
                        parsed_tuple = ast.literal_eval(qprops)

                        # Check if the first element of the tuple is a list
                        if isinstance(parsed_tuple, tuple) and len(parsed_tuple) > 0 and isinstance(parsed_tuple[0], list):
                            return parsed_tuple[0]
                        else:
                            return []
                    except (SyntaxError, ValueError):
                        # Handle cases where the string is not a valid Python literal
                        # or doesn't match the expected structure
                        return []
                if tom_type==0:
                    tom_seq = [[]]
                else:
                    tom_seq = [find_seq_explore(qprops)]

            
            sys_prompt, prompt_text = make_prefix(
                _story_str_for_prefix, 
                _question_str_for_prefix, 
                _choices_str_for_prefix, 
                _note_str_for_prefix,
                args.template_type, 
                args.reasoning, 
                data_source_type
            )
            if sys_prompt:
                data = {
                    "data_source": "tom_unified",
                    "prompt": [
                        {
                            "role": "system",
                            "content": sys_prompt,
                        },
                        {
                            "role": "user",
                            "content": prompt_text,
                        },
                    ],
                    "ability": "tom", 
                    "reward_model": {
                        "style": "rule",
                        "ground_truth": solution
                    },
                    "extra_info": {
                        'split': split_name,
                        'index': idx,
                        'tom_type': tom_type,
                        'tom_seq': tom_seq,
                        'original_type': data_source_type.split("_")[0],
                        'prompt': prompt_text,
                        'answer': solution["answer"]
                    }
                }
            else:
                data = {
                    "data_source": "tom_unified",
                    "prompt": [{
                        "role": "user", 
                        "content": prompt_text,
                    }],
                    "ability": "tom", 
                    "reward_model": {
                        "style": "rule",
                        "ground_truth": solution
                    },
                    "extra_info": {
                        'split': split_name,
                        'index': idx,
                        'tom_type': tom_type,
                        'tom_seq': tom_seq,
                        'original_type': data_source_type.split("_")[0]
                    }
                }
            
            return data
        return process_fn

    def normalize_records(records, all_keys):
        return [{k: record.get(k, None) for k in all_keys} for record in records]

    # Load datasets
    train_hitom = load_jsonl(os.path.join(base_path, "data_train.jsonl"))
    val_hitom = load_jsonl(os.path.join(base_path, "data_val.jsonl"))

    train_fantom = load_jsonl(os.path.join(base_path, "train.jsonl"))
    val_fantom = load_jsonl(os.path.join(base_path, "val.jsonl"))

    train_explore = load_jsonl(os.path.join(base_path, "explore_tom_train.jsonl"))
    val_explore = load_jsonl(os.path.join(base_path, "explore_tom_val.jsonl"))

    # Combine for final train and val data
    final_train_data = train_hitom + train_fantom + train_explore
    final_val_data = val_hitom + val_fantom + val_explore

    # Get full set of keys across each dataset
    all_train_keys = set().union(*(d.keys() for d in final_train_data))
    all_val_keys = set().union(*(d.keys() for d in final_val_data))

    # Optional: unify keys across train and val
    all_keys = all_train_keys.union(all_val_keys)

    # Normalize
    final_train_data = normalize_records(final_train_data, all_keys)
    final_val_data = normalize_records(final_val_data, all_keys)

    # Create Dataset objects
    train_dataset = Dataset.from_list(final_train_data)
    val_dataset = Dataset.from_list(final_val_data)
    print(len(final_train_data))
    if len(final_train_data) > 0:
        train_dataset = train_dataset.shuffle(seed=42)  
          
    if len(final_val_data) > 0:
        val_dataset = val_dataset.shuffle(seed=42)

    # Apply mapping functions
    if len(final_train_data) > 0:
        train_dataset = train_dataset.map(function=make_map_fn('train'), with_indices=True, num_proc=4 if len(final_train_data) > 1000 else 1)
    if len(final_val_data) > 0:
        val_dataset = val_dataset.map(function=make_map_fn('val'), with_indices=True, num_proc=4 if len(final_val_data) > 1000 else 1)
    
    # Save datasets
    if len(final_train_data) > 0:
        train_dataset.to_parquet(os.path.join(local_dir, 'train.parquet'))

    else:
        print("No training data to save.")
        
    if len(final_val_data) > 0:
        val_dataset.to_parquet(os.path.join(local_dir, 'test.parquet'))
        val_dataset.to_json(os.path.join(local_dir, 'test.jsonl'), orient='records', lines=True)
    else:
        print("No validation data to save.")
        
    # Copy to HDFS if specified
    if args.hdfs_dir is not None and HDFS_AVAILABLE:
        makedirs(args.hdfs_dir)
        copy(src=local_dir, dst=args.hdfs_dir)
    
    print(f"Datasets created successfully. Train size: {len(final_train_data)}, Val size: {len(final_val_data)}")
