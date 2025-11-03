import random
import tqdm
import argparse
import collections
import json
import concurrent.futures
import os
from datetime import datetime
from llm_utils import *
import re

DATA_DIR_TELL = '../input/hitom/test_data_tell.jsonl'
DATA_DIR_NO_TELL = '../input/hitom/test_data_no_tell.jsonl'

def parse_hitom(file_path):
    """
    Parses HiToM data.
    """
    parsed_data = []
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            for line_number, line in enumerate(file, 1):
                try:
                    data = json.loads(line.strip())
                    data["id"] = line_number
                    parsed_data.append(data)
                except json.JSONDecodeError as e:
                    print(f"Error decoding JSON on line {line_number}: {e}")
    except FileNotFoundError:
        print(f"File not found: {file_path}")
    except Exception as e:
        print(f"An error occurred: {e}")
    return parsed_data

def start_task(llm, story, question, choices, note):
    story = "\n".join(story) if isinstance(story, list) else story
    choices = "\n".join(choices) if isinstance(choices, list) else choices
    prompt=f'''Read the following story and answer the multiple-choice question. Please provide answer without explanations.
    
Story: {story}

{question}
Choices: {choices}

{note}

Answer with ONLY the correct choice. The answer should contain only a single word.

Format: <option_letter>: <answer>

Answer: 
'''
    answer = llm.get_output(prompt).strip().strip(".")
    return answer

def start_task_cot(llm, story, question, choices, note):
    story = "\n".join(story) if isinstance(story, list) else story
    choices = "\n".join(choices) if isinstance(choices, list) else choices
    prompt=f'''Read the following story and answer the multiple-choice question. Think step-by-step and then provide the answer.
    
Story: {story}

{question}
Choices: {choices}

{note}

Provide the relevant label alongside the answer when providing your answer (<option_label>: <answer>).
'''
    cot = llm.get_output(prompt)
    answer = llm.get_output(f'''This is the provided explanation for a question: {cot}
Provide the answer selected in the above solution. Answer with ONLY the correct choice. The answer should contain only a single word.
Format: <option_letter>: <answer> 
Answer: ''').strip().strip(".")
    return answer

def start_task_reason(llm, story, question, choices, note, persp=True):
    story = "\n".join(story) if isinstance(story, list) else story
    choices = "\n".join(choices) if isinstance(choices, list) else choices
    if persp:
        sys_prompt = "You are a theory-of-mind reasoning agent. You first think and then provide the answer. These are enclosed within <think>> and <answer> tags respectively. When reasoning, you should simulate the perspective of the relevant agents. To simulate a character A's perspective, you must list the events that they know, within <perspective> tags: Eg. <perspective: A> events known to A </perspective>. You can also simulate perspectives recursively: After simulating A's perspective, you can simulate A's perspective of another character B's perspective (list of events B knows from A's perspective) like: <perspective: A: B> perspective of B from A's view </perspective> This can be extended: for eg. <perspective: A: B: C> for recursive perspective of C from B's perspective from A's perspective>. Ensure you compute perspectives whenever necessary, especially when asked the beliefs of other agents. Example: If question about B's thoughts on C's thoughts about X: Response: <think> ... <perspective: B> ... </perspective> <perspective: B: C> ... </perspective> ..... </think> <answer> answer </answer>\n Ensure: 1. All opened tags are closed using the appropriate closing tag\n 2. There's an answer in the stated format enclosed within <answer> </answer> tags at the end of the output.\n 3. <think> </think> tags enclose all reasoning and close before the answer starts."
    else:
        sys_prompt = "You are a helpful assistant. You first think about the reasoning process and then provide the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\n"
    prompt=f'''You are given a story and a question about the mental states of characters in the story. The story happens in chronological order (ie. the events provided here happen sequentially, one after another). There's also a note attached at the end that should be considered. 
\nStory: {story}\n\nQuestion: {question}\n\nChoices: {choices}\n\n {note} 
\nAfter reasoning step-by-step, provide your answer in the format: <answer> (choice letter). choice </answer>. Eg. <answer> A. room </answer>\n
'''
    response = llm.get_output(messages = [{"role": "system", "content": f"{sys_prompt}"}, {"role": "user", "content": f"{prompt}"}], temperature = 0.6)
    if not response:
        return "error"
    answer_pattern = r'<answer>(.*?)</answer>'
    matches = list(re.finditer(answer_pattern, response, re.DOTALL))
    
    if not matches:
        print("[Error] No valid answer tags found")
        return "error","error"
        
    final_answer = matches[-1].group(1).strip()
    return final_answer, response

def process_entry(language_model, entry, method, tell_no_tell_type):
    """
    Process a single entry from the dataset and return the results.
    This function is self-contained and does not modify shared state.
    """
    question = entry.get("question")
    choices_list = entry.get("choices", [])
    options = {choice.split(". ")[1]: choice.split(". ")[0] for choice in choices_list}
    correct_answer_text = entry.get("answer").split(maxsplit=1)[1].strip()
    
    descriptor = entry.get("descriptor", {})
    order = descriptor.get("order")
    length = descriptor.get("length")
    
    answer_label = options.get(correct_answer_text, "").strip(".").strip().lower()
    log = None
    try:
        if method == "baseline":
            result = start_task(language_model, entry.get("story", []), question, choices_list, entry.get("note")).lower()
        elif method == "cot":
            result = start_task_cot(language_model, entry.get("story", []), question, choices_list, entry.get("note")).lower()
        elif method == "reason":
            result, log = start_task_reason(language_model, entry.get("story", []), question, choices_list, entry.get("note"))
            result=result.lower()
        else:
            result = "unknown_method"
    except Exception as e:
        print(f"Error processing entry {entry.get('id', 'unknown')}: {e}")
        result = "error"

    is_correct = False
    if result != "error":
        parsed_result = result.strip().lower()
        if (correct_answer_text.lower() in parsed_result) or (parsed_result and answer_label and parsed_result.startswith(answer_label)):
            is_correct = True
        if len(parsed_result.split()) > 2:
            is_correct = False
    return {
        "id": entry["id"],
        "question": question,
        "correct_answer_full": f"{answer_label}: {correct_answer_text}",
        "returned_answer": result,
        "returned_answer_log": log,
        "is_correct": is_correct,
        "order": order,
        "length": length,
        "tell_no_tell_type": tell_no_tell_type,
        "result_status": result
    }

def evaluate_hitom():
    tell_data = parse_hitom(DATA_DIR_TELL)
    no_tell_data = parse_hitom(DATA_DIR_NO_TELL)
    
    # Associate data with its type
    for item in tell_data:
        item['tell_no_tell_type'] = 'tell'
    for item in no_tell_data:
        item['tell_no_tell_type'] = 'no_tell'
    
    language_model = LanguageModel(model_name = args.model, model_type = args.model_type, temperature=0)
    
    results_dir = "../results"
    os.makedirs(results_dir, exist_ok=True)
    raw_dir = os.path.join(results_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_name_sanitized = args.model.replace('/', '_').replace('\\', '_')
    raw_results_filename = os.path.join(raw_dir, f"hitom_raw_{args.method}_{model_name_sanitized}_{timestamp}.jsonl")
    report_filename = os.path.join(results_dir, f"hitom_report_{args.method}_{model_name_sanitized}_{timestamp}.json")

    all_data = tell_data + no_tell_data
    partitions = collections.defaultdict(list)
    for entry in all_data:
        descriptor = entry.get("descriptor", {})
        order = descriptor.get("order", 0)
        if order > 0: # Exclude order 0
            partitions[(order, descriptor.get("length", 0), entry['tell_no_tell_type'])].append(entry)

    selected_data = []
    if args.num_problems > 0 and len(partitions) > 0:
        problems_per_partition = args.num_problems // len(partitions)
        for partition_key, entries in partitions.items():
            sample_size = min(problems_per_partition, len(entries))
            if sample_size > 0:
                selected_data.extend(random.sample(entries, sample_size))
    else:
        selected_data = [entry for partition in partitions.values() for entry in partition]

    if args.random_example:
        random_entry = random.choice(selected_data)
        res = process_entry(language_model, random_entry, args.method, random_entry['tell_no_tell_type'])
        
        story_text = "\n".join(random_entry.get("story", []))
        choices_text = "\n".join(random_entry.get("choices", []))
        
        print(f"Question: {res['question']}")
        print(f"\nStory: {story_text}")
        print(f"\nChoices: {choices_text}")
        print(f"\nCorrect Answer: {random_entry.get('answer')}")
        print(f"Returned Answer: {res['returned_answer']}")
        print(f"Was Correct: {res['is_correct']}")
        return

    all_results = []
    if args.parallel_execution:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_parallel) as executor:
            futures = [executor.submit(process_entry, language_model, entry, args.method, entry['tell_no_tell_type']) for entry in selected_data]
            for future in tqdm.tqdm(concurrent.futures.as_completed(futures), total=len(selected_data), desc="Processing Data"):
                all_results.append(future.result())
    else:
        for entry in tqdm.tqdm(selected_data, desc="Processing Data (Sequential)"):
            all_results.append(process_entry(language_model, entry, args.method, entry['tell_no_tell_type']))

    categories = {
        "order": collections.defaultdict(lambda: {"correct": 0, "total": 0}),
        "length": collections.defaultdict(lambda: {"correct": 0, "total": 0}),
        "tell_no_tell": collections.defaultdict(lambda: {"correct": 0, "total": 0})
    }

    with open(raw_results_filename, "w", encoding='utf-8') as log_file:
        for res in all_results:
            log_file.write(json.dumps(res) + "\n")

            if res["result_status"] != "error":
                is_correct = res["is_correct"]
                
                categories["order"][res["order"]]["total"] += 1
                categories["length"][res["length"]]["total"] += 1
                categories["tell_no_tell"][res["tell_no_tell_type"]]["total"] += 1

                if is_correct:
                    categories["order"][res["order"]]["correct"] += 1
                    categories["length"][res["length"]]["correct"] += 1
                    categories["tell_no_tell"][res["tell_no_tell_type"]]["correct"] += 1

    for category, stats_dict in categories.items():
        for key, values in stats_dict.items():
            values["accuracy"] = (values["correct"] / values["total"] * 100) if values["total"] > 0 else 0

    overall_correct = categories["tell_no_tell"]["tell"]["correct"] + categories["tell_no_tell"]["no_tell"]["correct"]
    overall_total = categories["tell_no_tell"]["tell"]["total"] + categories["tell_no_tell"]["no_tell"]["total"]
    overall_accuracy = (overall_correct / overall_total * 100) if overall_total > 0 else 0

    final_report = {
        "overall_accuracy": overall_accuracy,
        "accuracy_by_order": {order: stats for order, stats in sorted(categories["order"].items())},
        "accuracy_by_length": {length: stats for length, stats in sorted(categories["length"].items())},
        "accuracy_by_tell_no_tell": {category: stats for category, stats in categories["tell_no_tell"].items()},
        "raw_data_summary": {k: dict(v) for k, v in categories.items()}
    }
    
    print("\n------------------------")
    print("        RESULTS        ")
    print("------------------------")
    print(f"OVERALL ACCURACY: {overall_accuracy:.2f}% ({overall_correct}/{overall_total})")
    
    print("\nAccuracy by Order:")
    for order, stats in sorted(categories["order"].items()):
        print(f"  Order {order}: {stats['accuracy']:.2f}% ({stats['correct']}/{stats['total']})")
    
    print("\nAccuracy by Length:")
    for length, stats in sorted(categories["length"].items()):
        print(f"  Length {length}: {stats['accuracy']:.2f}% ({stats['correct']}/{stats['total']})")
    
    print("\nAccuracy by Tell/No-Tell:")
    for category, stats in categories["tell_no_tell"].items():
        print(f"  {category.capitalize()}: {stats['accuracy']:.2f}% ({stats['correct']}/{stats['total']})")
    print("------------------------\n")

    with open(report_filename, "w", encoding='utf-8') as f:
        json.dump(final_report, f, indent=4)
        
    print(f"HiToM evaluation report saved to {report_filename}")
    print(f"HiToM raw results saved to {raw_results_filename}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.3-70B-Instruct", help="Name of intended model to conduct analysis")
    parser.add_argument("--model_type", type=str, default="local", choices=["openai", "gemini","local","azure"], help="Select a model type.")
    parser.add_argument('--parallel_execution', action='store_true', help="Enable or disable parallel execution.")
    parser.add_argument('--random_example', action='store_true', help="Evaluate a single random example from the dataset.")
    parser.add_argument('--method', type=str, choices=['cot', 'baseline', 'reason'], default='reason', help="Method to use for evaluation.")
    parser.add_argument('--num_problems', type=int, default=0, help="Number of problems to evaluate (0 for all).")
    parser.add_argument('--num_parallel', type=int, default=os.cpu_count(), help="Number of threads for parallel execution.")

    global args
    args = parser.parse_args()

    evaluate_hitom()

if __name__ == '__main__':
    main()
