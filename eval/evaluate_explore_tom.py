import random
import tqdm
import argparse
import collections
import json
import concurrent.futures
import threading
import os
import re
from datetime import datetime
from llm_utils import *

DATA_DIR = '../input/explore_tom_test.jsonl'

def parse_explore_tom(file_path):
    """
    Parses Explore ToM data.

    :param file_path: Path to the JSONL file.
    :return: List of dictionaries representing each line in the file.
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

def start_task(llm, story, question):
    """
    Basic task execution without chain-of-thought.
    """
    prompt = f'''Read the following story and answer the question. Please provide answer without explanations.
    
Story: {story}

Question: {question}

Answer with ONLY the correct answer. Answer in a single word/few words.

Answer: '''
    
    answer = llm.get_output(prompt).strip().strip(".")
    return answer

def start_task_cot(llm, story, question):
    """
    Chain-of-thought task execution.
    """
    prompt = f'''Read the following story and answer the question. Think step-by-step and then provide the answer.
    
Story: {story}

Question: {question}

Think through this step by step, then provide your final answer in the format:

Format:
Answer: answer word/ few words '''
    
    cot = llm.get_output(prompt)
    if "Answer: " in cot:
        answer = cot.split("Answer: ")[1].strip()
    else:
        answer_prompt = f'''This is the provided explanation for a question: {cot}
        
Provide the final answer from the above explanation. Answer with ONLY the correct answer. Answer should only ocntain a single word/few words as required by the question.

Answer: '''
        
        answer = llm.get_output(answer_prompt).strip().strip(".")
    return answer

def start_task_reason(llm, story, question, persp=True):
    """
    Reasoning task execution with structured thinking.
    """

    if persp:
        sys_prompt = "You are a theory-of-mind reasoning agent. You first think and then provide the answer. These are enclosed within <think> and <answer> tags respectively. When reasoning, you should simulate the perspective of the relevant agents. To simulate a character A's perspective, you must list the events that they know, within <perspective> tags: Eg. <perspective: A> events known to A </perspective>. You can also simulate perspectives recursively: After simulating A's perspective, you can simulate A's perspective of another character B's perspective (list of events B knows from A's perspective) like: <perspective: A: B> perspective of B from A's view </perspective> This can be extended: for eg. <perspective: A: B: C> for recursive perspective of C from B's perspective from A's perspective>. Ensure you compute perspectives whenever necessary, especially when asked the beliefs of other agents. Example: If question about B's thoughts on C's thoughts about X: Response: <think> ... <perspective: B> ... </perspective> <perspective: B: C> ... </perspective> ..... </think> <answer> answer </answer>\n Ensure: 1. All opened tags are closed using the appropriate closing tag\n 2. There's an answer in the stated format enclosed within <answer> </answer> tags at the end of the output.\n 3. <think> </think> tags enclose all reasoning and close before the answer starts."
    else:
        sys_prompt = "You are a helpful assistant. You first think about the reasoning process and then provide the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\n"
    
    prompt = f"You are given a story and a question about the mental states of characters in the story. \n\nStory: {story}\n\nQuestion: {question} \n\nAfter reasoning step-by-step, provide your answer in the format: <answer> answer word/phrase </answer>. Eg. <answer> yellow room </answer>\n"
    
    response = llm.get_output(messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": prompt}], temperature=0.6)
    if not response:
        return "error", "error"
    answer_pattern = r'<answer>(.*?)</answer>'
    matches = list(re.finditer(answer_pattern, response, re.DOTALL))
    
    if not matches:
        print("[Error] No valid answer tags found")
        return "error"
        
    final_answer = matches[-1].group(1).strip()
    return final_answer, response

def normalize_answer(answer):
    """
    Normalize answers for comparison.
    """
    if answer is None:
        return ""
    
    answer = str(answer).lower().strip()
    answer = re.sub(r'[.,!?;:]', '', answer)
    answer = re.sub(r'\s+', ' ', answer)
    
    return answer

def check_exact_match(predicted, expected):
    """
    Check if the predicted answer exactly matches the expected answer.
    """
    predicted_norm = normalize_answer(predicted)
    expected_norm = normalize_answer(expected)
    
    return expected_norm in predicted_norm

def process_entry(language_model, entry, method):
    """
    Process a single entry from the dataset and return the results.
    This function is now self-contained and does not modify shared state.
    """
    story = entry.get("infilled_story", "")
    question = entry.get("question", "")
    expected_answer = entry.get("expected_answer", "")
    
    story_type = entry.get("param=story_type", "unknown")
    nth_order = entry.get("qprop=nth_order", "unknown")
    mental_state = entry.get("qprop=non_unique_mental_state", "unknown")
    question_type = "yes_no" if "yes or no" in question.lower() else "other"
    
    try:
        if method == "baseline":
            result = start_task(language_model, story, question)
        elif method == "cot":
            result = start_task_cot(language_model, story, question)
        elif method == "reason":
            result, log = start_task_reason(language_model, story, question)
        else:
            result = start_task(language_model, story, question)
    except Exception as e:
        print(f"Error processing entry {entry.get('id', 'unknown')}: {e}")
        result = "error"

    is_correct = False
    if result != "error":
        is_correct = check_exact_match(result, expected_answer)

    return {
        "id": entry["id"],
        "question": question,
        "expected_answer": expected_answer,
        "predicted_answer": result,
        "is_correct": is_correct,
        "story_type": story_type,
        "question_type": question_type,
        "nth_order": nth_order,
        "mental_state": mental_state,
        "result_status": result,
        "returned_answer_log": log
    }

def evaluate_explore_tom():
    """
    Main evaluation function for Explore ToM dataset.
    """
    data = parse_explore_tom(DATA_DIR)
    
    results_dir = "../results"
    os.makedirs(results_dir, exist_ok=True)
    raw_dir = os.path.join(results_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_name_sanitized = args.model.replace('/', '_').replace('\\', '_')
    raw_results_filename = os.path.join(raw_dir, f"explore_tom_raw_{args.method}_{model_name_sanitized}_{timestamp}.jsonl")
    report_filename = os.path.join(results_dir, f"explore_tom_report_{args.method}_{model_name_sanitized}_{timestamp}.json")

    if args.num_problems > 0:
        selected_data = random.sample(data, min(args.num_problems, len(data)))
    else:
        selected_data = data

    categories = {
        "overall": {"correct": 0, "total": 0},
        "story_type": {},
        "question_type": {},
        "nth_order": {},
        "mental_state": {}
    }

    language_model = LanguageModel(model_name=args.model, model_type=args.model_type, temperature=0)

    if args.random_example:
        random_entry = random.choice(selected_data)
        res = process_entry(language_model, random_entry, args.method)
        
        print(f"Story: {random_entry.get('infilled_story', '')}")
        print(f"\nQuestion: {res['question']}")
        print(f"Expected Answer: {res['expected_answer']}")
        print(f"Predicted Answer: {res['predicted_answer']}")
        print(f"Correct: {res['is_correct']}")
        return

    all_results = []
    if args.parallel_execution:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_parallel) as executor:
            futures = [executor.submit(process_entry, language_model, entry, args.method) for entry in selected_data]
            for future in tqdm.tqdm(concurrent.futures.as_completed(futures), total=len(selected_data), desc="Processing Data"):
                all_results.append(future.result())
    else:
        for entry in tqdm.tqdm(selected_data, desc="Processing Data (Sequential)"):
            all_results.append(process_entry(language_model, entry, args.method))

    # Aggregate results sequentially to prevent race conditions
    with open(raw_results_filename, "w", encoding='utf-8') as log_file:
        for res in all_results:
            log_file.write(json.dumps(res) + "\n")

            if res["result_status"] != "error":
                is_correct = res["is_correct"]
                
                categories["overall"]["total"] += 1
                if is_correct:
                    categories["overall"]["correct"] += 1

                for cat_key, res_key in [("story_type", "story_type"), ("question_type", "question_type"), ("nth_order", "nth_order"), ("mental_state", "mental_state")]:
                    sub_key = str(res[res_key])
                    if sub_key not in categories[cat_key]:
                        categories[cat_key][sub_key] = {"correct": 0, "total": 0}
                    
                    categories[cat_key][sub_key]["total"] += 1
                    if is_correct:
                        categories[cat_key][sub_key]["correct"] += 1
    
    overall_accuracy = (categories["overall"]["correct"] / categories["overall"]["total"] * 100) if categories["overall"]["total"] > 0 else 0
    
    for category_name, category_stats in categories.items():
        if category_name != "overall":
            for subcategory, stats in category_stats.items():
                stats["accuracy"] = (stats["correct"] / stats["total"] * 100) if stats["total"] > 0 else 0

    final_report = {
        "overall_accuracy": overall_accuracy,
        "accuracy_by_story_type": {story_type: stats for story_type, stats in categories["story_type"].items()},
        "accuracy_by_question_type": {question_type: stats for question_type, stats in categories["question_type"].items()},
        "accuracy_by_nth_order": {order: stats for order, stats in categories["nth_order"].items()},
        "accuracy_by_mental_state": {access: stats for access, stats in categories["mental_state"].items()},
        "raw_data_summary": categories
    }

    print("\n------------------------")
    print("        RESULTS        ")
    print("------------------------")
    print(f"OVERALL ACCURACY: {overall_accuracy:.2f}%")
    print(f"Total questions processed: {categories['overall']['total']}")
    
    print("\nAccuracy by Story Type:")
    for story_type, stats in sorted(categories["story_type"].items()):
        print(f"  {story_type}: {stats['accuracy']:.2f}% ({stats['correct']}/{stats['total']})")
    
    print("\nAccuracy by Question Type:")
    for question_type, stats in sorted(categories["question_type"].items()):
        print(f"  {question_type}: {stats['accuracy']:.2f}% ({stats['correct']}/{stats['total']})")

    print("\nAccuracy by Nth Order:")
    for order, stats in sorted(categories["nth_order"].items()):
        print(f"  Order {order}: {stats['accuracy']:.2f}% ({stats['correct']}/{stats['total']})")

    print("\nAccuracy by Mental State:")
    for access, stats in sorted(categories["mental_state"].items()):
        print(f"  {access}: {stats['accuracy']:.2f}% ({stats['correct']}/{stats['total']})")
    print("------------------------\n")

    with open(report_filename, "w", encoding='utf-8') as f:
        json.dump(final_report, f, indent=4)
    
    print(f"Evaluation report saved to {report_filename}")
    print(f"Raw results saved to {raw_results_filename}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate models on Explore ToM dataset")
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.3-70B-Instruct", help="Name of intended model to conduct analysis")
    parser.add_argument("--model_type", type=str, default="local", choices=["openai", "gemini", "local", "azure"], help="Select a model type.")
    parser.add_argument('--parallel_execution', action='store_true', help="Enable or disable parallel execution.")
    parser.add_argument('--random_example', action='store_true', help="Evaluate a single random example from the dataset.")
    parser.add_argument('--method', type=str, choices=['cot', 'baseline', 'reason'], default='reason', help="Method to use for evaluation.")
    parser.add_argument('--num_problems', type=int, default=0, help="Number of problems to evaluate (0 for all).")
    parser.add_argument('--num_parallel', type=int, default=os.cpu_count(), help="Number of threads for parallel execution.")

    global args
    args = parser.parse_args()

    evaluate_explore_tom()

if __name__ == '__main__':
    main()