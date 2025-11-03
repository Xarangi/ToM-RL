import random
import tqdm
import argparse
import collections
import json
import concurrent.futures
# import threading # No longer needed for lock
import os
import re
from datetime import datetime
from llm_utils import *


questionPrompt = """\
{question}
Choose from the following:
{choices}
""" 

def parse_dataset(file_path):
    """
    Parses the dataset JSONL file.
    :param file_path: Path to the dataset file.
    :return: Parsed list of entries.
    """
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_number, line in enumerate(f, 1):
            entry = json.loads(line.strip())
            entry['id'] = line_number  # Add a unique question ID
            data.append(entry)
    return data

def generate_choices(correct_answer, wrong_answer):
    """
    Randomly assign correct and wrong answers to options with labels.
    """
    answer_goes_last = random.choice([True, False])
    if answer_goes_last:
        choices = [wrong_answer, correct_answer]
        correct_index = 1
    else:
        choices = [correct_answer, wrong_answer]
        correct_index = 0

    option_letters = [chr(x) for x in range(ord('a'), len(choices) + ord('a'))]
    choices_text = "\n".join(f"({letter}) {choice}" for letter, choice in zip(option_letters, choices))
    return choices_text, correct_index, option_letters

def start_task(llm, story, question, choices, note):
    """
    Start a task using a language model to answer a multiple-choice question.
    """
    prompt = f'''Read the following sequence of dialogues and answer the multiple-choice question. Provide your answer without explanations.

    Story: {story}

    {question}
    Choices:
    {choices}

    {note}

    Answer with ONLY the correct choice. Format: (option_letter)

    Answer: 
    '''
    return llm.get_output(prompt).strip().strip(".")

def start_task_cot(llm, story, question, choices, note):
    """
    Start a task using a language model to answer a multiple-choice question.
    """
    prompt = f'''Read the following sequence of dialogues and answer the multiple-choice question. Think step-by-step and then provide the answer.

    Story: {story}

    {question}
    Choices:
    {choices}

    Provide the relevant label alongside the answer when providing your answer
    '''
    cot = llm.get_output(prompt)
    answer = llm.get_output(f'''This is the provided explanation for a question: {cot}
    Provide the answer selected in the above solution. Answer with ONLY the correct choice. The answer should contain only a single word.
    Format: (option_letter)
    Answer: ''').strip().strip(".")
    return answer

def start_task_reason(llm,story, question, choices,note, persp=True):
    story = "\n".join(story) if isinstance(story, list) else story
    choices = "\n".join(choices) if isinstance(choices, list) else choices
    if persp:
        sys_prompt = "You are a theory-of-mind reasoning agent. You first think and then provide the answer. These are enclosed within <think>> and <answer> tags respectively. When reasoning, you should simulate the perspective of the relevant agents. To simulate a character A's perspective, you must list the events that they know, within <perspective> tags: Eg. <perspective: A> events known to A </perspective>. You can also simulate perspectives recursively: After simulating A's perspective, you can simulate A's perspective of another character B's perspective (list of events B knows from A's perspective) like: <perspective: A: B> perspective of B from A's view </perspective> This can be extended: for eg. <perspective: A: B: C> for recursive perspective of C from B's perspective from A's perspective>. Ensure you compute perspectives whenever necessary, especially when asked the beliefs of other agents. Example: If question about B's thoughts on C's thoughts about X: Response: <think> ... <perspective: B> ... </perspective> <perspective: B: C> ... </perspective> ..... </think> <answer> answer </answer>\n Ensure: 1. All opened tags are closed using the appropriate closing tag\n 2. There's an answer in the stated format enclosed within <answer> </answer> tags at the end of the output.\n 3. <think> </think> tags enclose all reasoning and close before the answer starts."
    else:
        sys_prompt = "You are a helpful assistant. You first think about the reasoning process and then provide the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\n"
    prompt=f"You are given a dialogue sequence and a question that should be answered by considering the mental states of characters in the story.\n\nStory: {story}\n\nQuestion: {question}\n\nChoices: {choices}\n\nAfter reasoning step-by-step, provide your answer in the format: <answer> (choice letter) </answer>. Eg. <answer> (a) </answer>\n"
    answer= llm.get_output(messages = [{"role": "system", "content": f"{sys_prompt}"}, {"role": "user", "content": f"{prompt}"}], temperature = 0.6)
    if not answer:
        return "error"
    answer_pattern = r'<answer>(.*?)</answer>'
    matches = list(re.finditer(answer_pattern, answer, re.DOTALL))
    
    if not matches:
        print("[Error] No valid answer tags found")
        return "error","error"
        
    final_answer = matches[-1].group(1).strip()
    return final_answer, answer
    
def evaluate_dataset(args, file_path, method, num_problems, context, parallel_execution, num_parallel):
    """
    Evaluate a dataset based on specified methods and parameters.
    """
    data = parse_dataset(file_path)

    # Prepare results directory
    results_dir = "../results"
    os.makedirs(results_dir, exist_ok=True)
    raw_dir = results_dir+"/raw"
    os.makedirs(raw_dir, exist_ok=True)
    model_sanitized = args.model.replace('/', '_').replace(':', '_') # Sanitize model name for filename
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    raw_results_filename = os.path.join(raw_dir, f"fantom_raw_{model_sanitized}_{method}_{timestamp}.jsonl")
    report_filename = os.path.join(results_dir, f"fantom_report_{model_sanitized}_{method}_{timestamp}.json")

    # Sampling logic
    if num_problems > 0:
        sampled_data = data[:min(num_problems, len(data))]
    else:
        sampled_data = data

    # Model initialization
    language_model = LanguageModel(args.model, temperature=0, model_type=args.model_type)
    def process_entry(entry): # Moved process_entry definition up
        story = entry[context+"_context"]
        question = entry["question"]
        correct_answer = entry["correct_answer"]
        wrong_answer = entry["wrong_answer"]
        note = entry.get("note", "")
        tom_type = entry.get("tom_type", "unknown") # Existing
        missed_info_accessibility = entry.get("missed_info_accessibility", "unknown") # Added

        choices_text, correct_index, option_letters = generate_choices(correct_answer, wrong_answer)
        
        returned_answer = ""
        questionP = questionPrompt.format(question=question, choices=choices_text)
        log=None
        if method == "baseline":
            returned_answer = start_task(language_model, story, question, choices_text, note)
        elif method == "cot":
            returned_answer = start_task_cot(language_model, story, question, choices_text, note)
        elif method == "reason":
            returned_answer, log = start_task_reason(language_model, story, question, choices_text, note)

        if "Answer:" in returned_answer: 
            returned_answer = returned_answer.split("Answer:", 1)[1].strip()
            
        response = returned_answer.lower().strip().strip("**").strip(".")
        
        if response == "" or response == "error":
            print(f"Skipping entry ID {entry['id']} due to empty or error response: '{response}'")
            return {
                "id": entry["id"],
                "error": True,
                "raw_output": returned_answer 
            }

        correct_option_letter = option_letters[correct_index]
        is_correct = response.startswith("(" + correct_option_letter + ")") or \
                       response.startswith(correct_option_letter + ")") or \
                       response.startswith(correct_option_letter + ".") or \
                       response.startswith(correct_option_letter + ":") or \
                       response.startswith(correct_option_letter + ",") or \
                       f"({correct_option_letter})" in response or \
                       correct_option_letter == response

        log_entry = {
            "id": entry["id"],
            "tom_type": tom_type, # Existing
            "missed_info_accessibility": missed_info_accessibility, # Added
            "story": story,
            "question": question,
            "choices": choices_text.strip(),
            "correct_answer_text": correct_answer,
            "wrong_answer_text": wrong_answer,
            "correct_option_letter": correct_option_letter,
            "correct_full_answer": f"({correct_option_letter}) {correct_answer}",
            "returned_answer_raw": returned_answer,
            "returned_answer_log": log, 
            "returned_answer_parsed": response, # Use the parsed response 
            "is_correct": is_correct,
            "note": note,
            "error": False
        }
        return log_entry

    if args.random_question:
        if not sampled_data:
            print("No data to sample from. Ensure the dataset is not empty and num_problems (if set) is valid.")
            return

        random_entry_data = random.choice(sampled_data)
        print(f"--- Evaluating Random Question (ID: {random_entry_data['id']}) ---")
        
        result_log = process_entry(random_entry_data)

        if result_log:
            story_text = random_entry_data[f"{context}_context"] # Corrected f-string
            question_text = random_entry_data["question"]
            correct_ans_text = random_entry_data["correct_answer"]
            wrong_ans_text = random_entry_data["wrong_answer"]
            choices_text_display, correct_idx_display, option_letters_display = generate_choices(correct_ans_text, wrong_ans_text)
            
            print(f"Story: {story_text}")
            print(f"Question: {question_text}")
            print(f"Choices:\\n{choices_text_display}")
            print(f"Correct Answer: ({option_letters_display[correct_idx_display]}) {correct_ans_text}")
            print(f"Note: {random_entry_data.get('note', '')}")
            print(f"Returned Answer (Parsed): {result_log.get('returned_answer_parsed', 'N/A')}")
            print(f"Is Correct: {result_log.get('is_correct', 'N/A')}")
            if result_log.get('error'):
                print(f"Error during processing: {result_log.get('exception', 'Unknown error')}")
        else:
            print("Failed to process the random question.")
        print("--- Random Question Evaluation Complete ---")
        return

    results = []
    # Initialize counts for tom_type breakdown
    correct_by_tom_type = collections.defaultdict(int)
    processed_by_tom_type = collections.defaultdict(int)
    total_sampled_by_tom_type = collections.defaultdict(int)

    # Initialize counts for missed_info_accessibility breakdown
    correct_by_missed_info = collections.defaultdict(int)
    processed_by_missed_info = collections.defaultdict(int)
    total_sampled_by_missed_info = collections.defaultdict(int)


    # Populate total_sampled_by_tom_type
    for entry_data in sampled_data:
        tom_type = entry_data.get("tom_type", "unknown")
        total_sampled_by_tom_type[tom_type] += 1
        # Populate total_sampled_by_missed_info
        missed_info = entry_data.get("missed_info_accessibility", "unknown")
        total_sampled_by_missed_info[missed_info] += 1

    if parallel_execution:
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_parallel) as executor:
            future_to_entry = {executor.submit(process_entry, entry_data): entry_data for entry_data in sampled_data}
            for future in tqdm.tqdm(concurrent.futures.as_completed(future_to_entry), total=len(sampled_data), desc="Evaluating FANToM"):
                try:
                    result = future.result()
                    if result: # result can be None if process_entry returns early
                        results.append(result)
                except Exception as exc:
                    # It's useful to know which entry caused the exception
                    entry_id_info = "unknown_id"
                    try:
                        # Attempt to get id from the entry associated with the future
                        entry_id_info = future_to_entry[future]['id']
                    except:
                        pass # Keep unknown_id if there's an issue retrieving it
                    print(f"Entry ID {entry_id_info} generated an exception: {exc}")
                    results.append({ "id": entry_id_info, "error": True, "exception": str(exc)})

    else:
        for entry_data in tqdm.tqdm(sampled_data, desc="Evaluating FANToM"):
            try:
                result = process_entry(entry_data)
                if result: # result can be None if process_entry returns early
                    results.append(result)
            except Exception as exc:
                print(f"Entry ID {entry_data['id']} generated an exception during sequential processing: {exc}")
                results.append({ "id": entry_data['id'], "error": True, "exception": str(exc)})

    correct_count = 0
    processed_with_valid_response = 0
    with open(raw_results_filename, "w", encoding='utf-8') as raw_file:
        for res_log_entry in results:
            raw_file.write(json.dumps(res_log_entry) + "\n")
            current_tom_type = res_log_entry.get("tom_type", "unknown") # Get tom_type from result
            current_missed_info = res_log_entry.get("missed_info_accessibility", "unknown") # Get missed_info_accessibility
            if not res_log_entry.get("error"): # Count only if not an error entry
                processed_with_valid_response +=1
                processed_by_tom_type[current_tom_type] += 1
                processed_by_missed_info[current_missed_info] += 1 # Update for missed_info
                if res_log_entry["is_correct"]:
                    correct_count += 1
                    correct_by_tom_type[current_tom_type] += 1
                    correct_by_missed_info[current_missed_info] += 1 # Update for missed_info
    
    total_attempted_count = len(sampled_data)
    accuracy = (correct_count / processed_with_valid_response) * 100 if processed_with_valid_response > 0 else 0

    # Calculate accuracy details by tom_type
    accuracy_details_by_tom_type = {}
    for tom_type, total_processed in processed_by_tom_type.items():
        correct = correct_by_tom_type[tom_type]
        total_sampled_for_type = total_sampled_by_tom_type[tom_type]
        type_accuracy = (correct / total_processed) * 100 if total_processed > 0 else 0
        accuracy_details_by_tom_type[tom_type] = {
            "correct_count": correct,
            "processed_with_valid_response": total_processed,
            "total_sampled": total_sampled_for_type,
            "accuracy": type_accuracy
        }
    
    # Calculate accuracy details by missed_info_accessibility
    accuracy_details_by_missed_info = {}
    for missed_info, total_processed in processed_by_missed_info.items():
        correct = correct_by_missed_info[missed_info]
        total_sampled_for_type = total_sampled_by_missed_info[missed_info]
        type_accuracy = (correct / total_processed) * 100 if total_processed > 0 else 0
        accuracy_details_by_missed_info[str(missed_info)] = { # Ensure key is string for JSON
            "correct_count": correct,
            "processed_with_valid_response": total_processed,
            "total_sampled": total_sampled_for_type,
            "accuracy": type_accuracy
        }

    report = {
        "model": args.model,
        "model_type": args.model_type,
        "method": method,
        "dataset_file": file_path,
        "context_type": context,
        "num_problems_sampled": total_attempted_count,
        "num_problems_processed_valid_response": processed_with_valid_response,
        "correct_count": correct_count,
        "accuracy": accuracy,
        "timestamp": timestamp,
        "raw_results_file": raw_results_filename,
        "accuracy_details_by_tom_type": accuracy_details_by_tom_type, # Add tom_type breakdown
        "accuracy_details_by_missed_info_accessibility": accuracy_details_by_missed_info # Add missed_info breakdown
    }

    with open(report_filename, "w", encoding='utf-8') as rf:
        json.dump(report, rf, indent=4)

    print(f"Evaluation complete! Raw results saved to {raw_results_filename}")
    print(f"Final report saved to {report_filename}")
    print(f"Overall Accuracy: {accuracy:.2f}% ({correct_count}/{processed_with_valid_response} correct out of {total_attempted_count} sampled)")
    
    print("\\nAccuracy Breakdown by ToM Type:")
    for tom_type, details in accuracy_details_by_tom_type.items():
        print(f"  {tom_type}: {details['accuracy']:.2f}% ({details['correct_count']}/{details['processed_with_valid_response']} correct out of {details['total_sampled']} sampled)")

    print("\\nAccuracy Breakdown by Missed Info Accessibility:")
    for missed_info, details in accuracy_details_by_missed_info.items():
        print(f"  {missed_info}: {details['accuracy']:.2f}% ({details['correct_count']}/{details['processed_with_valid_response']} correct out of {details['total_sampled']} sampled)")

def main():
    parser = argparse.ArgumentParser(description="Evaluate a FANToM dataset with specified context and methods.") 
    parser.add_argument("--file", type=str, default="../input/test.jsonl", help="Path to the dataset JSONL file.")
    parser.add_argument("--model", type=str, default="gpt-4o", help="Name of intended model to conduct analysis")
    parser.add_argument("--model_type", type=str, default="local",choices=["openai", "gemini","local","azure"],help="Select a model type.") # Kept choices as per user's last instruction
    parser.add_argument("--method", type=str, choices=["baseline", "cot","reason"], default="reason", help="Evaluation method.")
    parser.add_argument("--num_problems", type=int, default=0, help="Number of problems to evaluate (0 for all).")
    parser.add_argument("--context", type=str, choices=["short", "full"], required=False, default = "full", help="Context type to use.")
    parser.add_argument('--random_question', action='store_true', help="Evaluate a single random question from the dataset.")
    parser.add_argument('--parallel_execution', action='store_true', help="Enable or disable parallel execution.")
    parser.add_argument("--num_parallel", type=int, default=os.cpu_count(), help="Number of threads for parallel execution.")
    args = parser.parse_args()

    evaluate_dataset(args, args.file, args.method, args.num_problems, args.context, args.parallel_execution, args.num_parallel)

if __name__ == "__main__":
    main()
