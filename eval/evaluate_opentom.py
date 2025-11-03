#!/usr/bin/env python3
import json
import random
import argparse
import os
import sys
import concurrent.futures
from datetime import datetime
from sklearn.metrics import accuracy_score, f1_score
import re

# Add our minimal opentom_evaluator to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import OpenToM evaluator and utilities
from opentom_evaluator.evaluate.opentom_evaluator import OpenToMEvaluator
from opentom_evaluator.utils.utils import DataUtils

# Import our local modules
from llm_utils import LanguageModel

# Initialize utilities
evaluator = OpenToMEvaluator()
datautils = DataUtils()

data_path = '../input/opentom_subset_balanced.json'
prompt_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'opentom_evaluator', 'prompts', 'chatgpt_opentom_prompts'))

question_types = [
    'location-fo',
    'location-so',
    'multihop-fo',
    'multihop-so',
    'attitude',
]

# Load OpenToM prompt templates
location_fg_prompt = None
location_cg_prompt = None
multihop_fullness_prompt = None
multihop_accessibility_prompt = None
attitude_prompt = None

def load_prompts():
    """Load the prompt templates used in OpenToM"""
    global location_fg_prompt, location_cg_prompt, multihop_fullness_prompt, multihop_accessibility_prompt, attitude_prompt
    
    location_fg_prompt = datautils.load_txt(os.path.join(prompt_dir, 'chatgpt_location_fg.txt'))
    multihop_fullness_prompt = datautils.load_txt(os.path.join(prompt_dir, 'chatgpt_multihop_fullness.txt'))
    multihop_accessibility_prompt = datautils.load_txt(os.path.join(prompt_dir, 'chatgpt_multihop_accessibility.txt'))
    attitude_prompt = datautils.load_txt(os.path.join(prompt_dir, 'chatgpt_attitude.txt'))


# Baseline prompt using the specific OpenToM templates
def start_task(llm, story, question, tom_type, label, choices):
    if location_fg_prompt is None:
        load_prompts()
    
    # Choose the appropriate prompt template based on question type
    if 'location' in tom_type:
        template = location_fg_prompt
        
    elif 'multihop' in tom_type:
        if 'full' in label.lower():
            template = multihop_fullness_prompt
        else:
            template = multihop_accessibility_prompt
    elif 'attitude' in tom_type:
        template = attitude_prompt
    else:
        # Fallback to generic prompt
        return generic_task(llm, story, question)
    
    # Fill in the template
    prompt = template.format(narrative=story, question=question) + "\nAnswer directly without explanation"
    if 'location' in tom_type:
        prompt+=f"\n{choices}"
    return llm.get_output(prompt).strip().strip('.').lower()


# Generic prompt for any question type
def generic_task(llm, story, question):
    prompt = f"""Read and comprehend the following short story. Then, answer the question that follows.

{story}

Question: {question} Answer the question directly without explanation using a single word or short phrase:
"""
    return llm.get_output(prompt).strip().strip('.').lower()


# Chain-of-thought prompt
def start_task_cot(llm, story, question, tom_type, label, choices):
    if location_fg_prompt is None:
        load_prompts()
    
    # Base on the standard prompt but add CoT instructions
    if 'location' in tom_type:
        template = location_fg_prompt
        
    elif 'multihop' in tom_type:
        if 'full' in label.lower():
            template = multihop_fullness_prompt
        else:
            template = multihop_accessibility_prompt
    elif 'attitude' in tom_type:
        template = attitude_prompt
    else:
        # Fallback
        return generic_task_cot(llm, story, question)
    
    # Modify to add CoT instruction
    prompt = template.format(narrative=story, question=question)
    prompt += "\n\nReason step by step before answering. Write the answer clearly in the end, with format: Answer: <your answer>."
    if 'location' in tom_type:
        prompt+=f"\n{choices}"
    
    cot = llm.get_output(prompt)
    # Extract just the answer
    follow = f"Here is the step-by-step reasoning: {cot}\nBased on this reasoning, what is the final answer? Respond with ONLY the answer word/phrase:"
    return llm.get_output(follow).strip().strip('.')


# Generic CoT prompt
def generic_task_cot(llm, story, question):
    prompt = f"""Read and comprehend the following short story. Then, answer the question that follows. Think step-by-step.

{story}

Question: {question}

Reason step by step before answering. Write the answer in the end.
"""
    cot = llm.get_output(prompt)
    # Extract just the answer
    follow = f"Here is the step-by-step reasoning: {cot}\nBased on this reasoning, what is the final answer? Respond with ONLY the answer word/phrase:"
    return llm.get_output(follow).strip().strip('.')


def start_task_reason(llm, story, question, tom_type, label, choices, persp=True):
    if location_fg_prompt is None:
        load_prompts()
    
    # Base on the standard prompt but add CoT instructions
    if 'location' in tom_type:
        template = location_fg_prompt
        
    elif 'multihop' in tom_type:
        if 'full' in label.lower():
            template = multihop_fullness_prompt
        else:
            template = multihop_accessibility_prompt
    elif 'attitude' in tom_type:
        template = attitude_prompt
    prompt = template.format(narrative=story, question=question)
    if 'location' in tom_type:
        prompt+=f"\n{choices}"
    if persp:
        sys_prompt = "You are a theory-of-mind reasoning agent. You first think and then provide the answer. These are enclosed within <think>> and <answer> tags respectively. When reasoning, you should simulate the perspective of the relevant agents. To simulate a character A's perspective, you must list the events that they know, within <perspective> tags: Eg. <perspective: A> events known to A </perspective>. You can also simulate perspectives recursively: After simulating A's perspective, you can simulate A's perspective of another character B's perspective (list of events B knows from A's perspective) like: <perspective: A: B> perspective of B from A's view </perspective> This can be extended: for eg. <perspective: A: B: C> for recursive perspective of C from B's perspective from A's perspective>. Ensure you compute perspectives whenever necessary, especially when asked the beliefs of other agents. Example: If question about B's thoughts on C's thoughts about X: Response: <think> ... <perspective: B> ... </perspective> <perspective: B: C> ... </perspective> ..... </think> <answer> answer </answer>\n Ensure: 1. All opened tags are closed using the appropriate closing tag\n 2. There's an answer in the stated format enclosed within <answer> </answer> tags at the end of the output.\n 3. <think> </think> tags enclose all reasoning and close before the answer starts."
    else:
        sys_prompt = "You are a helpful assistant. You first think about the reasoning process and then provide the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\n"
    prompt=f'''{prompt}\n\nAfter reasoning step-by-step, provide your answer in the format: <answer> choice </answer>. Eg. <answer> closet </answer>\n
    '''
    answer= llm.get_output(messages = [{"role": "system", "content": f"{sys_prompt}"}, {"role": "user", "content": f"{prompt}"}], temperature = 0.6)
    if not answer:
        return "error","error"
    answer_pattern = r'<answer>(.*?)</answer>'
    matches = list(re.finditer(answer_pattern, answer, re.DOTALL))
    
    if not matches:
        print("[Error] No valid answer tags found")
        return "error", "error"
        
    final_answer = matches[-1].group(1).strip()
    return final_answer, answer
    
# Parse the JSON array, skipping lines starting with //
def parse_dataset(file_path):
    lines = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip().startswith('//'):
                continue
            lines.append(line)
    data = json.loads(''.join(lines))
    parsed = []
    for idx, entry in enumerate(data, 1):
        
        entry['id'] = idx
        parsed.append(entry)
    return parsed


# Process a single entry and return log with ground truth and prediction
def process_entry(entry, llm, method):
    story = entry.get('long_narrative', '')
    qobj = entry.get('question', {})
    question = qobj.get('question', '')
    true_label = qobj.get('answer', '')
    tom_type = qobj.get('type', '')
    subtype = None  # Initialize subtype
    # if 'multihop-so' in tom_type and "full" in true_label:
    #     return None
    # if 'location-fo' in tom_type:
    #     return None
    # For location tasks, get the original and moved places
    plot_info = entry.get('plot_info', {})
    original_place = plot_info.get('original_place', '')
    move_to_place = plot_info.get('move_to_place', '')
    if random.random() < 0.5:
        choices = f"Choose from {original_place}, {move_to_place}"
    else:
        choices = f"Choose from {move_to_place}, {original_place}"
    # LLM call
    if method == 'baseline':
        pred = start_task(llm, story, question, tom_type, true_label,choices)
    elif method == 'cot':
        pred = start_task_cot(llm, story, question, tom_type, true_label,choices)
    else:
        pred,log = start_task_reason(llm, story, question, tom_type, true_label,choices)
    
    subtype = None # Initialize subtype
    # Apply appropriate scoring based on question type
    if tom_type in ('location-fo', 'location-so'):
        # Use lexical-overlap evaluator for location tasks
        gt_label, pred_label = evaluator.check_answer_for_fg_location(
            pred, true_label, original_place, move_to_place
        )
        is_error = (pred_label == -1)
        is_correct = (pred_label == gt_label)
    elif 'multihop' in tom_type:
        # Determine subtype and call appropriate evaluator, similar to start_task logic
        if 'full' in true_label.lower(): 
            subtype = 'fullness'
            gt_label, pred_label = evaluator.check_fullness_answer(pred, true_label)
        else: # Assumes accessibility if not fullness for multihop
            subtype = 'accessibility'
            gt_label, pred_label = evaluator.check_accessibility_answer(pred, true_label)
        
        is_error = (pred_label == -1)
        is_correct = (pred_label == gt_label)
        
    elif tom_type == 'attitude':
        # Attitude questions
        gt_label, pred_label = evaluator.check_attitude_answer(pred, true_label)
        is_error = (pred_label == -1)
        is_correct = (pred_label == gt_label)
        
    else:
        # Generic string match for other questions
        pred_clean = pred.lower().strip()
        is_error = (pred_clean == '' or pred_clean == 'error')
        is_correct = (pred_clean == true_label.lower()) and not is_error
        pred_label = pred_clean
        gt_label = true_label.lower()
    
    return {
        'id': entry['id'],
        'scenario': story,
        'question': question,
        'type': tom_type,
        'subtype': subtype, # Added subtype
        'true_label': gt_label,
        'pred_label': pred_label,
        "returned_answer_log": log,
        'raw_pred': pred,  # Keep raw prediction for debugging
        'is_correct': is_correct,
        'error': is_error,
    }


# Main evaluation function
def evaluate_opentom_long(args):
    dataset = parse_dataset(data_path)
    if not dataset:
        print('No data found at', data_path)
        return
    
    # Initialize model
    llm = LanguageModel(model_name=args.model, model_type=args.model_type, temperature=0)
    
    # Prepare results directory
    results_dir = '../results'
    os.makedirs(results_dir, exist_ok=True)
    raw_dir = results_dir+"/raw"
    os.makedirs(raw_dir, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    name = args.model.replace('/', '_').replace(':', '_')
    raw_file = os.path.join(raw_dir, f'opentom_long_raw_{args.method}_{name}_{ts}.jsonl')
    report_file = os.path.join(results_dir, f'opentom_long_report_{args.method}_{name}_{ts}.json')

    # Select data
    if args.num_problems > 0:
        data = dataset[:args.num_problems]
    else:
        data = dataset
    
    # Random example mode
    if args.random_example:
        entry = random.choice(data)
        log = process_entry(entry, llm, args.method)
        print(json.dumps(log, indent=2))
        return
    
    # Process entries
    entries = data
    logs = []
    
    if args.parallel_execution:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_parallel) as ex:
            futures = [ex.submit(process_entry, e, llm, args.method) for e in entries]
            for f in concurrent.futures.as_completed(futures):
                if f.result() is not None:
                    logs.append(f.result())
    else:
        for e in entries:
            logs.append(process_entry(e, llm, args.method))
    
    # Write raw logs
    with open(raw_file, 'w', encoding='utf-8') as rf:
        for log in logs:
            rf.write(json.dumps(log) + '\n')
    
    # Collect metrics per type and subtype
    metrics = {}
    all_true, all_pred, all_errors = [], [], []
    
    # Initialize metrics structure for types and subtypes
    for t in question_types:
        metrics[t] = {'y_true': [], 'y_pred': [], 'errors': 0, 'count': 0}
        if 'multihop' in t: # Add subtypes for multihop
            metrics[t + '_fullness'] = {'y_true': [], 'y_pred': [], 'errors': 0, 'count': 0}
            metrics[t + '_accessibility'] = {'y_true': [], 'y_pred': [], 'errors': 0, 'count': 0}

    for log in logs:
        t = log['type']
        subtype_key = None

        if 'multihop' in t and log['subtype']:
            subtype_key = t + '_' + log['subtype']

        # Increment count for the main type
        if t in metrics:
            metrics[t]['count'] += 1
            if log['error']:
                metrics[t]['errors'] += 1
            else:
                metrics[t]['y_true'].append(log['true_label'])
                metrics[t]['y_pred'].append(log['pred_label'])
                all_true.append(log['true_label'])
                all_pred.append(log['pred_label'])
        else: # Should not happen if question_types is comprehensive
            print(f"Warning: Unknown type {t} in log. Skipping for typed metrics.")

        # Increment count and store data for subtype if applicable
        if subtype_key and subtype_key in metrics:
            metrics[subtype_key]['count'] += 1
            if log['error']:
                metrics[subtype_key]['errors'] += 1
            else:
                metrics[subtype_key]['y_true'].append(log['true_label'])
                metrics[subtype_key]['y_pred'].append(log['pred_label'])
        elif 'multihop' in t and not log['subtype'] and not log['error']:
             print(f"Warning: Multihop log missing subtype: {log['id']}")

    
    # Compute and print metrics
    report = {
        'model': args.model,
        'method': args.method,
        'timestamp': ts,
        'num_total': len(logs),
        'num_correct': 0, # Will be sum of correct per type
        'num_error': sum(log['error'] for log in logs),
        'per_type_metric': {},
        'overall_accuracy_mean': 0,
        'overall_accuracy_std': 0,
        'overall_macro_f1_mean': 0,
        'overall_macro_f1_std': 0,
        'overall_corruption_rate_mean': 0,
        'overall_corruption_rate_std': 0,
    }
    print('\n--- OpenToM Long Evaluation ---')
    print(f"Model: {args.model}, Method: {args.method}")
    print(f"Total problems: {len(logs)}")
    print(f"Total errors (could not parse answer): {report['num_error']}")
    print('-----------------------------')

    accuracies = []
    f1_scores = []
    corruption_rates = []

    # Iterate over all defined metrics keys (types and subtypes)
    sorted_metric_keys = sorted(metrics.keys())

    for key in sorted_metric_keys:
        if key in ['multihop-fo', 'multihop-so']:
            continue
        vals = metrics[key]
        if vals['count'] == 0:
            # print(f"Type/Subtype: {key} | No entries found.")
            continue

        acc = 0
        f1 = 0
        # Ensure there are non-error entries to calculate acc/f1
        if len(vals['y_true']) > 0:
            acc = accuracy_score(vals['y_true'], vals['y_pred'])
            f1 = f1_score(vals['y_true'], vals['y_pred'], average='macro', zero_division=0)
            report['num_correct'] += int(acc * len(vals['y_true'])) # Add to total correct count
            accuracies.append(acc)
            f1_scores.append(f1)
        
        corruption_rate = (vals['errors'] / vals['count']) if vals['count'] > 0 else 0
        corruption_rates.append(corruption_rate)
        
        report['per_type_metric'][key] = {
            'accuracy': acc,
            'macro_f1': f1,
            'corruption_rate': corruption_rate,
            'count': vals['count'],
            'errors': vals['errors'],
            'correct_non_error': int(acc * len(vals['y_true'])) if len(vals['y_true']) > 0 else 0,
            'total_non_error': len(vals['y_true'])
        }
        
        print(f"Type/Subtype: {key}")
        print(f"  Accuracy: {acc:.3f} ({report['per_type_metric'][key]['correct_non_error']}/{report['per_type_metric'][key]['total_non_error']}) ")
        print(f"  Macro F1: {f1:.3f}")
        print(f"  Corruption Rate: {corruption_rate:.3f} ({vals['errors']}/{vals['count']})")
        print(f"  Count: {vals['count']}")

    # Overall metrics (mean and std of per-type/subtype scores)
    if accuracies: # Ensure there was at least one type with data
        report['overall_accuracy_mean'] = sum(accuracies) / len(accuracies)
        report['overall_accuracy_std'] = (sum([(x - report['overall_accuracy_mean']) ** 2 for x in accuracies]) / len(accuracies)) ** 0.5 if len(accuracies) > 1 else 0
        report['overall_macro_f1_mean'] = sum(f1_scores) / len(f1_scores)
        report['overall_macro_f1_std'] = (sum([(x - report['overall_macro_f1_mean']) ** 2 for x in f1_scores]) / len(f1_scores)) ** 0.5 if len(f1_scores) > 1 else 0
        report['overall_corruption_rate_mean'] = sum(corruption_rates) / len(corruption_rates)
        report['overall_corruption_rate_std'] = (sum([(x - report['overall_corruption_rate_mean']) ** 2 for x in corruption_rates]) / len(corruption_rates)) ** 0.5 if len(corruption_rates) > 1 else 0

    # Overall metrics based on all_true and all_pred (micro-average style for accuracy)
    if all_true: 
        overall_acc_micro = accuracy_score(all_true, all_pred)
        overall_f1_micro_macro = f1_score(all_true, all_pred, average='macro', zero_division=0) # Macro F1 on all combined non-error predictions
        report['overall_accuracy_micro'] = overall_acc_micro
        report['overall_macro_f1_all_samples'] = overall_f1_micro_macro
        print('-----------------------------')
        print(f"Overall Accuracy (micro-avg on non-error): {overall_acc_micro:.3f} ({sum(report['per_type_metric'][k]['correct_non_error'] for k in report['per_type_metric'])}/{sum(report['per_type_metric'][k]['total_non_error'] for k in report['per_type_metric'])})")
        print(f"Overall Macro F1 (on all non-error samples): {overall_f1_micro_macro:.3f}")

    print('-----------------------------')
    print(f"Mean Accuracy (avg of per-type acc): {report['overall_accuracy_mean']:.3f} (Std: {report['overall_accuracy_std']:.3f})")
    print(f"Mean Macro F1 (avg of per-type F1): {report['overall_macro_f1_mean']:.3f} (Std: {report['overall_macro_f1_std']:.3f})")
    print(f"Mean Corruption Rate (avg of per-type CR): {report['overall_corruption_rate_mean']:.3f} (Std: {report['overall_corruption_rate_std']:.3f})")

    # Save report
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(f"Report saved to {report_file}")
    print(f"Raw results saved to {raw_file}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate OpenToM Long dataset.')
    parser.add_argument('--model', type=str, default='gpt-4o', help='Model name to use.')
    parser.add_argument("--model_type", type=str, default="azure", choices=["openai", "gemini", "local", "azure"], help="Type of the model.")
    parser.add_argument('--method', type=str, default='baseline', choices=['baseline', 'cot', 'reason'], help='Evaluation method.')
    parser.add_argument('--num_problems', type=int, default=0, help='Number of problems to evaluate. 0 for all.')
    parser.add_argument('--random_example', action='store_true', help='Run a single random example and print its log.')
    parser.add_argument('--parallel_execution', action='store_true', help='Enable parallel execution of problem processing.')
    parser.add_argument('--num_parallel', type=int, default=os.cpu_count(), help='Number of parallel workers if parallel_execution is enabled.')
    
    args = parser.parse_args()
    load_prompts() # Load prompts once at the beginning
    evaluate_opentom_long(args)