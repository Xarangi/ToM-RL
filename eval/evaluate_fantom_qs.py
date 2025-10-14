import json
import argparse
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import random
import datetime
from llm_utils import LanguageModel # Added import
import re
import os
LIST_QUESTIONS_FILE = "../input/list_questions_inaccessible.jsonl"


class MinimalFantomEvalList:
    def __init__(self, args):
        self.args = args
        self.lm = LanguageModel(model_name=self.args.model, model_type=self.args.model_type) # Instantiate LM here
        with open(LIST_QUESTIONS_FILE, "r", encoding="utf-8") as f:
            self.qas = [json.loads(line) for line in f if line.strip() and not line.strip().startswith("//")]
        self.qas=self.qas[:500]

    def evaluate_list_q(self, qa, model_response):
        excluded_aware = False
        included_unaware = False
        if model_response=="":
            return "error","",""
        for char in qa['correct_answer']:
            if char.lower() not in model_response.lower():
                excluded_aware = True
                break
        for char in qa['wrong_answer']:
            if char.lower() in model_response.lower():
                included_unaware = True
                break
        overall = not (excluded_aware or included_unaware)
        return overall, excluded_aware, included_unaware

    def process_qa(self, qa):
        prompt = qa['input_text']
        if self.args.method == "cot":
            prompt += " Let's think step by step."
        elif self.args.method == "baseline":
            prompt += " Answer with just the names in a list format"
        # self.lm is now initialized in __init__
        if not self.args.method == "reason":
            response = self.lm.get_output(prompt)
            if self.args.method == "cot":
                messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}, {"role": "user", "content": "Now answer with just the names in a list format"}]
                response = self.lm.get_output(messages=messages)
        else:
            persp=True
            if persp:
                sys_prompt = "You are a theory-of-mind reasoning agent. You first think and then provide the answer. These are enclosed within <think> and <answer> tags respectively. When reasoning, you should simulate the perspective of the relevant agents. To simulate a character A's perspective, you must list the events that they know, within <perspective> tags: Eg. <perspective: A> events known to A </perspective>. You can also simulate perspectives recursively: After simulating A's perspective, you can simulate A's perspective of another character B's perspective (list of events B knows from A's perspective) like: <perspective: A: B> perspective of B from A's view </perspective> This can be extended: for eg. <perspective: A: B: C> for recursive perspective of C from B's perspective from A's perspective>. Ensure you compute perspectives whenever necessary, especially when asked the beliefs of other agents. Example: If question about B's thoughts on C's thoughts about X: Response: <think> ... <perspective: B> ... </perspective> <perspective: B: C> ... </perspective> ..... </think> <answer> answer </answer>\n Ensure: 1. All opened tags are closed using the appropriate closing tag\n 2. There's an answer in the stated format enclosed within <answer> </answer> tags at the end of the output.\n 3. <think> </think> tags enclose all reasoning and close before the answer starts."
            else:
                sys_prompt = "You are a helpful assistant. You first think about the reasoning process and then provide the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\n"
            prompt+= "\nAfter reasoning step-by-step, provide your answer in the format: <answer> [name1, name2, ...] </answer>. Eg. <answer> [A, B, C]</answer>\n"
            answer= self.lm.get_output(messages = [{"role": "system", "content": f"{sys_prompt}"}, {"role": "user", "content": f"{prompt}"}], temperature = 0.6)
            if not answer:
                answer = ""
            answer_pattern = r'<answer>(.*?)</answer>'
            matches = list(re.finditer(answer_pattern, answer, re.DOTALL))
            
            if not matches:
                print("[Error] No valid answer tags found")
                response = ""
            else:
                response = matches[-1].group(1).strip()
            
        overall, excluded, included = self.evaluate_list_q(qa, response)
        qa['model_response'] = response
        qa['log']= answer
        qa['evaluation'] = overall
        qa['excluded_aware'] = excluded
        qa['included_unaware'] = included
        return qa, overall

    def run(self):
        results = []
        correct_count = 0
        total_count=0
        print("Evaluating list questions in parallel...")
        with ThreadPoolExecutor(max_workers=self.args.num_workers) as executor:
            futures = [executor.submit(self.process_qa, qa) for qa in self.qas]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Questions"):
                qa, overall = future.result()
                results.append(qa)
                if overall=="error":
                    continue
                if overall:
                    correct_count += 1
                total_count+=1
        ans_total = 0
        ans_correct = 0
        info_total = 0
        info_correct = 0
        for qa in results:
            if qa['evaluation']=="error":
                continue
            if qa['question_type'] == "answerability_list":
                ans_total += 1
                if qa['evaluation']:
                    ans_correct += 1
            elif qa['question_type'] == "info_accessibility_list":
                info_total += 1
                if qa['evaluation']:
                    info_correct += 1
        overall_total = len(self.qas)
        overall_accuracy = (correct_count / total_count * 100) if total_count > 0 else 0
        ans_accuracy = (ans_correct / ans_total * 100) if ans_total > 0 else 0
        info_accuracy = (info_correct / info_total * 100) if info_total > 0 else 0
        report = {
            "total_questions": overall_total,
            "overall_correct": correct_count,
            "overall_accuracy": overall_accuracy,
            "answerability_total": ans_total,
            "answerability_correct": ans_correct,
            "answerability_accuracy": ans_accuracy,
            "info_accessibility_total": info_total,
            "info_accessibility_correct": info_correct,
            "info_accessibility_accuracy": info_accuracy
        }
        print("\nEvaluation Report:")
        print(json.dumps(report, indent=4))

        results_dir = Path("../results")
        results_dir.mkdir(exist_ok=True)
        raw_dir = Path("../results/raw")
        raw_dir.mkdir(exist_ok=True)

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        method_name = self.args.method
        model_name_sanitized = self.args.model.replace('/', '_').replace('\\\\', '_')

        raw_results_filename = raw_dir / f"evaluated_list_{model_name_sanitized}_{method_name}_{timestamp}.json"
        report_filename = results_dir / f"report_list_{model_name_sanitized}_{method_name}_{timestamp}.json"

        with open(raw_results_filename, "w", encoding='utf-8') as f:  # Added encoding
            json.dump(results, f, indent=4)
        print(f"Raw evaluation results saved to {raw_results_filename}")

        with open(report_filename, "w", encoding='utf-8') as f:  # Added encoding
            json.dump(report, f, indent=4)
        print(f"Evaluation report saved to {report_filename}")

def main(args):
    evaluator = MinimalFantomEvalList(args) # evaluator.lm is now set here
    if args.random_sample:
        random_qa = random.choice(evaluator.qas)
        print("Randomly selected question:")
        print(json.dumps(random_qa, indent=4))
        # process_qa will use evaluator.lm which is already initialized
        processed_qa, overall = evaluator.process_qa(random_qa)
        print("\nProcessed result:")
        print(json.dumps(processed_qa, indent=4))
    else:
        evaluator.run()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate minimal FANToM list questions (free-form) with optional CoT."
    )
    parser.add_argument('--model', type=str, required=True,
                        help="Name/path of the language model to evaluate.")
    parser.add_argument('--model_type', type=str, required=True,
                        help="Name/path of the language model to evaluate.")
    parser.add_argument('--method', type=str, choices=['cot', 'baseline', 'reason'], default='baseline', help="Method to use for evaluation.")
    parser.add_argument('--num-workers', type=int, default=os.cpu_count(),
                        help="Number of workers for parallel evaluation.")
    parser.add_argument('--random-sample', action='store_true',
                        help="Pick a random sample from the dataset and run the chosen method on it.")
    parser.add_argument('--parallel_execution', action='store_true', help="Enable or disable parallel execution.")

    args = parser.parse_args()
    main(args)
