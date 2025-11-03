import re
from typing import Dict, Tuple, Optional

def extract_solution(solution_str: str) -> Tuple[Optional[str], str]:
    """Extracts the final answer from the model's response string.
    
    Args:
        solution_str: Raw response string from the language model
        
    Returns:
        Tuple containing (extracted_answer, processed_string)
    """
    # Split response to isolate assistant output
    if "Assistant:" in solution_str:
        processed_str = solution_str.split("Assistant:", 1)[1]
    elif "<|im_start|>assistant" in solution_str:
        processed_str = solution_str.split("<|im_start|>assistant", 1)[1]
    else:
        if "<think>" not in solution_str:
            solution_str = "<think>" + solution_str
        processed_str = solution_str
    # Extract final answer using XML-style tags
    answer_pattern = r'<answer>(.*?)</answer>'
    matches = list(re.finditer(answer_pattern, processed_str, re.DOTALL))
    
    if not matches:
        print("[Error] No valid answer tags found")
        return None, processed_str
        
    final_answer = matches[-1].group(1).strip()
    return final_answer, processed_str


def check_model_answer(answer_text: str, ground_truth: Dict[str,str]) -> Optional[Dict[str, str]]:
    solution_label = ground_truth.get('answer_label', '')
    solution_choice = ground_truth.get('answer_choice', '')
    print(f"[Ground Truth] Answer: {solution_label}. {solution_choice}")
    if "(a)" in answer_text and "(b)" in answer_text:
        return False
    if solution_label != "" and solution_choice in answer_text.lower() and len(answer_text.lower().strip().split())>len(solution_choice.split())+1:
        return False 
    if solution_label == "":
        if answer_text.strip().strip('.').lower()==solution_choice.strip().lower():
            return True
    elif (solution_choice in answer_text.lower()) or (answer_text.strip().strip('.').lower() == solution_label):
        return True
    else:
        return False
def validate_response_structure(processed_str: str) -> bool:
    """Performs comprehensive validation of response structure.
    
    Args:
        processed_str: Processed response string from the model
        
    Returns:
        Boolean indicating whether all formatting requirements are met
    """
    print("\n[Structure Validation]")
    validation_passed = True

    # Check required tags
    tags = {
        'think_start': ('<think>', 1),
        'think_end': ('</think>', 1),
        'answer_start': ('<answer>', 1),
        'answer_end': ('</answer>', 1)
    }

    positions = {}
    for tag_name, (tag_str, expected_count) in tags.items():
        count = processed_str.count(tag_str)
        positions[tag_name] = pos = processed_str.find(tag_str)
        
        print(f"  {tag_str}: count={count}, position={pos}")
        
        if count != expected_count:
            print(f"  [Error] {tag_str} appears {count} times (expected {expected_count})")
            validation_passed = False

    # Verify tag order
    if (positions['think_start'] > positions['think_end'] or
        positions['think_end'] > positions['answer_start'] or
        positions['answer_start'] > positions['answer_end']):
        print("  [Error] Incorrect tag order: Expected <think>...</think><answer>...</answer>")
        validation_passed = False
    else:
        print("  Tag sequence validation passed")

    return validation_passed

def compute_score(data_source, solution_str: str, 
                 ground_truth: Dict[str, str],
                 format_reward: float = 0.1,
                 answer_reward: float = 1.0, extra_info = None) :
    """Computes comprehensive score for model response.
    
    Args:
        solution_str: Raw model response string
        ground_truth: Dictionary containing ground truth data
        format_reward: Points awarded/deducted for format correctness
        answer_reward: Points awarded/deducted for answer correctness
        
    Returns:
        Total score (sum of format and answer rewards)
    """
    print("\n" + "="*80)
    print(" Processing New Sample ".center(80, '='))
    answer_score=0
    format_score=0
    # Extract model answer
    answer_text, processed_str = extract_solution(solution_str)
    print(f"\n[Question]\n{ground_truth.get('question','')}")
    print(f"\n[Model Response]\n{processed_str}")

    # Validate response structure
    format_correct = validate_response_structure(processed_str)
    # format_score = format_reward if format_correct else -abs(format_reward)
    print(f"\n  Format validation: {'PASS' if format_correct else 'FAIL'}")
    # print(f"  Format score: {format_score}")

    if answer_text==None or format_correct==False:
        print("\n[Content Validation] Skipped due to format errors or missing answer")
        format_score=0
    else:
        format_score=format_reward
        if check_model_answer(answer_text,ground_truth):
            answer_score=answer_reward
    print(f"  Format score: {format_score}")
    total_score = format_score + answer_score
    print("\n" + "-"*80)
    print(f" Final Score ".center(80, '-'))
    print(f"  Format: {format_score}")
    print(f"  Answer: {answer_score}")
    print(f"  Total: {total_score}")
    print("="*80 + "\n")

    return total_score