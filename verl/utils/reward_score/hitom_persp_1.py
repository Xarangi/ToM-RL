import re
from typing import Dict, Tuple, Optional, List, Any

def extract_solution(solution_str: str) -> Tuple[Optional[str], str]:
    """Extracts the final answer from the model's response string.
    """
    # existing logic...
    if "Assistant:" in solution_str:
        processed_str = solution_str.split("Assistant:", 1)[1]
    elif "<|im_start|>assistant" in solution_str:
        processed_str = solution_str.split("<|im_start|>assistant", 1)[1]
    else:
        if "<think>" not in solution_str:
            solution_str = "<think>" + solution_str
        processed_str = solution_str

    answer_pattern = r'<answer>(.*?)</answer>'
    matches = list(re.finditer(answer_pattern, processed_str, re.DOTALL))

    if not matches:
        print("[Error] No valid answer tags found")
        return None, processed_str

    final_answer = matches[-1].group(1).strip()
    return final_answer, processed_str


def extract_thinking(processed_str: str) -> Optional[str]:
    """Extracts reasoning text between <think> tags."""
    think_pattern = r'<think>(.*?)</think>'
    match = re.search(think_pattern, processed_str, re.DOTALL)
    return match.group(1).strip() if match else None


def extract_perspectives(processed_str: str) -> List[Tuple[str, str]]:
    """Extracts all perspectives as (perspective_key, content) tuples."""
    pattern = r'<perspective: ([^>]+)>(.*?)</perspective>'
    return [(m.group(1).strip(), m.group(2).strip())
            for m in re.finditer(pattern, processed_str, re.DOTALL)]


def validate_perspectives(perspectives: List[Tuple[str, str]], tom_seq: List[List[str]], perspective_reward_unit: float) -> float:
    """
    Validates that the <perspective> tags follow tom_seq structure.

    Returns:
        (pass_flag, score)
    """
    required = []
    # flatten seq to generate required order or sets
    for group in tom_seq:
        if len(group) > 1:
            temp = []
            for i in range(len(group)):
                if i==0:
                    temp.append(group[i])
                else:
                    temp.append(f"{temp[i-1]}: {group[i]}")
            required.append(temp)
        else:
            required.append(group)

    found_keys = [key for key, _ in perspectives]
    total_score = 0.0
    penalty = 0.0
    # check no extra perspectives
    extra = set(found_keys) - set(sum(required, []))
    if extra:
        penalty_per_extra = perspective_reward_unit * 0.2  # tweak this value as needed
        penalty = len(extra) * penalty_per_extra
        print(f"[Penalty] Unexpected perspectives found: {extra} (-{penalty:.3f})")

    per_group_reward = float(perspective_reward_unit) / len(required) if required else 0.0
    total_score-=penalty
    for group in required:
        if len(group)==0:
            if total_score==0:
                total_score=per_group_reward
            else:
                total_score=0
            continue
        group_score = 0.0
        idxs = []
        for k in group:
            idxs.append(found_keys.index(k) if k in found_keys else None)

        # Count matching sequence from start
        match_len = 0
        for i in range(len(group)):
            if idxs[i] is None:
                break
            if i > 0 and idxs[i] <= idxs[i - 1]:
                break
            match_len += 1

        if match_len > 0:
            group_score = (match_len / len(group)) * per_group_reward
            total_score += group_score
        if match_len < len(group):
            print(f"[Partial] Group {group}: matched {match_len}/{len(group)}")

    return max(0.0,total_score)


def validate_response_structure(processed_str: str) -> bool:
    """Performs comprehensive validation of response structure."""
    tags = {
        'think_start': ('<think>', 1),
        'think_end': ('</think>', 1),
        'answer_start': ('<answer>', 1),
        'answer_end': ('</answer>', 1)
    }
    positions = {}
    valid = True
    for name, (tag, expected) in tags.items():
        count = processed_str.count(tag)
        positions[name] = processed_str.find(tag)
        if count != expected:
            print(f"[Error] {tag} count {count}, expected {expected}")
            valid = False
    # order
    if not (positions['think_start'] < positions['think_end'] <
            positions['answer_start'] < positions['answer_end']):
        print("[Error] Incorrect tag order")
        valid = False
    return valid

def check_model_answer(answer_text: str, ground_truth: Dict[str,str]) -> Optional[Dict[str, str]]:
    solution_label = ground_truth.get('answer_label', '')
    solution_choice = ground_truth.get('answer_choice', '')
    print(f"[Ground Truth] Answer: {solution_label}. {solution_choice}")
    if (solution_choice in answer_text.lower()) or (answer_text.strip().strip('.').lower() == solution_label):
        return True
    else:
        return False

def compute_score(data_source: Any,
                 solution_str: str,
                 ground_truth: Dict[str, Any],
                 format_reward: float = 0.1,
                 answer_reward: float = 1.0,
                 perspective_reward_unit: float = 0.6,
                 extra_info: Dict[str, Any] = None) -> float:
    """Computes comprehensive score for model response including perspective tags."""
    print("\n" + "="*30 + " Processing New Sample " + "="*30)
    answer_score = 0.0
    format_score = 0.0
    perspective_score = 0.0

    answer_text, processed_str = extract_solution(solution_str)
    print(f"\n[Question]\n{ground_truth.get('question','')}")
    print(f"\n[Model Response]\n{processed_str}")

    thinking = extract_thinking(processed_str)
    perspectives = extract_perspectives(processed_str)
    tom_seq = extra_info.get('tom_seq', [])
    tom_type = extra_info.get('tom_type', 0)
    print(f"\n[ToM Sequence GT]\n{tom_seq}")
    print(f"\n[ToM Sequence Extracted] {[p[0] for p in perspectives]}")

    # format
    if validate_response_structure(processed_str):
        format_score = format_reward
        if check_model_answer(answer_text,ground_truth):
            answer_score=answer_reward
        # perspective validation
        if tom_seq:
            perspective_score = validate_perspectives(perspectives, tom_seq, perspective_reward_unit)

    total = format_score + answer_score + perspective_score
    print(f"Scores -> Format: {format_score}, Answer: {answer_score}, Perspective: {perspective_score}")
    print(f"Total score: {total}\n")
    return total
