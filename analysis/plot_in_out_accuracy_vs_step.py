import os
import re
import json
import argparse
import glob
import matplotlib.pyplot as plt
from collections import defaultdict

# Map model types to their identifying substrings in filenames
MODEL_TYPES = {
    'hitom': 'hitom',
    'fantom': 'fantom',
    'explore': 'explore',
    'opentom': 'opentom',
    'fantom_list': 'fantom_list',  # allow fantom_list to be included in in/out sets
}

# Helper to extract step from filename or model field
STEP_RE = re.compile(r'global_step_(\d+)')

def extract_step(meta):
    if 'model' in meta and (m := STEP_RE.search(str(meta['model']))):
        return int(m.group(1))
    if 'model_type' in meta and (m := STEP_RE.search(str(meta['model_type']))):
        return int(m.group(1))
    if 'filename' in meta and (m := STEP_RE.search(meta['filename'])):
        return int(m.group(1))
    return None

def get_model_type(filename):
    fname = filename.lower()
    for k, v in MODEL_TYPES.items():
        if v in fname:
            return k
    return None  # Will check for fantom_list in extract_accuracy

def extract_accuracy(model_type, meta):
    if model_type == 'hitom':
        # Average of orders 1,2,3 from accuracy_by_order
        accs = []
        if 'accuracy_by_order' in meta:
            for k in ['1', '2', '3']:
                if k in meta['accuracy_by_order']:
                    val = meta['accuracy_by_order'][k]
                    if isinstance(val, dict):
                        accs.append(val.get('accuracy'))
                    else:
                        accs.append(val)
        # Filter out None values (in case 'accuracy' missing)
        accs = [a for a in accs if a is not None]
        if accs:
            return sum(accs) / len(accs)
    elif model_type == 'fantom':
        # Use top-level accuracy
        return meta.get("accuracy_details_by_missed_info_accessibility")["inaccessible"]["accuracy"]
    elif model_type == 'explore':
        return meta.get('overall_accuracy')
    elif model_type == 'opentom':
        # Use num_correct/num_total or overall_accuracy_mean
        return meta.get("overall_accuracy_micro")
    elif model_type == 'fantom_list':
        return meta.get('overall_accuracy')
    return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--in_sets', nargs='+', default=['hitom', 'fantom', 'explore'],
                        help='List of in sets (hitom, fantom, explore)')
    parser.add_argument('--results_dir', default='results_table1', help='Results directory')
    args = parser.parse_args()

    in_sets = set([s.lower() for s in args.in_sets])
    out_sets = set(MODEL_TYPES.keys()) - in_sets

    # Gather all result files
    files = glob.glob(os.path.join(args.results_dir, '*global_step_*.json'))
    data = defaultdict(lambda: defaultdict(list))  # step -> model_type -> [accuracy]

    for f in files:
        model_type = get_model_type(f)
        with open(f) as fin:
            meta = json.load(fin)
            meta['filename'] = f
        # If no model_type, check if it's a fantom_list type (top-level overall_accuracy)
        if not model_type and 'overall_accuracy' in meta:
            model_type = 'fantom_list'
        if not model_type:
            continue
        step = extract_step(meta)
        if step is None:
            continue
        acc = extract_accuracy(model_type, meta)
        if acc is not None:
            data[step][model_type].append(acc)

    # For each step, compute average accuracy for in and out sets
    steps = sorted(data.keys())
    in_accs, out_accs = [], []
    for step in steps:
        in_vals = [v for k in in_sets for v in data[step].get(k, [])]
        out_vals = [v for k in out_sets for v in data[step].get(k, [])]
        if in_vals or out_vals:
            in_accs.append(sum(in_vals)/len(in_vals) if in_vals else None)
            out_accs.append(sum(out_vals)/len(out_vals) if out_vals else None)
    x_steps = list(range(len(in_accs)))

    plt.figure(figsize=(8,5))
    plt.plot(x_steps, in_accs, label=f'In sets: {", ".join(in_sets)}', marker='o')
    plt.plot(x_steps, out_accs, label=f'Out sets: {", ".join(out_sets)}', marker='x')
    plt.xlabel('Epoch', fontsize=18)
    plt.ylabel('Average Accuracy (%)', fontsize=18)
    # plt.title('Average Accuracy vs Step')
    plt.legend()
    plt.grid(True)
    plt.xlim(left=0)
    plt.xticks(x_steps, x_steps)
    plt.tight_layout()
    # Save plot with in_sets in filename
    in_sets_str = '_'.join(sorted(in_sets))
    out_path = f'accuracy_vs_step_in_{in_sets_str}.png'
    plt.savefig(out_path)
    print(f"Plot saved to {out_path}")
    plt.show()

if __name__ == '__main__':
    main()
