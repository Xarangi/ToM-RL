#!/usr/bin/env python3
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import argparse


def load_model_data(results_dir, global_step):
    """Load data for a specific global_step from a results directory."""
    model_data = {}
    rd = Path(results_dir)
    x = global_step
    try:
        # ExploreToM
        files = list(rd.glob(f'explore*_global_step_{x}_*.json'))
        if files:
            with open(files[0], 'r') as f:
                data = json.load(f)
                model_data['explore_tom'] = data.get('overall_accuracy', 0)
        # FANToM
        files = list(rd.glob(f'fantom*_global_step_{x}_*.json'))
        if files:
            with open(files[0], 'r') as f:
                data = json.load(f)
                # Use 'accuracy_details_by_missed_info_accessibility'['inaccessible']['accuracy'] if present
                acc = data.get('accuracy_details_by_missed_info_accessibility', {}).get('inaccessible', {}).get('accuracy', None)
                if acc is not None:
                    model_data['fantom'] = acc
                else:
                    model_data['fantom'] = data.get('accuracy', 0)
        # HiToM
        files = list(rd.glob(f'hitom*_global_step_{x}_*.json'))
        if files:
            with open(files[0], 'r') as f:
                data = json.load(f)
                model_data['hitom_overall'] = data.get('overall_accuracy', 0)
                model_data['hitom_orders'] = data.get('accuracy_by_order', {})
        # OpenToM
        files = list(rd.glob(f'opentom*_global_step_{x}_*.json'))
        if files:
            with open(files[0], 'r') as f:
                data = json.load(f)
                total = data.get('num_total', 1)
                model_data['opentom_overall'] = (data.get('num_correct', 0) / max(total, 1)) * 100
                cats = {}
                per_type = data.get('per_type_metric', {})
                # Add location categories
                if 'location-fo' in per_type:
                    cats['location-fo'] = per_type['location-fo'].get('accuracy', 0) * 100
                if 'location-so' in per_type:
                    cats['location-so'] = per_type['location-so'].get('accuracy', 0) * 100
                # Aggregate accessibility from multihop categories
                acc_keys = ['multihop-so_accessibility', 'multihop-fo_accessibility']
                acc_vals = [per_type[k].get('accuracy', 0) for k in acc_keys if k in per_type]
                if acc_vals:
                    cats['accessibility'] = sum(acc_vals) / len(acc_vals) * 100
                # Aggregate fullness from multihop categories
                full_keys = ['multihop-fo_fullness', 'multihop-so_fullness']
                full_vals = [per_type[k].get('accuracy', 0) for k in full_keys if k in per_type]
                if full_vals:
                    cats['fullness'] = sum(full_vals) / len(full_vals) * 100
                model_data['opentom_categories'] = cats
        # Report List
        files = list(rd.glob(f'report_list*_global_step_{x}_*.json'))
        if files:
            with open(files[0], 'r') as f:
                data = json.load(f)
                model_data['fantom_report_list'] = {
                    'overall': data.get('overall_accuracy', 0),
                    'answerability': data.get('answerability_accuracy', 0),
                    'info_accessibility': data.get('info_accessibility_accuracy', 0)
                }
    except Exception as e:
        print(f"Error loading data in {results_dir}: {e}")
    return model_data

def organize_models(all_models):
    """Organize models according to specifications"""
    organized = []
    
    # 1. Baseline first, then CoT
    if "baseline" in all_models:
        organized.append("baseline")
    if "cot" in all_models:
        organized.append("cot")
    
    # 2. Models with "single" in the names
    single_models = [m for m in all_models if "single" in m and m not in ["baseline", "cot"]]
    organized.extend(sorted(single_models))
    
    # 3. Models with hi_exp, fan_exp, hi_fan (but not hi_fan_exp)
    special_models = []
    for m in all_models:
        if m not in organized and m not in ["baseline", "cot"]:
            if (("hi-exp" in m and "hi-fan-exp" not in m) or 
                ("fan-exp" in m and "hi-fan-exp" not in m) or 
                ("hi-fan" in m and "hi-fan-exp" not in m)):
                special_models.append(m)
    organized.extend(sorted(special_models))
    
    # 4. Finally models with hi_fan_exp
    hi_fan_exp_models = [m for m in all_models if "hi-fan-exp" in m and m not in organized]
    organized.extend(sorted(hi_fan_exp_models))
    
    return organized

def main():
    parser = argparse.ArgumentParser(description="Process result directories for global step files")
    parser.add_argument('results_dirs', nargs='+', help='Paths to result directories')
    args = parser.parse_args()
    # Initialize data storage
    all_data = {}
    # Load data for each provided directory
    for rd in args.results_dirs:
        orig_name = Path(rd).name.split("-results")[0]
        model_name = orig_name.split("-8-8")[0] if orig_name.endswith('-8-8') else orig_name
        # Prompt for global step for this directory
        step = input(f"Enter global step value for directory {orig_name}: ")
        data = load_model_data(rd, step)
        if data:
            all_data[model_name] = data
    organized_models = list(all_data.keys())
    
    # Create comprehensive table
    table_data = []
    
    for model_name in organized_models:
        if model_name not in all_data:
            continue
        model_data = all_data[model_name]
        if not model_data:
            continue
        # Always use the directory name as the model name
        hitom_orders = model_data.get('hitom_orders', {})
        def get_order_acc(order):
            v = hitom_orders.get(str(order), 0)
            if isinstance(v, dict):
                return v.get('accuracy', 0)
            return v
        row = {
            'Model': model_name,
            'ExploreToM_Overall': f"{model_data.get('explore_tom', 0):.1f}%",
            'FANToM_Overall': f"{model_data.get('fantom', 0):.1f}%",
            'HiToM_Overall': f"{model_data.get('hitom_overall', 0):.1f}%",
            'HiToM_Order1': f"{get_order_acc(1):.1f}%",
            'HiToM_Order2': f"{get_order_acc(2):.1f}%",
            'HiToM_Order3': f"{get_order_acc(3):.1f}%",
            'HiToM_Order4': f"{get_order_acc(4):.1f}%",
            'OpenToM_Overall': f"{model_data.get('opentom_overall', 0):.1f}%",
            'FANToM List_Overall': f"{model_data.get('fantom_report_list', {}).get('overall', 0):.1f}%",
            'FANToM List_Answerability': f"{model_data.get('fantom_report_list', {}).get('answerability', 0):.1f}%",
            'FANToM List_InfoAccess': f"{model_data.get('fantom_report_list', {}).get('info_accessibility', 0):.1f}%"
        }
        opentom_cats = model_data.get('opentom_categories', {})
        for cat, score in opentom_cats.items():
            clean_cat = cat.replace('multihop-', '').replace('_', '-')
            row[f'OpenToM_{clean_cat}'] = f"{score:.1f}%"
        table_data.append(row)
    
    # Create DataFrame
    df = pd.DataFrame(table_data)
    
    # Reorder columns to match desired layout
    column_order = ['Model', 'ExploreToM_Overall', 'FANToM_Overall', 'HiToM_Overall', 
                   'HiToM_Order1', 'HiToM_Order2', 'HiToM_Order3', 'HiToM_Order4',
                   'OpenToM_Overall']
    
    # Add OpenToM category columns in specific order
    opentom_order = ['OpenToM_location-fo', 'OpenToM_location-so', 'OpenToM_fullness', 'OpenToM_accessibility']
    opentom_cols = [col for col in opentom_order if col in df.columns]
    column_order.extend(opentom_cols)
    
    # Add FANToM List columns
    fantom_rl_cols = [col for col in df.columns if col.startswith('FANToM List_')]
    column_order.extend(sorted(fantom_rl_cols))
    
    # Reorder DataFrame
    df = df[column_order]
    
    # Save CSV
    df.to_csv('updated_comprehensive_table.csv', index=False)
    
    print("Updated Comprehensive Table:")
    print("=" * 120)
    print(df.to_string(index=False))
    
    # Extract numeric data for plotting
    def extract_numeric(value):
        if pd.isna(value) or value == '' or value == 'N/A':
            return 0
        return float(value.replace('%', ''))
    
    models = df['Model'].tolist()
    
    # Create separate visualizations
    # Plot 1: Overall Performance Comparison
    fig1, ax1 = plt.subplots(figsize=(12, 8))
    explore_scores = [extract_numeric(df.iloc[i]['ExploreToM_Overall']) for i in range(len(df))]
    fantom_scores = [extract_numeric(df.iloc[i]['FANToM_Overall']) for i in range(len(df))]
    hitom_scores = [extract_numeric(df.iloc[i]['HiToM_Overall']) for i in range(len(df))]
    opentom_scores = [extract_numeric(df.iloc[i]['OpenToM_Overall']) for i in range(len(df))]
    fantom_rl_scores = [extract_numeric(df.iloc[i]['FANToM List_Overall']) for i in range(len(df))]
    
    x = np.arange(len(models))
    width = 0.15
    
    ax1.bar(x - 2*width, explore_scores, width, label='ExploreToM', alpha=0.8)
    ax1.bar(x - width, fantom_scores, width, label='FANToM', alpha=0.8)
    ax1.bar(x, hitom_scores, width, label='HiToM', alpha=0.8)
    ax1.bar(x + width, opentom_scores, width, label='OpenToM', alpha=0.8)
    ax1.bar(x + 2*width, fantom_rl_scores, width, label='FANToM List', alpha=0.8)
    
    ax1.set_xlabel('Models', fontsize=18)
    ax1.set_ylabel('Accuracy (%)', fontsize=18)
    # ax1.set_title('Overall Performance Comparison')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=45, ha='right',fontsize=16)
    ax1.legend(fontsize=16)
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1.savefig('updated_overall_performance.png', dpi=300, bbox_inches='tight')
    
    # Plot 2: Baseline/COT vs Best Performers
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    benchmarks = ['ExploreToM', 'FANToM', 'HiToM', 'OpenToM', 'FANToM List']
    # Find index for baseline and cot
    try:
        baseline_idx = models.index('baseline')
    except ValueError:
        baseline_idx = 0
    try:
        cot_idx = models.index('cot')
    except ValueError:
        cot_idx = 0
    # For each benchmark, use max(baseline, cot)
    baseline_cot_scores = [max(explore_scores[baseline_idx], explore_scores[cot_idx]),
                          max(fantom_scores[baseline_idx], fantom_scores[cot_idx]),
                          max(hitom_scores[baseline_idx], hitom_scores[cot_idx]),
                          max(opentom_scores[baseline_idx], opentom_scores[cot_idx]),
                          max(fantom_rl_scores[baseline_idx], fantom_rl_scores[cot_idx])]
    
    # Find best scores and best model names
    all_scores = [explore_scores, fantom_scores, hitom_scores, opentom_scores, fantom_rl_scores]
    best_scores = [max(scores) for scores in all_scores]
    best_model_names = [models[np.argmax(scores)] for scores in all_scores]
    
    # Find best and worst performers not trained on each set
    def is_trained_on_set(model_name, set_name):
        """Check if model was trained on specific set based on name"""
        if set_name == 'ExploreToM':
            return 'exp' in model_name.lower()
        elif set_name == 'FANToM':
            return 'fan' in model_name.lower()
        elif set_name == 'HiToM':
            return 'hi' in model_name.lower()
        else:  # OpenToM and FANToM List - no models trained on these
            return False
    
    def is_baseline_or_cot(model_name):
        """Check if model is baseline or cot"""
        return model_name.lower() in ['baseline', 'cot']
    
    not_trained = []
    trained = []
    
    
    for i, (benchmark, scores) in enumerate(zip(benchmarks, all_scores)):
        # Filter out models trained on this set AND baseline/cot
        not_trained_indices = [j for j, model in enumerate(models) 
                              if not is_trained_on_set(model, benchmark) and not is_baseline_or_cot(model)]
        not_trained_scores = [scores[j] for j in not_trained_indices]
        not_trained_models = [models[j] for j in not_trained_indices]
        trained_indices = [j for j, model in enumerate(models) 
                              if is_trained_on_set(model, benchmark)]
        trained_scores = [scores[j] for j in trained_indices]
        trained_models = [models[j] for j in trained_indices]
        not_trained.append(np.mean(not_trained_scores)) if not_trained_scores else 0
        trained.append(np.mean(trained_scores)) if trained_scores else 0
    
    x = np.arange(len(benchmarks))
    base_width = 0.6 # Total width for bars in a group

    # Loop through each benchmark to plot its bars dynamically
    for i, benchmark in enumerate(benchmarks):
        # Determine which scores and labels to use for this benchmark
        scores_to_plot = []
        labels_to_plot = []

        # All benchmarks have these three bars
        scores_to_plot.extend([
            baseline_cot_scores[i],
            not_trained[i]
        ])
        labels_to_plot.extend([
            'Best of Baseline/COT',
            'Average when Not Trained'
        ])

        if benchmark in ['ExploreToM', 'FANToM', 'HiToM']:
            scores_to_plot.insert(1, trained[i])
            labels_to_plot.insert(1, 'Average when Trained')

        num_bars = len(scores_to_plot)
        bar_width = base_width / num_bars
        
        # Calculate the starting position to center the bars for this group
        start_pos = x[i] - (base_width / 2) + (bar_width / 2)
        
        colors = {
            'Best of Baseline/COT': 'lightblue',
            'Average when Not Trained': 'green',
            'Average when Trained': 'darkblue'
        }

        # Plot the bars for the current benchmark
        for j, (score, label) in enumerate(zip(scores_to_plot, labels_to_plot)):
            position = start_pos + j * bar_width
            # Only add the label to the legend once (for the first benchmark)
            legend_label = label if i == 0 else None
            ax2.bar(position, score, width=bar_width * 0.95, label=legend_label, alpha=0.8, color=colors[label])


    # Set x-tick labels with model names
    xtick_labels = []
    for i, bench in enumerate(benchmarks):
        label=f"{bench}"
        xtick_labels.append(label)

    ax2.set_xlabel('Benchmarks', fontsize=18)
    ax2.set_ylabel('Accuracy (%)', fontsize=18)
    # ax2.set_title('Performance Comparison: Baseline/COT vs Best vs Not-Trained Models')
    ax2.set_xticks(x)
    ax2.set_xticklabels(xtick_labels, rotation=0, ha='center', fontsize=16)
    ax2.legend(fontsize=16)
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig('updated_baseline_vs_best.png', dpi=300, bbox_inches='tight')
    
    # Plot 3: Performance Heatmap
    fig3, ax3 = plt.subplots(figsize=(10, 8))
    heatmap_data = []
    for i in range(len(df)):
        row_data = [
            extract_numeric(df.iloc[i]['ExploreToM_Overall']),
            extract_numeric(df.iloc[i]['FANToM_Overall']),
            extract_numeric(df.iloc[i]['HiToM_Overall']),
            extract_numeric(df.iloc[i]['OpenToM_Overall']),
            extract_numeric(df.iloc[i]['FANToM List_Overall'])
        ]
        heatmap_data.append(row_data)
    
    heatmap_df = pd.DataFrame(heatmap_data, 
                             index=models, 
                             columns=['ExploreToM', 'FANToM', 'HiToM', 'OpenToM', 'FANToM List'])
    
    sns.heatmap(heatmap_df, annot=True, fmt='.1f', cmap='RdYlBu_r', ax=ax3,
               cbar_kws={'label': 'Accuracy (%)'}, annot_kws={'size': 16})
    # ax3.set_title('Performance Heatmap')
    ax3.set_xlabel('Benchmarks', fontsize=18)
    ax3.set_ylabel('Models', fontsize=18)
    ax3.tick_params(axis='x', labelsize=16)
    ax3.tick_params(axis='y', labelsize=16, rotation=0)
    fig3.tight_layout()
    fig3.savefig('updated_performance_heatmap.png', dpi=300, bbox_inches='tight')
    
    # Plot 4: HiToM Orders Performance
    fig4, ax_hitom = plt.subplots(figsize=(10, 6))
    hitom_order_data = []
    for i in range(len(df)):
        orders = [extract_numeric(df.iloc[i][f'HiToM_Order{j}']) for j in range(1, 5)]
        hitom_order_data.append(orders)
    hitom_order_data = np.array(hitom_order_data).T
    x = np.arange(len(models))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    for i, (order_data, color) in enumerate(zip(hitom_order_data, colors)):
        ax_hitom.bar(x + i*0.2, order_data, 0.2, label=f'Order {i+1}', alpha=0.8, color=color)
    ax_hitom.set_xlabel('Models', fontsize=18)
    ax_hitom.set_ylabel('Accuracy (%)', fontsize=18)
    # ax_hitom.set_title('HiToM Performance by Order')
    ax_hitom.set_xticks(x + 0.3)
    ax_hitom.set_xticklabels(models, rotation=45, ha='right', fontsize=16)
    ax_hitom.legend(fontsize=16)
    ax_hitom.grid(True, alpha=0.3)
    fig4.tight_layout()
    fig4.savefig('updated_hitom_orders_visualization.png', dpi=300, bbox_inches='tight')
    
    print(f"\nOverall performance visualization saved to: updated_overall_performance.png")
    print(f"Baseline vs best visualization saved to: updated_baseline_vs_best.png")
    print(f"Performance heatmap saved to: updated_performance_heatmap.png")
    print(f"HiToM order visualization saved to: updated_hitom_orders_visualization.png")
    print(f"Updated CSV saved to: updated_comprehensive_table.csv")
    
    # Print summary
    print(f"\nSUMMARY:")
    print(f"Total models: {len(models)}")
    print(f"Model organization:")
    print(f"  1. Baseline: {[m for m in models if m == 'baseline']}")
    print(f"  2. CoT: {[m for m in models if m == 'cot']}")
    print(f"  3. Single models: {[m for m in models if 'single' in m]}")
    print(f"  4. Special models: {[m for m in models if m not in ['baseline', 'cot'] and 'single' not in m and 'hi-fan-exp' not in m]}")
    print(f"  5. Hi-Fan-Exp models: {[m for m in models if 'hi-fan-exp' in m]}")

if __name__ == "__main__":
    main()