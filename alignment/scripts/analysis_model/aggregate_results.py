#!/usr/bin/env python3
"""
Aggregate alignment results and generate report with plots.

Output: data/ (CSVs) + figures/ (PNGs) (single folder, overwritten on each run)

Creates:
- report.md - Markdown report
- report.docx - Word document (if python-docx available)
- training/ - Training dataset figures
- fdi16/ - FDI16 dataset figures
- comparison/ - Cross-dataset comparison figures
  - comparison_cd_template.png - CD to canonical templates
  - comparison_cd_target.png - CD to per-sample targets (training only)

Usage:
    # All methods -> data/ + figures/
    python scripts/analysis_model/aggregate_results.py

    # Only ICP and PointNet
    python scripts/analysis_model/aggregate_results.py --methods icp,pointnet

    # Custom output directory (relative to reports/)
    python scripts/analysis_model/aggregate_results.py --output-dir custom_report
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
OUTPUT_BASE = PROJECT_ROOT / "instance" / "analysis" / "model_alignment"
METHODS_DIR = OUTPUT_BASE / "methods"
DATA_DIR = OUTPUT_BASE / "data"
FIGURES_DIR = OUTPUT_BASE / "figures"

# Method display names and colors (full set)
ALL_METHOD_NAMES = {
    'icp': 'ICP',
    'icppca': 'PCA',
    'pointnet': 'PointNet',
    'pointnetlk': 'PointNetLK',
    'pointnet_icppca': 'rPointNet',
    'pcaicp_pointnet': 'gPCA',
    'pcaicp_pointnet_refine': 'gPCA-rPointNet',
}
ALL_METHOD_ORDER = ['icp', 'icppca', 'pointnet', 'pointnetlk', 'pointnet_icppca', 'pcaicp_pointnet', 'pcaicp_pointnet_refine']
ALL_METHOD_COLORS = {
    'icp': '#d62728',
    'icppca': '#9467bd',
    'pointnet': '#2ca02c',
    'pointnetlk': '#8c564b',
    'pointnet_icppca': '#ff7f0e',
    'pcaicp_pointnet': '#1f77b4',
    'pcaicp_pointnet_refine': '#17becf',
}

# These will be set by main() based on --methods argument
METHOD_NAMES = ALL_METHOD_NAMES.copy()
METHOD_ORDER = ALL_METHOD_ORDER.copy()
METHOD_COLORS = ALL_METHOD_COLORS.copy()

PAIR_CLASS_ORDER = ['U1', 'U2', 'U3', 'U4', 'U5', 'U6', 'U7']
PAIR_CLASS_NAMES = {
    'U1': 'Central Incisor',
    'U2': 'Lateral Incisor',
    'U3': 'Canine',
    'U4': 'First Premolar',
    'U5': 'Second Premolar',
    'U6': 'First Molar',
    'U7': 'Second Molar',
}
PAIR_CLASS_NAMES_UPPER = {
    'U1': 'Upper Central Incisor',
    'U2': 'Upper Lateral Incisor',
    'U3': 'Upper Canine',
    'U4': 'Upper First Premolar',
    'U5': 'Upper Second Premolar',
    'U6': 'Upper First Molar',
    'U7': 'Upper Second Molar',
}
METHOD_TYPE = {
    'icp': 'Classical',
    'icppca': 'Classical',
    'pointnet': 'Neural',
    'pointnet_cd': 'Neural',
    'pointnet_icppca': 'Hybrid',
    'pointnet2': 'Neural',
    'pointnetvae': 'Neural',
}

MCD_SCALE = 1000.0
MCD_LABEL = 'Chamfer Distance (CD, ×10⁻³)'
BOX_FLIER_PROPS = {
    'marker': 'o',
    'markersize': 2.0,
    'markerfacecolor': 'none',
    'markeredgecolor': '#555555',
    'markeredgewidth': 0.6,
    'alpha': 0.65,
}


def is_session_id(name: str) -> bool:
    """Check if a name looks like a session ID (timestamp format)."""
    return name.startswith('20') and '__model_' in name


def extract_method_from_session_id(session_id: str) -> str:
    """Extract method name from session ID."""
    if '__model_' in session_id:
        return session_id.split('__model_')[1]
    return session_id


def load_all_results():
    """Load all CD results from session eval pkl files.

    Scans instance/sessions/ for eval_training.pkl and eval_fdi16.pkl,
    extracts CD metrics, and returns DataFrames keyed by (dataset, method).

    Falls back to methods/cd.csv if eval pkls are not found.
    """
    from alignment.utils.data import list_active_sessions
    from alignment.utils.eval_store import load_eval_pkl, eval_pkl_exists

    results = {}
    dataset_map = {'val': 'Training', 'fdi16': 'FDI16'}
    sessions_loaded = 0

    # Primary: load from session eval pkls
    sessions = list_active_sessions()
    for s in sessions:
        method = s['method']
        session_dir = s['session_dir']

        for eval_ds, ds_label in dataset_map.items():
            if not eval_pkl_exists(session_dir, eval_ds):
                continue

            samples = load_eval_pkl(session_dir, eval_ds)

            # For training dataset, get val sample IDs from dataset.json
            # to filter out any train-split samples that leaked into cache
            val_ids = None
            if eval_ds == 'val':
                import json
                ds_json = session_dir / 'data' / 'dataset.json'
                if ds_json.exists():
                    with open(ds_json) as djf:
                        ds_meta = json.load(djf)
                    val_lists = ds_meta.get('val', {})
                    if isinstance(val_lists, dict):
                        val_ids = set()
                        for id_list in val_lists.values():
                            val_ids.update(str(sid) for sid in id_list)

            rows = []
            for sample_id, data in samples.items():
                # Skip train-split samples if we have val_ids
                if val_ids is not None and sample_id not in val_ids:
                    continue
                row = {
                    'pair_class': data.get('pair_class', ''),
                    'sample_id': sample_id,
                    'tooth_class': data.get('tooth_class', ''),
                    'split': data.get('split', 'val'),
                    'cd_template': data.get('cd_template'),
                }
                cd_target = data.get('cd_target')
                if cd_target is not None:
                    row['cd_target'] = cd_target
                rows.append(row)

            if rows:
                df = pd.DataFrame(rows)
                df['method'] = method
                df['session_id'] = s['session_id']
                df['dataset'] = ds_label
                key = (ds_label, method)
                results[key] = df
                sessions_loaded += 1

    if sessions_loaded > 0:
        print(f"  Loaded {sessions_loaded} dataset/method combos from session eval pkls")
        return results

    # Fallback: load from methods/cd.csv (legacy)
    print("  No eval pkls found, falling back to methods/cd.csv")
    if not METHODS_DIR.exists():
        return results

    for method_dir in sorted(METHODS_DIR.iterdir()):
        if not method_dir.is_dir():
            continue
        dir_name = method_dir.name
        for ds_folder, ds_label in dataset_map.items():
            csv_path = method_dir / ds_folder / "cd.csv"
            if not csv_path.exists():
                continue
            df = pd.read_csv(csv_path)
            df['method'] = dir_name
            df['session_id'] = dir_name
            df['dataset'] = ds_label
            results[(ds_label, dir_name)] = df

    return results


def compute_statistics(results):
    """Compute summary statistics.

    For training data with dual CD columns (cd_target and cd_template):
    - cd_target: CD against per-sample ground truth
    - cd_template: CD against canonical template

    For FDI16 data:
    - cd_template: CD against template (no ground truth available)
    """
    stats = []

    for (dataset, method), df in results.items():
        dataset_name = dataset  # Already 'Training' or 'FDI16'

        # Determine CD columns based on dataset
        has_dual_cd = 'cd_target' in df.columns and 'cd_template' in df.columns

        if dataset == 'Training':
            if has_dual_cd:
                cd_cols = {'cd_target': 'CD Target', 'cd_template': 'CD Template'}
            else:
                cd_cols = {'cd': 'Mean CD'}
        else:
            # FDI16 only has template CD
            cd_col = 'cd_template' if 'cd_template' in df.columns else 'cd'
            cd_cols = {cd_col: 'CD Template'}

        # Overall stats
        stat_row = {
            'Dataset': dataset_name,
            'Method': METHOD_NAMES.get(method, method),
            'method_key': method,
            'Pair Class': 'All', 'Pair_Class': 'All',
            'N': len(df), 'N_val': len(df),
        }
        for col, label in cd_cols.items():
            prefix = label.replace(' ', '_')
            stat_row[f'Mean_{prefix}'] = df[col].mean()
            stat_row[f'Median_{prefix}'] = df[col].median()
            stat_row[f'Std_{prefix}'] = df[col].std()
            stat_row[f'Min_{prefix}'] = df[col].min()
            stat_row[f'Max_{prefix}'] = df[col].max()
        # Backwards compatibility - also store as 'Mean CD', etc.
        primary_col = 'cd_target' if has_dual_cd and dataset == 'Training' else list(cd_cols.keys())[0]
        stat_row['Mean CD'] = df[primary_col].mean()
        stat_row['Median CD'] = df[primary_col].median()
        stat_row['Std CD'] = df[primary_col].std()
        stat_row['Min CD'] = df[primary_col].min()
        stat_row['Max CD'] = df[primary_col].max()
        stats.append(stat_row)

        # Per-class stats
        for pc in df['pair_class'].unique():
            pc_df = df[df['pair_class'] == pc]
            stat_row = {
                'Dataset': dataset_name,
                'Method': METHOD_NAMES.get(method, method),
                'method_key': method,
                'Pair Class': pc, 'Pair_Class': pc,
                'N': len(pc_df), 'N_val': len(pc_df),
            }
            for col, label in cd_cols.items():
                prefix = label.replace(' ', '_')
                stat_row[f'Mean_{prefix}'] = pc_df[col].mean()
                stat_row[f'Median_{prefix}'] = pc_df[col].median()
                stat_row[f'Std_{prefix}'] = pc_df[col].std()
                stat_row[f'Min_{prefix}'] = pc_df[col].min()
                stat_row[f'Max_{prefix}'] = pc_df[col].max()
            # Backwards compatibility
            stat_row['Mean CD'] = pc_df[primary_col].mean()
            stat_row['Median CD'] = pc_df[primary_col].median()
            stat_row['Std CD'] = pc_df[primary_col].std()
            stat_row['Min CD'] = pc_df[primary_col].min()
            stat_row['Max CD'] = pc_df[primary_col].max()
            stats.append(stat_row)

    return pd.DataFrame(stats)


# ============================================================
# FIGURE GENERATION FUNCTIONS
# ============================================================

def create_overall_barplot(stats_df, dataset_name, output_path):
    """Create bar plot for overall performance."""
    overall = stats_df[(stats_df['Dataset'] == dataset_name) & (stats_df['Pair Class'] == 'All')].copy()

    if overall.empty:
        return

    overall['sort_order'] = overall['method_key'].map({m: i for i, m in enumerate(METHOD_ORDER)})
    overall = overall.sort_values('sort_order')
    overall['Mean CD'] = overall['Mean CD'] * MCD_SCALE
    overall['Std CD'] = overall['Std CD'] * MCD_SCALE

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = [METHOD_COLORS.get(m, '#999999') for m in overall['method_key']]
    bars = ax.bar(overall['Method'], overall['Mean CD'], color=colors, edgecolor='black', linewidth=0.5)

    ax.errorbar(overall['Method'], overall['Mean CD'], yerr=overall['Std CD'],
               fmt='none', color='black', capsize=4, capthick=1)

    # No text annotations on bars to avoid clutter

    ax.set_ylabel(MCD_LABEL)
    ax.set_title(f'{dataset_name} Dataset - Overall Performance\n(n={overall["N"].iloc[0]} per method)',
                 fontsize=12, fontweight='bold')
    ax.set_ylim(0, max(overall['Mean CD'] + overall['Std CD']) * 1.3)
    ax.grid(axis='y', alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=15, ha='right')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path.name}")


def create_perclass_barplot(stats_df, dataset_name, output_path):
    """Create per-class bar plot."""
    perclass = stats_df[(stats_df['Dataset'] == dataset_name) & (stats_df['Pair Class'] != 'All')].copy()

    if perclass.empty:
        return

    perclass['Mean CD'] = perclass['Mean CD'] * MCD_SCALE
    perclass['Std CD'] = perclass['Std CD'] * MCD_SCALE

    # Get unique classes in this dataset
    classes_in_data = [pc for pc in PAIR_CLASS_ORDER if pc in perclass['Pair Class'].unique()]
    n_classes = len(classes_in_data)
    n_methods = len(METHOD_ORDER)

    # Adjust layout based on number of classes
    if n_classes == 1:
        # Single class: wider bars, more spacing, smaller figure
        fig, ax = plt.subplots(figsize=(8, 6))
        width = 0.6
        # Place methods as separate x positions
        x_positions = np.arange(n_methods)

        method_data = perclass[perclass['Pair Class'] == classes_in_data[0]]
        for i, method in enumerate(METHOD_ORDER):
            row = method_data[method_data['method_key'] == method]
            if row.empty:
                continue
            mean_val = row['Mean CD'].iloc[0]
            std_val = row['Std CD'].iloc[0]
            ax.bar(i, mean_val, width,
                   label=METHOD_NAMES[method],
                   color=METHOD_COLORS[method],
                   edgecolor='black', linewidth=0.5)
            ax.errorbar(i, mean_val, yerr=std_val, fmt='none',
                       color='black', capsize=4, capthick=1)

        ax.set_xticks(x_positions)
        ax.set_xticklabels([METHOD_NAMES[m] for m in METHOD_ORDER], fontsize=10)
        ax.set_xlabel('Method')
        subtitle = f'{classes_in_data[0]} - {PAIR_CLASS_NAMES[classes_in_data[0]]}'
        ax.set_title(f'{dataset_name} Dataset - {subtitle}', fontsize=12, fontweight='bold')
    else:
        # Multiple classes: grouped bars
        fig, ax = plt.subplots(figsize=(14, 6))
        x = np.arange(n_classes)
        width = 0.18
        offsets = np.linspace(-1.5*width, 1.5*width, n_methods)

        for i, method in enumerate(METHOD_ORDER):
            method_data = perclass[perclass['method_key'] == method]
            if method_data.empty:
                continue

            means = []
            stds = []
            for pc in classes_in_data:
                pc_row = method_data[method_data['Pair Class'] == pc]
                if not pc_row.empty:
                    means.append(pc_row['Mean CD'].iloc[0])
                    stds.append(pc_row['Std CD'].iloc[0])
                else:
                    means.append(0)
                    stds.append(0)

            ax.bar(x + offsets[i], means, width,
                   label=METHOD_NAMES[method],
                   color=METHOD_COLORS[method],
                   edgecolor='black', linewidth=0.5)
            ax.errorbar(x + offsets[i], means, yerr=stds, fmt='none',
                       color='black', capsize=2, capthick=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels([f'{pc}\n{PAIR_CLASS_NAMES[pc]}' for pc in classes_in_data], fontsize=9)
        ax.set_xlabel('Tooth Class')
        ax.legend(loc='upper left')
        ax.set_title(f'{dataset_name} Dataset - Per-Class Performance', fontsize=12, fontweight='bold')

    ax.set_ylabel(MCD_LABEL)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path.name}")


def create_heatmap(stats_df, dataset_name, output_path):
    """Create heatmap of per-class performance."""
    perclass = stats_df[(stats_df['Dataset'] == dataset_name) & (stats_df['Pair Class'] != 'All')].copy()
    overall = stats_df[(stats_df['Dataset'] == dataset_name) & (stats_df['Pair Class'] == 'All')].copy()

    if perclass.empty and overall.empty:
        return

    if not overall.empty:
        overall_row = overall[['Method', 'method_key', 'Mean CD']].copy()
        overall_row['Pair Class'] = 'All'
        perclass = pd.concat([overall_row, perclass], ignore_index=True)

    pivot = perclass.pivot_table(
        index='Pair Class',
        columns='Method',
        values='Mean CD',
        aggfunc='first'
    )
    pivot = pivot * MCD_SCALE

    method_order_names = [METHOD_NAMES[m] for m in METHOD_ORDER if METHOD_NAMES[m] in pivot.columns]
    pivot = pivot[method_order_names]
    heatmap_order = ['All'] + [pc for pc in PAIR_CLASS_ORDER if pc in pivot.index]
    pivot = pivot.reindex([pc for pc in heatmap_order if pc in pivot.index])

    fig_h = max(4.9, 0.52 * len(pivot) + 0.9)
    fig, ax = plt.subplots(figsize=(6.4, fig_h))

    sns.heatmap(pivot, annot=True, fmt='.2f', cmap='RdYlGn_r',
                ax=ax, cbar_kws={'label': MCD_LABEL, 'shrink': 0.85},
                linewidths=0.5, linecolor='white')

    ax.set_title(f'{dataset_name} Dataset - Per-Class Mean CD Heatmap', fontsize=11, fontweight='bold')
    ax.set_xlabel('Method')
    ax.set_ylabel('Tooth Class')

    yticklabels = []
    for pc in pivot.index:
        if pc == 'All':
            yticklabels.append('All | All Classes')
        else:
            yticklabels.append(f'{pc:<3}| {PAIR_CLASS_NAMES[pc]}')
    ax.set_yticklabels(yticklabels, rotation=0)
    for label in ax.get_yticklabels():
        label.set_fontfamily('DejaVu Sans Mono')
        label.set_horizontalalignment('right')
    ax.tick_params(axis='y', pad=8, length=0)
    ax.tick_params(axis='x', rotation=35)
    plt.setp(ax.get_xticklabels(), ha='right')
    fig.subplots_adjust(left=0.34, right=0.93, top=0.92, bottom=0.16)

    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path.name}")


def create_boxplot(results, dataset_key, dataset_name, output_path, y_max=None, cd_metric='cd_target'):
    """Create box plot of CD distributions.

    Args:
        cd_metric: Which CD column to use ('cd_target' or 'cd_template').
    """
    dfs = []
    for (ds, method), df in results.items():
        if ds == dataset_key:
            df_copy = df.copy()
            df_copy['Method'] = METHOD_NAMES.get(method, method)
            df_copy['method_key'] = method
            # Use requested cd_metric, with fallbacks
            if cd_metric in df_copy.columns:
                cd_col = cd_metric
            elif cd_metric == 'cd_target' and 'cd_target' in df_copy.columns:
                cd_col = 'cd_target'
            elif 'cd_template' in df_copy.columns:
                cd_col = 'cd_template'
            else:
                cd_col = 'cd'
            df_copy['cd'] = df_copy[cd_col] * MCD_SCALE
            dfs.append(df_copy)

    if not dfs:
        return

    combined = pd.concat(dfs, ignore_index=True)
    combined['sort_order'] = combined['method_key'].map({m: i for i, m in enumerate(METHOD_ORDER)})
    combined = combined.sort_values('sort_order')

    fig, ax = plt.subplots(figsize=(4.8, 4.2))

    palette = {METHOD_NAMES[m]: METHOD_COLORS[m] for m in METHOD_ORDER}
    order = [METHOD_NAMES[m] for m in METHOD_ORDER if METHOD_NAMES[m] in combined['Method'].unique()]

    sns.boxplot(data=combined, x='Method', y='cd', hue='Method',
                palette=palette, ax=ax, order=order, legend=False,
                width=0.52,
                flierprops=BOX_FLIER_PROPS,
                showmeans=True, meanprops={'marker': 'x', 'markerfacecolor': 'black',
                                           'markeredgecolor': 'black', 'markersize': 8})

    ax.set_ylabel(MCD_LABEL, labelpad=12)
    ax.set_xlabel('')
    metric_label = 'CD Target' if cd_metric == 'cd_target' else 'CD Template'
    ax.set_title(f'{dataset_name} Dataset - {metric_label} Distribution (All Classes)',
                 fontsize=11, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    ax.tick_params(axis='x', rotation=30)
    plt.setp(ax.get_xticklabels(), ha='right')
    if y_max is None:
        ax.set_ylim(bottom=0)
    else:
        ax.set_ylim(0, y_max + 4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path.name}")


def create_classwise_boxplot(results, dataset_key, dataset_name, output_path, cd_metric='cd_target'):
    """Create single grouped boxplot: X=tooth class, hue=method.

    Args:
        cd_metric: Which CD column to use ('cd_target' or 'cd_template').
    """
    dfs = []
    for (ds, method), df in results.items():
        if ds == dataset_key:
            df_copy = df.copy()
            df_copy['Method'] = METHOD_NAMES.get(method, method)
            df_copy['method_key'] = method
            # Use requested cd_metric, with fallbacks
            if cd_metric in df_copy.columns:
                cd_col = cd_metric
            elif cd_metric == 'cd_target' and 'cd_target' in df_copy.columns:
                cd_col = 'cd_target'
            elif 'cd_template' in df_copy.columns:
                cd_col = 'cd_template'
            else:
                cd_col = 'cd'
            df_copy['cd'] = df_copy[cd_col] * MCD_SCALE
            dfs.append(df_copy)

    if not dfs:
        return

    combined = pd.concat(dfs, ignore_index=True)

    # Classes present in data
    classes_in_data = [pc for pc in PAIR_CLASS_ORDER if pc in combined['pair_class'].unique()]
    if combined.empty:
        return

    # Add "All Classes" label for full dataset, then per-class labels
    combined['Tooth Class'] = combined['pair_class'].map(
        lambda pc: f"{pc}\n{PAIR_CLASS_NAMES.get(pc, pc)}"
    )
    # Create an "All\nClasses" copy of the full dataset
    all_copy = combined.copy()
    all_copy['Tooth Class'] = 'All\nClasses'
    combined = pd.concat([all_copy, combined], ignore_index=True)

    class_label_order = ['All\nClasses'] + [f"{pc}\n{PAIR_CLASS_NAMES[pc]}" for pc in classes_in_data]

    palette = {METHOD_NAMES[m]: METHOD_COLORS[m] for m in METHOD_ORDER}
    hue_order = [METHOD_NAMES[m] for m in METHOD_ORDER if METHOD_NAMES[m] in combined['Method'].unique()]

    fig, ax = plt.subplots(figsize=(11, 5.5))

    sns.boxplot(data=combined, x='Tooth Class', y='cd', hue='Method',
                palette=palette, ax=ax, order=class_label_order, hue_order=hue_order,
                width=0.75,
                flierprops=BOX_FLIER_PROPS,
                showmeans=True, meanprops={'marker': 'x', 'markerfacecolor': 'black',
                                           'markeredgecolor': 'black', 'markersize': 5})

    ax.set_ylabel(MCD_LABEL, labelpad=12)
    ax.set_xlabel('')
    metric_label = 'CD Target' if cd_metric == 'cd_target' else 'CD Template'
    ax.set_title(f'{dataset_name} Dataset - {metric_label} by Tooth Class',
                 fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(title='Method', loc='upper left', bbox_to_anchor=(1.01, 1),
              fontsize=8, title_fontsize=9, borderaxespad=0)
    ax.set_ylim(0, 35)
    ax.set_yticks(np.arange(0, 36, 5))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path.name}")


def create_violinplot(results, dataset_key, dataset_name, output_path):
    """Create violin plot of CD distributions (alternative to boxplot)."""
    dfs = []
    for (ds, method), df in results.items():
        if ds != dataset_key:
            continue
        df_copy = df.copy()
        df_copy['Method'] = METHOD_NAMES.get(method, method)
        if ds == 'training_dataset':
            cd_col = 'cd_target' if 'cd_target' in df_copy.columns else 'cd'
        else:
            cd_col = 'cd_template' if 'cd_template' in df_copy.columns else 'cd'
        df_copy['cd'] = df_copy[cd_col] * MCD_SCALE
        dfs.append(df_copy)

    if not dfs:
        return

    combined = pd.concat(dfs, ignore_index=True)
    order = [METHOD_NAMES[m] for m in METHOD_ORDER if METHOD_NAMES[m] in combined['Method'].unique()]
    palette = {METHOD_NAMES[m]: METHOD_COLORS[m] for m in METHOD_ORDER}

    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    sns.violinplot(
        data=combined,
        x='Method',
        y='cd',
        order=order,
        palette=palette,
        cut=0,
        inner='quartile',
        linewidth=0.9,
        saturation=0.95,
        ax=ax,
    )
    sns.stripplot(
        data=combined,
        x='Method',
        y='cd',
        order=order,
        color='#4a4a4a',
        size=1.0,
        alpha=0.22,
        jitter=0.22,
        ax=ax,
    )

    ax.set_ylabel(MCD_LABEL)
    ax.set_xlabel('')
    ax.set_title(f'{dataset_name} Dataset - CD Violin Distribution (All Classes)',
                 fontsize=11, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    ax.tick_params(axis='x', rotation=15)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path.name}")


def create_classwise_violinplot(results, dataset_key, dataset_name, output_path):
    """Create violin plots per class as counterpart to classwise boxplot."""
    dfs = []
    for (ds, method), df in results.items():
        if ds != dataset_key:
            continue
        df_copy = df.copy()
        df_copy['Method'] = METHOD_NAMES.get(method, method)
        if ds == 'training_dataset':
            cd_col = 'cd_target' if 'cd_target' in df_copy.columns else 'cd'
        else:
            cd_col = 'cd_template' if 'cd_template' in df_copy.columns else 'cd'
        df_copy['cd'] = df_copy[cd_col] * MCD_SCALE
        dfs.append(df_copy)

    if not dfs:
        return

    combined = pd.concat(dfs, ignore_index=True)
    panel_keys = ['All'] + PAIR_CLASS_ORDER
    cols = 4
    rows = int(np.ceil(len(panel_keys) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12.8, 6.4 if rows == 2 else 3.6))
    axes = np.atleast_1d(axes).flatten()

    order = [METHOD_NAMES[m] for m in METHOD_ORDER if METHOD_NAMES[m] in combined['Method'].unique()]
    palette = {METHOD_NAMES[m]: METHOD_COLORS[m] for m in METHOD_ORDER}

    for idx, panel_key in enumerate(panel_keys):
        ax = axes[idx]
        pc_data = combined if panel_key == 'All' else combined[combined['pair_class'] == panel_key]
        if pc_data.empty:
            ax.text(0.5, 0.5, f'No data for {panel_key}', ha='center', va='center')
            continue
        sns.violinplot(
            data=pc_data,
            x='Method',
            y='cd',
            order=order,
            palette=palette,
            cut=0,
            inner='quartile',
            linewidth=0.8,
            saturation=0.95,
            ax=ax,
        )
        panel_title = 'All - All Classes' if panel_key == 'All' else f'{panel_key} - {PAIR_CLASS_NAMES[panel_key]}'
        ax.set_title(panel_title, fontsize=9, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('CD (×10⁻³)' if idx % cols == 0 else '')
        ax.tick_params(axis='x', rotation=15)
        ax.grid(axis='y', alpha=0.25)

    y_upper = max(1.0, float(np.nanpercentile(combined['cd'], 99.0)) * 1.15)
    for idx in range(len(panel_keys)):
        axes[idx].set_ylim(0, y_upper)
    for idx in range(len(panel_keys), len(axes)):
        axes[idx].axis('off')

    plt.suptitle(f'{dataset_name} Dataset - Classwise CD Violin Distribution', fontsize=12, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path.name}")


def create_comparison_plot(stats_df, output_path, cd_column='Mean CD', title_suffix=''):
    """Create cross-dataset comparison plot.

    Args:
        stats_df: DataFrame with statistics
        output_path: Path to save figure
        cd_column: Column to use for CD values ('Mean CD', 'Mean_CD_Target', 'Mean_CD_Template')
        title_suffix: Suffix for title (e.g., ' (CD Template)')
    """
    training_overall = stats_df[(stats_df['Dataset'] == 'Training') & (stats_df['Pair Class'] == 'All')]
    fdi16_overall = stats_df[(stats_df['Dataset'] == 'FDI16') & (stats_df['Pair Class'] == 'All')]

    if training_overall.empty or fdi16_overall.empty:
        return

    # Determine which columns to use for training (may have dual CD) and FDI16
    # FDI16 only has template CD, so we use Mean CD (which equals Mean_CD_Template)
    training_cd_col = cd_column if cd_column in training_overall.columns else 'Mean CD'
    training_std_col = training_cd_col.replace('Mean', 'Std')
    if training_std_col not in training_overall.columns:
        training_std_col = 'Std CD'

    # FDI16 always uses Mean CD / Std CD (which is template-based)
    fdi16_cd_col = 'Mean CD'
    fdi16_std_col = 'Std CD'

    fig, (ax, ax_tbl) = plt.subplots(
        2, 1, figsize=(7.8, 5.8), gridspec_kw={'height_ratios': [4.2, 1.0]}
    )
    x = np.arange(len(METHOD_ORDER))
    width = 0.35

    # Single-panel figure: class-matched validation U6 vs external FDI16 U6.
    training_u6 = stats_df[(stats_df['Dataset'] == 'Training') & (stats_df['Pair Class'] == 'U6')]
    training_u6_means = []
    fdi16_u6_means = []
    training_u6_stds = []
    fdi16_u6_stds = []

    for method in METHOD_ORDER:
        t_row = training_u6[training_u6['method_key'] == method]
        f_row = fdi16_overall[fdi16_overall['method_key'] == method]
        training_u6_means.append((t_row[training_cd_col].iloc[0] if not t_row.empty else 0) * MCD_SCALE)
        fdi16_u6_means.append((f_row[fdi16_cd_col].iloc[0] if not f_row.empty else 0) * MCD_SCALE)
        training_u6_stds.append((t_row[training_std_col].iloc[0] if not t_row.empty else 0) * MCD_SCALE)
        fdi16_u6_stds.append((f_row[fdi16_std_col].iloc[0] if not f_row.empty else 0) * MCD_SCALE)

    train_n = int(training_u6['N'].median()) if not training_u6.empty else 0
    fdi16_n = int(fdi16_overall['N'].median()) if not fdi16_overall.empty else 0

    bars1 = ax.bar(x - width/2, training_u6_means, width, label=f'Validation U6 (n={train_n})',
                   color=[METHOD_COLORS[m] for m in METHOD_ORDER], edgecolor='black', alpha=0.7)
    bars2 = ax.bar(x + width/2, fdi16_u6_means, width, label=f'FDI16 U6 (n={fdi16_n})',
                   color=[METHOD_COLORS[m] for m in METHOD_ORDER], edgecolor='black', hatch='//')

    training_u6_yerr = np.vstack([np.zeros(len(training_u6_stds)), np.array(training_u6_stds)])
    fdi16_u6_yerr = np.vstack([np.zeros(len(fdi16_u6_stds)), np.array(fdi16_u6_stds)])
    ax.errorbar(x - width/2, training_u6_means, yerr=training_u6_yerr, fmt='none', color='black', capsize=3)
    ax.errorbar(x + width/2, fdi16_u6_means, yerr=fdi16_u6_yerr, fmt='none', color='black', capsize=3)

    ax.set_ylabel(MCD_LABEL)
    ax.set_title(f'Validation U6 vs FDI16 U6{title_suffix}', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_NAMES[m] for m in METHOD_ORDER])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(bottom=0)
    ax.margins(x=0.04)

    # Place mean values in a separate table panel to keep bars uncluttered.
    ax_tbl.axis('off')
    col_labels = [METHOD_NAMES[m] for m in METHOD_ORDER]
    row_labels = [f'Validation U6 (n={train_n})', f'FDI16 U6 (n={fdi16_n})']
    cell_text = [
        [f'{v:.2f}' for v in training_u6_means],
        [f'{v:.2f}' for v in fdi16_u6_means],
    ]
    tbl = ax_tbl.table(
        cellText=cell_text,
        rowLabels=row_labels,
        colLabels=col_labels,
        loc='center',
        cellLoc='center',
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.15)

    fig.tight_layout(h_pad=0.25)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path.name}")


def create_u6_comparison_boxplot(results, output_path):
    """Create paired boxplots comparing Validation U6 vs FDI16 U6 per method."""
    dfs = []

    for (ds, method), df in results.items():
        df_copy = df.copy()
        df_copy['Method'] = METHOD_NAMES.get(method, method)
        df_copy['method_key'] = method

        if ds == 'Training':
            # Filter to U6 only
            df_copy = df_copy[df_copy['pair_class'] == 'U6']
            if df_copy.empty:
                continue
            cd_col = 'cd_template' if 'cd_template' in df_copy.columns else 'cd'
            df_copy['cd'] = df_copy[cd_col] * MCD_SCALE
            df_copy['Dataset'] = 'Validation U6'
            dfs.append(df_copy)
        elif ds == 'FDI16':
            cd_col = 'cd_template' if 'cd_template' in df_copy.columns else 'cd'
            df_copy['cd'] = df_copy[cd_col] * MCD_SCALE
            df_copy['Dataset'] = 'FDI16 U6'
            dfs.append(df_copy)

    if not dfs:
        return

    combined = pd.concat(dfs, ignore_index=True)
    combined['sort_order'] = combined['method_key'].map({m: i for i, m in enumerate(METHOD_ORDER)})
    combined = combined.sort_values('sort_order')

    palette = {'Validation U6': '#5DA5DA', 'FDI16 U6': '#FAA43A'}
    hue_order = ['Validation U6', 'FDI16 U6']
    method_order = [METHOD_NAMES[m] for m in METHOD_ORDER if METHOD_NAMES[m] in combined['Method'].unique()]

    fig, ax = plt.subplots(figsize=(4.8, 4.2))

    sns.boxplot(data=combined, x='Method', y='cd', hue='Dataset',
                palette=palette, ax=ax, order=method_order, hue_order=hue_order,
                width=0.6,
                flierprops=BOX_FLIER_PROPS,
                showmeans=True, meanprops={'marker': 'x', 'markerfacecolor': 'black',
                                           'markeredgecolor': 'black', 'markersize': 7})

    ax.set_ylabel(MCD_LABEL, labelpad=12)
    ax.set_xlabel('')
    ax.set_title('Validation U6 vs FDI16 U6 (CD Template)',
                 fontsize=11, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    ax.tick_params(axis='x', rotation=30)
    plt.setp(ax.get_xticklabels(), ha='right')
    ax.legend(title='Dataset', fontsize=9, title_fontsize=9)
    ax.set_ylim(0, 110)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path.name}")


# ============================================================
# REPORT GENERATION
# ============================================================

def generate_u6_comparison_section(stats_df, results):
    """Generate fair U6 vs U6 comparison section.

    Compares Training U6 samples against FDI16 U6 samples using
    the same metric (CD Template) for a fair apples-to-apples comparison.
    """
    lines = []

    # Get training U6 data
    training_u6 = stats_df[(stats_df['Dataset'] == 'Training') & (stats_df['Pair Class'] == 'U6')]
    fdi16_overall = stats_df[(stats_df['Dataset'] == 'FDI16') & (stats_df['Pair Class'] == 'All')]

    if training_u6.empty or fdi16_overall.empty:
        return lines

    # Check if training has dual CD columns
    has_dual_cd = 'Mean_CD_Template' in training_u6.columns

    # Sample counts may differ by method if result files come from different runs.
    train_u6_counts = {
        method: int(training_u6[training_u6['method_key'] == method]['N'].iloc[0])
        for method in METHOD_ORDER
        if not training_u6[training_u6['method_key'] == method].empty
    }
    fdi16_counts = {
        method: int(fdi16_overall[fdi16_overall['method_key'] == method]['N'].iloc[0])
        for method in METHOD_ORDER
        if not fdi16_overall[fdi16_overall['method_key'] == method].empty
    }
    train_unique_n = sorted(set(train_u6_counts.values()))
    fdi16_unique_n = sorted(set(fdi16_counts.values()))
    train_u6_label = (
        str(train_unique_n[0]) if len(train_unique_n) == 1 else ", ".join(str(v) for v in train_unique_n)
    )
    fdi16_label = (
        str(fdi16_unique_n[0]) if len(fdi16_unique_n) == 1 else ", ".join(str(v) for v in fdi16_unique_n)
    )

    lines.append("## Fair U6 Comparison (CD to Template)")
    lines.append("")
    lines.append("> **Note:** This table compares the same tooth class (First Molar/U6) across both datasets,")
    lines.append("> providing a fair apples-to-apples comparison. Both metrics are Chamfer Distance to the")
    lines.append("> canonical U6 template, enabling direct comparison of alignment quality.")
    lines.append(">")
    lines.append(f"> - Validation U6 samples (by method): {train_u6_label}")
    lines.append(f"> - FDI16 U6 samples (by method): {fdi16_label}")
    lines.append("")

    lines.append("| Method | Validation U6 | FDI16 U6 | Δ (Absolute) | Δ% |")
    lines.append("|--------|-------------|----------|--------------|-----|")

    for method in METHOD_ORDER:
        t_row = training_u6[training_u6['method_key'] == method]
        f_row = fdi16_overall[fdi16_overall['method_key'] == method]

        if t_row.empty or f_row.empty:
            continue

        # Use CD Template for training (matches FDI16 which only has template)
        t_cd = t_row['Mean_CD_Template'].iloc[0] if has_dual_cd else t_row['Mean CD'].iloc[0]
        t_std = t_row['Std_CD_Template'].iloc[0] if has_dual_cd else t_row['Std CD'].iloc[0]
        f_cd = f_row['Mean CD'].iloc[0]
        f_std = f_row['Std CD'].iloc[0]

        # Calculate delta
        delta = f_cd - t_cd
        delta_pct = (delta / t_cd) * 100 if t_cd > 0 else 0

        # Format delta with sign
        delta_sign = "+" if delta >= 0 else ""
        delta_pct_sign = "+" if delta_pct >= 0 else ""

        lines.append(
            f"| {METHOD_NAMES[method]} | {t_cd:.4f}±{t_std:.4f} | {f_cd:.4f}±{f_std:.4f} | "
            f"{delta_sign}{delta:.4f} | {delta_pct_sign}{delta_pct:.1f}% |"
        )

    lines.append("")
    lines.append("**Interpretation:**")
    lines.append("- **Negative Δ**: Method performs *better* on external data than internal validation")
    lines.append("- **Positive Δ**: Method shows degradation on external data (expected generalization gap)")
    lines.append("- **Small |Δ|**: Good generalization; method is robust to dataset distribution shift")
    if len(train_unique_n) > 1 or len(fdi16_unique_n) > 1:
        lines.append("- **Note on N:** Sample counts vary across methods; values are computed from each method's available results.")
    lines.append("")

    return lines


def generate_dataset_section(stats_df, dataset_name, pair_classes):
    """Generate markdown section for a dataset."""
    lines = []

    overall = stats_df[(stats_df['Dataset'] == dataset_name) & (stats_df['Pair Class'] == 'All')]
    perclass = stats_df[(stats_df['Dataset'] == dataset_name) & (stats_df['Pair Class'] != 'All')]

    if overall.empty:
        return lines

    lines.append(f"## {dataset_name} Dataset Results")
    lines.append("")

    # Note for FDI16
    if dataset_name == 'FDI16':
        lines.append("> **Note:** FDI16 dataset contains only U6 (First Molar) tooth class. All CD values are **CD Template** (against canonical template) since no ground truth is available for external data.")
        lines.append("")

    # Check if we have dual CD columns for training
    has_dual_cd = dataset_name == 'Training' and 'Mean_CD_Target' in overall.columns

    # Overall Performance
    lines.append("### Overall Performance")
    lines.append("")

    overall_sorted = overall.copy()
    overall_sorted['sort_order'] = overall_sorted['method_key'].map({m: i for i, m in enumerate(METHOD_ORDER)})
    overall_sorted = overall_sorted.sort_values('sort_order')

    if has_dual_cd:
        lines.append("> **Note:** CD Target = against per-sample ground truth, CD Template = against canonical template")
        lines.append("")
        lines.append("| Method | N | Mean CD Target | Mean CD Template | Std CD Target | Std CD Template |")
        lines.append("|--------|---|----------------|------------------|---------------|-----------------|")
        for _, row in overall_sorted.iterrows():
            lines.append(f"| {row['Method']} | {row['N']} | {row['Mean_CD_Target']:.4f} | {row['Mean_CD_Template']:.4f} | {row['Std_CD_Target']:.4f} | {row['Std_CD_Template']:.4f} |")
    else:
        # For FDI16, explicitly label as CD Template
        cd_label = "CD Template" if dataset_name == 'FDI16' else "CD"
        lines.append(f"| Method | N | Mean {cd_label} | Median {cd_label} | Std {cd_label} | Min {cd_label} | Max {cd_label} |")
        lines.append("|--------|---|---------|-----------|--------|--------|--------|")
        for _, row in overall_sorted.iterrows():
            lines.append(f"| {row['Method']} | {row['N']} | {row['Mean CD']:.4f} | {row['Median CD']:.4f} | {row['Std CD']:.4f} | {row['Min CD']:.4f} | {row['Max CD']:.4f} |")
    lines.append("")

    # Per-Class Performance Summary (Mean ± Std)
    if not perclass.empty:
        if has_dual_cd:
            lines.append("### Per-Class Performance - CD Target (Mean ± Std)")
        elif dataset_name == 'FDI16':
            lines.append("### Per-Class Performance - CD Template (Mean ± Std)")
        else:
            lines.append("### Per-Class Performance (Mean ± Std)")
        lines.append("")

        # Determine which columns to use for the pivot table
        mean_col = 'Mean_CD_Target' if has_dual_cd else 'Mean CD'
        std_col = 'Std_CD_Target' if has_dual_cd else 'Std CD'

        # Create pivot tables for both mean and std
        pivot_mean = perclass.pivot_table(
            index='Pair Class',
            columns='Method',
            values=mean_col,
            aggfunc='first'
        )
        pivot_std = perclass.pivot_table(
            index='Pair Class',
            columns='Method',
            values=std_col,
            aggfunc='first'
        )
        method_order_names = [METHOD_NAMES[m] for m in METHOD_ORDER if METHOD_NAMES[m] in pivot_mean.columns]
        pivot_mean = pivot_mean[method_order_names]
        pivot_std = pivot_std[method_order_names]
        pivot_mean = pivot_mean.reindex([pc for pc in pair_classes if pc in pivot_mean.index])
        pivot_std = pivot_std.reindex([pc for pc in pair_classes if pc in pivot_std.index])

        header = "| Pair Class | Tooth Name | " + " | ".join(pivot_mean.columns) + " |"
        separator = "|------------|------------|" + "|".join(["--------" for _ in pivot_mean.columns]) + "|"
        lines.append(header)
        lines.append(separator)
        for pc in pivot_mean.index:
            row_vals = []
            for col in pivot_mean.columns:
                mean_val = pivot_mean.loc[pc, col]
                std_val = pivot_std.loc[pc, col] if pc in pivot_std.index else None
                if pd.notna(mean_val) and pd.notna(std_val):
                    row_vals.append(f"{mean_val:.4f}±{std_val:.4f}")
                elif pd.notna(mean_val):
                    row_vals.append(f"{mean_val:.4f}")
                else:
                    row_vals.append("-")
            lines.append(f"| {pc} | {PAIR_CLASS_NAMES[pc]} | " + " | ".join(row_vals) + " |")
        lines.append("")

        # For training with dual CD, also show template CD summary
        if has_dual_cd:
            lines.append("### Per-Class Performance - CD Template (Mean ± Std)")
            lines.append("")

            pivot_mean_tpl = perclass.pivot_table(
                index='Pair Class',
                columns='Method',
                values='Mean_CD_Template',
                aggfunc='first'
            )
            pivot_std_tpl = perclass.pivot_table(
                index='Pair Class',
                columns='Method',
                values='Std_CD_Template',
                aggfunc='first'
            )
            pivot_mean_tpl = pivot_mean_tpl[method_order_names]
            pivot_std_tpl = pivot_std_tpl[method_order_names]
            pivot_mean_tpl = pivot_mean_tpl.reindex([pc for pc in pair_classes if pc in pivot_mean_tpl.index])
            pivot_std_tpl = pivot_std_tpl.reindex([pc for pc in pair_classes if pc in pivot_std_tpl.index])

            lines.append(header)
            lines.append(separator)
            for pc in pivot_mean_tpl.index:
                row_vals = []
                for col in pivot_mean_tpl.columns:
                    mean_val = pivot_mean_tpl.loc[pc, col]
                    std_val = pivot_std_tpl.loc[pc, col] if pc in pivot_std_tpl.index else None
                    if pd.notna(mean_val) and pd.notna(std_val):
                        row_vals.append(f"{mean_val:.4f}±{std_val:.4f}")
                    elif pd.notna(mean_val):
                        row_vals.append(f"{mean_val:.4f}")
                    else:
                        row_vals.append("-")
                lines.append(f"| {pc} | {PAIR_CLASS_NAMES[pc]} | " + " | ".join(row_vals) + " |")
            lines.append("")

        # Detailed Per-Class Statistics
        lines.append("### Detailed Per-Class Statistics")
        lines.append("")

        for pc in pair_classes:
            pc_data = stats_df[(stats_df['Dataset'] == dataset_name) & (stats_df['Pair Class'] == pc)]
            if pc_data.empty:
                continue

            lines.append(f"#### {pc} - {PAIR_CLASS_NAMES[pc]}")
            lines.append("")

            pc_sorted = pc_data.copy()
            pc_sorted['sort_order'] = pc_sorted['method_key'].map({m: i for i, m in enumerate(METHOD_ORDER)})
            pc_sorted = pc_sorted.sort_values('sort_order')

            if has_dual_cd:
                lines.append("| Method | N | Mean CD Target | Mean CD Template | Std Target | Std Template |")
                lines.append("|--------|---|----------------|------------------|------------|--------------|")
                for _, row in pc_sorted.iterrows():
                    lines.append(f"| {row['Method']} | {row['N']} | {row['Mean_CD_Target']:.4f} | {row['Mean_CD_Template']:.4f} | {row['Std_CD_Target']:.4f} | {row['Std_CD_Template']:.4f} |")
            else:
                # For FDI16, explicitly label as CD Template
                cd_label = "CD Template" if dataset_name == 'FDI16' else "CD"
                lines.append(f"| Method | N | Mean {cd_label} | Median {cd_label} | Std {cd_label} | Min {cd_label} | Max {cd_label} |")
                lines.append("|--------|---|---------|-----------|--------|--------|--------|")
                for _, row in pc_sorted.iterrows():
                    lines.append(f"| {row['Method']} | {row['N']} | {row['Mean CD']:.4f} | {row['Median CD']:.4f} | {row['Std CD']:.4f} | {row['Min CD']:.4f} | {row['Max CD']:.4f} |")
            lines.append("")

    return lines


def generate_markdown_report(stats_df, results, output_path):
    """Generate markdown report."""
    lines = []
    lines.append("# Tooth Alignment Model Comparison Report")
    lines.append("")
    lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    # Metrics explanation
    lines.append("## Metric Definitions")
    lines.append("")
    lines.append("| Metric | Description |")
    lines.append("|--------|-------------|")
    lines.append("| **CD Target** | Chamfer Distance to per-sample ground truth (Training only) |")
    lines.append("| **CD Template** | Chamfer Distance to canonical class template (Training & FDI16) |")
    lines.append("")
    lines.append("> **Note:** FDI16 dataset has no ground truth, so only CD Template is available.")
    lines.append("> For cross-dataset comparisons, always use CD Template for fair comparison.")
    lines.append("")

    # Executive Summary
    lines.append("## Executive Summary")
    lines.append("")

    training_overall = stats_df[(stats_df['Dataset'] == 'Training') & (stats_df['Pair Class'] == 'All')]
    fdi16_overall = stats_df[(stats_df['Dataset'] == 'FDI16') & (stats_df['Pair Class'] == 'All')]

    # Check if training has dual CD columns
    has_dual_cd = 'Mean_CD_Target' in training_overall.columns if not training_overall.empty else False

    if not training_overall.empty:
        train_n = training_overall['N'].iloc[0]
        if has_dual_cd:
            best_target = training_overall.loc[training_overall['Mean_CD_Target'].idxmin()]
            best_template = training_overall.loc[training_overall['Mean_CD_Template'].idxmin()]
            lines.append(f"- **Training Dataset (N={train_n}):**")
            lines.append(f"  - Best CD Target: **{best_target['Method']}** ({best_target['Mean_CD_Target']:.4f})")
            lines.append(f"  - Best CD Template: **{best_template['Method']}** ({best_template['Mean_CD_Template']:.4f})")
        else:
            best = training_overall.loc[training_overall['Mean CD'].idxmin()]
            lines.append(f"- **Training Dataset (N={train_n}):** Best performer is **{best['Method']}** with Mean CD = {best['Mean CD']:.4f}")

    if not fdi16_overall.empty:
        fdi16_n = fdi16_overall['N'].iloc[0]
        best = fdi16_overall.loc[fdi16_overall['Mean CD'].idxmin()]
        lines.append(f"- **FDI16 Dataset (N={fdi16_n}, External):** Best performer is **{best['Method']}** with CD Template = {best['Mean CD']:.4f}")

    lines.append("")

    # Methods
    lines.append("## Methods")
    lines.append("")
    lines.append("| Method | Type | Description |")
    lines.append("|--------|------|-------------|")
    lines.append("| ICP | Classical | Iterative Closest Point registration |")
    lines.append("| PCA-ICP | Classical | PCA pre-alignment + ICP refinement |")
    lines.append("| rPointNet | Hybrid | PCA-ICP + PointNet residual correction |")
    lines.append("| PointNet | Deep Learning | Point cloud encoder + pose regression (~3.5M params) |")
    lines.append("| PointNet-VAE | Deep Learning | Variational autoencoder with pose estimation (~1.2M params) |")
    lines.append("| PointNet++ | Deep Learning | Hierarchical point cloud learning (~1.5M params) |")
    lines.append("")

    # Training Dataset Section
    training_classes = [pc for pc in PAIR_CLASS_ORDER
                       if any((ds == 'training_dataset' and pc in df['pair_class'].values)
                             for (ds, _), df in results.items())]
    lines.extend(generate_dataset_section(stats_df, 'Training', training_classes))

    # FDI16 Dataset Section
    fdi16_classes = [pc for pc in PAIR_CLASS_ORDER
                    if any((ds == 'fdi16_dataset' and pc in df['pair_class'].values)
                          for (ds, _), df in results.items())]
    lines.extend(generate_dataset_section(stats_df, 'FDI16', fdi16_classes))

    # Fair U6 Comparison Section (new detailed comparison)
    lines.extend(generate_u6_comparison_section(stats_df, results))

    # Cross-Dataset Comparison Summary
    lines.append("## Cross-Dataset Comparison Summary")
    lines.append("")
    lines.append("### Training All Classes vs FDI16 U6")
    lines.append("")
    lines.append("> **Note:** Training includes all tooth classes (U1-U7), while FDI16 contains only U6 (First Molar).")
    lines.append("> This comparison shows overall performance but is not a direct apples-to-apples comparison.")
    lines.append("> See 'Fair U6 Comparison' section above for class-matched comparison.")
    lines.append("")

    training_u6 = stats_df[(stats_df['Dataset'] == 'Training') & (stats_df['Pair Class'] == 'U6')]

    # Check if training has dual CD - use CD Template for fair comparison with FDI16
    has_dual_cd = 'Mean_CD_Template' in training_u6.columns if not training_u6.empty else False

    if not training_overall.empty and not fdi16_overall.empty:
        train_n = training_overall['N'].iloc[0]
        fdi16_n = fdi16_overall['N'].iloc[0]

        lines.append(f"| Method | Training All (N={train_n}) | FDI16 U6 (N={fdi16_n}) |")
        lines.append("|--------|---------------------------|------------------------|")

        for method in METHOD_ORDER:
            t_row = training_overall[training_overall['method_key'] == method]
            f_row = fdi16_overall[fdi16_overall['method_key'] == method]
            if not t_row.empty and not f_row.empty:
                # Use CD Template for training (fair comparison metric)
                t_cd = t_row['Mean_CD_Template'].iloc[0] if has_dual_cd else t_row['Mean CD'].iloc[0]
                t_std = t_row['Std_CD_Template'].iloc[0] if has_dual_cd else t_row['Std CD'].iloc[0]
                f_cd = f_row['Mean CD'].iloc[0]
                f_std = f_row['Std CD'].iloc[0]
                lines.append(f"| {METHOD_NAMES[method]} | {t_cd:.4f}±{t_std:.4f} | {f_cd:.4f}±{f_std:.4f} |")
        lines.append("")

    # Figures
    lines.append("## Figures")
    lines.append("")

    lines.append("### Training Dataset")
    lines.append("![Training Overall](training/overall_barplot.png)")
    lines.append("![Training Per-Class](training/perclass_barplot.png)")
    lines.append("![Training Heatmap](training/heatmap.png)")
    lines.append("![Training Boxplot](training/boxplot.png)")
    lines.append("![Training Violin](training/violinplot.png)")
    lines.append("![Training Classwise Boxplot](training/classwise_boxplot.png)")
    lines.append("")

    lines.append("### FDI16 Dataset")
    lines.append("![FDI16 Overall](fdi16/overall_barplot.png)")
    lines.append("![FDI16 Per-Class](fdi16/perclass_barplot.png)")
    lines.append("![FDI16 Heatmap](fdi16/heatmap.png)")
    lines.append("![FDI16 Boxplot](fdi16/boxplot.png)")
    lines.append("![FDI16 Violin](fdi16/violinplot.png)")
    lines.append("![FDI16 Classwise Boxplot](fdi16/classwise_boxplot.png)")
    lines.append("")

    lines.append("### Cross-Dataset Comparison")
    lines.append("![Comparison CD Template](comparison/comparison_cd_template.png)")
    lines.append("![Comparison CD Target](comparison/comparison_cd_target.png)")
    lines.append("")

    # Key Findings
    lines.append("## Key Findings")
    lines.append("")

    # Check for dual CD
    has_dual_cd = 'Mean_CD_Target' in training_overall.columns if not training_overall.empty else False

    if not training_overall.empty and not fdi16_overall.empty:
        if has_dual_cd:
            best_train_target = training_overall.loc[training_overall['Mean_CD_Target'].idxmin(), 'Method']
            best_train_template = training_overall.loc[training_overall['Mean_CD_Template'].idxmin(), 'Method']
        else:
            best_train_target = training_overall.loc[training_overall['Mean CD'].idxmin(), 'Method']
            best_train_template = best_train_target
        best_fdi16 = fdi16_overall.loc[fdi16_overall['Mean CD'].idxmin(), 'Method']

        lines.append(f"1. **Training Dataset (CD Target):** {best_train_target} achieves the lowest mean CD to per-sample ground truth.")
        lines.append(f"2. **Training Dataset (CD Template):** {best_train_template} achieves the lowest mean CD to canonical template.")
        lines.append(f"3. **External Validation:** {best_fdi16} generalizes best to the external FDI16 dataset (CD Template).")

        # U6 comparison for ICP (using CD Template for fair comparison)
        icp_train_u6 = training_u6[training_u6['Method'] == 'ICP']
        icp_fdi16 = fdi16_overall[fdi16_overall['Method'] == 'ICP']
        if not icp_train_u6.empty and not icp_fdi16.empty:
            icp_train_cd = icp_train_u6['Mean_CD_Template'].iloc[0] if has_dual_cd else icp_train_u6['Mean CD'].iloc[0]
            icp_fdi16_cd = icp_fdi16['Mean CD'].iloc[0]
            icp_gap_pct = ((icp_fdi16_cd - icp_train_cd) / icp_train_cd) * 100
            gap_sign = "+" if icp_gap_pct >= 0 else ""
            lines.append(f"4. **ICP U6 Performance:** ICP shows {gap_sign}{icp_gap_pct:.0f}% delta on external U6 data (FDI16 vs Training U6).")

        # Check hybrid methods (PCA-ICP and PointNet-PCA-ICP)
        hybrid_methods = ['icppca', 'pointnet_icppca']
        hybrid_gaps = []
        for method in hybrid_methods:
            t_row = training_u6[training_u6['method_key'] == method]
            f_row = fdi16_overall[fdi16_overall['method_key'] == method]
            if not t_row.empty and not f_row.empty:
                t_cd = t_row['Mean_CD_Template'].iloc[0] if has_dual_cd else t_row['Mean CD'].iloc[0]
                gap_pct = ((f_row['Mean CD'].iloc[0] - t_cd) / t_cd) * 100
                hybrid_gaps.append((METHOD_NAMES[method], gap_pct))

        if hybrid_gaps:
            avg_hybrid_gap = np.mean([g[1] for g in hybrid_gaps])
            lines.append(f"5. **Hybrid Method Robustness:** Hybrid methods (PCA-ICP, PointNet-PCA-ICP) show average {avg_hybrid_gap:+.0f}% delta on external data.")

    lines.append("")

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    print(f"  Saved: {output_path.name}")


def set_table_font_size(table, size_pt=9):
    """Set font size for all cells in a table."""
    from docx.shared import Pt
    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(size_pt)


def generate_docx_report(stats_df, results, output_path):
    """Generate Word document report."""
    try:
        from docx import Document
        from docx.shared import Inches, Pt
        from docx.enum.text import WD_ALIGN_PARAGRAPH
    except ImportError:
        print("  python-docx not available, skipping DOCX generation")
        return False

    doc = Document()
    TABLE_FONT_SIZE = 8  # Reduced font size for tables

    title = doc.add_heading('Tooth Alignment Model Comparison Report', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Add main content (simplified for brevity - tables only)
    for dataset_name in ['Training', 'FDI16']:
        overall = stats_df[(stats_df['Dataset'] == dataset_name) & (stats_df['Pair Class'] == 'All')]
        if overall.empty:
            continue

        doc.add_heading(f'{dataset_name} Dataset Results', level=1)

        if dataset_name == 'FDI16':
            doc.add_paragraph('Note: FDI16 dataset contains only U6 (First Molar) tooth class.')

        doc.add_heading('Overall Performance', level=2)

        overall_sorted = overall.copy()
        overall_sorted['sort_order'] = overall_sorted['method_key'].map({m: i for i, m in enumerate(METHOD_ORDER)})
        overall_sorted = overall_sorted.sort_values('sort_order')

        table = doc.add_table(rows=1, cols=7)
        table.style = 'Table Grid'
        hdr = table.rows[0].cells
        for i, h in enumerate(['Method', 'N', 'Mean CD', 'Median CD', 'Std CD', 'Min CD', 'Max CD']):
            hdr[i].text = h
            # Set header font size
            for run in hdr[i].paragraphs[0].runs:
                run.font.size = Pt(TABLE_FONT_SIZE)
                run.font.bold = True

        for _, row in overall_sorted.iterrows():
            cells = table.add_row().cells
            cells[0].text = row['Method']
            cells[1].text = str(row['N'])
            cells[2].text = f"{row['Mean CD']:.4f}"
            cells[3].text = f"{row['Median CD']:.4f}"
            cells[4].text = f"{row['Std CD']:.4f}"
            cells[5].text = f"{row['Min CD']:.4f}"
            cells[6].text = f"{row['Max CD']:.4f}"
            # Set data row font size
            for cell in cells:
                for run in cell.paragraphs[0].runs:
                    run.font.size = Pt(TABLE_FONT_SIZE)

        set_table_font_size(table, TABLE_FONT_SIZE)

    # Add figures
    doc.add_heading('Figures', level=1)

    # Use parent of output_path to find figure directories
    results_dir = output_path.parent
    for subdir, label in [('training', 'Training'), ('fdi16', 'FDI16'), ('comparison', 'Comparison')]:
        fig_dir = results_dir / subdir
        if not fig_dir.exists():
            continue

        doc.add_heading(f'{label} Dataset', level=2)
        for fig_file in sorted(fig_dir.glob('*.png')):
            doc.add_paragraph(fig_file.stem.replace('_', ' ').title(), style='Caption')
            doc.add_picture(str(fig_file), width=Inches(6))
            doc.add_paragraph()

    doc.save(output_path)
    print(f"  Saved: {output_path.name}")
    return True


# ============================================================
# MAIN
# ============================================================

def main():
    global METHOD_NAMES, METHOD_ORDER, METHOD_COLORS

    # Parse arguments
    parser = argparse.ArgumentParser(description='Aggregate alignment results and generate reports')
    parser.add_argument('--methods', type=str, default='icp,icppca,pointnet,pointnetlk,pointnet_icppca,pcaicp_pointnet,pcaicp_pointnet_refine',
                        help='Comma-separated list of methods (default: all 7 manuscript methods). Use "all" for all methods.')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Override output directory name (default: auto-generated from methods)')
    args = parser.parse_args()

    # Filter methods
    if args.methods.strip().lower() == 'all':
        METHOD_ORDER = ALL_METHOD_ORDER.copy()
        METHOD_NAMES = ALL_METHOD_NAMES.copy()
        METHOD_COLORS = ALL_METHOD_COLORS.copy()
    else:
        selected = [m.strip() for m in args.methods.split(',')]
        METHOD_ORDER = [m for m in ALL_METHOD_ORDER if m in selected]
        METHOD_NAMES = {k: v for k, v in ALL_METHOD_NAMES.items() if k in selected}
        METHOD_COLORS = {k: v for k, v in ALL_METHOD_COLORS.items() if k in selected}
    print(f"Methods: {METHOD_ORDER}")

    # Output directories: CSVs to data/, figures to figures/{subdir}
    output_dir = DATA_DIR
    figures_base = FIGURES_DIR

    print("=" * 60)
    print("AGGREGATE ALIGNMENT RESULTS")
    print("=" * 60)
    print(f"Methods: {', '.join(METHOD_NAMES.values())}")

    # Create output directories
    training_dir = figures_base / "training"
    fdi16_dir = figures_base / "fdi16"
    comparison_dir = figures_base / "comparison"
    for d in [training_dir, fdi16_dir, comparison_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Load results
    print("\nLoading results...")
    all_results = load_all_results()
    # Filter to selected methods
    results = {k: v for k, v in all_results.items() if k[1] in METHOD_ORDER}
    print(f"  Found {len(results)} result files (filtered from {len(all_results)})")
    for key, df in results.items():
        print(f"    {key[0]}/{key[1]}: {len(df)} samples")

    # Filter METHOD_ORDER to only include methods with actual data
    methods_with_data = set(k[1] for k in results.keys())
    METHOD_ORDER = [m for m in METHOD_ORDER if m in methods_with_data]
    METHOD_NAMES = {k: v for k, v in METHOD_NAMES.items() if k in methods_with_data}
    METHOD_COLORS = {k: v for k, v in METHOD_COLORS.items() if k in methods_with_data}
    print(f"  Methods with data: {METHOD_ORDER}")

    # Compute statistics
    print("\nComputing statistics...")
    stats_df = compute_statistics(results)
    stats_df.to_csv(output_dir / "aggregated_stats.csv", index=False)
    print(f"  Saved: aggregated_stats.csv")

    # Generate Training figures
    print("\nGenerating Training figures...")
    create_overall_barplot(stats_df, 'Training', training_dir / "overall_barplot.png")
    create_perclass_barplot(stats_df, 'Training', training_dir / "perclass_barplot.png")
    create_heatmap(stats_df, 'Training', training_dir / "heatmap.png")
    # Figure 1a/1b: overall boxplots (CD Target / CD Template)
    create_boxplot(results, 'Training', 'Training', training_dir / "boxplot_target.png", cd_metric='cd_target')
    create_boxplot(results, 'Training', 'Training', training_dir / "boxplot_template.png", cd_metric='cd_template', y_max=80.0)
    # Legacy: keep old names for backward compat
    create_boxplot(results, 'Training', 'Training', training_dir / "boxplot.png")
    create_boxplot(results, 'Training', 'Training', training_dir / "boxplot_capped40.png", y_max=40.0)
    create_violinplot(results, 'Training', 'Training', training_dir / "violinplot.png")
    # Figure 2a/2b: classwise boxplots (CD Target / CD Template)
    create_classwise_boxplot(results, 'Training', 'Training', training_dir / "classwise_boxplot_target.png", cd_metric='cd_target')
    create_classwise_boxplot(results, 'Training', 'Training', training_dir / "classwise_boxplot_template.png", cd_metric='cd_template')
    # Legacy
    create_classwise_boxplot(results, 'Training', 'Training', training_dir / "classwise_boxplot.png")
    create_classwise_violinplot(results, 'Training', 'Training', training_dir / "classwise_violinplot.png")

    # Generate FDI16 figures
    print("\nGenerating FDI16 figures...")
    create_overall_barplot(stats_df, 'FDI16', fdi16_dir / "overall_barplot.png")
    create_perclass_barplot(stats_df, 'FDI16', fdi16_dir / "perclass_barplot.png")
    create_heatmap(stats_df, 'FDI16', fdi16_dir / "heatmap.png")
    create_boxplot(results, 'fdi16_dataset', 'FDI16', fdi16_dir / "boxplot.png")
    create_violinplot(results, 'fdi16_dataset', 'FDI16', fdi16_dir / "violinplot.png")
    create_classwise_boxplot(results, 'fdi16_dataset', 'FDI16', fdi16_dir / "classwise_boxplot.png")
    create_classwise_violinplot(results, 'fdi16_dataset', 'FDI16', fdi16_dir / "classwise_violinplot.png")

    # Generate comparison figures
    print("\nGenerating comparison figures...")
    # CD Template comparison (available for both datasets)
    create_comparison_plot(stats_df, comparison_dir / "comparison_cd_template.png",
                           cd_column='Mean_CD_Template', title_suffix=' (CD Template)')
    # CD Target comparison (training only has this, FDI16 uses template)
    create_comparison_plot(stats_df, comparison_dir / "comparison_cd_target.png",
                           cd_column='Mean_CD_Target', title_suffix=' (CD Target)')
    # U6 comparison boxplot (manuscript Figure 3)
    create_u6_comparison_boxplot(results, comparison_dir / "comparison_u6_boxplot.png")

    # Generate reports
    print("\nGenerating reports...")
    # Reports removed — manuscript build reads aggregated_stats.csv directly

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"\nOutput directory: {output_dir}")
    print(f"  training/ - Training dataset figures")
    print(f"  fdi16/ - FDI16 dataset figures")
    print(f"  comparison/ - Cross-dataset comparison")


if __name__ == '__main__':
    main()
