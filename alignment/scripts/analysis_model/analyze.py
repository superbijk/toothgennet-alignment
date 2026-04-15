#!/usr/bin/env python3
"""
Unified Model Alignment Analysis.

Computes Chamfer Distance and generates visualizations for:
- Neural network models: pointnet, pointnet2, pointnetvae, pointnet_icppca
- Classical baselines: icp, icppca

Output structure:
    instance/analysis/model_alignment/{dataset}/{method}/
        cd.csv
        annotations.json
        figures/
            alignment_{class}.png      (3-color: target + input + aligned)
            alignment_pair_{class}.png (2-color: target + aligned)
            {subset_name}/             (e.g., all__seed-67__samples-200/)
                all_{class}_images.hdf5

Usage:
    # Analyze specific methods with consistent subsampling
    python -m alignment.scripts.analysis_model.analyze \\
        --methods icp,icppca,pointnet,pointnet_icppca \\
        --seed 67 \\
        --n-samples 200 \\
        --datasets training,fdi16

    # Analyze specific session
    python -m alignment.scripts.analysis_model.analyze \\
        --session 20260202_112513__model_pointnet_icppca \\
        --seed 67 \\
        --n-samples 200
"""

import sys
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import h5py
from tqdm import tqdm
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Mock StructuralLosses before importing models
from unittest.mock import MagicMock
mock_structural_losses = MagicMock()
mock_structural_losses.evaluation_metrics.distChamfer = lambda x, y: (MagicMock(), MagicMock())
sys.modules['StructuralLosses'] = mock_structural_losses
sys.modules['StructuralLosses.evaluation_metrics'] = mock_structural_losses.evaluation_metrics

from alignment.models.training.dataset import PairedAlignmentDataset
from alignment.utils.preprocessing import (
    subsample_points,
    fdi_to_pair_class,
    PAIR_CLASS_TO_IDX,
)
from alignment.utils.registration import (
    icp_align,
    pca_prealign,
    chamfer_distance,
    random_so3_rotation,
)
from alignment.utils.visualization import (
    set_equal_axis_limits,
    TARGET_COLOR,
    INPUT_COLOR,
    ALIGNED_COLOR,
)
from alignment.utils.data import (
    load_all_templates,
    find_session_for_model,
    load_model,
    get_sessions_dir,
    get_training_dataset_path,
    get_fdi16_dataset_path,
    get_template_dataset_path,
    get_analysis_output_dir,
)
from alignment.scripts.analysis_model.cache import (
    AlignmentCache,
    is_session_id,
    extract_method_from_session_id,
    get_session_id_for_method,
)
from alignment.scripts.analysis_model.subsampling import (
    get_consistent_samples,
    format_subset_name,
)
from alignment.models.config import (
    ICP_PARAMS_REAL,
    ICP_MAX_ITERATIONS,
    DEFAULT_GLOBAL_SCALE,
)

# Alias for ICP-specific usage
ICP_GLOBAL_SCALE = DEFAULT_GLOBAL_SCALE

# ============================================================
# PATHS (using shared utils)
# ============================================================
TRAINING_DATASET = get_training_dataset_path()
FDI16_DATASET = get_fdi16_dataset_path()
TEMPLATE_DATASET = get_template_dataset_path()
SESSIONS_DIR = get_sessions_dir()
OUTPUT_BASE = get_analysis_output_dir() / "model_alignment"
METHODS_DIR = OUTPUT_BASE / "methods"

# Available methods
AVAILABLE_METHODS = ['icp', 'icppca', 'pointnet', 'pointnet2', 'pointnetvae', 'pointnet_icppca', 'pointnetlk']
DEFAULT_METHODS = ['icp', 'icppca', 'pointnet', 'pointnetlk', 'pointnet_icppca']

VIEWS = {
    'incisal':     {'elev': 90, 'azim': 0,   'title': 'Incisal'},
    'mesial':      {'elev': 0,  'azim': 0,   'title': 'Mesial'},
    'buccal':      {'elev': 0,  'azim': 90,  'title': 'Buccal'},
    'iso_buccal':  {'elev': 30, 'azim': 225, 'title': 'Isometric\nBuccal'},
    'iso_lingual': {'elev': 30, 'azim': 45,  'title': 'Isometric\nLingual'},
    'iso_mesial':  {'elev': 30, 'azim': 135, 'title': 'Isometric\nMesial'},
}
VIEW_ORDER = ['incisal', 'mesial', 'buccal', 'iso_buccal', 'iso_lingual', 'iso_mesial']
POINT_SIZE = 0.3
POINT_ALPHA = 0.35
DPI = 300


def resolve_session_id(method_or_session: str) -> Tuple[str, str]:
    """Resolve method name or session ID to (session_id, method).

    Args:
        method_or_session: Either a method name ('pointnet') or session ID

    Returns:
        Tuple of (session_id, method_name)
    """
    if is_session_id(method_or_session):
        session_id = method_or_session
        method = extract_method_from_session_id(session_id)
    else:
        method = method_or_session
        session_id = get_session_id_for_method(method)
        if session_id is None:
            # Fallback for methods without sessions (shouldn't happen normally)
            session_id = method
    return session_id, method


# ============================================================
# VISUALIZATION
# ============================================================
def create_alignment_figure(
    samples: List[Tuple],
    template_points: np.ndarray,
    output_path: Path,
    pair_class: str,
    title_prefix: str = "",
    max_samples: int = 10,
    show_input: bool = True,
) -> None:
    """Create alignment visualization figure.

    Args:
        samples: List of (sample_id, tooth_class, input_pts, target_pts, aligned_pts, cd)
        template_points: Template for header row
        output_path: Where to save
        pair_class: Tooth class (e.g., 'U1', 'U6')
        title_prefix: Prefix for title (e.g., session name)
        max_samples: Max samples to show
        show_input: If True, show 3 colors. If False, show 2 colors (pair).
    """
    n_samples = min(len(samples), max_samples)
    if n_samples == 0:
        return

    total_rows = 1 + n_samples
    n_cols = len(VIEW_ORDER)
    fig_height = 3.0 * total_rows + 0.8

    fig = plt.figure(figsize=(18, fig_height), dpi=DPI)

    # Row 0: Template only (blue)
    for col_idx, view_name in enumerate(VIEW_ORDER):
        ax = fig.add_subplot(total_rows, n_cols, col_idx + 1, projection='3d')
        ax.scatter(
            template_points[:, 0], template_points[:, 1], template_points[:, 2],
            c=TARGET_COLOR, s=POINT_SIZE, alpha=POINT_ALPHA
        )
        view_config = VIEWS[view_name]
        ax.view_init(elev=view_config['elev'], azim=view_config['azim'])
        set_equal_axis_limits(ax, {'template': template_points})
        ax.set_axis_off()
        ax.set_title(view_config['title'], fontsize=9, fontweight='bold', pad=2)
        if col_idx == 0:
            ax.text2D(-0.08, 0.5, 'Template', fontsize=7, transform=ax.transAxes,
                      rotation=90, va='center', ha='center')

    # Row 1+: Target (blue) + [Input (green)] + Aligned (red)
    for row_idx, (sample_id, tooth_class, input_pts, target_pts, aligned_pts, cd) in enumerate(samples[:n_samples]):
        for col_idx, view_name in enumerate(VIEW_ORDER):
            ax = fig.add_subplot(total_rows, n_cols, (row_idx + 1) * n_cols + col_idx + 1, projection='3d')

            # Target (blue)
            ax.scatter(
                target_pts[:, 0], target_pts[:, 1], target_pts[:, 2],
                c=TARGET_COLOR, s=POINT_SIZE, alpha=POINT_ALPHA
            )
            # Input (green) - optional
            if show_input:
                ax.scatter(
                    input_pts[:, 0], input_pts[:, 1], input_pts[:, 2],
                    c=INPUT_COLOR, s=POINT_SIZE, alpha=POINT_ALPHA
                )
            # Aligned (red)
            ax.scatter(
                aligned_pts[:, 0], aligned_pts[:, 1], aligned_pts[:, 2],
                c=ALIGNED_COLOR, s=POINT_SIZE, alpha=POINT_ALPHA
            )

            view_config = VIEWS[view_name]
            ax.view_init(elev=view_config['elev'], azim=view_config['azim'])

            clouds = {'target': target_pts, 'aligned': aligned_pts}
            if show_input:
                clouds['input'] = input_pts
            set_equal_axis_limits(ax, clouds)
            ax.set_axis_off()

            if col_idx == 0:
                ax.text2D(-0.08, 0.5, f"{tooth_class}\n{sample_id[:6]}", fontsize=7,
                          transform=ax.transAxes, rotation=90, va='center', ha='center')
            if col_idx == n_cols - 1:
                ax.text2D(1.02, 0.5, f"CD: {cd:.6f}", fontsize=6, transform=ax.transAxes,
                          va='center', ha='left', family='monospace')

    # Legend
    if show_input:
        legend_elements = [
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=TARGET_COLOR,
                       markersize=8, label='Target'),
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=INPUT_COLOR,
                       markersize=8, label='Input'),
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=ALIGNED_COLOR,
                       markersize=8, label='Aligned'),
        ]
    else:
        legend_elements = [
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=TARGET_COLOR,
                       markersize=8, label='Target'),
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=ALIGNED_COLOR,
                       markersize=8, label='Aligned'),
        ]

    fig.legend(handles=legend_elements, loc='lower center',
               ncol=len(legend_elements), fontsize=8, bbox_to_anchor=(0.5, 0.005))

    title = f'{pair_class} Alignment ({n_samples} samples)'
    if title_prefix:
        title = f'[{title_prefix}] {title}'
    fig.suptitle(title, fontsize=11, fontweight='bold', y=0.995)

    plt.subplots_adjust(left=0.04, right=0.99, top=0.94, bottom=0.05, hspace=0.02, wspace=0.01)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"    Saved: {output_path.name}")


def create_all_pages_gallery(
    samples: List[Tuple],
    template_points: np.ndarray,
    output_dir: Path,
    pair_class: str,
    per_page: int = 10,
    title_prefix: str = "",
) -> int:
    """Generate multi-page gallery with ALL samples, sorted by sample_id.

    Uses same format as alignment_pair_{class}.png:
    - Row 0: Template (6 views)
    - Rows 1-N: Samples (6 views each)
    - Blue=target, Red=aligned (2-color mode)

    Args:
        samples: List of (sample_id, tooth_class, input_pts, target_pts, aligned_pts, cd)
        template_points: Template for header row
        output_dir: Output directory (e.g., figures/all_U1/)
        pair_class: Tooth class (e.g., 'U1', 'U6')
        per_page: Samples per page
        title_prefix: Prefix for title

    Returns:
        Number of pages generated.
    """
    if not samples:
        return 0

    # Sort samples by sample_id (numeric ascending) for consistent inspection
    samples = sorted(samples, key=lambda x: int(x[0]))

    total_pages = (len(samples) + per_page - 1) // per_page
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"      Generating {total_pages} pages for {pair_class} ({len(samples)} samples)...")

    for page_num in range(1, total_pages + 1):
        start = (page_num - 1) * per_page
        end = min(start + per_page, len(samples))
        page_samples = samples[start:end]

        # Use existing create_alignment_figure with show_input=False (2-color)
        page_title = f"{title_prefix} | Page {page_num}/{total_pages}" if title_prefix else f"Page {page_num}/{total_pages}"
        create_alignment_figure(
            samples=page_samples,
            template_points=template_points,
            output_path=output_dir / f'page_{page_num:02d}.png',
            pair_class=pair_class,
            title_prefix=page_title,
            max_samples=per_page,
            show_input=False,  # 2-color mode like alignment_pair_*
        )

    return total_pages


# ============================================================
# TRAINING DATASET PROCESSING
# ============================================================
def process_training_dataset(
    session_id: str,
    method: str,
    model=None,
    device=None,
    config=None,
    templates: Dict[str, np.ndarray] = None,
    sample_ids: List[str] = None,
    samples_by_class: Dict[str, List[Tuple[str, str]]] = None,
    n_points: int = 2048,
    seed: int = 42,
    title_prefix: str = "",
    cache: 'AlignmentCache' = None,
    force: bool = False,
    skip_plot: bool = False,
    max_figures: int = 20,
    verbose: bool = False,
    all_pages: bool = False,
    per_page: int = 10,
    classes_filter: List[str] = None,
    classical_model=None,  # ICP/ICPPCA model with built-in templates
) -> pd.DataFrame:
    """Process training dataset for model or ICP.

    Uses cache for skip capability:
    - If sample exists in cache and not force: skip processing, load from cache
    - Otherwise: process and store in cache
    """
    print(f"\n=== Training Dataset ({session_id}) ===")

    global_scale = config['data']['global_scale'] if config else DEFAULT_GLOBAL_SCALE

    # Process
    records = []
    viz_data = defaultdict(list)
    cached_count = 0
    processed_count = 0

    with h5py.File(TRAINING_DATASET, 'r') as f:
        for pair_class in sorted(samples_by_class.keys()):
            class_samples = samples_by_class[pair_class]
            print(f"\n  {pair_class}: {len(class_samples)} samples")

            if verbose:
                class_iter = tqdm(class_samples, desc=f"    Processing", leave=False)
            else:
                class_iter = class_samples
            for sample_id, tooth_class in class_iter:
                # Check cache first
                if cache and not force and cache.has_sample('training_dataset', method, sample_id):
                    # Load from cache
                    cached = cache.get_sample('training_dataset', method, sample_id)
                    # Support both old (cd) and new (cd_target/cd_template) cache formats
                    cd_target = cached.get('cd_target', cached.get('cd', 0.0))
                    cd_template = cached.get('cd_template', cached.get('cd', 0.0))
                    aligned = cached['aligned_points']
                    input_for_viz = cached['input_points']
                    target_for_viz = cached['target_points']
                    cached_count += 1

                    # Add to records and viz_data
                    records.append({
                        'pair_class': pair_class,
                        'sample_id': sample_id,
                        'tooth_class': tooth_class,
                        'split': 'val',
                        'cd_target': cd_target,
                        'cd_template': cd_template,
                    })
                    viz_data[pair_class].append((sample_id, tooth_class, input_for_viz, target_for_viz, aligned, cd_target))
                    continue
                else:
                    # Process
                    grp = f[sample_id]
                    source_raw = grp['source_points'][:].astype(np.float32)
                    target = grp['target_points'][:].astype(np.float32)
                    # Subsample only if n_points is specified (neural network uses 2048, ICP uses all 15k)
                    if n_points is not None:
                        source_raw = subsample_points(source_raw, n_points, seed=seed)
                        target = subsample_points(target, n_points, seed=seed)

                    # Preprocess source
                    source_pp = PairedAlignmentDataset.preprocess_single(source_raw, tooth_class, global_scale)

                    rotation = None
                    translation = None
                    template_for_cd = None  # Will be set based on method
                    transforms_chain = []  # Store each step's 4x4 transform
                    T_full = None  # Full composed transform
                    R_aug = None  # Random SO(3) augmentation (neural methods)

                    if method in ('icp', 'icppca', 'pcaicp_pointnet'):
                        # Classical/hybrid alignment using model (self-sufficient with built-in templates)
                        result = classical_model.align(source_pp, pair_class=pair_class, compute_cd=False)
                        aligned_15k = result.aligned_points

                        # Get template for CD calculation
                        template = templates.get(pair_class)

                        # Subsample to 2048 for CD calculation and visualization
                        rng = np.random.RandomState(seed)
                        viz_indices = rng.choice(len(aligned_15k), 2048, replace=False)
                        aligned = aligned_15k[viz_indices]
                        input_for_viz = source_pp[viz_indices]
                        target_for_viz = subsample_points(target, 2048, seed=seed)
                        # Set template for cd_template calculation
                        template_for_cd = subsample_points(template, 2048, seed=seed)
                        # Store transform chain
                        if hasattr(result, 'transformation') and result.transformation is not None:
                            transforms_chain = [{'step': method, 'T': result.transformation}]
                            T_full = result.transformation
                    elif method == 'pointnet_icppca':
                        # PointNet trained on PCA-ICP pre-aligned data
                        template = templates.get(pair_class)

                        # Reload full resolution source for ICPPCA (matching FDI16 pipeline)
                        # This ensures ICPPCA quality is consistent across datasets
                        source_full = grp['source_points'][:].astype(np.float32)
                        source_pp_full = PairedAlignmentDataset.preprocess_single(
                            source_full, tooth_class, global_scale
                        )

                        # Step 1+2: ICPPCA pre-alignment on full 15k points
                        # Use model's internal icppca if available, otherwise use classical_model
                        if hasattr(model, 'icppca'):
                            icppca_result = model.icppca.align(source_pp_full, pair_class=pair_class, compute_cd=False)
                        else:
                            # Model is plain PointNet, use external classical_model for pre-alignment
                            icppca_result = classical_model.align(source_pp_full, pair_class=pair_class, compute_cd=False)
                        source_icppca_15k = icppca_result.aligned_points

                        # Subsample AFTER ICPPCA for NN (model expects 2048 points)
                        source_icppca = subsample_points(source_icppca_15k, n_points, seed=seed)

                        # Step 3: NN residual correction
                        with torch.no_grad():
                            input_t = torch.from_numpy(source_icppca).float().unsqueeze(0).to(device)
                            class_idx = torch.tensor([PAIR_CLASS_TO_IDX.get(pair_class, 0)], dtype=torch.long, device=device)
                            result = model(input_t, class_idx)
                            aligned = result['aligned'].squeeze(0).cpu().numpy()
                            if 'rotation' in result:
                                rotation = result['rotation'].squeeze(0).cpu().numpy()
                            if 'translation' in result:
                                translation = result['translation'].squeeze(0).cpu().numpy()
                        input_for_viz = source_icppca
                        target_for_viz = target
                        template_for_cd = template
                        # Store transform chain: PCA-ICP + NN residual
                        T_pcaicp = icppca_result.transformation if hasattr(icppca_result, 'transformation') and icppca_result.transformation is not None else None
                        T_nn = result['transform'].squeeze(0).cpu().numpy() if 'transform' in result else None
                        transforms_chain = []
                        if T_pcaicp is not None:
                            transforms_chain.append({'step': 'pcaicp', 'T': T_pcaicp})
                        if T_nn is not None:
                            transforms_chain.append({'step': 'nn_residual', 'T': T_nn})
                        if T_pcaicp is not None and T_nn is not None:
                            T_full = T_nn @ T_pcaicp
                        elif T_nn is not None:
                            T_full = T_nn
                    else:
                        # Neural network model: apply random rotation to test robustness
                        R = random_so3_rotation()
                        source_rotated = source_pp @ R.T
                        with torch.no_grad():
                            input_t = torch.from_numpy(source_rotated).float().unsqueeze(0).to(device)
                            class_idx = torch.tensor([PAIR_CLASS_TO_IDX.get(pair_class, 0)], dtype=torch.long, device=device)
                            result = model(input_t, class_idx)
                            aligned = result['aligned'].squeeze(0).cpu().numpy()
                            # Extract rotation and translation from model output
                            if 'rotation' in result:
                                rotation = result['rotation'].squeeze(0).cpu().numpy()
                            if 'translation' in result:
                                translation = result['translation'].squeeze(0).cpu().numpy()
                        input_for_viz = source_rotated
                        target_for_viz = target
                        template_for_cd = templates.get(pair_class, target)
                        # Store transform chain
                        R_aug = R  # The random SO(3) augmentation
                        T_nn = result['transform'].squeeze(0).cpu().numpy() if 'transform' in result else None
                        if T_nn is not None:
                            transforms_chain = [{'step': 'nn', 'T': T_nn}]
                            T_full = T_nn

                    # Compute BOTH CDs for training dataset:
                    # - cd_target: against per-sample ground truth (primary metric)
                    # - cd_template: against canonical template (for comparison)
                    cd_target = chamfer_distance(aligned, target_for_viz)
                    if template_for_cd is None:
                        template_for_cd = templates.get(pair_class, target_for_viz)
                    cd_template = chamfer_distance(aligned, template_for_cd)
                    processed_count += 1

                    # Store in cache
                    cache.add_sample('training_dataset', method, sample_id, {
                        'aligned_points': aligned,
                        'input_points': input_for_viz,
                        'target_points': target_for_viz,
                        'rotation': rotation,
                        'translation': translation,
                        'cd_target': cd_target,
                        'cd_template': cd_template,
                        'pair_class': pair_class,
                        'tooth_class': tooth_class,
                        'split': 'val',
                        'transforms': transforms_chain,
                        'T_full': T_full,
                        'R_aug': R_aug,
                    })

                records.append({
                    'pair_class': pair_class,
                    'sample_id': sample_id,
                    'tooth_class': tooth_class,
                    'split': 'val',
                    'cd_target': cd_target,
                    'cd_template': cd_template,
                })
                viz_data[pair_class].append((sample_id, tooth_class, input_for_viz, target_for_viz, aligned, cd_target))

    print(f"\n  Processed: {processed_count}, Cached: {cached_count}")

    # Save cache immediately after processing (before visualization which can crash)
    cache.save()
    print(f"  Cache saved: {cache.get_stats()}")

    # Generate visualizations
    output_dir = METHODS_DIR / method / "training"
    output_dir.mkdir(parents=True, exist_ok=True)

    if skip_plot and not all_pages:
        print(f"\n  Skipping visualizations (use --plot to generate)")
    else:
        figures_dir = output_dir / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)

        # Generate per-class summary figures (skip if all_pages only)
        if not skip_plot:
            print(f"\n  Generating visualizations...")
            for pair_class in sorted(viz_data.keys()):
                samples = viz_data[pair_class]
                template = templates.get(pair_class, samples[0][3])  # Use target if no template
                # For ICP, subsample template to 2048 for header visualization (matching samples)
                template_for_viz = subsample_points(template, 2048, seed=seed) if method in ('icp', 'icppca', 'pcaicp_pointnet') else template

                # Full (3-color)
                create_alignment_figure(
                    samples=samples,
                    template_points=template_for_viz,
                    output_path=figures_dir / f"alignment_{pair_class}.png",
                    pair_class=pair_class,
                    title_prefix=title_prefix,
                    max_samples=max_figures,
                    show_input=True,
                )
                # Pair (2-color)
                create_alignment_figure(
                    samples=samples,
                    template_points=template_for_viz,
                    output_path=figures_dir / f"alignment_pair_{pair_class}.png",
                    pair_class=pair_class,
                    title_prefix=title_prefix,
                    max_samples=max_figures,
                    show_input=False,
                )

        # All-pages gallery (if requested)
        if all_pages:
            # Filter by classes_filter if specified
            classes_to_process = classes_filter if classes_filter else sorted(viz_data.keys())
            print(f"\n  Generating all-pages galleries...")
            for pair_class in classes_to_process:
                if pair_class not in viz_data:
                    print(f"    {pair_class}: No data available, skipping")
                    continue
                samples = viz_data[pair_class]
                template = templates.get(pair_class, samples[0][3])
                template_for_viz = subsample_points(template, 2048, seed=seed) if method in ('icp', 'icppca', 'pcaicp_pointnet') else template
                all_pages_dir = figures_dir / f"all_{pair_class}"
                create_all_pages_gallery(
                    samples=samples,
                    template_points=template_for_viz,
                    output_dir=all_pages_dir,
                    pair_class=pair_class,
                    per_page=per_page,
                    title_prefix=title_prefix,
                )

    # Save CSV with proper sorting
    df = pd.DataFrame(records)
    # Sort by: split -> pair_class -> sample_id (numeric) -> tooth_class -> cd_target
    df['sample_id_numeric'] = df['sample_id'].apply(lambda x: int(x) if x.isdigit() else 0)
    df = df.sort_values(['split', 'pair_class', 'sample_id_numeric', 'tooth_class', 'cd_target'])
    df = df.drop('sample_id_numeric', axis=1)
    csv_path = output_dir / "cd.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  Saved: {csv_path}")

    return df


# ============================================================
# FDI16 DATASET PROCESSING
# ============================================================
def process_fdi16_dataset(
    session_id: str,
    method: str,
    model=None,
    device=None,
    config=None,
    templates: Dict[str, np.ndarray] = None,
    sample_ids: List[str] = None,
    samples_by_class: Dict[str, List[Tuple[str, str]]] = None,
    n_points: int = 2048,
    seed: int = 42,
    title_prefix: str = "",
    cache: 'AlignmentCache' = None,
    force: bool = False,
    skip_plot: bool = False,
    max_figures: int = 20,
    verbose: bool = False,
    all_pages: bool = False,
    per_page: int = 10,
    classical_model=None,  # ICP/ICPPCA model with built-in templates
) -> pd.DataFrame:
    """Process FDI16 external dataset with cache support.

    Uses pre-built fdi16_dataset.hdf5 with 15k Poisson-sampled points per sample.
    """
    print(f"\n=== FDI16 Dataset ({session_id}) ===")

    if not FDI16_DATASET.exists():
        print(f"  FDI16 dataset not found: {FDI16_DATASET}")
        print("  Run: python scripts/data/build_fdi16.py")
        return pd.DataFrame()

    global_scale = config['data']['global_scale'] if config else DEFAULT_GLOBAL_SCALE
    template_u6 = templates.get('U6')
    if template_u6 is None:
        print("  U6 template not found!")
        return pd.DataFrame()

    # Use provided sample list (from subsampling module)
    selected_ids = sample_ids if sample_ids else []
    print(f"  Selected {len(selected_ids)} samples")

    records = []
    viz_samples = []
    cached_count = 0
    processed_count = 0

    with h5py.File(FDI16_DATASET, 'r') as f:
        if verbose:
            sample_iter = tqdm(selected_ids, desc="  Processing")
        else:
            sample_iter = selected_ids
        for sample_id in sample_iter:
            # Check cache first
            if cache and not force and cache.has_sample('fdi16_dataset', method, sample_id):
                cached = cache.get_sample('fdi16_dataset', method, sample_id)
                # Support both old (cd) and new (cd_template) cache formats
                cd_template = cached.get('cd_template', cached.get('cd', 0.0))
                aligned = cached.get('aligned_points')
                input_for_viz = cached.get('input_points')
                target_for_viz = cached.get('target_points')
                cached_count += 1

                # Add to records and viz_samples
                records.append({
                    'pair_class': 'U6',
                    'sample_id': sample_id,
                    'tooth_class': '16',
                    'split': 'val',
                    'cd_template': cd_template,
                })
                viz_samples.append((sample_id, '16', input_for_viz, target_for_viz, aligned, cd_template))
                continue
            else:
                # Load 15k points from HDF5
                source_raw = f[sample_id]['source_points'][:].astype(np.float32)
                rotation = None
                translation = None
                transforms_chain = []
                T_full = None
                R_aug = None

                # Preprocess source
                source_pp = PairedAlignmentDataset.preprocess_single(source_raw, '16', global_scale)

                if method in ('icp', 'icppca', 'pcaicp_pointnet'):
                    # ICP-based alignment using model (self-sufficient with built-in templates)
                    result = classical_model.align(source_pp, pair_class='U6', compute_cd=False)
                    aligned_15k = result.aligned_points

                    # Subsample to 2048 for CD calculation and visualization
                    rng = np.random.RandomState(42)
                    viz_indices = rng.choice(len(aligned_15k), 2048, replace=False)
                    aligned = aligned_15k[viz_indices]
                    input_for_viz = source_pp[viz_indices]
                    target_for_viz = subsample_points(template_u6, 2048, seed=42)
                    # Store transform
                    if hasattr(result, 'transformation') and result.transformation is not None:
                        transforms_chain = [{'step': method, 'T': result.transformation}]
                        T_full = result.transformation
                elif method == 'pointnet_icppca':
                    # PointNet trained on PCA-ICP pre-aligned data
                    # Step 1+2: ICPPCA pre-alignment
                    if hasattr(model, 'icppca'):
                        icppca_result = model.icppca.align(source_pp, pair_class='U6', compute_cd=False)
                    else:
                        icppca_result = classical_model.align(source_pp, pair_class='U6', compute_cd=False)
                    source_icppca_15k = icppca_result.aligned_points

                    # Subsample to 2048 for NN (model expects 2048 points)
                    source_icppca = subsample_points(source_icppca_15k, n_points, seed=seed)

                    # Step 3: NN residual correction
                    with torch.no_grad():
                        input_t = torch.from_numpy(source_icppca).float().unsqueeze(0).to(device)
                        class_idx = torch.tensor([PAIR_CLASS_TO_IDX.get('U6', 5)], dtype=torch.long, device=device)
                        result = model(input_t, class_idx)
                        aligned = result['aligned'].squeeze(0).cpu().numpy()
                        if 'rotation' in result:
                            rotation = result['rotation'].squeeze(0).cpu().numpy()
                        if 'translation' in result:
                            translation = result['translation'].squeeze(0).cpu().numpy()
                    input_for_viz = source_icppca
                    target_for_viz = template_u6
                    # Store transform chain: PCA-ICP + NN residual
                    T_pcaicp = icppca_result.transformation if hasattr(icppca_result, 'transformation') and icppca_result.transformation is not None else None
                    T_nn = result['transform'].squeeze(0).cpu().numpy() if 'transform' in result else None
                    if T_pcaicp is not None:
                        transforms_chain.append({'step': 'pcaicp', 'T': T_pcaicp})
                    if T_nn is not None:
                        transforms_chain.append({'step': 'nn_residual', 'T': T_nn})
                    if T_pcaicp is not None and T_nn is not None:
                        T_full = T_nn @ T_pcaicp
                    elif T_nn is not None:
                        T_full = T_nn
                else:
                    # Neural network: subsample to n_points (2048)
                    source_sub = subsample_points(source_pp, n_points, seed=seed)

                    # Apply random rotation to test robustness
                    R = random_so3_rotation()
                    source_rotated = source_sub @ R.T
                    with torch.no_grad():
                        input_t = torch.from_numpy(source_rotated).float().unsqueeze(0).to(device)
                        class_idx = torch.tensor([PAIR_CLASS_TO_IDX.get('U6', 5)], dtype=torch.long, device=device)
                        result = model(input_t, class_idx)
                        aligned = result['aligned'].squeeze(0).cpu().numpy()
                        if 'rotation' in result:
                            rotation = result['rotation'].squeeze(0).cpu().numpy()
                        if 'translation' in result:
                            translation = result['translation'].squeeze(0).cpu().numpy()
                    input_for_viz = source_rotated
                    target_for_viz = template_u6
                    # Store transform chain
                    R_aug = R
                    T_nn = result['transform'].squeeze(0).cpu().numpy() if 'transform' in result else None
                    if T_nn is not None:
                        transforms_chain = [{'step': 'nn', 'T': T_nn}]
                        T_full = T_nn

                # FDI16 only has template-based CD (no ground truth available)
                cd_template = chamfer_distance(aligned, target_for_viz)
                processed_count += 1

                # Store in cache
                cache.add_sample('fdi16_dataset', method, sample_id, {
                    'aligned_points': aligned,
                    'input_points': input_for_viz,
                    'target_points': target_for_viz,
                    'rotation': rotation,
                    'translation': translation,
                    'cd_template': cd_template,
                    'pair_class': 'U6',
                    'tooth_class': '16',
                    'split': 'val',
                    'transforms': transforms_chain,
                    'T_full': T_full,
                    'R_aug': R_aug,
                })

            records.append({
                'pair_class': 'U6',
                'sample_id': sample_id,
                'tooth_class': '16',
                'split': 'val',
                'cd_template': cd_template,
            })
            viz_samples.append((sample_id, '16', input_for_viz, target_for_viz, aligned, cd_template))

    print(f"\n  Processed: {processed_count}, Cached: {cached_count}")

    # Save cache immediately after processing (before visualization which can crash)
    cache.save()
    print(f"  Cache saved: {cache.get_stats()}")

    # Generate visualizations
    output_dir = METHODS_DIR / method / "fdi16"
    output_dir.mkdir(parents=True, exist_ok=True)

    if skip_plot and not all_pages:
        print(f"\n  Skipping visualizations (use --plot to generate)")
    else:
        figures_dir = output_dir / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)

        # For header visualization, use 2048-point template (matching samples)
        template_for_viz = subsample_points(template_u6, 2048, seed=42) if method in ('icp', 'icppca', 'pcaicp_pointnet') else template_u6

        # Generate summary figures (skip if all_pages only)
        if not skip_plot:
            print(f"\n  Generating visualizations...")
            # Full (3-color)
            create_alignment_figure(
                samples=viz_samples,
                template_points=template_for_viz,
                output_path=figures_dir / "alignment_U6.png",
                pair_class='U6',
                title_prefix=title_prefix,
                max_samples=max_figures,
                show_input=True,
            )
            # Pair (2-color)
            create_alignment_figure(
                samples=viz_samples,
                template_points=template_for_viz,
                output_path=figures_dir / "alignment_pair_U6.png",
                pair_class='U6',
                title_prefix=title_prefix,
                max_samples=max_figures,
                show_input=False,
            )

        # All-pages gallery (if requested)
        if all_pages:
            print(f"\n  Generating all-pages gallery for U6...")
            all_pages_dir = figures_dir / "all_U6"
            create_all_pages_gallery(
                samples=viz_samples,
                template_points=template_for_viz,
                output_dir=all_pages_dir,
                pair_class='U6',
                per_page=per_page,
                title_prefix=title_prefix,
            )

    # Save CSV with proper sorting
    df = pd.DataFrame(records)
    # Sort by: split -> pair_class -> sample_id (numeric) -> tooth_class -> cd_template
    df['sample_id_numeric'] = df['sample_id'].apply(lambda x: int(x) if x.isdigit() else 0)
    df = df.sort_values(['split', 'pair_class', 'sample_id_numeric', 'tooth_class', 'cd_template'])
    df = df.drop('sample_id_numeric', axis=1)
    csv_path = output_dir / "cd.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  Saved: {csv_path}")

    return df


# ============================================================
# SINGLE METHOD PROCESSING
# ============================================================
def process_single_method(
    method_or_session: str,
    datasets: List[str],
    seed: int,
    n_samples: Optional[int],
    samples_per_class: Optional[int],
    n_points: int,
    force: bool,
    plot: bool,
    max_figures: int,
    verbose: bool,
    all_pages: bool,
    per_page: int,
    classes_filter: List[str],
) -> Dict[str, pd.DataFrame]:
    """Process a single method/session on specified datasets."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Resolve session ID and method
    session_id, method = resolve_session_id(method_or_session)
    print(f"\nProcessing: {session_id} (method={method})")

    # Determine n_points based on method
    if method in ('icp', 'icppca', 'pcaicp_pointnet'):
        n_points_to_use = None  # None means use all 15k points
        print(f"  Using 15k points for {method.upper()}")
    else:
        n_points_to_use = n_points
        print(f"  Using {n_points_to_use} points for neural network")

    # Load templates
    templates = load_all_templates(n_points=n_points_to_use)
    print(f"  Templates: {sorted(templates.keys())}")

    # Setup model
    model = None
    classical_model = None  # For ICP/ICPPCA
    config = {'data': {'global_scale': DEFAULT_GLOBAL_SCALE}}
    title_prefix = ""

    if method == 'icp':
        title_prefix = "ICP Baseline"
        # Build ICP model with templates (self-sufficient)
        from alignment.models.networks import build_model
        classical_model = build_model('icp', templates=templates)
        print(f"  Built ICP model with {len(classical_model.templates)} templates")
    elif method == 'icppca':
        title_prefix = "PCA-ICP Baseline"
        # Build ICPPCA model with templates (self-sufficient)
        from alignment.models.networks import build_model
        classical_model = build_model('icppca', templates=templates)
        print(f"  Built ICPPCA model with {len(classical_model.templates)} templates")
    elif method == 'pcaicp_pointnet':
        title_prefix = "gPCA-ICP (PointNet-guided PCA-ICP)"
        from alignment.models.networks import build_model
        classical_model = build_model('pcaicp_pointnet', templates=templates)
        # Find and load PointNet checkpoint
        pointnet_session = find_session_for_model('pointnet')
        if not pointnet_session:
            print(f"ERROR: No PointNet session found for gPCA-ICP")
            return {}
        # Find best checkpoint
        ckpt_dir = pointnet_session / "checkpoints"
        ckpts = sorted(ckpt_dir.glob("step_*.pt"))
        if not ckpts:
            print(f"ERROR: No checkpoints in {ckpt_dir}")
            return {}
        ckpt_path = ckpts[-1]  # latest checkpoint
        classical_model.load_pointnet(str(ckpt_path), device)
        print(f"  Built gPCA-ICP with PointNet from {pointnet_session.name}/{ckpt_path.name}")
    else:
        # Neural network model
        session_dir = SESSIONS_DIR / session_id
        if not session_dir.exists():
            # Try to find session by method
            session_dir = find_session_for_model(method)
            if session_dir:
                session_id = session_dir.name

        if not session_dir or not session_dir.exists():
            print(f"ERROR: No session found for '{method_or_session}'")
            return {}

        print(f"  Session: {session_dir.name}")
        model, config, checkpoint_name = load_model(session_dir, device)
        title_prefix = f"{session_dir.name} | {checkpoint_name}"
        print(f"  Checkpoint: {checkpoint_name}")

        # For pointnetlk, inject templates (required for forward pass)
        if method == 'pointnetlk' and hasattr(model, 'set_templates'):
            model.set_templates(templates)
            model = model.to(device)
            print(f"  Injected {len(templates)} templates into PointNetLK model")

        # For pointnet_icppca, ensure we have an ICPPCA model for pre-alignment
        if method == 'pointnet_icppca':
            if hasattr(model, 'icppca'):
                model.icppca.templates = templates
                model.templates = templates
                print(f"  Injected {len(templates)} templates into model.icppca")
            else:
                from alignment.models.networks import build_model as build_alignment_model
                classical_model = build_alignment_model('icppca', templates=templates)
                print(f"  Created ICPPCA model for pre-alignment ({len(templates)} templates)")

        # For 3-stage models, inject templates + load Stage 1
        if method in ('pointnet_icppca_correction', 'pcaicp_pointnet_refine'):
            # Inject templates into whichever ICPPCA attribute exists
            for attr in ('stage2_icppca', 'icppca'):
                if hasattr(model, attr):
                    getattr(model, attr).templates = templates
                    model.templates = templates
                    print(f"  Injected {len(templates)} templates into model.{attr}")
                    break
            if hasattr(model, 'load_stage1') and not model._stage1_loaded:
                stage1_ckpt = config.get('model', {}).get('stage1_checkpoint', '')
                from pathlib import Path
                ckpt_path = Path(stage1_ckpt)
                if not ckpt_path.is_absolute():
                    ckpt_path = Path(__file__).parent.parent.parent.parent / ckpt_path
                model.load_stage1(str(ckpt_path))
            model = model.to(device)

    # Initialize cache (always enabled for consistency)
    cache = AlignmentCache()
    print(f"  Cache: {cache.cache_path}")

    results = {}

    # Process training dataset
    if 'training' in datasets:
        # Get consistent samples
        sample_ids, samples_by_class = get_consistent_samples(
            dataset='training',
            seed=seed,
            n_samples=n_samples,
            samples_per_class=samples_per_class,
        )
        print(f"  Training samples: {len(sample_ids)}")

        df_training = process_training_dataset(
            session_id=session_id,
            method=method,
            model=model,
            device=device,
            config=config,
            templates=templates,
            sample_ids=sample_ids,
            samples_by_class=samples_by_class,
            n_points=n_points_to_use,
            seed=seed,
            title_prefix=title_prefix,
            cache=cache,
            force=force,
            skip_plot=not plot,
            max_figures=max_figures,
            verbose=verbose,
            all_pages=all_pages,
            per_page=per_page,
            classes_filter=classes_filter,
            classical_model=classical_model,
        )
        results['training'] = df_training

    # Process FDI16 dataset
    if 'fdi16' in datasets:
        # Get consistent samples
        sample_ids, samples_by_class = get_consistent_samples(
            dataset='fdi16',
            seed=seed,
            n_samples=n_samples,
            samples_per_class=samples_per_class,
        )
        print(f"  FDI16 samples: {len(sample_ids)}")

        df_fdi16 = process_fdi16_dataset(
            session_id=session_id,
            method=method,
            model=model,
            device=device,
            config=config,
            templates=templates,
            sample_ids=sample_ids,
            samples_by_class=samples_by_class,
            n_points=n_points_to_use,
            seed=seed,
            title_prefix=title_prefix,
            cache=cache,
            force=force,
            skip_plot=not plot,
            max_figures=max_figures,
            verbose=verbose,
            all_pages=all_pages,
            per_page=per_page,
            classical_model=classical_model,
        )
        results['fdi16'] = df_fdi16

    # Save cache
    cache.save()

    return results


# ============================================================
# MAIN
# ============================================================
def main():
    import argparse
    parser = argparse.ArgumentParser(description='Unified model alignment analysis')
    parser.add_argument('--method', type=str, default=None,
                        choices=AVAILABLE_METHODS,
                        help='Single method to analyze (deprecated, use --methods)')
    parser.add_argument('--methods', type=str, default=None,
                        help=f'Comma-separated methods to analyze (default: {",".join(DEFAULT_METHODS)})')
    parser.add_argument('--session', type=str, default=None,
                        help='Specific session ID (for single method analysis)')
    parser.add_argument('--dataset', type=str, default=None,
                        choices=['training', 'fdi16', 'both'],
                        help='Dataset to analyze (deprecated, use --datasets)')
    parser.add_argument('--datasets', type=str, default='both',
                        help='Comma-separated datasets: training,fdi16 (default: both)')
    parser.add_argument('--samples-per-class', type=int, default=None,
                        help='Samples per tooth class (default: all)')
    parser.add_argument('--n-samples', type=int, default=None,
                        help='Total samples (overrides --samples-per-class)')
    parser.add_argument('--n-points', type=int, default=2048,
                        help='Points per sample for neural networks (default: 2048)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for consistent subsampling (default: 42)')
    parser.add_argument('--force', action='store_true',
                        help='Force reprocessing even if cached')
    parser.add_argument('--plot', action='store_true',
                        help='Generate visualizations (default: only compute and cache)')
    parser.add_argument('--max-figures', type=int, default=20,
                        help='Max samples per figure (default: 20)')
    parser.add_argument('--verbose', action='store_true',
                        help='Show tqdm progress bars')
    parser.add_argument('--all-pages', action='store_true',
                        help='Generate multi-page gallery with ALL samples (sorted by sample_id)')
    parser.add_argument('--per-page', type=int, default=10,
                        help='Samples per page for --all-pages (default: 10)')
    parser.add_argument('--classes', type=str, default=None,
                        help='Comma-separated classes for --all-pages (e.g., U1,U6)')
    args = parser.parse_args()

    print("=" * 60)
    print("UNIFIED ALIGNMENT ANALYSIS")
    print("=" * 60)

    # Resolve datasets
    if args.dataset:
        # Legacy single dataset arg
        if args.dataset == 'both':
            datasets = ['training', 'fdi16']
        else:
            datasets = [args.dataset]
    else:
        # New comma-separated format
        if args.datasets == 'both':
            datasets = ['training', 'fdi16']
        else:
            datasets = [d.strip() for d in args.datasets.split(',')]

    print(f"Datasets: {datasets}")
    print(f"Seed: {args.seed}")
    if args.n_samples:
        print(f"Total samples: {args.n_samples}")
    elif args.samples_per_class:
        print(f"Samples per class: {args.samples_per_class}")
    else:
        print(f"Samples: all")

    # Parse classes filter if provided
    classes_filter = None
    if args.classes:
        classes_filter = [c.strip() for c in args.classes.split(',')]
        print(f"Classes filter: {classes_filter}")

    # Determine methods to process
    if args.session:
        # Single session mode
        methods_to_process = [args.session]
    elif args.method:
        # Legacy single method mode
        methods_to_process = [args.method]
    elif args.methods:
        methods_to_process = [m.strip() for m in args.methods.split(',')]
    else:
        methods_to_process = DEFAULT_METHODS

    print(f"Methods: {methods_to_process}")

    # Process each method
    all_results = {}
    for method_or_session in methods_to_process:
        results = process_single_method(
            method_or_session=method_or_session,
            datasets=datasets,
            seed=args.seed,
            n_samples=args.n_samples,
            samples_per_class=args.samples_per_class,
            n_points=args.n_points,
            force=args.force,
            plot=args.plot,
            max_figures=args.max_figures,
            verbose=args.verbose,
            all_pages=args.all_pages,
            per_page=args.per_page,
            classes_filter=classes_filter,
        )
        all_results[method_or_session] = results

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    for method_or_session, results in all_results.items():
        session_id, method = resolve_session_id(method_or_session)
        print(f"\n{session_id}:")
        for dataset_name, df in results.items():
            if df.empty:
                continue
            print(f"  {dataset_name}:")
            print(f"    Samples: {len(df)}")
            # Handle both training (cd_target/cd_template) and fdi16 (cd_template only) formats
            if 'cd_target' in df.columns:
                print(f"    Mean CD (target): {df['cd_target'].mean():.6f}")
                print(f"    Mean CD (template): {df['cd_template'].mean():.6f}")
            elif 'cd_template' in df.columns:
                print(f"    Mean CD (template): {df['cd_template'].mean():.6f}")
            else:
                print(f"    Mean CD: {df['cd'].mean():.6f}")
            if 'pair_class' in df.columns:
                for pc in sorted(df['pair_class'].unique()):
                    pc_df = df[df['pair_class'] == pc]
                    if 'cd_target' in df.columns:
                        print(f"      {pc}: target={pc_df['cd_target'].mean():.6f}, template={pc_df['cd_template'].mean():.6f} (n={len(pc_df)})")
                    elif 'cd_template' in df.columns:
                        print(f"      {pc}: template={pc_df['cd_template'].mean():.6f} (n={len(pc_df)})")
                    else:
                        print(f"      {pc}: mean={pc_df['cd'].mean():.6f} (n={len(pc_df)})")

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)


if __name__ == '__main__':
    main()
