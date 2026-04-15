#!/usr/bin/env python3
"""
Inspect alignment samples by method, dataset, and CD range.

Renders overlay grids (blue template + red aligned) using the same rendering
pipeline as fig_cd_progression.py. For manual inspection and annotation.

Usage:
    python alignment/scripts/manuscript/inspect_alignment.py \
        --method pcaicp_pointnet_refine --dataset training \
        --cd-type template --cd-min 0.010 --cd-max 0.020

    python alignment/scripts/manuscript/inspect_alignment.py \
        --method pcaicp_pointnet_refine --dataset fdi16 \
        --cd-type template --cd-min 0.020 --cd-max 0.500 \
        --subsample 20 --random 42
"""

import sys
import math
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from alignment.scripts.manuscript.fig_cd_progression import (
    render_mesh_3d,
    load_aligned_mesh,
    load_template_mesh,
    compute_template_limits,
    set_fixed_axis_limits,
    TARGET_COLOR,
    ALIGNED_COLOR,
    METHOD_NAMES,
    get_samples_for_method,
)
from alignment.utils.eval_store import load_eval_pkl
from alignment.utils.data import find_session_for_model

OUTPUT_DIR = PROJECT_ROOT / '.manuscript' / 'manuscript_tooth_canonicalization' / 'outputs' / 'extra_materials'
POSE_ERRORS_CSV = PROJECT_ROOT / 'instance' / 'analysis' / 'model_alignment' / 'data' / 'pose_errors.csv'

DATASET_MAP = {
    'training': 'training_dataset',
    'fdi16': 'fdi16_dataset',
}


def _load_rotation_errors(method, dataset):
    """Load geodesic rotation errors from pose_errors.csv -> {sample_id: degrees}."""
    import csv
    if not POSE_ERRORS_CSV.exists():
        return {}
    ds_key = DATASET_MAP[dataset]
    result = {}
    with open(POSE_ERRORS_CSV) as f:
        for r in csv.DictReader(f):
            if r['method'] == method and r['dataset'] == ds_key:
                result[r['sample_id']] = float(r['rotation_total_deg'])
    return result


def get_samples(method, dataset, cd_type, cd_min=None, cd_max=None,
                rot_min=None, rot_max=None):
    """Get all samples in the requested bin, all tooth classes.

    Filtering mode is chosen by which bin pair is set:
        - ``cd_min``/``cd_max`` → filter by CD value (raw, not ×10⁻³)
        - ``rot_min``/``rot_max`` → filter by geodesic rotation degrees
    Both pairs cannot be set simultaneously. Samples are sorted by the
    filter axis. Reads from the session eval store.
    """
    if (cd_min is not None or cd_max is not None) and (rot_min is not None or rot_max is not None):
        raise ValueError("specify either CD bounds or rotation bounds, not both")
    use_rot = rot_min is not None or rot_max is not None
    if use_rot and dataset == 'fdi16':
        print(f"  ERROR: rotation binning not supported for FDI16 "
              f"(no per-sample ground-truth rotation available); skip.")
        return []

    session_dir = find_session_for_model(method)
    if session_dir is None:
        return []
    split = 'fdi16' if dataset == 'fdi16' else 'val'
    cache = load_eval_pkl(session_dir, split)
    if not cache:
        return []
    cd_field = f'cd_{cd_type}'
    rot_errors = _load_rotation_errors(method, dataset)
    samples = []
    for sample_id, data in cache.items():
        cd_val = data.get(cd_field, data.get('cd'))
        rot_val = rot_errors.get(sample_id)
        if use_rot:
            if rot_val is None:
                continue
            lo = rot_min if rot_min is not None else 0.0
            hi = rot_max if rot_max is not None else 1e9
            if not (lo <= rot_val < hi):
                continue
        else:
            lo = cd_min if cd_min is not None else 0.0
            hi = cd_max if cd_max is not None else 1e9
            if cd_val is None or not (lo <= cd_val < hi):
                continue
        samples.append({
            'sample_id': sample_id,
            'cd_value': cd_val,
            'pair_class': data.get('pair_class', '?'),
            'rotation_deg': rot_val,
            **data,
        })
    samples.sort(key=lambda s: (s['rotation_deg'] if use_rot else s['cd_value']) or 0)
    return samples


def plot_grid(samples, method, dataset, cd_type, cd_min, cd_max, cols, output_path,
              pair_class=None, show_rotation=True, total_samples=None,
              rot_min=None, rot_max=None):
    """Render overlay grid of samples for a single tooth class."""
    n = len(samples)
    if total_samples is None:
        total_samples = n
    if n == 0:
        print(f"  No samples for {pair_class or 'all'}")
        return

    rows = math.ceil(n / cols)
    cell_w, cell_h = 1.6, 1.4
    title_h = 0.4
    fig_w = cell_w * cols
    fig_h = cell_h * rows + title_h
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200)

    # Load correct class template
    pc = pair_class or 'U6'
    template_verts, template_faces = load_template_mesh(pc)
    if template_verts is not None:
        template_limits = compute_template_limits(template_verts, margin=1.15)
    else:
        template_limits = None

    method_name = METHOD_NAMES.get(method, method)
    dataset_name = 'FDI16' if dataset == 'fdi16' else 'Training'
    top_frac = 1.0 - title_h / fig_h
    use_rot = rot_min is not None or rot_max is not None
    if use_rot:
        lo = rot_min if rot_min is not None else 0.0
        hi = rot_max if rot_max is not None else 180.0
        metric_str = f'Rotation error (\u00b0): {lo:.0f}\u2013{hi:.0f}'
    else:
        cd_min_s = f"{cd_min * 1000:.0f}"
        if cd_max >= 0.5:
            cd_range_str = f'>{cd_min_s}'
        else:
            cd_max_s = f"{cd_max * 1000:.0f}"
            cd_range_str = f'{cd_min_s}\u2013{cd_max_s}'
        metric_str = f'CD {cd_type.title()} (\u00d710\u207b\u00b3): {cd_range_str}'
    pct = n / total_samples * 100 if total_samples > 0 else 0
    fig.suptitle(
        f'Model: {method_name}  |  Dataset: {dataset_name}  |  '
        f'{metric_str}  |  {pct:.1f}% (n={n}/{total_samples})',
        fontsize=11, fontweight='bold', y=top_frac + title_h / fig_h * 0.5
    )

    for i, s in enumerate(samples):
        ax = fig.add_subplot(rows, cols, i + 1, projection='3d')

        T_full = s.get('T_full')
        R_aug = s.get('R_aug')
        source = 'fdi16' if dataset == 'fdi16' else 'training'
        aligned_verts, aligned_faces = load_aligned_mesh(
            s['sample_id'], T_full, R_aug, source=source
        )

        if template_verts is not None and template_faces is not None:
            render_mesh_3d(ax, template_verts, template_faces, TARGET_COLOR, alpha=0.12)
        if aligned_verts is not None and aligned_faces is not None:
            render_mesh_3d(ax, aligned_verts, aligned_faces, ALIGNED_COLOR, alpha=0.45)

        if template_limits:
            set_fixed_axis_limits(ax, template_limits)
        ax.view_init(elev=22, azim=-62)
        ax.set_axis_off()

        # Label inside cell
        cd_disp = s['cd_value'] * 1000
        rot_deg = s.get('rotation_deg')
        if show_rotation and rot_deg is not None:
            label = f"{s['sample_id']}  CD={cd_disp:.1f}  {rot_deg:.1f}\u00b0"
        else:
            label = f"{s['sample_id']}  CD={cd_disp:.1f}"
        ax.text2D(0.5, 0.97, label,
                  transform=ax.transAxes, fontsize=3.5, ha='center', va='top',
                  color='#555555')

    fig.subplots_adjust(left=0.01, right=0.99, top=top_frac, bottom=0.01, wspace=-0.1, hspace=-0.15)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=200, bbox_inches='tight')
    print(f"  Saved: {output_path} ({n} samples, {rows}x{cols})")
    plt.close(fig)


# ============================================================
# Correlation plot: CD vs geodesic rotation error
# ============================================================
# Colors matching fig_rotation_error.py METHOD_COLORS
CLASS_COLORS = {
    'U1': '#d62728', 'U2': '#ff7f0e', 'U3': '#2ca02c', 'U4': '#1f77b4',
    'U5': '#9467bd', 'U6': '#8c564b', 'U7': '#17becf',
}


AXIS_SPECS = {
    'cd_template': {'label': 'CD Template (\u00d710\u207b\u00b3)', 'lim': (-1, 60),
                    'ticks': None, 'getter': lambda s: (s.get('cd_template') or s.get('cd') or 0) * 1000},
    'cd_target':   {'label': 'CD Target (\u00d710\u207b\u00b3)',   'lim': (-1, 60),
                    'ticks': None, 'getter': lambda s: (s.get('cd_target') or 0) * 1000},
    'rotation_deg': {'label': 'Geodesic rotation (\u00b0)', 'lim': (-2, 182),
                     'ticks': [0, 30, 60, 90, 120, 150, 180],
                     'getter': lambda s: s.get('rotation_deg')},
    'mesh_area':   {'label': 'Mesh surface area (mm\u00b2)', 'lim': (0, 500),
                    'ticks': None, 'getter': lambda s: s.get('mesh_area')},
}


def plot_correlation(all_samples, method, dataset, output_path, x_axis='cd_template', y_axis='rotation_deg'):
    """Generic two-axis scatter, all classes + per-class subplots.

    x_axis / y_axis are keys into AXIS_SPECS. Samples with missing values
    on either axis are skipped silently.
    """
    if x_axis not in AXIS_SPECS:
        raise ValueError(f"unknown x_axis {x_axis!r}; choose from {sorted(AXIS_SPECS)}")
    if y_axis not in AXIS_SPECS:
        raise ValueError(f"unknown y_axis {y_axis!r}; choose from {sorted(AXIS_SPECS)}")
    x_spec = AXIS_SPECS[x_axis]
    y_spec = AXIS_SPECS[y_axis]
    x_get = x_spec['getter']
    y_get = y_spec['getter']

    # Filter to samples with both axis values
    samples = [s for s in all_samples if x_get(s) is not None and y_get(s) is not None]
    if not samples:
        print(f"  No samples with both {x_axis} and {y_axis}.")
        return

    from collections import defaultdict
    by_class = defaultdict(list)
    for s in samples:
        by_class[s['pair_class']].append(s)
    classes = sorted(by_class.keys())
    n_classes = len(classes)

    fig, axes = plt.subplots(1, n_classes + 1, figsize=(3.2 * (n_classes + 1), 3.0), dpi=200)
    if n_classes + 1 == 1:
        axes = [axes]

    method_name = 'All (excl. PointNetLK)' if method == 'all' else METHOD_NAMES.get(method, method)

    def setup_axis(ax, title):
        ax.set_xlabel(x_spec['label'], fontsize=8)
        if ax is axes[0]:
            ax.set_ylabel(y_spec['label'], fontsize=8)
        ax.set_title(title, fontsize=9, fontweight='bold')
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.2)
        ax.set_xlim(*x_spec['lim'])
        ax.set_ylim(*y_spec['lim'])
        if y_spec['ticks']:
            ax.set_yticks(y_spec['ticks'])
        if x_spec['ticks']:
            ax.set_xticks(x_spec['ticks'])

    # --- All classes combined (first panel) ---
    ax = axes[0]
    for pc in classes:
        pts = by_class[pc]
        xs = [x_get(s) for s in pts]
        ys = [y_get(s) for s in pts]
        ax.scatter(xs, ys, s=6, alpha=0.25, color=CLASS_COLORS.get(pc, '#888'),
                   label=pc, edgecolors='none')
    setup_axis(ax, f'{method_name} | {dataset} | All')
    ax.legend(fontsize=6, markerscale=2, loc='upper left', framealpha=0.7)

    # --- Per-class subplots ---
    for j, pc in enumerate(classes):
        ax = axes[j + 1]
        pts = by_class[pc]
        xs = np.array([x_get(s) for s in pts])
        ys = np.array([y_get(s) for s in pts])
        ax.scatter(xs, ys, s=8, alpha=0.3, color=CLASS_COLORS.get(pc, '#888'),
                   edgecolors='none')
        setup_axis(ax, f'{pc} (n={len(pts)})')
        if len(xs) > 2:
            r = np.corrcoef(xs, ys)[0, 1]
            ax.text(0.95, 0.95, f'r={r:.2f}', transform=ax.transAxes, fontsize=7,
                    ha='right', va='top', color='#333',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='#ccc'))

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=200, bbox_inches='tight')
    print(f"  Saved correlation: {output_path}")
    plt.close(fig)


def _attach_mesh_areas(samples, dataset):
    """Annotate each sample dict in-place with a ``mesh_area`` key (mm²).

    Memoized at module level so repeated calls within one script run
    walk the HDF5 only once per dataset.
    """
    cache_key = f'_mesh_area_cache_{dataset}'
    if cache_key not in _attach_mesh_areas.__dict__:
        from alignment.utils.data import compute_mesh_area_per_sample
        print(f"  Computing mesh areas for {dataset}…", flush=True)
        _attach_mesh_areas.__dict__[cache_key] = compute_mesh_area_per_sample(dataset=dataset)
    areas = _attach_mesh_areas.__dict__[cache_key]
    for s in samples:
        sid = s['sample_id']
        # Try direct match first; fall back to "{tooth_class}/{person_stem}" key
        area = areas.get(sid)
        if area is None:
            tc = s.get('tooth_class')
            ps = s.get('person_stem')
            if tc and ps:
                area = areas.get(f'{tc}/{ps}')
        s['mesh_area'] = area


# ============================================================
# Full inspection matrix — the canonical set of folders the
# manuscript review session uses. Drives `--regenerate-all`.
# ============================================================
INSPECTION_MATRIX = {
    'models': ['pointnet', 'pcaicp_pointnet_refine'],
    'datasets': ['training', 'fdi16'],
    'cd_bins': [
        (0.010, 0.020),    # rendered as cdtemplate_10_20
        (0.020, 0.500),    # rendered as cdtemplate_20_inf
    ],
    'rot_bins': [
        (20.0, 150.0),     # rendered as rot_20_150
        (150.0, 180.0),    # rendered as rot_150_180
    ],
    'correlations': [
        ('cd_template',  'rotation_deg'),
        ('rotation_deg', 'cd_template'),
        ('mesh_area',    'rotation_deg'),
    ],
}

# Default subsample for matrix mode so PointNet's 200+-sample bins do not
# produce 40-row grids. Individual cells can be re-run without the matrix
# flag for full-grid renders.
MATRIX_SUBSAMPLE = 24
MATRIX_SEED = 42
MATRIX_COLS = 6


def _run_inspection_cell(method, dataset, cd_min=None, cd_max=None,
                          rot_min=None, rot_max=None, subsample=MATRIX_SUBSAMPLE,
                          random_seed=MATRIX_SEED, cols=MATRIX_COLS,
                          show_rotation=True):
    """Render one inspection cell — equivalent to a single CLI invocation
    without --correlation. Used by both ``main()`` and ``regenerate_all()``.
    """
    use_rot = rot_min is not None or rot_max is not None
    all_samples = get_samples(method, dataset, 'template',
                              cd_min=cd_min, cd_max=cd_max,
                              rot_min=rot_min, rot_max=rot_max)
    if not all_samples:
        return 0

    if use_rot:
        bin_label = f"rot_{int(rot_min or 0)}_{int(rot_max) if rot_max is not None else 'inf'}"
    else:
        cd_min_s = f"{(cd_min or 0.0) * 1000:.0f}"
        cd_max_s = f"{cd_max * 1000:.0f}" if (cd_max is not None and cd_max < 0.5) else "inf"
        bin_label = f"cdtemplate_{cd_min_s}_{cd_max_s}"

    method_short = METHOD_NAMES.get(method, method).replace('-', '').lower()
    run_dir = OUTPUT_DIR / 'inspection' / dataset
    run_dir.mkdir(parents=True, exist_ok=True)

    from collections import defaultdict
    by_class = defaultdict(list)
    for s in all_samples:
        by_class[s['pair_class']].append(s)

    n_total = 0
    for pc in sorted(by_class.keys()):
        samples = by_class[pc]
        if subsample and len(samples) > subsample:
            rng = np.random.RandomState(random_seed)
            indices = rng.choice(len(samples), subsample, replace=False)
            samples = sorted([samples[i] for i in indices],
                             key=lambda s: (s['rotation_deg'] if use_rot else s['cd_value']) or 0)
        n_total += len(samples)
        output_path = run_dir / f"{method_short}_{bin_label}_{pc}.png"
        plot_grid(samples, method, dataset, 'template',
                  cd_min if cd_min is not None else 0.0,
                  cd_max if cd_max is not None else 0.5,
                  cols, output_path,
                  pair_class=pc, show_rotation=show_rotation,
                  rot_min=rot_min, rot_max=rot_max)
    return n_total


def _run_correlation_cell(method, dataset, corr_x, corr_y):
    """Render one correlation scatter — equivalent to a single CLI
    invocation with --correlation. Used by both ``main()`` and
    ``regenerate_all()``.
    """
    all_samples = get_samples(method, dataset, 'template', cd_min=0.0, cd_max=0.5)
    if not all_samples:
        return False
    if 'mesh_area' in (corr_x, corr_y):
        _attach_mesh_areas(all_samples, dataset)

    subdir_name = f"{corr_x}_x_{corr_y}"
    corr_dir = OUTPUT_DIR / 'inspection' / 'correlation' / subdir_name
    corr_dir.mkdir(parents=True, exist_ok=True)

    method_short = METHOD_NAMES.get(method, method).replace('-', '').lower()
    out = corr_dir / f"{method_short}.png"
    plot_correlation(all_samples, method, dataset, out, x_axis=corr_x, y_axis=corr_y)
    return True


def regenerate_all():
    """Run the full inspection matrix in one call.

    Walks INSPECTION_MATRIX over (models × datasets × CD bins) for the
    inspection grids, (models × training × rot bins) for the rotation
    grids (FDI16 has no per-sample rotation ground truth and is skipped),
    and (models × correlations) for the scatter plots. Defaults to a
    subsample of 24 per class so PointNet's larger bins do not produce
    40-row grids; individual cells can be re-run with full samples by
    invoking the script without --regenerate-all.

    Verbose summary at the end reports cell counts and any skipped
    combinations so the missing-folders mistake from earlier cannot
    repeat silently.
    """
    print("=" * 60)
    print("REGENERATE INSPECTION MATRIX")
    print("=" * 60)

    n_inspection = n_inspection_skipped = 0
    n_correlation = n_correlation_skipped = 0

    # CD-bin inspection grids: every model × dataset × CD bin
    print("\n[1/3] CD-bin inspection grids")
    for model in INSPECTION_MATRIX['models']:
        for dataset in INSPECTION_MATRIX['datasets']:
            for cd_min, cd_max in INSPECTION_MATRIX['cd_bins']:
                label = f"{model} | {dataset} | CD [{cd_min}, {cd_max})"
                print(f"  {label}", flush=True)
                count = _run_inspection_cell(model, dataset, cd_min=cd_min, cd_max=cd_max)
                if count:
                    n_inspection += 1
                else:
                    n_inspection_skipped += 1
                    print(f"    SKIP (no samples)")

    # Rotation-bin inspection grids: training only (FDI16 has no rotation GT)
    print("\n[2/3] Rotation-bin inspection grids (training only)")
    for model in INSPECTION_MATRIX['models']:
        for rot_min, rot_max in INSPECTION_MATRIX['rot_bins']:
            label = f"{model} | training | rot [{rot_min}, {rot_max})"
            print(f"  {label}", flush=True)
            count = _run_inspection_cell(model, 'training', rot_min=rot_min, rot_max=rot_max)
            if count:
                n_inspection += 1
            else:
                n_inspection_skipped += 1
                print(f"    SKIP (no samples)")
        # Document why FDI16 is skipped
        for rot_min, rot_max in INSPECTION_MATRIX['rot_bins']:
            print(f"  {model} | fdi16 | rot [{rot_min}, {rot_max}) → SKIP "
                  f"(FDI16 has no per-sample rotation ground truth)")
            n_inspection_skipped += 1

    # Correlation scatters: every model × correlation pair (training)
    print("\n[3/3] Correlation scatters (training)")
    for model in INSPECTION_MATRIX['models']:
        for corr_x, corr_y in INSPECTION_MATRIX['correlations']:
            label = f"{model} | training | {corr_x}_x_{corr_y}"
            print(f"  {label}", flush=True)
            ok = _run_correlation_cell(model, 'training', corr_x, corr_y)
            if ok:
                n_correlation += 1
            else:
                n_correlation_skipped += 1
                print(f"    SKIP (no samples)")

    print()
    print("=" * 60)
    print(f"  Inspection grids  : {n_inspection} rendered, {n_inspection_skipped} skipped")
    print(f"  Correlation plots : {n_correlation} rendered, {n_correlation_skipped} skipped")
    print(f"  Output            : {OUTPUT_DIR / 'inspection'}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='Inspect alignment samples')
    parser.add_argument('--method', default=None, help='Method key (e.g., pcaicp_pointnet_refine) or "all"')
    parser.add_argument('--regenerate-all', action='store_true',
                        help='Run the full inspection matrix in one call (overrides --method, --dataset, --bin flags)')
    parser.add_argument('--dataset', default='training', choices=['training', 'fdi16'])
    parser.add_argument('--cd-type', default='template', choices=['template', 'target'])
    parser.add_argument('--cd-min', type=float, default=None, help='Min CD (raw, not ×10⁻³)')
    parser.add_argument('--cd-max', type=float, default=None, help='Max CD (raw)')
    parser.add_argument('--rot-min', type=float, default=None, help='Min geodesic rotation (degrees)')
    parser.add_argument('--rot-max', type=float, default=None, help='Max geodesic rotation (degrees)')
    parser.add_argument('--subsample', type=int, default=None, help='Max samples to show')
    parser.add_argument('--random', type=int, default=None, help='Random seed for subsampling')
    parser.add_argument('--cols', type=int, default=8, help='Grid columns')
    parser.add_argument('--output', default=None, help='Output filename')
    parser.add_argument('--no-rotation', action='store_true', help='Hide rotation error in labels')
    parser.add_argument('--correlation', action='store_true', help='Plot two-axis correlation scatter')
    parser.add_argument('--corr-x', default='cd_template',
                        choices=list(AXIS_SPECS.keys()), help='Correlation X axis')
    parser.add_argument('--corr-y', default='rotation_deg',
                        choices=list(AXIS_SPECS.keys()), help='Correlation Y axis')
    args = parser.parse_args()

    if args.regenerate_all:
        regenerate_all()
        return

    if not args.method:
        parser.error("--method is required (or pass --regenerate-all)")

    show_rotation = not args.no_rotation

    if args.correlation:
        # Folder layout: inspection/correlation/{x_axis}_x_{y_axis}/
        subdir_name = f"{args.corr_x}_x_{args.corr_y}"
        corr_dir = OUTPUT_DIR / 'inspection' / 'correlation' / subdir_name
        corr_dir.mkdir(parents=True, exist_ok=True)

        if args.method == 'all':
            exclude = {'pointnetlk'}
            combined_methods = [m for m in METHOD_NAMES.keys() if m not in exclude]
            all_samples = []
            for m in combined_methods:
                samples = get_samples(m, args.dataset, args.cd_type, 0.0, 0.5)
                for s in samples:
                    s['_method'] = m
                all_samples.extend(samples)
            print(f"Correlation (all excl. PointNetLK): {len(all_samples)} samples")
            if 'mesh_area' in (args.corr_x, args.corr_y):
                _attach_mesh_areas(all_samples, args.dataset)
            out = corr_dir / "all_exclude_pointnetlk.png"
            plot_correlation(all_samples, 'all', args.dataset, out,
                             x_axis=args.corr_x, y_axis=args.corr_y)
        else:
            all_samples = get_samples(args.method, args.dataset, args.cd_type, 0.0, 0.5)
            print(f"Correlation: {len(all_samples)} total samples for {args.method} {args.dataset}")
            if 'mesh_area' in (args.corr_x, args.corr_y):
                _attach_mesh_areas(all_samples, args.dataset)
            method_short = METHOD_NAMES.get(args.method, args.method).replace('-', '').lower()
            out = corr_dir / f"{method_short}.png"
            plot_correlation(all_samples, args.method, args.dataset, out,
                             x_axis=args.corr_x, y_axis=args.corr_y)
        return

    # Bin selection: rotation if --rot-* set, else CD (default 0..0.5 if neither)
    use_rot = args.rot_min is not None or args.rot_max is not None
    if use_rot:
        all_samples = get_samples(args.method, args.dataset, args.cd_type,
                                  rot_min=args.rot_min, rot_max=args.rot_max)
        print(f"Found {len(all_samples)} total samples for {args.method} {args.dataset} "
              f"rotation [{args.rot_min}, {args.rot_max})")
        bin_label = f"rot_{int(args.rot_min or 0)}_{int(args.rot_max) if args.rot_max is not None else 'inf'}"
    else:
        cd_min = args.cd_min if args.cd_min is not None else 0.0
        cd_max = args.cd_max if args.cd_max is not None else 0.5
        all_samples = get_samples(args.method, args.dataset, args.cd_type,
                                  cd_min=cd_min, cd_max=cd_max)
        print(f"Found {len(all_samples)} total samples for {args.method} {args.dataset} "
              f"CD {args.cd_type} [{cd_min}, {cd_max})")
        cd_min_s = f"{cd_min * 1000:.0f}"
        cd_max_s = f"{cd_max * 1000:.0f}" if cd_max < 0.5 else "inf"
        bin_label = f"cd{args.cd_type}_{cd_min_s}_{cd_max_s}"

    from collections import defaultdict
    by_class = defaultdict(list)
    for s in all_samples:
        by_class[s['pair_class']].append(s)

    method_short = METHOD_NAMES.get(args.method, args.method).replace('-', '').lower()

    for pc in sorted(by_class.keys()):
        samples = by_class[pc]

        if args.subsample and len(samples) > args.subsample:
            rng = np.random.RandomState(args.random)
            indices = rng.choice(len(samples), args.subsample, replace=False)
            samples = sorted([samples[i] for i in indices],
                             key=lambda s: (s['rotation_deg'] if use_rot else s['cd_value']) or 0)
            print(f"  {pc}: {len(by_class[pc])} \u2192 subsampled to {len(samples)} (seed={args.random})")
        else:
            print(f"  {pc}: {len(samples)} samples")

        run_dir = OUTPUT_DIR / 'inspection' / args.dataset
        run_dir.mkdir(parents=True, exist_ok=True)
        output_path = run_dir / f"{method_short}_{bin_label}_{pc}.png"

        plot_grid(samples, args.method, args.dataset, args.cd_type,
                  args.cd_min if args.cd_min is not None else 0.0,
                  args.cd_max if args.cd_max is not None else 0.5,
                  args.cols, output_path,
                  pair_class=pc, show_rotation=show_rotation,
                  rot_min=args.rot_min, rot_max=args.rot_max)


if __name__ == '__main__':
    main()
