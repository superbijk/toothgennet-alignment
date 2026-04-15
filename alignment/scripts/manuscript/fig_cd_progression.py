#!/usr/bin/env python3
"""
Generate CD Progression Grid Figure.

Creates a grid showing alignment quality degradation across CD ranges:
- Column 1: Template only (blue)
- Remaining columns: Methods aligned (red) at different CD levels

Three figures with separated data sources:
- 1a: Training U6 only, CD to per-sample target
- 1b: Training U6 only, CD to canonical template
- 2:  FDI16 U6 only, CD to canonical template

Usage:
    # All 3 figures (default)
    python scripts/manuscript/fig_cd_progression.py

    # Specific figure
    python scripts/manuscript/fig_cd_progression.py --cd-type fdi16_template
"""

import sys
import argparse
import io
import hashlib
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import h5py
from PIL import Image

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / '.manuscript' / 'manuscript_tooth_canonicalization'))

from alignment.utils.eval_store import load_eval_pkl
from alignment.utils.data import find_session_for_model
from alignment.utils.preprocessing import subsample_points
from alignment.utils.figure_cache import FigureImageCache

# ============================================================
# PATHS
# ============================================================
OUTPUT_BASE = PROJECT_ROOT / "instance" / "analysis" / "model_alignment"
TEMPLATE_DATASET = PROJECT_ROOT / "instance" / "datasets" / "base" / "3dteethseg_aligned" / "default_dataset.hdf5"
FIGURE_CACHE_PATH = OUTPUT_BASE / "figures" / "cache" / "mesh_panels.pkl"
FIGURE_DEBUG_DIR  = OUTPUT_BASE / "figures" / "cache" / "debug"

# Base seed for per-cell sample selection.  Combined with method / row / col
# indices to derive a deterministic per-cell RNG seed so the same samples
# reappear on every rebuild.  Bump this value to get a fresh sample draw
# across all figures (e.g., when current draws contain ugly outliers).
FIGURE_SAMPLE_SEED = 20260415

# ============================================================
# METHOD CONFIG
# ============================================================
ALL_METHODS = ['icp', 'icppca', 'pointnet', 'pointnet_icppca', 'pcaicp_pointnet', 'pcaicp_pointnet_refine']
METHOD_NAMES = {
    'icp': 'ICP',
    'icppca': 'PCA',
    'pointnet': 'PointNet',
    'pointnet_icppca': 'rPointNet',
    'pcaicp_pointnet': 'gPCA',
    'pcaicp_pointnet_refine': 'gPCA-rPointNet',
}


def load_template(pair_class: str = 'U6', n_points: int = 2048) -> np.ndarray:
    """Load template points from default_dataset.hdf5."""
    with h5py.File(TEMPLATE_DATASET, 'r') as f:
        for idx in f['alignment_templates']['0'].keys():
            pc = f['alignment_templates']['0'][idx].attrs.get('pair_class', b'')
            if isinstance(pc, bytes):
                pc = pc.decode()
            if pc == pair_class:
                points = f['alignment_templates']['0'][idx]['sampled_points_15k'][:].astype(np.float32)
                return subsample_points(points, n_points, seed=42)
    return None


def load_template_mesh(pair_class: str = 'U6'):
    """Load template mesh (vertices + faces) from default_dataset.hdf5."""
    with h5py.File(TEMPLATE_DATASET, 'r') as f:
        for idx in f['alignment_templates']['0'].keys():
            pc = f['alignment_templates']['0'][idx].attrs.get('pair_class', b'')
            if isinstance(pc, bytes):
                pc = pc.decode()
            if pc == pair_class:
                verts = f['alignment_templates']['0'][idx]['vertices'][:].astype(np.float32)
                faces = f['alignment_templates']['0'][idx]['faces'][:].astype(np.int32)
                return verts, faces
    return None, None


def build_sample_index():
    """Build index: sample_id -> (person_idx, tooth_idx) for the aligned dataset."""
    index = {}
    with h5py.File(TEMPLATE_DATASET, 'r') as f:
        idx = 0
        for pi in sorted(f['data'].keys(), key=int):
            for ti in sorted(f['data'][pi].keys(), key=lambda x: int(x) if x.isdigit() else 999):
                if not ti.isdigit():
                    continue
                g = f['data'][pi][ti]
                ps = g.attrs.get('person_stem', '')
                tc = g.attrs.get('tooth_class', '')
                index[f'{idx:06d}'] = {'pi': pi, 'ti': ti, 'person_stem': ps, 'tooth_class': tc}
                idx += 1
    return index


UNPROCESSED_HDF5 = PROJECT_ROOT / "instance" / "datasets" / "base" / "3dteethseg_unprocessed" / "tooth_instances_sampled_15k_points.hdf5"
from alignment.utils.data import get_training_dataset_path
TRAINING_HDF5 = get_training_dataset_path()
FDI16_HDF5 = PROJECT_ROOT / "instance" / "datasets" / "processed" / "fdi16_dataset.hdf5"


def load_aligned_mesh(sample_id: str, T_full, R_aug=None, source='training'):
    """Load original mesh, preprocess, apply augmentation + method's transform.

    Pipeline:
      Classical (no R_aug): unprocessed → preprocess → T_full → aligned
      Neural (with R_aug):  unprocessed → preprocess → R_aug → T_full → aligned

    Returns (verts, faces) in the method's predicted canonical coordinates.
    """
    from alignment.models.training.dataset import DEFAULT_GLOBAL_SCALE

    if source == 'fdi16':
        return _load_aligned_mesh_fdi16(sample_id, T_full, R_aug)

    # Training path: get person_stem + tooth_class from processed dataset
    try:
        with h5py.File(str(TRAINING_HDF5), 'r') as f:
            if sample_id not in f:
                return None, None
            person_stem = f[sample_id].attrs['person_stem']
            tooth_class = f[sample_id].attrs['tooth_class']
    except Exception:
        return None, None

    # Load original mesh from unprocessed dataset
    try:
        with h5py.File(str(UNPROCESSED_HDF5), 'r') as f:
            if tooth_class not in f or person_stem not in f[tooth_class]:
                return None, None
            verts = f[tooth_class][person_stem]['vertices'][:].astype(np.float64)
            faces = f[tooth_class][person_stem]['faces'][:].astype(np.int32)
    except Exception:
        return None, None

    # Preprocess: center + scale + sagittal flip
    centroid = verts.mean(axis=0)
    verts = verts - centroid
    verts = verts * DEFAULT_GLOBAL_SCALE
    fdi = int(tooth_class)
    if 21 <= fdi <= 27:
        verts[:, 0] = -verts[:, 0]
        faces = faces[:, ::-1]

    # Apply random augmentation rotation (neural methods only)
    if R_aug is not None:
        R_a = np.array(R_aug, dtype=np.float64)
        verts = verts @ R_a.T

    # Apply method's predicted transform
    R = T_full[:3, :3].astype(np.float64)
    t = T_full[:3, 3].astype(np.float64)
    verts = (R @ verts.T).T + t

    return verts.astype(np.float32), faces


def _load_aligned_mesh_fdi16(sample_id: str, T_full, R_aug=None):
    """Load FDI16 mesh from fdi16_dataset.hdf5 (has vertices+faces)."""
    from alignment.models.training.dataset import DEFAULT_GLOBAL_SCALE

    try:
        with h5py.File(str(FDI16_HDF5), 'r') as f:
            if sample_id not in f:
                return None, None
            grp = f[sample_id]
            if 'vertices' not in grp or 'faces' not in grp:
                return None, None
            verts = grp['vertices'][:].astype(np.float64)
            faces = grp['faces'][:].astype(np.int32)
    except Exception:
        return None, None

    # Preprocess: center + scale (FDI16 is all tooth_class 16, no sagittal flip needed)
    centroid = verts.mean(axis=0)
    verts = verts - centroid
    verts = verts * DEFAULT_GLOBAL_SCALE

    if R_aug is not None:
        R_a = np.array(R_aug, dtype=np.float64)
        verts = verts @ R_a.T

    R = T_full[:3, :3].astype(np.float64)
    t = T_full[:3, 3].astype(np.float64)
    verts = (R @ verts.T).T + t

    return verts.astype(np.float32), faces


def render_mesh_3d(ax, verts, faces, color, alpha=0.4):
    """Render mesh with simple diffuse shading."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    tris = verts[faces]
    rgba = list(plt.matplotlib.colors.to_rgba(color, alpha))
    fc = np.tile(rgba, (len(faces), 1))
    # Diffuse shading
    light = np.array([0.3, -0.5, 0.8])
    light = light / np.linalg.norm(light)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    normals = np.cross(e1, e2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms[norms < 1e-10] = 1
    normals = normals / norms
    diffuse = np.abs(normals @ light)
    brightness = 0.4 + 0.6 * diffuse
    fc[:, :3] *= brightness[:, None]
    ec = fc.copy()
    ec[:, :3] *= 0.8
    ec[:, 3] = 0.02
    poly = Poly3DCollection(tris, facecolor=fc, edgecolor=ec, linewidth=0.01)
    ax.add_collection3d(poly)


def _hash_array(arr) -> str:
    """Stable short hash for numpy-like arrays."""
    if arr is None:
        return "none"
    data = np.asarray(arr)
    return hashlib.sha1(data.tobytes()).hexdigest()


def _crop_panel_margins(img: Image.Image, layout: dict) -> Image.Image:
    """Adjust panel margins per side.

    Each side's ``panel_crop_<side>_frac`` parameter works as follows:
      * POSITIVE fraction → crop that fraction of whitespace from that side.
      * NEGATIVE fraction → pad that fraction of white pixels on that side.
      * Zero                → no change.

    Fractions are expressed relative to the original panel dimension so the
    resulting geometry is predictable regardless of processing order.
    """
    left_f   = layout.get('panel_crop_left_frac',   0.0)
    right_f  = layout.get('panel_crop_right_frac',  0.0)
    top_f    = layout.get('panel_crop_top_frac',    0.0)
    bottom_f = layout.get('panel_crop_bottom_frac', 0.0)
    if left_f == 0 and right_f == 0 and top_f == 0 and bottom_f == 0:
        return img

    w, h = img.size

    # Phase 1: crop (use only the positive parts of each fraction).
    crop_l = int(round(w * max(left_f,   0.0)))
    crop_r = int(round(w * max(right_f,  0.0)))
    crop_t = int(round(h * max(top_f,    0.0)))
    crop_b = int(round(h * max(bottom_f, 0.0)))
    right_bound  = w - crop_r
    bottom_bound = h - crop_b
    if right_bound > crop_l and bottom_bound > crop_t:
        img = img.crop((crop_l, crop_t, right_bound, bottom_bound))

    # Phase 2: pad (use only the negative parts of each fraction, expressed positive).
    pad_l = int(round(w * max(-left_f,   0.0)))
    pad_r = int(round(w * max(-right_f,  0.0)))
    pad_t = int(round(h * max(-top_f,    0.0)))
    pad_b = int(round(h * max(-bottom_f, 0.0)))
    if pad_l or pad_r or pad_t or pad_b:
        cw, ch = img.size
        new_w = cw + pad_l + pad_r
        new_h = ch + pad_t + pad_b
        fill = (255, 255, 255, 255) if img.mode == 'RGBA' else 'white'
        padded = Image.new(img.mode, (new_w, new_h), fill)
        padded.paste(img, (pad_l, pad_t))
        img = padded

    return img


def _render_sample_panel_image(verts, faces, points, template_verts, template_faces, layout,
                                 *, overlay=False, template_limits=None):
    """Render one sample panel to a RAW RGBA image.

    Does NOT apply margin cropping — that's done post-cache via ``_crop_panel_margins``
    so the cached render can be reused when only crop parameters change.
    """
    panel_w = layout.get('panel_width_in', layout['cell_size'])
    panel_h = layout.get('panel_height_in', layout['cell_size'])
    panel_dpi = layout['panel_dpi']
    fig = plt.figure(figsize=(panel_w, panel_h), dpi=panel_dpi, facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], projection='3d')
    ax.set_axis_off()

    if overlay and template_verts is not None and template_faces is not None:
        render_mesh_3d(ax, template_verts, template_faces, TARGET_COLOR, alpha=0.15)

    if verts is not None and faces is not None:
        render_mesh_3d(ax, verts, faces, ALIGNED_COLOR, alpha=0.45)
    elif points is not None:
        ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                   c=ALIGNED_COLOR, s=POINT_SIZE * 2, alpha=0.55,
                   rasterized=True, depthshade=True)

    if template_limits is not None:
        center, max_range = template_limits
        ax.set_xlim3d(center[0] - max_range, center[0] + max_range)
        ax.set_ylim3d(center[1] - max_range, center[1] + max_range)
        ax.set_zlim3d(center[2] - max_range, center[2] + max_range)

    ax.view_init(elev=layout['view_elev'], azim=layout['view_azim'])
    ax.set_box_aspect(layout['mesh_box_aspect'], zoom=layout['mesh_zoom'])
    ax.margins(0)

    buf = io.BytesIO()
    fig.savefig(buf, dpi=panel_dpi, facecolor='white', format='png')
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert('RGBA')


def _compose_cell_image(sample_images, layout, *, empty=False):
    """Compose a 2x2 cell image from cached sample panels."""
    cc = int(layout.get('cell_grid_cols', 2))
    cr = int(layout.get('cell_grid_rows', 2))
    if not sample_images:
        # White cell background; percent text is drawn separately in the figure.
        base = Image.new('RGBA', (cc * 64, cr * 64), 'white')
        return base

    first = sample_images[0]
    panel_w, panel_h = first.size
    canvas = Image.new('RGBA', (panel_w * cc, panel_h * cr), 'white')
    for idx, img in enumerate(sample_images):
        r = idx // cc
        c = idx % cc
        if r >= cr:
            break
        if img.size != (panel_w, panel_h):
            img = img.resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        canvas.paste(img, (c * panel_w, r * panel_h))
    return canvas


def _sample_panel_spec(method, sample, cd_type, overlay, layout, panel_px):
    """Build a stable cache spec for one sample panel.

    Crop parameters are deliberately NOT part of the spec — the crop is applied
    AFTER cache lookup, so cached renders stay valid across crop adjustments.
    Only render-affecting parameters (geometry, 3D view, zoom, dpi) invalidate.
    """
    return {
        'version': 4,  # bumped: crop params moved out of cache (post-cache transform)
        'kind': 'sample_panel',
        'method': method,
        'sample_id': sample.get('sample_id'),
        'source': sample.get('source'),
        'cd_type': cd_type,
        'overlay': bool(overlay),
        'panel_px': int(panel_px),
        'panel_dpi': layout['panel_dpi'],
        'panel_width_in': layout.get('panel_width_in', layout['cell_size']),
        'panel_height_in': layout.get('panel_height_in', layout['cell_size']),
        'view_elev': layout['view_elev'],
        'view_azim': layout['view_azim'],
        'mesh_zoom': layout['mesh_zoom'],
        'mesh_box_aspect': tuple(layout['mesh_box_aspect']),
        'template_margin': layout['template_margin'],
        'geom_hash': sample.get('geom_hash'),
        'T_full_hash': _hash_array(sample.get('T_full')),
        'R_aug_hash': _hash_array(sample.get('R_aug')),
    }


# ============================================================
# VISUALIZATION CONFIG
# ============================================================
TARGET_COLOR = '#2196F3'  # Blue
ALIGNED_COLOR = '#F44336'  # Red
POINT_SIZE = 0.3
POINT_ALPHA = 0.35
OVERLAY_TEMPLATE_ALPHA = 0.15
VIEW_ELEV = 30
VIEW_AZIM = 225

CD_TRANSPOSED_LAYOUT = {
    'cell_size': 1.4,                # square panel side length (inches)
    'panel_width_in': 1.4,           # == cell_size by default (square panel)
    'panel_height_in': 1.4,
    # Per-side adjustment applied AFTER the cached 3D render (not part of cache key).
    # POSITIVE fraction = crop inward (remove that fraction of whitespace from that side).
    # NEGATIVE fraction = pad outward (add that fraction of white pixels on that side).
    # Since the crop is a post-cache transform, changing these values is instant —
    # no 3D re-render required.  The gridspec mesh cell aspect is recomputed to match
    # the resulting image aspect so imshow fills the allocation exactly.
    'panel_crop_top_frac':    0.20,
    'panel_crop_bottom_frac': 0.05,
    'panel_crop_left_frac':   0.10,
    'panel_crop_right_frac':  0.10,
    'row_edge_crop_frac': 0.0,       # disabled: breaks square mesh cells → aspect mismatch
    'figure_width_extra': 0.3,
    'figure_height_extra': 0.25,
    'template_margin': 1.15,         # 15% buffer around template bbox — zoom out a bit
    'row_label_band_in': 1.55,
    'header_band_in': 0.45,
    'pct_band_in': 0.28,             # height of the percentage text band above each mesh cell
    'mesh_band_extra_in': 0.0,       # 0 → mesh_h == cell_w → square mesh allocation
    'pct_text_offset_fig': 0.004,    # figure-fraction offset above the mesh top border
    'outer_left': 0.02,
    'outer_right': 0.995,
    'outer_top': 0.975,
    'outer_bottom': 0.012,
    'outer_hspace': 0.02,
    'outer_wspace': 0.02,
    'header_fontsize': 11,
    'header_text_y': 0.66,
    'row_label_fontsize': 11,
    'row_label_x_divisor': 2.0,
    'inner_mesh_hspace': 0.003,
    'inner_mesh_wspace': 0.003,
    'text_fontsize': 11,
    'pct_text_fontsize': 11,         # same size as column header / row label; not bold
    'pct_text_top_ratio': 0.82,      # ratio from top of pct band (1.0 = bottom of band, near mesh)
    'pct_text_y': 0.90,              # legacy, unused after text band move
    'panel_dpi': 320,                # bump for higher-quality cached renders
    'mesh_zoom': 1.00,               # no extra zoom; template_limits defines the box
    'mesh_box_aspect': (1, 1, 1),
    'view_elev': 22,
    'view_azim': -62,
    'vertical_divider_lw': 0.8,
    'vertical_divider_color': '#CCCCCC',
    'show_row_divider': True,
    'row_divider_xpad': 0.01,
    'row_divider_lw': 0.8,
    'row_divider_color': '#CCCCCC',
}

# Shared label/range definitions — only CD Template bins are used by the four
# manuscript figures (the legacy CD Target bins were removed with their configs).
_TEMPLATE_LABELS = ['CD <5\u00d710\u207b\u00b3', 'CD 5\u201310\u00d710\u207b\u00b3', 'CD 10\u201320\u00d710\u207b\u00b3', 'CD >20\u00d710\u207b\u00b3']
_TEMPLATE_RANGES = [(0.00, 0.005), (0.005, 0.010), (0.010, 0.020), (0.020, 0.50)]

# CD configs for each figure variant.  Only transposed layouts are used by the
# manuscript build; the legacy non-transposed variants were removed.
CD_CONFIGS = {
    'template_overlay': {  # Supplementary Figure 3 — all 6 methods, training
        'labels': _TEMPLATE_LABELS,
        'ranges': _TEMPLATE_RANGES,
        'title': 'Training Alignment Examples by CD Template Range',
        'cd_field': 'cd_template',
        'datasets': ['training'],
        'overlay': True,
        'output_name': 'training_cd_template_progression_overlay.png',
        'layout': 'transposed',
    },
    'template_overlay_main': {  # Figure 4 — PointNet vs gPCA-rPointNet, training
        'labels': _TEMPLATE_LABELS,
        'ranges': _TEMPLATE_RANGES,
        'title': 'Training Alignment: PointNet vs gPCA-rPointNet',
        'cd_field': 'cd_template',
        'datasets': ['training'],
        'overlay': True,
        'output_name': 'training_cd_template_progression_overlay_main.png',
        'methods_override': ['pointnet', 'pcaicp_pointnet_refine'],
        'layout': 'transposed',
    },
    'fdi16_overlay_all': {  # Supplementary Figure 4 — all 6 methods, FDI16
        'labels': _TEMPLATE_LABELS,
        'ranges': _TEMPLATE_RANGES,
        'title': 'FDI16 Alignment Examples by CD Template Range (All Methods)',
        'cd_field': 'cd_template',
        'datasets': ['fdi16'],
        'overlay': True,
        'output_name': 'fdi16_cd_template_progression_overlay_all.png',
        'layout': 'transposed',
    },
    'fdi16_overlay_single': {  # Figure 5 — PointNet vs gPCA-rPointNet, FDI16
        'labels': _TEMPLATE_LABELS,
        'ranges': _TEMPLATE_RANGES,
        'title': 'FDI16 Alignment: PointNet vs gPCA-rPointNet',
        'cd_field': 'cd_template',
        'datasets': ['fdi16'],
        'overlay': True,
        'output_name': 'fdi16_cd_template_progression_overlay_single.png',
        'methods_override': ['pointnet', 'pcaicp_pointnet_refine'],
        'layout': 'transposed',
    },
}

ALL_CD_TYPES = [
    'template_overlay',        # suppl_figure_3 (all methods, training)
    'template_overlay_main',   # figure_4 (ICP vs gPCA-rPointNet, training)
    'fdi16_overlay_all',       # suppl_figure_4 (all methods, FDI16)
    'fdi16_overlay_single',    # figure_5 (gPCA-rPointNet, FDI16)
]

N_SAMPLES = 3
DPI = 300


def compute_template_limits(template: np.ndarray, margin: float = 1.15):
    """Compute fixed axis limits from template point cloud.

    Returns (center, max_range) tuple for consistent axis limits across all subplots.
    """
    center = template.mean(axis=0)
    max_range = (template.max(axis=0) - template.min(axis=0)).max() / 2 * margin
    return center, max_range


def set_fixed_axis_limits(ax, template_limits):
    """Apply precomputed fixed axis limits to a 3D axis."""
    center, max_range = template_limits
    ax.set_xlim(center[0] - max_range, center[0] + max_range)
    ax.set_ylim(center[1] - max_range, center[1] + max_range)
    ax.set_zlim(center[2] - max_range, center[2] + max_range)


def get_samples_for_method(method: str, cd_field: str = 'cd',
                           datasets: list = None) -> list:
    """Get U6 samples for a method, attaching the requested CD field.

    Args:
        cd_field: Which CD metric to use ('cd_target' or 'cd_template').
        datasets: Which datasets to draw from (['training'], ['fdi16'], or both).
    """
    if datasets is None:
        datasets = ['training', 'fdi16']

    samples = []
    session_dir = find_session_for_model(method)
    if session_dir is None:
        return samples

    if 'training' in datasets:
        cache = load_eval_pkl(session_dir, 'val')
        if cache:
            for sample_id, data in cache.items():
                if data.get('pair_class') == 'U6':
                    cd_val = data.get(cd_field, data.get('cd'))
                    if cd_val is not None:
                        samples.append({'sample_id': f'train_{sample_id}', 'source': 'training',
                                        'cd_value': cd_val, **data})

    if 'fdi16' in datasets:
        cache = load_eval_pkl(session_dir, 'fdi16')
        if cache:
            for sample_id, data in cache.items():
                cd_val = data.get(cd_field, data.get('cd'))
                if cd_val is not None:
                    samples.append({'sample_id': f'fdi16_{sample_id}', 'source': 'fdi16',
                                    'cd_value': cd_val, **data})

    return samples


def create_cd_progression_figure(methods: list, output_suffix: str = '', cd_type: str = 'target',
                                  show_subplot_values: bool = False, verbose: bool = False,
                                  cache_path=FIGURE_CACHE_PATH, force_cache=False,
                                  layout_overrides=None):
    """Create the CD progression grid figure using cached data.

    Args:
        cd_type: 'target' or 'template' — selects thresholds, CD field, and output name.
        show_subplot_values: If True, show per-subplot CD values as titles.
    """
    config = CD_CONFIGS[cd_type]

    # Dispatch to transposed layout if configured
    if config.get('layout') == 'transposed':
        cell_grid = config.get('cell_grid', (2, 2))
        create_transposed_figure(methods, output_suffix, cd_type=cd_type,
                                  cell_grid=cell_grid, verbose=verbose,
                                  cache_path=cache_path, force_cache=force_cache,
                                  layout_overrides=layout_overrides)
        return

    # If method_grid is set, delegate to grid renderer (concat approach)
    if config.get('method_grid'):
        _create_grid_figure(methods, output_suffix, cd_type, show_subplot_values)
        return

    cd_labels = config['labels']
    cd_ranges = config['ranges']
    cd_field = config['cd_field']
    datasets = config['datasets']
    overlay = config.get('overlay', False)
    fig_title = config['title']
    output_name = config['output_name']

    # Override methods and n_samples if config specifies
    if 'methods_override' in config:
        methods = config['methods_override']
    n_samples = config.get('n_samples_override', N_SAMPLES)

    print(f"Creating CD progression figure ({cd_type})...")
    print(f"  Methods: {', '.join(METHOD_NAMES[m] for m in methods)}")
    print(f"  Datasets: {datasets}")

    # Get samples from session eval pkls (U6 only)
    method_samples = {}
    for method in methods:
        samples = get_samples_for_method(method, cd_field=cd_field, datasets=datasets)
        method_samples[method] = samples
        train_count = sum(1 for s in samples if s['source'] == 'training')
        fdi16_count = sum(1 for s in samples if s['source'] == 'fdi16')
        print(f"  {METHOD_NAMES[method]}: {len(samples)} total (training={train_count}, fdi16={fdi16_count})")

    if not all(method_samples.values()):
        print("  ERROR: No cached samples found for some methods. Run analyze.py first.")
        return

    # Load template points + mesh + sample index for mesh loading
    template = load_template('U6', n_points=2048)
    template_verts, template_faces = load_template_mesh('U6')
    sample_index = build_sample_index()
    if template is None:
        print("  ERROR: Could not load U6 template")
        return
    print(f"  Template loaded: points={template.shape}, mesh={'yes' if template_verts is not None else 'no'}")
    print(f"  Sample index: {len(sample_index)} entries")

    # Precompute fixed axis limits from template
    template_limits = compute_template_limits(template)

    # Track per-method per-row counts for annotations
    method_row_counts = {}  # (method_idx, row_idx) -> (n_in_range, n_total)

    # Create figure layout
    n_rows = len(cd_ranges)
    n_methods = len(methods)
    n_cols = n_samples * n_methods

    fig_width = 1.5 * n_cols
    fig_height = 1.6 * n_rows
    fig = plt.figure(figsize=(fig_width, fig_height), dpi=DPI)

    # Load template mesh for overlay rendering
    template_mesh_verts = None
    template_mesh_faces = None
    try:
        with h5py.File(str(TEMPLATE_DATASET), 'r') as f:
            at0 = f['alignment_templates']['0']
            for idx in at0.keys():
                if at0[idx].attrs.get('pair_class') == 'U6':
                    template_mesh_verts = at0[idx]['vertices'][:].astype(np.float32)
                    template_mesh_faces = at0[idx]['faces'][:].astype(np.int32)
                    break
    except Exception:
        pass

    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    def render_mesh(ax, verts, faces, color, alpha=0.4):
        """Render mesh with simple shading."""
        tris = verts[faces]
        fc = np.full((len(faces), 4), list(plt.matplotlib.colors.to_rgba(color, alpha)))
        # Simple diffuse shading
        light = np.array([0.3, -0.5, 0.8])
        light = light / np.linalg.norm(light)
        e1 = tris[:, 1] - tris[:, 0]; e2 = tris[:, 2] - tris[:, 0]
        normals = np.cross(e1, e2)
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        norms[norms < 1e-10] = 1
        normals = normals / norms
        diffuse = np.abs(normals @ light)
        brightness = 0.4 + 0.6 * diffuse
        fc[:, :3] *= brightness[:, None]
        ec = fc.copy(); ec[:, :3] *= 0.8; ec[:, 3] = 0.08
        poly = Poly3DCollection(tris, facecolor=fc, edgecolor=ec, linewidth=0.03)
        ax.add_collection3d(poly)

    for row_idx, (cd_min, cd_max) in enumerate(cd_ranges):
        print(f"  Row {row_idx + 1}: CD [{cd_min:.3f}, {cd_max:.3f})")

        for method_idx, method in enumerate(methods):
            samples = method_samples[method]
            in_range = [s for s in samples if cd_min <= s['cd_value'] < cd_max]
            method_row_counts[(method_idx, row_idx)] = (len(in_range), len(samples))

            method_stable_idx = ALL_METHODS.index(method)
            rng = np.random.RandomState(FIGURE_SAMPLE_SEED + method_stable_idx * 100 + row_idx)
            if len(in_range) > n_samples:
                indices = rng.choice(len(in_range), n_samples, replace=False)
                selected = [in_range[i] for i in indices]
            else:
                selected = in_range

            print(f"    {METHOD_NAMES[method]}: {len(selected)} samples (from {len(in_range)} in range)")

            for col_idx in range(n_samples):
                col_num = method_idx * n_samples + col_idx
                ax = fig.add_subplot(n_rows, n_cols, row_idx * n_cols + col_num + 1, projection='3d')

                if col_idx < len(selected):
                    sample = selected[col_idx]
                    aligned = sample['aligned_points']
                    cd_val = sample['cd_value'] * 1000  # x10^-3
                    sid = sample.get('sample_id', '').replace('fdi16_', '').replace('train_', '')

                    if overlay and template_verts is not None:
                        # Template mesh (blue, very transparent)
                        render_mesh_3d(ax, template_verts, template_faces, TARGET_COLOR, alpha=0.12)

                    # Load original mesh, preprocess, apply R_aug + T_full
                    T_full = sample.get('T_full')
                    R_aug = sample.get('R_aug')
                    aligned_verts, aligned_faces = None, None
                    if T_full is not None:
                        aligned_verts, aligned_faces = load_aligned_mesh(
                            sid, np.array(T_full),
                            R_aug=np.array(R_aug) if R_aug is not None else None,
                            source=sample.get('source', 'training')
                        )

                    if aligned_verts is not None:
                        render_mesh_3d(ax, aligned_verts, aligned_faces, ALIGNED_COLOR, alpha=0.45)
                    else:
                        ax.scatter(aligned[:, 0], aligned[:, 1], aligned[:, 2],
                                   c=ALIGNED_COLOR, s=POINT_SIZE * 2, alpha=0.55,
                                   rasterized=True, depthshade=True)

                    ax.view_init(elev=22, azim=-62)
                    set_fixed_axis_limits(ax, template_limits)

                    # (no CD value label per cell)
                else:
                    # Empty cell — leave blank (count shown in floating annotation)
                    pass
                ax.set_axis_off()

    from matplotlib.lines import Line2D
    fig.subplots_adjust(left=0.18, right=1.0, top=0.88, bottom=0.02, wspace=-0.15, hspace=-0.25)

    # Place group headers AFTER tight_layout
    axes = fig.get_axes()

    header_y = 0.92
    for method_idx, method in enumerate(methods):
        first_col = method_idx * n_samples
        last_col = first_col + n_samples - 1
        if last_col >= len(axes):
            continue
        first_bbox = axes[first_col].get_position()
        last_bbox = axes[last_col].get_position()
        method_x = (first_bbox.x0 + last_bbox.x1) / 2
        fig.text(method_x, header_y, METHOD_NAMES[method], fontsize=14, fontweight='bold', ha='center')

    # Gray vertical dividers between method groups
    top_y = axes[0].get_position().y1
    bottom_y = axes[min((n_rows - 1) * n_cols, len(axes) - 1)].get_position().y0

    for method_idx in range(n_methods - 1):
        last_col = method_idx * n_samples + n_samples - 1
        next_col = last_col + 1
        if next_col >= len(axes):
            continue
        left_bbox = axes[last_col].get_position()
        right_bbox = axes[next_col].get_position()
        x = (left_bbox.x1 + right_bbox.x0) / 2
        fig.add_artist(Line2D([x, x], [bottom_y, top_y],
                              transform=fig.transFigure, color='#CCCCCC', lw=1, clip_on=False))

    # --- CD labels + count/percentage annotations per row ---
    for row_idx in range(n_rows):
        row_offset = row_idx * n_cols
        first_bbox = axes[row_offset].get_position()
        label_y = first_bbox.y0 + (first_bbox.y1 - first_bbox.y0) * 0.45
        label_x = first_bbox.x0 - 0.01
        fig.text(label_x, label_y, cd_labels[row_idx], fontsize=10, fontweight='bold',
                 ha='right', va='center', color='#333333')

        # Count annotations centered in each method's row area
        for method_idx in range(n_methods):
            n_in_range, n_total = method_row_counts[(method_idx, row_idx)]
            if n_in_range == 0:
                continue
            pct = n_in_range / n_total * 100 if n_total > 0 else 0
            text = f"{pct:.1f}% ({n_in_range:,}/{n_total:,})"
            row_offset = row_idx * n_cols
            first_ax = row_offset + method_idx * n_samples
            last_ax = first_ax + n_samples - 1
            if last_ax >= len(axes):
                continue
            first_bbox = axes[first_ax].get_position()
            last_bbox = axes[last_ax].get_position()
            cx = (first_bbox.x0 + last_bbox.x1) / 2
            cy = first_bbox.y0 + (first_bbox.y1 - first_bbox.y0) * 0.80
            fig.text(cx, cy, text, fontsize=10, ha='center', va='center', color='#222222')

    # No suptitle for manuscript figures

    output_path = OUTPUT_BASE / f'figures{output_suffix}' / output_name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {output_path}")
    try:
        from build import auto_copy_figure
        auto_copy_figure(output_path)
    except ImportError:
        pass


def _create_grid_figure(methods, output_suffix, cd_type, show_subplot_values=False):
    """Render method_grid figures by splitting methods into rows, rendering each, and concatenating."""
    from PIL import Image
    import io

    config = CD_CONFIGS[cd_type]
    method_grid = config.get('method_grid')
    if not method_grid:
        return

    grid_rows, grid_cols = method_grid
    output_name = config['output_name']
    output_path = OUTPUT_BASE / f'figures{output_suffix}' / output_name
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Temporarily remove method_grid to use standard rendering
    orig_grid = config.pop('method_grid')
    orig_methods = config.get('methods_override')

    images = []
    for gr in range(grid_rows):
        start = gr * grid_cols
        all_m = orig_methods or methods or ALL_METHODS
        end = min(start + grid_cols, len(all_m))
        row_methods = all_m[start:end]
        if not row_methods:
            break

        config['methods_override'] = row_methods
        config['output_name'] = f'_tmp_grid_row_{gr}.png'

        create_cd_progression_figure(row_methods, output_suffix, cd_type=cd_type,
                                      show_subplot_values=show_subplot_values)

        tmp_path = OUTPUT_BASE / f'figures{output_suffix}' / f'_tmp_grid_row_{gr}.png'
        if tmp_path.exists():
            images.append(Image.open(tmp_path))
            tmp_path.unlink()

    # Restore config
    config['method_grid'] = orig_grid
    config['output_name'] = output_name
    if orig_methods:
        config['methods_override'] = orig_methods
    elif 'methods_override' in config:
        del config['methods_override']

    if images:
        # Concat vertically — resize to same width
        max_w = max(img.width for img in images)
        resized = []
        for img in images:
            if img.width != max_w:
                ratio = max_w / img.width
                img = img.resize((max_w, int(img.height * ratio)), Image.LANCZOS)
            resized.append(img)
        total_h = sum(img.height for img in resized)
        combined = Image.new('RGB', (max_w, total_h), 'white')
        y = 0
        for img in resized:
            combined.paste(img, (0, y))
            y += img.height
        combined.save(str(output_path), dpi=(DPI, DPI))
        print(f"  Saved (2×3 grid): {output_path}")


def create_transposed_figure(methods, output_suffix, cd_type='template_overlay',
                              cell_grid=(2, 2), cell_size=1.4, verbose=False,
                              cache_path=FIGURE_CACHE_PATH, force_cache=False,
                              layout_overrides=None):
    """Create CD progression with a fixed banded layout.

    The figure is built as:
      - one header band for CD labels
      - one two-row band per method
      - within each method band:
          - a label column spanning both rows
          - a percentage row
          - a mesh row rendered as a 2D sub-grid

    Args:
        cell_grid: (rows, cols) of mesh renders per cell, e.g. (2,2) = 4 samples
        cell_size: size in inches per mesh render
        verbose: print component positions for verification
    """
    import matplotlib.gridspec as gridspec

    config = CD_CONFIGS[cd_type]
    cd_labels = config['labels']
    cd_ranges = config['ranges']
    cd_field = config['cd_field']
    datasets = config['datasets']
    overlay = config.get('overlay', False)
    output_name = config['output_name']

    if 'methods_override' in config:
        methods = config['methods_override']
    n_samples = cell_grid[0] * cell_grid[1]  # total samples per cell

    print(f"Creating transposed CD progression ({cd_type})...")
    print(f"  Methods: {', '.join(METHOD_NAMES[m] for m in methods)}")
    print(f"  CD ranges: {len(cd_ranges)}, Cell grid: {cell_grid}, Samples/cell: {n_samples}")

    # Load data
    method_samples = {}
    for method in methods:
        samples = get_samples_for_method(method, cd_field=cd_field, datasets=datasets)
        method_samples[method] = samples
        n_train = sum(1 for s in samples if s.get('source') == 'training')
        n_fdi16 = sum(1 for s in samples if s.get('source') == 'fdi16')
        print(f"  {METHOD_NAMES[method]}: {len(samples)} total (training={n_train}, fdi16={n_fdi16})")

    layout = dict(CD_TRANSPOSED_LAYOUT)
    if layout_overrides:
        layout.update(layout_overrides)

    # Load template
    template = load_template('U6', n_points=2048)
    template_verts, template_faces = load_template_mesh('U6')
    template_limits = compute_template_limits(
        template, margin=layout['template_margin']) if template is not None else None

    # Figure dimensions derived from band sizes, not ad hoc offsets.
    n_methods = len(methods)
    n_cd = len(cd_ranges)
    cr, cc = cell_grid
    layout['cell_grid_rows'] = cr
    layout['cell_grid_cols'] = cc
    mesh_size = layout['cell_size'] if cell_size == 1.4 else cell_size
    panel_w_in = layout.get('panel_width_in', mesh_size)
    panel_h_in = layout.get('panel_height_in', mesh_size)
    label_w = layout['row_label_band_in']
    cell_w = panel_w_in * cc
    header_h = layout['header_band_in']
    pct_h = layout['pct_band_in']
    # Mesh cell aspect follows the composed-panel image aspect so imshow fills the
    # gridspec cell exactly (no whitespace bars).  Panel crop fractions can be
    # asymmetric (positive=crop, negative=pad), so we derive the cell's h/w ratio
    # from the surviving width/height of a single panel after the crop+pad pass.
    _l_f = layout.get('panel_crop_left_frac',   0.0)
    _r_f = layout.get('panel_crop_right_frac',  0.0)
    _t_f = layout.get('panel_crop_top_frac',    0.0)
    _b_f = layout.get('panel_crop_bottom_frac', 0.0)
    _w_keep = 1.0 - _l_f - _r_f   # negative frac = pad, so this can exceed 1
    _h_keep = 1.0 - _t_f - _b_f
    _cell_aspect_h_over_w = (_h_keep / _w_keep) if _w_keep > 0 else 1.0
    mesh_h_full = cell_w * _cell_aspect_h_over_w + layout.get('mesh_band_extra_in', 0.0)

    mesh_heights = [mesh_h_full] * n_methods

    fig_width = label_w + cell_w * n_cd + layout['figure_width_extra']
    fig_height = header_h + n_methods * (pct_h + mesh_h_full) + layout['figure_height_extra']

    fig = plt.figure(figsize=(fig_width, fig_height), dpi=DPI, facecolor='white')
    panel_cache = FigureImageCache(cache_path)

    if verbose:
        print(f"[LAYOUT] Figure: {fig_width:.1f} × {fig_height:.1f} inches (aspect {fig_width/fig_height:.2f})")
        print(f"[LAYOUT] Panel: {panel_w_in:.2f}\" × {panel_h_in:.2f}\"  Cell: {cell_w:.2f}\" × {mesh_h_full:.2f}\" (square)")
        print(f"[LAYOUT] Bands: header={header_h:.2f}\" pct={pct_h:.2f}\"")
        print(f"[LAYOUT] Total subplots: {n_methods} × {n_cd} × {n_samples} = {n_methods * n_cd * n_samples}")

    # Outer grid with explicit component bands.
    height_ratios = [header_h]
    for mh in mesh_heights:
        height_ratios += [pct_h, mh]
    outer_gs = gridspec.GridSpec(
        1 + 2 * n_methods, 1 + n_cd,
        figure=fig,
        left=layout['outer_left'], right=layout['outer_right'],
        top=layout['outer_top'], bottom=layout['outer_bottom'],
        width_ratios=[label_w] + [cell_w] * n_cd,
        height_ratios=height_ratios,
        hspace=layout['outer_hspace'], wspace=layout['outer_wspace'],
    )

    from matplotlib.lines import Line2D

    # Column headers.
    for cd_idx, label in enumerate(cd_labels):
        ax_header = fig.add_subplot(outer_gs[0, cd_idx + 1])
        ax_header.set_axis_off()
        ax_header.text(0.5, layout['header_text_y'], label, fontsize=layout['header_fontsize'],
                       fontweight='bold', ha='center', va='center',
                       transform=ax_header.transAxes)
        if verbose:
            pos = outer_gs[0, cd_idx + 1].get_position(fig)
            cx = (pos.x0 + pos.x1) / 2
            print(f"[HEADER] Col {cd_idx} \"{label}\": x={cx:.3f}, y=0.96")

    # Top-left corner label — names the dataset being shown.  Lives in the
    # previously empty cell at the intersection of the row-label column
    # (where method names sit) and the header row (where CD bin labels sit).
    if 'training' in datasets:
        corner_label = 'Validation Set'
    elif 'fdi16' in datasets:
        corner_label = 'FDI16 Dataset'
    else:
        corner_label = None
    if corner_label:
        ax_corner = fig.add_subplot(outer_gs[0, 0])
        ax_corner.set_axis_off()
        ax_corner.text(0.5, layout['header_text_y'], corner_label,
                       fontsize=layout['header_fontsize'],
                       fontweight='bold', ha='center', va='center',
                       transform=ax_corner.transAxes)

    # Process each method band.
    for method_idx, method in enumerate(methods):
        samples = method_samples[method]
        n_total = len(samples)
        pct_row = 1 + method_idx * 2
        mesh_row = pct_row + 1

        label_ax = fig.add_subplot(outer_gs[pct_row:mesh_row + 1, 0])
        label_ax.set_axis_off()
        label_pos = outer_gs[pct_row:mesh_row + 1, 0].get_position(fig)
        label_y = (label_pos.y0 + label_pos.y1) / 2
        label_ax.text(0.5, 0.5, METHOD_NAMES[method],
                      fontsize=layout['row_label_fontsize'], fontweight='bold',
                      ha='center', va='center', transform=label_ax.transAxes)
        if verbose:
            print(f"[ROW] Method {method_idx} \"{METHOD_NAMES[method]}\": y_center={label_y:.3f}")

        if layout.get('show_row_divider', False):
            row_left = outer_gs[mesh_row, 1].get_position(fig).x0 + layout['row_divider_xpad']
            row_right = outer_gs[mesh_row, n_cd].get_position(fig).x1 - layout['row_divider_xpad']
            divider_y = outer_gs[mesh_row, 1].get_position(fig).y0
            if method_idx < n_methods - 1:
                fig.add_artist(Line2D(
                    [row_left, row_right], [divider_y, divider_y],
                    transform=fig.transFigure,
                    color=layout['row_divider_color'],
                    lw=layout['row_divider_lw'],
                    clip_on=False,
                    zorder=20,
                ))

        for cd_idx, (cd_min, cd_max) in enumerate(cd_ranges):
            in_range = [s for s in samples if cd_min <= s['cd_value'] < cd_max]
            n_in = len(in_range)
            pct = n_in / n_total * 100 if n_total > 0 else 0

            # Select samples for rendering.  Seed is derived from the stable
            # method-name index (ALL_METHODS) rather than the positional
            # method_idx, so Figures 3/4 and Supp Figs 3/4 show the same
            # samples for the same method even though they include a different
            # subset of methods.
            method_stable_idx = ALL_METHODS.index(method)
            rng = np.random.RandomState(FIGURE_SAMPLE_SEED + method_stable_idx * 100 + cd_idx)
            if n_in > n_samples:
                indices = rng.choice(n_in, n_samples, replace=False)
                selected = [in_range[i] for i in indices]
            else:
                selected = in_range

            cell_col = cd_idx + 1
            text_str = f"{pct:.1f}% ({n_in:,}/{n_total:,})"
            pct_fontsize = layout.get('pct_text_fontsize', layout['text_fontsize'])
            # Ratio from the TOP of the pct band.  0.0 = at top of band, 1.0 = at bottom
            # of band (just above the mesh).  Larger value → text moves "down" toward mesh.
            top_ratio = layout.get('pct_text_top_ratio', 0.75)

            if n_in == 0:
                # Empty cell: center the "0.0%" across the combined pct+mesh area.
                full_ax = fig.add_subplot(outer_gs[pct_row:mesh_row + 1, cell_col])
                full_ax.set_axis_off()
                full_ax.text(
                    0.5, 0.5, text_str,
                    ha='center', va='center',
                    fontsize=pct_fontsize, color='#222222',
                    transform=full_ax.transAxes,
                )
                if verbose:
                    print(f"[CELL] {METHOD_NAMES[method]} × {cd_labels[cd_idx]}: EMPTY ({text_str})")
                continue

            # Non-empty: place the percentage inside the pct band using a ratio-based
            # y position computed from the pct_row bounding box.
            pct_cell_bbox  = outer_gs[pct_row,  cell_col].get_position(fig)
            mesh_cell_bbox = outer_gs[mesh_row, cell_col].get_position(fig)
            text_x = (mesh_cell_bbox.x0 + mesh_cell_bbox.x1) / 2
            pct_band_top    = pct_cell_bbox.y1
            pct_band_bottom = pct_cell_bbox.y0
            text_y = pct_band_top - top_ratio * (pct_band_top - pct_band_bottom)
            fig.text(
                text_x, text_y, text_str,
                ha='center', va='center',
                fontsize=pct_fontsize, color='#222222',
            )

            if verbose:
                print(f"[CELL] {METHOD_NAMES[method]} × {cd_labels[cd_idx]}: {text_str}, {len(selected)} renders")

            panel_px = int(round(layout.get('panel_width_in', layout['cell_size']) * layout['panel_dpi']))
            panel_images = []
            for si, sample in enumerate(selected):
                aligned = sample['aligned_points']
                sid = sample.get('sample_id', '').replace('fdi16_', '').replace('train_', '')
                T_full = sample.get('T_full')
                R_aug = sample.get('R_aug')
                source = 'fdi16' if sample.get('source') == 'fdi16' else 'training'
                aligned_verts, aligned_faces = load_aligned_mesh(
                    sid, np.array(T_full) if T_full is not None else np.eye(4),
                    R_aug=np.array(R_aug) if R_aug is not None else None,
                    source=source
                )
                geom_hash = _hash_array(aligned_verts if aligned_verts is not None else aligned)
                sample_spec = _sample_panel_spec(method, {**sample, 'geom_hash': geom_hash},
                                                 cd_type, overlay, layout, panel_px)

                def _renderer(aligned_verts=aligned_verts, aligned_faces=aligned_faces, aligned=aligned):
                    return _render_sample_panel_image(
                        aligned_verts, aligned_faces, aligned,
                        template_verts, template_faces, layout, overlay=overlay,
                        template_limits=template_limits,
                    )

                panel_img = panel_cache.get_image(sample_spec, _renderer, force=force_cache)
                # Apply crop AFTER cache lookup — crop changes don't invalidate the cache.
                panel_img = _crop_panel_margins(panel_img, layout)
                panel_images.append(panel_img)

            cell_img = _compose_cell_image(panel_images, layout, empty=False)

            mesh_ax = fig.add_subplot(outer_gs[mesh_row, cell_col])
            mesh_ax.set_axis_off()
            mesh_ax.imshow(cell_img)
            mesh_ax.set_aspect('equal')

    # Vertical dividers between CD columns.
    top_y = outer_gs[2, 1].get_position(fig).y1
    bot_y = outer_gs[2 * n_methods, 1].get_position(fig).y0
    for cd_idx in range(n_cd - 1):
        col_right = outer_gs[1, cd_idx + 1].get_position(fig).x1
        next_left = outer_gs[1, cd_idx + 2].get_position(fig).x0
        vx = (col_right + next_left) / 2
        fig.add_artist(Line2D([vx, vx], [bot_y, top_y],
                              transform=fig.transFigure,
                              color=layout['vertical_divider_color'],
                              lw=layout['vertical_divider_lw'],
                              clip_on=False))
        if verbose:
            print(f"[V-DIV] After col {cd_idx}: x={vx:.3f}")

    output_path = OUTPUT_BASE / f'figures{output_suffix}' / output_name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=DPI, facecolor='white')
    panel_cache.save()
    plt.close()
    print(f"  Saved: {output_path}")
    try:
        from build import auto_copy_figure
        auto_copy_figure(output_path)
    except ImportError:
        pass
    if verbose:
        print(f"[SAVE] {output_path}")


def _find_font(size: int):
    """Pick a TTF font that exists on the system; fall back to PIL default."""
    from PIL import ImageFont
    candidates = [
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
        '/usr/share/fonts/TTF/DejaVuSans.ttf',
        '/System/Library/Fonts/Helvetica.ttc',
        'arial.ttf',
    ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def _dashed_rect(draw, x0, y0, x1, y1, color, width=3, dash=8, gap=5):
    """Draw a dashed rectangle outline in axis-aligned segments."""
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    for y in (y0, y1):
        x = x0
        while x < x1:
            xe = min(x + dash, x1)
            draw.line([(x, y), (xe, y)], fill=color, width=width)
            x = xe + gap
    for x in (x0, x1):
        y = y0
        while y < y1:
            ye = min(y + dash, y1)
            draw.line([(x, y), (x, ye)], fill=color, width=width)
            y = ye + gap


def dump_debug_panels(pair_class: str = 'U6', cd_type: str = 'template_overlay',
                       method: str = 'pcaicp_pointnet_refine',
                       layout_overrides: dict = None) -> None:
    """Render three debug images for eyeballing crop / text / cell params.

    Outputs (in instance/analysis/model_alignment/figures/cache/debug/):

      - debug_overlay.png          : raw 2×2 (no crop, no borders).  Shows exactly
                                     what the 3D renderer produces per panel.
      - debug_overlay_bordered.png : same raw 2×2 with red solid frames around each
                                     panel and blue DASHED frames where the crop
                                     boundary sits under the current layout params.
      - debug_overlay_cell.png     : a full SINGLE-CELL preview — cropped 2×2 with
                                     a pct band above containing placeholder text,
                                     positioned exactly like the real suppl_fig_3 cell.
    """
    from PIL import ImageDraw
    config = CD_CONFIGS[cd_type]
    overlay = config.get('overlay', False)
    datasets = config['datasets']

    layout = dict(CD_TRANSPOSED_LAYOUT)
    if layout_overrides:
        layout.update(layout_overrides)

    layout.setdefault('cell_grid_rows', 2)
    layout.setdefault('cell_grid_cols', 2)

    template_verts, template_faces = load_template_mesh(pair_class)
    template_pts = load_template(pair_class, n_points=2048)
    template_limits = compute_template_limits(
        template_pts, margin=layout['template_margin']) if template_pts is not None else None

    samples = get_samples_for_method(method, cd_field=config['cd_field'], datasets=datasets)
    cls_samples = [s for s in samples if s.get('pair_class') == pair_class]
    if len(cls_samples) < 4:
        print(f"[debug] need ≥4 {pair_class} samples for {method}, found {len(cls_samples)}")
        return
    cls_samples.sort(key=lambda s: s.get('cd_value', 0))
    chosen = cls_samples[:4]

    FIGURE_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    for stale in FIGURE_DEBUG_DIR.glob('*.png'):
        try:
            stale.unlink()
        except OSError:
            pass

    # Render 4 RAW panels (no crop — _render_sample_panel_image no longer crops).
    panels_raw = []
    for s in chosen:
        sid = s.get('sample_id', '').replace('fdi16_', '').replace('train_', '')
        T_full = s.get('T_full')
        R_aug = s.get('R_aug')
        source = 'fdi16' if s.get('source') == 'fdi16' else 'training'
        verts, faces = load_aligned_mesh(
            sid, np.array(T_full) if T_full is not None else np.eye(4),
            R_aug=np.array(R_aug) if R_aug is not None else None,
            source=source,
        )
        p_raw = _render_sample_panel_image(
            verts, faces, s['aligned_points'],
            template_verts, template_faces, layout, overlay=overlay,
            template_limits=template_limits,
        )
        panels_raw.append(p_raw)

    panel_w, panel_h = panels_raw[0].size

    # ---- (1) debug_overlay.png : raw 2×2, clean ----
    raw_cell = _compose_cell_image(panels_raw, layout, empty=False).convert('RGBA')
    W_raw, H_raw = raw_cell.size
    out_clean = FIGURE_DEBUG_DIR / 'debug_overlay.png'
    raw_cell.save(out_clean)

    # ---- (2) debug_overlay_bordered.png : raw 2×2 with red raw + blue dashed crop ----
    overlay_layer = Image.new('RGBA', (W_raw, H_raw), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay_layer)

    red_solid   = (255, 60, 60, 180)  # raw panel outer bound (translucent)
    blue_dashed = (40, 90, 255, 255)  # crop boundary (drawn dashed below)

    left_f   = layout.get('panel_crop_left_frac',   0.0)
    right_f  = layout.get('panel_crop_right_frac',  0.0)
    top_f    = layout.get('panel_crop_top_frac',    0.0)
    bottom_f = layout.get('panel_crop_bottom_frac', 0.0)

    frame_lw = 3
    for gr in range(2):
        for gc in range(2):
            x0 = gc * panel_w
            y0 = gr * panel_h
            x1 = x0 + panel_w - 1
            y1 = y0 + panel_h - 1
            draw.rectangle([x0, y0, x1, y1], outline=red_solid, width=frame_lw)
            cx0 = x0 + int(round(panel_w * left_f))
            cy0 = y0 + int(round(panel_h * top_f))
            cx1 = x1 - int(round(panel_w * right_f))
            cy1 = y1 - int(round(panel_h * bottom_f))
            cx0 = max(0, min(W_raw - 1, cx0))
            cx1 = max(0, min(W_raw - 1, cx1))
            cy0 = max(0, min(H_raw - 1, cy0))
            cy1 = max(0, min(H_raw - 1, cy1))
            _dashed_rect(draw, cx0, cy0, cx1, cy1, blue_dashed, width=frame_lw)

    bordered = Image.alpha_composite(raw_cell, overlay_layer)
    out_bordered = FIGURE_DEBUG_DIR / 'debug_overlay_bordered.png'
    bordered.save(out_bordered)

    # ---- (3) debug_overlay_cell.png : single-cell preview matching real figure ----
    # Build from the CROPPED panels, compose 2×2, then stack a pct band above.
    panels_cropped = [_crop_panel_margins(p, layout) for p in panels_raw]
    cell_body = _compose_cell_image(panels_cropped, layout, empty=False).convert('RGBA')
    W_cell, H_mesh = cell_body.size

    # Pct band height in pixels, scaled from the real-figure ratio
    # pct_band_in / panel_height_in == pct_band_px / panel_h_px
    pct_band_px = int(round(panel_h * layout['pct_band_in'] / layout.get('panel_height_in', layout['cell_size'])))
    total_h = pct_band_px + H_mesh

    preview = Image.new('RGBA', (W_cell, total_h), (255, 255, 255, 255))
    preview.paste(cell_body, (0, pct_band_px))

    # Match the real figure's fontsize (points → px at panel_dpi).
    pct_fontsize_pt = layout.get('pct_text_fontsize', layout['text_fontsize'])
    pct_fontsize_px = int(round(pct_fontsize_pt * layout['panel_dpi'] / 72))
    font = _find_font(pct_fontsize_px)

    placeholder = "12.3% (37/298)"
    top_ratio = layout.get('pct_text_top_ratio', 0.88)
    text_y = int(round(top_ratio * pct_band_px))
    text_x = W_cell // 2

    draw_p = ImageDraw.Draw(preview)

    # Red borders around each cropped panel in the 2×2 grid (so the user can see
    # the cell structure), plus a red outer frame around the whole single-cell preview.
    cw_px, ch_px = panels_cropped[0].size
    cell_border_color = (200, 50, 50, 255)
    cell_border_w = 2
    for gr in range(2):
        for gc in range(2):
            x0 = gc * cw_px
            y0 = pct_band_px + gr * ch_px
            x1 = x0 + cw_px - 1
            y1 = y0 + ch_px - 1
            draw_p.rectangle([x0, y0, x1, y1],
                             outline=cell_border_color, width=cell_border_w)
    draw_p.rectangle([0, 0, W_cell - 1, total_h - 1],
                     outline=cell_border_color, width=cell_border_w)

    # Anchor 'mm' centers the text on (text_x, text_y).  Pillow ≥ 8 required.
    try:
        draw_p.text((text_x, text_y), placeholder, fill=(34, 34, 34, 255),
                    anchor='mm', font=font)
    except TypeError:
        # Old Pillow: fall back to manual centering via textbbox.
        try:
            bbox = draw_p.textbbox((0, 0), placeholder, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
        except AttributeError:
            tw, th = font.getsize(placeholder)
        draw_p.text((text_x - tw // 2, text_y - th // 2), placeholder,
                    fill=(34, 34, 34, 255), font=font)

    out_cell = FIGURE_DEBUG_DIR / 'debug_overlay_cell.png'
    preview.save(out_cell)

    print(f"[debug] raw panel:       {panel_w}×{panel_h} px ({layout['panel_dpi']} dpi)")
    print(f"[debug] crop fracs:      L={left_f:.2f} R={right_f:.2f} T={top_f:.2f} B={bottom_f:.2f}")
    print(f"[debug] template_margin={layout['template_margin']:.2f}  mesh_zoom={layout['mesh_zoom']:.2f}")
    print(f"[debug] raw 2×2:         {W_raw}×{H_raw} px")
    print(f"[debug] cropped panel:   {panels_cropped[0].size[0]}×{panels_cropped[0].size[1]} px")
    print(f"[debug] cell preview:    {W_cell}×{total_h} px  (pct band: {pct_band_px} px, font: {pct_fontsize_px} px)")
    print(f"[debug] wrote 3 files:")
    print(f"        {out_clean.name}           (raw, no overlay)")
    print(f"        {out_bordered.name}  (raw + red solid + blue dashed crop)")
    print(f"        {out_cell.name}      (cropped 2×2 + pct band — cell preview)")


def main():
    parser = argparse.ArgumentParser(description='Generate CD progression figure')
    parser.add_argument('--methods', type=str, default=None,
                        help='Comma-separated methods (default: all 6)')
    parser.add_argument('--output-suffix', type=str, default='/manuscript',
                        help='Suffix for output directory (default: /manuscript)')
    parser.add_argument('--cd-type', type=str, default='all',
                        choices=list(CD_CONFIGS.keys()) + ['all'],
                        help='Which CD variant to generate (default: all)')
    parser.add_argument('--show-values', action='store_true',
                        help='Show per-subplot CD values as titles')
    parser.add_argument('--layout', type=str, default='auto',
                        choices=['auto', 'horizontal', 'transposed'],
                        help='Figure layout (auto uses config, transposed forces new layout)')
    parser.add_argument('--cell-grid', type=str, default='2,2',
                        help='Inner cell grid for transposed layout (default: 2,2)')
    parser.add_argument('--cache-file', type=str, default=str(FIGURE_CACHE_PATH),
                        help='Path to the PNG layer cache pickle')
    parser.add_argument('--force-cache', action='store_true',
                        help='Re-render cached image layers even if present')
    parser.add_argument('--verbose', action='store_true',
                        help='Print component positions for layout verification')
    parser.add_argument('--dump-debug', action='store_true',
                        help='Dump example panel images to cache/debug/ and exit '
                             '(use to eyeball margin crop parameters)')
    args = parser.parse_args()

    if args.dump_debug:
        dump_debug_panels()
        return

    if args.methods:
        methods = [m.strip() for m in args.methods.split(',')]
    else:
        methods = ALL_METHODS

    cell_grid = tuple(int(x) for x in args.cell_grid.split(','))

    if args.cd_type == 'all':
        for cd_type in ALL_CD_TYPES:
            if args.layout == 'transposed':
                create_transposed_figure(methods, args.output_suffix, cd_type=cd_type,
                                          cell_grid=cell_grid, verbose=args.verbose,
                                          cache_path=Path(args.cache_file), force_cache=args.force_cache)
            else:
                create_cd_progression_figure(methods, args.output_suffix, cd_type=cd_type,
                                              show_subplot_values=args.show_values, verbose=args.verbose,
                                              cache_path=Path(args.cache_file), force_cache=args.force_cache)
    else:
        if args.layout == 'transposed':
            create_transposed_figure(methods, args.output_suffix, cd_type=args.cd_type,
                                      cell_grid=cell_grid, verbose=args.verbose,
                                      cache_path=Path(args.cache_file), force_cache=args.force_cache)
        else:
            create_cd_progression_figure(methods, args.output_suffix, cd_type=args.cd_type,
                                          show_subplot_values=args.show_values, verbose=args.verbose,
                                          cache_path=Path(args.cache_file), force_cache=args.force_cache)


if __name__ == '__main__':
    main()
