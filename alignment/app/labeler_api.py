"""
Labeler API - Flask Blueprint for alignment quality labeling.

Provides endpoints for:
- Listing datasets, sessions (models), and classes
- Listing samples with CD values and annotation status
- Serving images from HDF5 (template and sample separately)
- Saving/loading annotations
- Exporting annotations as CSV/JSON

Annotations are stored as JSON files at:
    instance/analysis/model_alignment/{dataset}/{session_id}/annotations.json

HDF5 Structure (new format):
    /templates/
        image: bytes (PNG of 6-view template row)
    /samples/
        /{sample_id}/
            image: bytes (PNG of 6-view sample row)
            attrs: cd, tooth_class, pair_class
"""

import json
import pickle  # nosec B403 - needed for existing cache format
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
import io

from flask import Blueprint, jsonify, request, send_file, Response
import h5py
import numpy as np

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent

from alignment.utils.data import (
    get_training_dataset_path, get_fdi16_dataset_path,
    get_template_dataset_path, get_analysis_output_dir,
)
ANALYSIS_BASE = get_analysis_output_dir()
TEMPLATE_DATASET = get_template_dataset_path()
TRAINING_DATASET = get_training_dataset_path()
FDI16_DATASET = get_fdi16_dataset_path()

# Cache for person_stem lookups
_person_stem_cache: Dict[str, Dict[str, str]] = {}  # {dataset: {sample_id: person_stem}}

# Alignment cache (lazy loaded)
_alignment_cache = None
_alignment_cache_mtime = None

# Visualization config
TARGET_COLOR = '#2196F3'      # Blue
ALIGNED_COLOR = '#F44336'     # Red
VIEWS = {
    'incisal':     {'elev': 90, 'azim': 0,   'title': 'Incisal'},
    'mesial':      {'elev': 0,  'azim': 0,   'title': 'Mesial'},
    'buccal':      {'elev': 0,  'azim': 90,  'title': 'Buccal'},
    'iso_buccal':  {'elev': 30, 'azim': 225, 'title': 'Iso Buccal'},
    'iso_lingual': {'elev': 30, 'azim': 45,  'title': 'Iso Lingual'},
    'iso_mesial':  {'elev': 30, 'azim': 135, 'title': 'Iso Mesial'},
}
VIEW_ORDER = ['incisal', 'mesial', 'buccal', 'iso_buccal', 'iso_lingual', 'iso_mesial']


def get_alignment_cache() -> Optional[Dict]:
    """Load alignment cache, reloading if file changed."""
    global _alignment_cache, _alignment_cache_mtime

    if not CACHE_PATH.exists():
        return None

    current_mtime = CACHE_PATH.stat().st_mtime
    if _alignment_cache is None or _alignment_cache_mtime != current_mtime:
        with open(CACHE_PATH, 'rb') as f:
            _alignment_cache = pickle.load(f)  # nosec B301 - trusted local cache
        _alignment_cache_mtime = current_mtime

    return _alignment_cache


def get_person_stem(dataset: str, sample_id: str) -> Optional[str]:
    """Look up person_stem for a sample from the source dataset."""
    global _person_stem_cache

    # Determine which dataset file to use
    if 'training' in dataset:
        dataset_path = TRAINING_DATASET
        cache_key = 'training'
    elif 'fdi16' in dataset:
        dataset_path = FDI16_DATASET
        cache_key = 'fdi16'
    else:
        return None

    # Load cache if not present
    if cache_key not in _person_stem_cache:
        _person_stem_cache[cache_key] = {}
        if dataset_path.exists():
            try:
                with h5py.File(dataset_path, 'r') as f:
                    for sid in f.keys():
                        if sid in ('train', 'val', 'test'):
                            continue
                        grp = f[sid]
                        if 'person_stem' in grp.attrs:
                            _person_stem_cache[cache_key][sid] = grp.attrs['person_stem']
            except Exception:
                pass

    return _person_stem_cache.get(cache_key, {}).get(sample_id)


def render_sample_image_from_cache(
    target_pts: np.ndarray,
    aligned_pts: np.ndarray,
    sample_id: str,
    cd: float,
    tooth_class: str,
) -> bytes:
    """Render 6-view sample image showing target (blue) vs aligned (red)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def _set_equal_axis_limits(ax, pts):
        center = pts.mean(axis=0)
        max_range = (pts.max(axis=0) - pts.min(axis=0)).max() / 2 * 1.1
        ax.set_xlim(center[0] - max_range, center[0] + max_range)
        ax.set_ylim(center[1] - max_range, center[1] + max_range)
        ax.set_zlim(center[2] - max_range, center[2] + max_range)

    n_cols = len(VIEW_ORDER)
    fig = plt.figure(figsize=(12, 2.2), dpi=100)

    for col_idx, view_name in enumerate(VIEW_ORDER):
        ax = fig.add_subplot(1, n_cols, col_idx + 1, projection='3d')
        ax.scatter(target_pts[:, 0], target_pts[:, 1], target_pts[:, 2],
                   c=TARGET_COLOR, s=0.5, alpha=0.4)
        ax.scatter(aligned_pts[:, 0], aligned_pts[:, 1], aligned_pts[:, 2],
                   c=ALIGNED_COLOR, s=0.5, alpha=0.4)

        view_config = VIEWS[view_name]
        ax.view_init(elev=view_config['elev'], azim=view_config['azim'])
        _set_equal_axis_limits(ax, target_pts)
        ax.set_axis_off()

        if col_idx == 0:
            ax.text2D(-0.05, 0.5, f'{tooth_class}\n{sample_id[:8]}', fontsize=6,
                      transform=ax.transAxes, rotation=90, va='center', ha='center')
        if col_idx == n_cols - 1:
            ax.text2D(1.02, 0.5, f'CD: {cd:.4f}', fontsize=7, transform=ax.transAxes,
                      va='center', ha='left', family='monospace')

    plt.subplots_adjust(left=0.05, right=0.95, top=0.92, bottom=0.05, wspace=0.02)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def render_template_image_from_cache(template_pts: np.ndarray, pair_class: str) -> bytes:
    """Render 6-view template image."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def _set_equal_axis_limits(ax, pts):
        center = pts.mean(axis=0)
        max_range = (pts.max(axis=0) - pts.min(axis=0)).max() / 2 * 1.1
        ax.set_xlim(center[0] - max_range, center[0] + max_range)
        ax.set_ylim(center[1] - max_range, center[1] + max_range)
        ax.set_zlim(center[2] - max_range, center[2] + max_range)

    n_cols = len(VIEW_ORDER)
    fig = plt.figure(figsize=(12, 2.2), dpi=100)

    for col_idx, view_name in enumerate(VIEW_ORDER):
        ax = fig.add_subplot(1, n_cols, col_idx + 1, projection='3d')
        ax.scatter(template_pts[:, 0], template_pts[:, 1], template_pts[:, 2],
                   c=TARGET_COLOR, s=0.5, alpha=0.4)

        view_config = VIEWS[view_name]
        ax.view_init(elev=view_config['elev'], azim=view_config['azim'])
        _set_equal_axis_limits(ax, template_pts)
        ax.set_axis_off()

        if col_idx == 0:
            ax.text2D(-0.05, 0.5, f'Template\n({pair_class})', fontsize=7, transform=ax.transAxes,
                      rotation=90, va='center', ha='center')
        ax.set_title(view_config['title'], fontsize=8, pad=2)

    plt.subplots_adjust(left=0.05, right=0.98, top=0.88, bottom=0.05, wspace=0.02)

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    return buf.read()

# Blueprint
labeler_bp = Blueprint('labeler', __name__, url_prefix='/api/labeler')


@labeler_bp.route('/mesh/<dataset>/<session_id>/<pair_class>/<sample_id>')
def labeler_mesh(dataset, session_id, pair_class, sample_id):
    """Serve 3D mesh data (aligned + target points) from session eval pkls."""
    try:
        from alignment.utils.eval_store import load_eval_pkl
        from alignment.utils.data import get_sessions_dir

        session_dir = get_sessions_dir() / session_id
        eval_ds = 'val' if 'training' in dataset else 'fdi16'
        samples = load_eval_pkl(session_dir, eval_ds)

        if sample_id not in samples:
            return jsonify({'error': 'Sample not found'}), 404

        s = samples[sample_id]
        result = {
            'success': True,
            'sample_id': sample_id,
            'pair_class': s.get('pair_class', pair_class),
            'tooth_class': s.get('tooth_class', ''),
            'cd_target': s.get('cd_target'),
            'cd_template': s.get('cd_template'),
            'aligned_points': s['aligned_points'].flatten().tolist(),
        }
        if 'target_points' in s and s['target_points'] is not None:
            result['target_points'] = s['target_points'].flatten().tolist()
        if 'input_points' in s and s['input_points'] is not None:
            result['input_points'] = s['input_points'].flatten().tolist()

        return jsonify(result)
    except FileNotFoundError:
        return jsonify({'error': 'Eval data not found for session'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@labeler_bp.route('/template-mesh/<pair_class>')
def labeler_template_mesh(pair_class):
    """Serve template mesh for a pair class (from HDF5)."""
    try:
        from alignment.utils.data import load_all_templates
        templates = load_all_templates(n_points=2048)
        if pair_class not in templates:
            return jsonify({'error': 'Template not found'}), 404
        return jsonify({
            'success': True,
            'pair_class': pair_class,
            'vertices': templates[pair_class].flatten().tolist(),
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


def is_session_id(name: str) -> bool:
    """Check if a name looks like a session ID (timestamp format)."""
    # Session IDs look like: 20260202_002222__model_icp
    return name.startswith('20') and '__model_' in name


def extract_method_from_session_id(session_id: str) -> str:
    """Extract method name from session ID."""
    if '__model_' in session_id:
        return session_id.split('__model_')[1]
    return session_id


# ============================================================
# ANNOTATION STORE
# ============================================================
class AnnotationStore:
    """Manages annotations for a dataset/session combination."""

    VERSION = 1

    def __init__(self, dataset: str, session_id: str):
        self.dataset = dataset
        self.session_id = session_id
        self.path = ANALYSIS_BASE / dataset / session_id / "annotations.json"
        self.data = self._load()

    def _load(self) -> Dict:
        """Load annotations from disk."""
        if self.path.exists():
            with open(self.path, 'r') as f:
                return json.load(f)
        return {'version': self.VERSION, 'samples': {}}

    def save(self):
        """Save annotations to disk."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, 'w') as f:
            json.dump(self.data, f, indent=2)

    def get_sample(self, sample_id: str) -> Optional[Dict]:
        """Get annotation for a sample."""
        return self.data['samples'].get(str(sample_id))

    def set_sample(self, sample_id: str, status: str, notes: str = ''):
        """Set annotation for a sample."""
        self.data['samples'][str(sample_id)] = {
            'status': status,
            'notes': notes,
        }
        self.save()

    def set_notes(self, sample_id: str, notes: str):
        """Update notes for an existing annotation, or create pending annotation with notes."""
        sample_id = str(sample_id)
        if sample_id in self.data['samples']:
            self.data['samples'][sample_id]['notes'] = notes
        else:
            # Create annotation with 'unprocessed' status just for notes
            self.data['samples'][sample_id] = {
                'status': 'unprocessed',
                'notes': notes,
            }
        self.save()

    def remove_sample(self, sample_id: str):
        """Remove annotation for a sample."""
        sample_id = str(sample_id)
        if sample_id in self.data['samples']:
            del self.data['samples'][sample_id]
            self.save()

    def get_stats(self) -> Dict:
        """Get annotation statistics."""
        samples = self.data['samples']
        total = len(samples)
        passed = sum(1 for s in samples.values() if s.get('status') == 'passed')
        failed = sum(1 for s in samples.values() if s.get('status') == 'failed')
        return {
            'total': total,
            'passed': passed,
            'failed': failed,
        }

    def to_list(self) -> List[Dict]:
        """Export annotations as a list."""
        return [
            {'sample_id': sid, **data}
            for sid, data in self.data['samples'].items()
        ]


# Cache for annotation stores
_annotation_stores: Dict[str, AnnotationStore] = {}


def get_annotation_store(dataset: str, session_id: str) -> AnnotationStore:
    """Get or create annotation store for dataset/session."""
    key = f"{dataset}/{session_id}"
    if key not in _annotation_stores:
        _annotation_stores[key] = AnnotationStore(dataset, session_id)
    return _annotation_stores[key]


# ============================================================
# UTILITY FUNCTIONS
# ============================================================
def _is_new_format(hdf5_file: h5py.File) -> bool:
    """Check if HDF5 file uses new format (samples/ group)."""
    return 'samples' in hdf5_file


def list_available_datasets() -> List[Dict]:
    """List all available datasets with their sessions and classes.

    Supports two data formats:
    1. HDF5 format: figures/all_*_images.hdf5 (preferred, has embedded images)
    2. CSV format: cd.csv (fallback, uses grid PNG images)

    Returns structure:
    [
        {
            'name': 'training_dataset',
            'sessions': [
                {
                    'id': 'icp',
                    'method': 'icp',
                    'classes': [
                        {'name': 'U1', 'count': 50, 'hdf5_path': '...' or 'csv_path': '...'},
                        ...
                    ]
                },
                ...
            ]
        },
        ...
    ]
    """
    import pandas as pd

    datasets = []

    if not ANALYSIS_BASE.exists():
        return datasets

    for dataset_dir in ANALYSIS_BASE.iterdir():
        if not dataset_dir.is_dir():
            continue

        dataset_name = dataset_dir.name
        # Skip non-dataset directories like 'reports'
        if dataset_name in ('reports',):
            continue

        sessions = []

        for session_dir in dataset_dir.iterdir():
            if not session_dir.is_dir():
                continue

            session_id = session_dir.name

            # Extract method from session ID if possible
            if is_session_id(session_id):
                method = extract_method_from_session_id(session_id)
            else:
                # Legacy method-name based directories
                method = session_id

            figures_dir = session_dir / "figures"
            csv_path = session_dir / "cd.csv"

            classes = []

            # Try HDF5 format first (has embedded images)
            if figures_dir.exists():
                for hdf5_file in figures_dir.glob("all_*_images.hdf5"):
                    pair_class = hdf5_file.stem.replace('all_', '').replace('_images', '')
                    try:
                        with h5py.File(hdf5_file, 'r') as f:
                            if _is_new_format(f):
                                count = len(f['samples'].keys())
                            else:
                                count = len([k for k in f.keys() if k not in ('templates',)])
                        classes.append({
                            'name': pair_class,
                            'count': count,
                            'hdf5_path': str(hdf5_file),
                            'format': 'hdf5',
                        })
                    except Exception:
                        pass

            # Fallback to CSV format if no HDF5 files found
            if not classes and csv_path.exists():
                try:
                    df = pd.read_csv(csv_path)
                    # Group by pair_class and count samples
                    for pair_class, group in df.groupby('pair_class'):
                        classes.append({
                            'name': pair_class,
                            'count': len(group),
                            'csv_path': str(csv_path),
                            'format': 'csv',
                        })
                except Exception:
                    pass

            if classes:
                sessions.append({
                    'id': session_id,
                    'method': method,
                    'classes': sorted(classes, key=lambda x: x['name']),
                })

        if sessions:
            # Sort sessions by ID (latest first)
            sessions.sort(key=lambda x: x['id'], reverse=True)
            datasets.append({
                'name': dataset_name,
                'sessions': sessions,
                'methods': [{'name': s['method'], 'classes': s['classes']} for s in sessions],
            })

    return sorted(datasets, key=lambda x: x['name'])


def load_samples_from_hdf5(
    dataset: str,
    session_id: str,
    pair_class: str,
) -> List[Dict]:
    """Load sample metadata from HDF5 or CSV file."""
    import pandas as pd

    hdf5_path = ANALYSIS_BASE / dataset / session_id / "figures" / f"all_{pair_class}_images.hdf5"
    csv_path = ANALYSIS_BASE / dataset / session_id / "cd.csv"

    samples = []

    # Try HDF5 first
    if hdf5_path.exists():
        import math
        import numpy as np

        def safe_float(val):
            """Convert to float, returning None for NaN values."""
            if val is None:
                return None
            try:
                f = float(val)
                if math.isnan(f):
                    return None
                return f
            except (TypeError, ValueError):
                return None

        with h5py.File(hdf5_path, 'r') as f:
            if _is_new_format(f):
                for sample_id in f['samples'].keys():
                    grp = f['samples'][sample_id]
                    # Get CD metrics - only use explicit cd_target/cd_template, no fallback
                    cd_target = safe_float(grp.attrs.get('cd_target'))
                    cd_template = safe_float(grp.attrs.get('cd_template'))
                    # Primary CD: prefer cd_template (always available), then cd_target
                    cd_primary = cd_template if cd_template is not None else (cd_target if cd_target is not None else 0.0)
                    tooth_class = grp.attrs.get('tooth_class', '')
                    samples.append({
                        'sample_id': sample_id,
                        'cd': cd_primary,
                        'cd_target': cd_target,
                        'cd_template': cd_template,
                        'tooth_class': tooth_class,
                        'pair_class': grp.attrs.get('pair_class', pair_class),
                        'person_stem': get_person_stem(dataset, sample_id),
                        'format': 'hdf5',
                    })
            else:
                for sample_id in f.keys():
                    if sample_id in ('templates',):
                        continue
                    grp = f[sample_id]
                    # Get CD metrics - only use explicit cd_target/cd_template, no fallback
                    cd_target = safe_float(grp.attrs.get('cd_target'))
                    cd_template = safe_float(grp.attrs.get('cd_template'))
                    # Primary CD: prefer cd_template (always available), then cd_target
                    cd_primary = cd_template if cd_template is not None else (cd_target if cd_target is not None else 0.0)
                    tooth_class = grp.attrs.get('tooth_class', '')
                    samples.append({
                        'sample_id': sample_id,
                        'cd': cd_primary,
                        'cd_target': cd_target,
                        'cd_template': cd_template,
                        'tooth_class': tooth_class,
                        'pair_class': grp.attrs.get('pair_class', pair_class),
                        'person_stem': get_person_stem(dataset, sample_id),
                        'format': 'hdf5',
                    })
        return samples

    # Fallback to CSV
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            # Filter by pair_class
            df_class = df[df['pair_class'] == pair_class]
            # Check which CD columns exist
            has_cd_target = 'cd_target' in df.columns
            has_cd_template = 'cd_template' in df.columns
            has_cd = 'cd' in df.columns
            for _, row in df_class.iterrows():
                # Get both CD metrics if available (handle missing columns)
                cd_target = row['cd_target'] if has_cd_target else (row['cd'] if has_cd else None)
                cd_template = row['cd_template'] if has_cd_template else (row['cd'] if has_cd else None)
                # Primary CD for sorting: prefer cd_template (always available), then cd_target
                cd_primary = cd_template if cd_template is not None else cd_target
                sample_id = str(row['sample_id']).zfill(6)
                samples.append({
                    'sample_id': sample_id,
                    'cd': float(cd_primary) if cd_primary is not None else 0,
                    'cd_target': float(cd_target) if cd_target is not None and not pd.isna(cd_target) else None,
                    'cd_template': float(cd_template) if cd_template is not None and not pd.isna(cd_template) else None,
                    'tooth_class': str(row.get('tooth_class', '')),
                    'pair_class': pair_class,
                    'person_stem': get_person_stem(dataset, sample_id),
                    'format': 'csv',
                })
        except Exception:
            pass

    return samples


def get_template_from_hdf5(
    dataset: str,
    session_id: str,
    pair_class: str,
) -> Optional[bytes]:
    """Get template PNG image bytes from HDF5."""
    hdf5_path = ANALYSIS_BASE / dataset / session_id / "figures" / f"all_{pair_class}_images.hdf5"

    if not hdf5_path.exists():
        return None

    try:
        with h5py.File(hdf5_path, 'r') as f:
            if 'templates' not in f or 'image' not in f['templates']:
                return None
            return f['templates']['image'][:].tobytes()
    except Exception:
        return None


def get_image_from_hdf5(
    dataset: str,
    session_id: str,
    pair_class: str,
    sample_id: str,
) -> Optional[bytes]:
    """Get sample PNG image bytes from HDF5."""
    hdf5_path = ANALYSIS_BASE / dataset / session_id / "figures" / f"all_{pair_class}_images.hdf5"

    if not hdf5_path.exists():
        return None

    try:
        with h5py.File(hdf5_path, 'r') as f:
            if _is_new_format(f):
                # New format: samples under /samples/
                if sample_id not in f['samples']:
                    return None
                return f['samples'][sample_id]['image'][:].tobytes()
            else:
                # Old format: samples at root level
                if sample_id not in f:
                    return None
                return f[sample_id]['image'][:].tobytes()
    except Exception:
        return None


# ============================================================
# API ENDPOINTS
# ============================================================
@labeler_bp.route('/datasets')
def api_datasets():
    """List available datasets with sessions and classes."""
    try:
        datasets = list_available_datasets()
        return jsonify({
            'success': True,
            'datasets': datasets,
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@labeler_bp.route('/samples')
def api_samples():
    """List samples with CD values and annotation status.

    Query params:
        dataset: Dataset name (required)
        session: Session ID (required) - can also use 'method' for legacy
        method: Legacy alias for session
        pair_class: Pair class (required)
        sort: Sort field ('cd', 'sample_id', 'status'), default 'cd'
        order: Sort order ('asc', 'desc'), default 'desc'
        status: Filter by status ('all', 'unprocessed', 'passed', 'failed')
        seed: Optional random seed for reproducible ordering (int)
        limit: Optional limit on number of samples returned (int)
    """
    try:
        dataset = request.args.get('dataset')
        session_id = request.args.get('session') or request.args.get('method')
        pair_class = request.args.get('pair_class')
        sort_param = request.args.get('sort', 'cd_target_asc')
        # Parse combined sort param (e.g., 'cd_target_asc', 'cd_template_desc', 'id_asc')
        if sort_param.startswith('cd_target'):
            sort_field = 'cd_target'
            sort_order = 'asc' if sort_param.endswith('asc') else 'desc'
        elif sort_param.startswith('cd_template'):
            sort_field = 'cd_template'
            sort_order = 'asc' if sort_param.endswith('asc') else 'desc'
        elif sort_param.startswith('id'):
            sort_field = 'sample_id'
            sort_order = 'asc' if sort_param.endswith('asc') else 'desc'
        else:
            # Legacy support: separate sort and order params
            sort_field = request.args.get('sort', 'cd_target')
            sort_order = request.args.get('order', 'asc')
        status_filter = request.args.get('status', 'all')
        seed = request.args.get('seed', None, type=int)
        limit = request.args.get('limit', None, type=int)

        if not all([dataset, session_id, pair_class]):
            return jsonify({'success': False, 'error': 'Missing required params'}), 400

        # Load samples from HDF5
        samples = load_samples_from_hdf5(dataset, session_id, pair_class)
        if not samples:
            return jsonify({
                'success': True,
                'samples': [],
                'total': 0,
                'stats': {'total': 0, 'passed': 0, 'failed': 0, 'unprocessed': 0},
            })

        # Add annotation status
        store = get_annotation_store(dataset, session_id)
        for sample in samples:
            annotation = store.get_sample(sample['sample_id'])
            if annotation:
                sample['status'] = annotation['status']
                sample['notes'] = annotation.get('notes', '')
            else:
                sample['status'] = 'unprocessed'
                sample['notes'] = ''

        # Filter by status
        if status_filter != 'all':
            samples = [s for s in samples if s['status'] == status_filter]

        # Sort
        reverse = (sort_order == 'desc')
        if sort_field == 'cd_target':
            # Sort by cd_target, fallback to cd if not available
            samples.sort(key=lambda x: x.get('cd_target') or x.get('cd', 0), reverse=reverse)
        elif sort_field == 'cd_template':
            # Sort by cd_template, fallback to cd if not available
            samples.sort(key=lambda x: x.get('cd_template') or x.get('cd', 0), reverse=reverse)
        elif sort_field == 'cd':
            # Legacy: sort by primary cd
            samples.sort(key=lambda x: x['cd'], reverse=reverse)
        elif sort_field == 'sample_id':
            samples.sort(key=lambda x: int(x['sample_id']) if x['sample_id'].isdigit() else 0, reverse=reverse)
        elif sort_field == 'status':
            status_order = {'passed': 0, 'failed': 1, 'unprocessed': 2}
            samples.sort(key=lambda x: (status_order.get(x['status'], 3), x['cd']), reverse=reverse)

        # Apply seed-based shuffling if provided (for reproducible random ordering)
        # BUT only when not using deterministic sorts (id_asc, id_desc)
        if seed is not None and sort_field != 'sample_id':
            rng = np.random.default_rng(seed)
            indices = np.arange(len(samples))
            rng.shuffle(indices)
            samples = [samples[i] for i in indices]

        # Apply limit if provided
        total_before_limit = len(samples)
        if limit is not None and limit > 0:
            samples = samples[:limit]

        # Stats (from full sample set before filtering)
        all_samples = load_samples_from_hdf5(dataset, session_id, pair_class)
        annotated_stats = store.get_stats()
        stats = {
            'total': len(all_samples),
            'passed': annotated_stats['passed'],
            'failed': annotated_stats['failed'],
            'unprocessed': len(all_samples) - annotated_stats['total'],
        }

        return jsonify({
            'success': True,
            'samples': samples,
            'total': len(samples),
            'total_before_limit': total_before_limit,
            'seed': seed,
            'limit': limit,
            'stats': stats,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


def _create_placeholder_svg(text: str, width: int = 600, height: int = 100) -> bytes:
    """Create a placeholder SVG with informative text."""
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
  <rect width="100%" height="100%" fill="#2a2a3a"/>
  <text x="50%" y="50%" text-anchor="middle" dominant-baseline="middle"
        fill="#888" font-family="sans-serif" font-size="14">{text}</text>
</svg>'''
    return svg.encode('utf-8')


@labeler_bp.route('/template/<dataset>/<session_id>/<pair_class>')
def api_template(dataset: str, session_id: str, pair_class: str):
    """Serve template PNG image from HDF5, cache, or render on-demand."""
    try:
        # Try HDF5 first
        png_bytes = get_template_from_hdf5(dataset, session_id, pair_class)
        if png_bytes is not None:
            return Response(
                png_bytes,
                mimetype='image/png',
                headers={'Cache-Control': 'public, max-age=86400'}
            )

        # Try rendering from alignment cache (get template from first sample)
        cache = get_alignment_cache()
        if cache and dataset in cache and session_id in cache[dataset]:
            # Find a sample of this pair_class to get template
            for sample_id, sample_data in cache[dataset][session_id].items():
                if sample_data.get('pair_class') == pair_class and 'target_points' in sample_data:
                    png_bytes = render_template_image_from_cache(
                        sample_data['target_points'],
                        pair_class
                    )
                    return Response(
                        png_bytes,
                        mimetype='image/png',
                        headers={'Cache-Control': 'public, max-age=86400'}
                    )

        # Fallback to placeholder
        svg_bytes = _create_placeholder_svg(
            f"Template for {pair_class} (no data in cache)",
            width=800, height=120
        )
        return Response(
            svg_bytes,
            mimetype='image/svg+xml',
            headers={'Cache-Control': 'public, max-age=86400'}
        )
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@labeler_bp.route('/image/<dataset>/<session_id>/<pair_class>/<sample_id>')
def api_image(dataset: str, session_id: str, pair_class: str, sample_id: str):
    """Serve sample PNG image from HDF5, cache, or render on-demand."""
    try:
        # Try HDF5 first
        png_bytes = get_image_from_hdf5(dataset, session_id, pair_class, sample_id)
        if png_bytes is not None:
            return Response(
                png_bytes,
                mimetype='image/png',
                headers={'Cache-Control': 'public, max-age=3600'}
            )

        # Try rendering from alignment cache
        cache = get_alignment_cache()
        if cache and dataset in cache and session_id in cache[dataset]:
            sample_data = cache[dataset][session_id].get(sample_id)
            if sample_data and 'aligned_points' in sample_data and 'target_points' in sample_data:
                png_bytes = render_sample_image_from_cache(
                    sample_data['target_points'],
                    sample_data['aligned_points'],
                    sample_id,
                    sample_data.get('cd', 0),
                    sample_data.get('tooth_class', pair_class),
                )
                return Response(
                    png_bytes,
                    mimetype='image/png',
                    headers={'Cache-Control': 'public, max-age=3600'}
                )

        # Fallback to placeholder
        svg_bytes = _create_placeholder_svg(
            f"Sample {sample_id} - not in cache",
            width=800, height=120
        )
        return Response(
            svg_bytes,
            mimetype='image/svg+xml',
            headers={'Cache-Control': 'public, max-age=3600'}
        )
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@labeler_bp.route('/grid/<dataset>/<session_id>/<pair_class>')
def api_grid_image(dataset: str, session_id: str, pair_class: str):
    """Serve grid PNG image showing all samples for a class."""
    try:
        grid_path = ANALYSIS_BASE / dataset / session_id / "figures" / f"alignment_{pair_class}.png"
        if not grid_path.exists():
            # Try pair version
            grid_path = ANALYSIS_BASE / dataset / session_id / "figures" / f"alignment_pair_{pair_class}.png"

        if not grid_path.exists():
            return jsonify({'error': 'Grid image not found'}), 404

        return send_file(
            grid_path,
            mimetype='image/png',
            max_age=3600
        )
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@labeler_bp.route('/annotate', methods=['POST'])
def api_annotate():
    """Save annotation for a sample.

    JSON body:
        dataset: Dataset name
        session: Session ID (or 'method' for legacy)
        sample_id: Sample ID
        status: 'passed' or 'failed'
        notes: Optional notes
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'No data provided'}), 400

        dataset = data.get('dataset')
        session_id = data.get('session') or data.get('method')
        sample_id = str(data.get('sample_id')) if data.get('sample_id') is not None else None
        status = data.get('status')
        notes = data.get('notes', '')

        if not all([dataset, session_id, sample_id, status]):
            return jsonify({'success': False, 'error': 'Missing required fields'}), 400

        if status not in ['passed', 'failed']:
            return jsonify({'success': False, 'error': 'Invalid status'}), 400

        store = get_annotation_store(dataset, session_id)
        store.set_sample(sample_id, status, notes)

        # Debug: log save location
        print(f"[Annotate] Saved {sample_id} as {status} to {store.path}")

        return jsonify({
            'success': True,
            'stats': store.get_stats(),
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@labeler_bp.route('/annotate/remove', methods=['POST'])
def api_annotate_remove():
    """Remove annotation for a sample.

    JSON body:
        dataset: Dataset name
        session: Session ID
        sample_id: Sample ID
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'No data provided'}), 400

        dataset = data.get('dataset')
        session_id = data.get('session') or data.get('method')
        sample_id = str(data.get('sample_id')) if data.get('sample_id') is not None else None

        if not all([dataset, session_id, sample_id]):
            return jsonify({'success': False, 'error': 'Missing required fields'}), 400

        store = get_annotation_store(dataset, session_id)
        store.remove_sample(sample_id)

        return jsonify({
            'success': True,
            'stats': store.get_stats(),
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@labeler_bp.route('/annotate/notes', methods=['POST'])
def api_annotate_notes():
    """Update notes for a sample.

    JSON body:
        dataset: Dataset name
        session: Session ID
        sample_id: Sample ID
        notes: Notes text
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'No data provided'}), 400

        dataset = data.get('dataset')
        session_id = data.get('session') or data.get('method')
        sample_id = str(data.get('sample_id')) if data.get('sample_id') is not None else None
        notes = data.get('notes', '')

        if not all([dataset, session_id, sample_id]):
            return jsonify({'success': False, 'error': 'Missing required fields'}), 400

        store = get_annotation_store(dataset, session_id)
        store.set_notes(sample_id, notes)

        return jsonify({
            'success': True,
            'notes': notes,
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@labeler_bp.route('/annotate/reset', methods=['POST'])
def api_annotate_reset():
    """Reset all annotations for a dataset/session combination.

    JSON body:
        dataset: Dataset name
        session: Session ID
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'No data provided'}), 400

        dataset = data.get('dataset')
        session_id = data.get('session') or data.get('method')

        if not all([dataset, session_id]):
            return jsonify({'success': False, 'error': 'Missing required fields'}), 400

        store = get_annotation_store(dataset, session_id)
        count = len(store.data['samples'])
        store.data['samples'] = {}
        store.save()

        # Clear from cache to ensure fresh state
        key = f"{dataset}/{session_id}"
        if key in _annotation_stores:
            del _annotation_stores[key]

        return jsonify({
            'success': True,
            'reset_count': count,
            'message': f'Reset {count} annotations',
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@labeler_bp.route('/export')
def api_export():
    """Export annotations as CSV or JSON.

    Query params:
        dataset: Dataset name (required)
        session: Session ID (required)
        format: 'csv' or 'json' (default: 'json')
    """
    try:
        dataset = request.args.get('dataset')
        session_id = request.args.get('session') or request.args.get('method')
        export_format = request.args.get('format', 'json')

        if not all([dataset, session_id]):
            return jsonify({'success': False, 'error': 'Missing required params'}), 400

        store = get_annotation_store(dataset, session_id)
        annotations = store.to_list()

        if export_format == 'csv':
            # Build CSV
            lines = ['sample_id,status,notes']
            for ann in annotations:
                notes = ann.get('notes', '').replace('"', '""')
                lines.append(f"{ann['sample_id']},{ann['status']},\"{notes}\"")
            content = '\n'.join(lines)
            return Response(
                content,
                mimetype='text/csv',
                headers={
                    'Content-Disposition': f'attachment; filename={dataset}_{session_id}_annotations.csv'
                }
            )
        else:
            return jsonify({
                'success': True,
                'dataset': dataset,
                'session': session_id,
                'annotations': annotations,
                'stats': store.get_stats(),
            })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@labeler_bp.route('/stats')
def api_stats():
    """Get annotation statistics for a dataset/session.

    Query params:
        dataset: Dataset name (required)
        session: Session ID (required)
    """
    try:
        dataset = request.args.get('dataset')
        session_id = request.args.get('session') or request.args.get('method')

        if not all([dataset, session_id]):
            return jsonify({'success': False, 'error': 'Missing required params'}), 400

        store = get_annotation_store(dataset, session_id)
        return jsonify({
            'success': True,
            'stats': store.get_stats(),
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500
