#!/usr/bin/env python3
"""
Flask server for tooth mesh alignment visualization.

Provides a web interface to:
- Upload tooth meshes (.obj, .ply, .stl) and align with any model
- Browse training dataset (HDF5) - see original vs aligned meshes
- Compare ICP alignment parameters
- Label alignment quality

Usage:
    python -m app.webapp.server [--port 5000] [--debug]
    ./run.sh webapp
"""

import os
import sys
import io
import json
import tempfile
from pathlib import Path
from typing import Optional
import h5py

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, render_template, request, jsonify, send_file
import numpy as np
import trimesh

from alignment.app.pipeline import AlignmentPipeline
from alignment.app.pipeline.align_mesh import (
    parse_model_type_from_session,
    get_display_name,
    MODEL_DISPLAY_NAMES,
    SESSION_SUFFIX_TO_MODEL_TYPE,
)
from alignment.app.labeler_api import labeler_bp
from alignment.app.icp_compare_api import icp_compare_bp
from alignment.app.inspect_api import inspect_bp

# Initialize Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max upload
app.config['TEMPLATES_AUTO_RELOAD'] = True  # Auto-reload templates on change

# Cache-busting timestamp
import time
STARTUP_TIMESTAMP = int(time.time())

@app.context_processor
def inject_timestamp():
    """Inject timestamp for cache busting."""
    return {'TIMESTAMP': STARTUP_TIMESTAMP}

@app.after_request
def add_header(response):
    """Disable caching for HTML pages during development."""
    if 'text/html' in response.content_type:
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
    return response

# Dataset paths
PROCESSED_DATASET_PATH = PROJECT_ROOT / "instance" / "datasets" / "base" / "3dteethseg_aligned" / "default_dataset.hdf5"
RAW_DATASET_PATH = PROJECT_ROOT / "instance" / "datasets" / "base" / "3dteethseg_unprocessed" / "tooth_instances_sampled_15k_points.hdf5"

# Cache directory
CACHE_DIR = PROJECT_ROOT / 'instance' / 'temp' / 'caches'
CACHE_DIR.mkdir(parents=True, exist_ok=True)
STEMS_CACHE_FILE = CACHE_DIR / 'stems_cache.json'

# Sessions directory
SESSIONS_DIR = PROJECT_ROOT / 'instance' / 'sessions'

# Stems cache (loaded lazily)
_stems_cache = None

def get_stems_cache():
    """Get or build stems cache from processed dataset."""
    global _stems_cache
    if _stems_cache is not None:
        return _stems_cache

    if STEMS_CACHE_FILE.exists():
        with open(STEMS_CACHE_FILE, 'r') as f:
            _stems_cache = json.load(f)
            print(f"Loaded stems cache from {STEMS_CACHE_FILE}: {len(_stems_cache)} tooth types", flush=True)
            return _stems_cache

    print(f"Building stems cache (saving to {STEMS_CACHE_FILE})...")
    _stems_cache = {}

    with h5py.File(PROCESSED_DATASET_PATH, 'r') as f:
        for person_idx in f['data'].keys():
            for tooth_idx in f[f'data/{person_idx}'].keys():
                if not tooth_idx.isdigit():
                    continue
                sample = f[f'data/{person_idx}/{tooth_idx}']
                tooth_class = str(sample.attrs.get('tooth_class', ''))
                stem = sample.attrs.get('person_stem', '')
                if isinstance(stem, bytes):
                    stem = stem.decode()
                if tooth_class and stem:
                    if tooth_class not in _stems_cache:
                        _stems_cache[tooth_class] = []
                    if stem not in _stems_cache[tooth_class]:
                        _stems_cache[tooth_class].append(stem)

    for tc in _stems_cache:
        _stems_cache[tc].sort()

    with open(STEMS_CACHE_FILE, 'w') as f:
        json.dump(_stems_cache, f)
    print(f"Built stems cache: {len(_stems_cache)} tooth types")

    return _stems_cache


# ============== .env Configuration ==============

def _load_available_models():
    """Load available models from webapp config or auto-discover sessions."""
    from alignment.config_loader import cfg
    config_models = cfg.webapp.get('available_models', None)

    # Environment variable overrides file
    env_var = os.environ.get('AVAILABLE_MODELS', '').strip()
    if env_var:
        config_models = [s.strip() for s in env_var.split(',') if s.strip()]

    if config_models:
        return config_models

    # Auto-discover: all session folders with checkpoints or classical data
    if not SESSIONS_DIR.exists():
        return []

    sessions = []
    for session_dir in sorted(SESSIONS_DIR.iterdir(), reverse=True):
        if not session_dir.is_dir() or not session_dir.name[0].isdigit():
            continue
        # Include if it has checkpoints or is a classical model with data/
        has_checkpoints = (session_dir / 'checkpoints').exists() and \
            any((session_dir / 'checkpoints').glob('*.pt'))
        has_data = (session_dir / 'data').exists()
        if has_checkpoints or has_data:
            sessions.append(session_dir.name)

    return sessions


# Cached available models list
_available_models = None

def get_available_models():
    """Get list of available model session names."""
    global _available_models
    if _available_models is None:
        _available_models = _load_available_models()
    return _available_models


# Global pipeline (lazy loaded)
_pipeline: Optional[AlignmentPipeline] = None
_current_session: Optional[str] = None


def get_pipeline(session: str = None) -> AlignmentPipeline:
    """Get or create the alignment pipeline. Optionally switch to a different session."""
    global _pipeline, _current_session

    if session and session != _current_session:
        print(f"Loading model from session: {session}")
        _pipeline = AlignmentPipeline(session=session)
        _current_session = session
    elif _pipeline is None:
        # Default: use first available model
        available = get_available_models()
        if available:
            print(f"Loading default model: {available[0]}")
            _pipeline = AlignmentPipeline(session=available[0])
            _current_session = available[0]
        else:
            print("Loading alignment model (auto-discover)...")
            _pipeline = AlignmentPipeline()
            if _pipeline.session_dir:
                _current_session = _pipeline.session_dir.name

    return _pipeline


def mesh_to_json(mesh: trimesh.Trimesh) -> dict:
    """Convert trimesh to JSON-serializable format for Three.js."""
    vertices = mesh.vertices.flatten().tolist()

    if hasattr(mesh, 'faces') and len(mesh.faces) > 0:
        faces = mesh.faces.flatten().tolist()
    else:
        faces = []

    if hasattr(mesh, 'vertex_normals'):
        normals = mesh.vertex_normals.flatten().tolist()
    else:
        normals = []

    return {
        'vertices': vertices,
        'faces': faces,
        'normals': normals,
    }


def points_to_json(points: np.ndarray) -> dict:
    """Convert point cloud to JSON format."""
    return {
        'vertices': points.flatten().tolist(),
        'faces': [],
        'normals': [],
    }


# Register blueprints
app.register_blueprint(labeler_bp)
app.register_blueprint(icp_compare_bp)
app.register_blueprint(inspect_bp)


@app.route('/')
def splash():
    """Serve the splash/landing page."""
    return render_template('splash.html')


@app.route('/process-mesh')
def process_mesh():
    """Serve the 3D mesh viewer page."""
    return render_template('index.html')


@app.route('/labeler')
def labeler():
    """Serve the alignment quality labeler page."""
    return render_template('labeler.html')


@app.route('/icp-compare')
def icp_compare():
    """Serve the ICP comparison tool page."""
    return render_template('icp_compare.html')


@app.route('/models')
def models_dashboard():
    """Serve the model selection dashboard."""
    return render_template('models.html')


@app.route('/inspect')
def inspect():
    """Serve the alignment inspection page with 3D viewer."""
    return render_template('inspect.html')


# ============== Model Selection API ==============

@app.route('/api/models')
def list_models():
    """List available models from .env config or auto-discovery."""
    try:
        available = get_available_models()
        models = []

        for session_name in available:
            model_type = parse_model_type_from_session(session_name)
            display_name = get_display_name(model_type)

            # Check if checkpoint exists
            session_dir = SESSIONS_DIR / session_name
            has_checkpoint = False
            if session_dir.exists():
                ckpt_dir = session_dir / 'checkpoints'
                has_checkpoint = ckpt_dir.exists() and any(ckpt_dir.glob('*.pt'))

            models.append({
                'session': session_name,
                'model_type': model_type,
                'display_name': display_name,
                'has_checkpoint': has_checkpoint,
            })

        return jsonify({
            'success': True,
            'models': models,
            'current': _current_session,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/model/load', methods=['POST'])
def load_model():
    """Load a specific model by session name."""
    global _pipeline, _current_session
    try:
        data = request.get_json()
        session = data.get('session', '')

        if not session:
            return jsonify({'error': 'No session specified'}), 400

        # Validate session exists
        session_dir = SESSIONS_DIR / session
        if not session_dir.exists():
            return jsonify({'error': f'Session not found: {session}'}), 404

        # Load the model
        _pipeline = AlignmentPipeline(session=session)
        _current_session = session

        model_type = _pipeline.model_type
        return jsonify({
            'success': True,
            'session': session,
            'model_type': model_type,
            'display_name': get_display_name(model_type),
            'global_scale': _pipeline.global_scale,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/models/dashboard')
def models_dashboard_api():
    """Full session list for the dashboard, with training metrics."""
    try:
        import yaml

        enabled = set(get_available_models())
        sessions = []

        if SESSIONS_DIR.exists():
            for session_dir in sorted(SESSIONS_DIR.iterdir()):
                if not session_dir.is_dir() or not session_dir.name[0].isdigit():
                    continue

                name = session_dir.name
                model_type = parse_model_type_from_session(name)
                display_name = get_display_name(model_type)

                # Count checkpoints
                ckpt_dir = session_dir / 'checkpoints'
                n_ckpts = len(list(ckpt_dir.glob('*.pt'))) if ckpt_dir.exists() else 0

                # Read summary.json for training metrics
                summary = {}
                summary_path = session_dir / 'summary.json'
                if summary_path.exists():
                    with open(summary_path) as f:
                        summary = json.load(f)

                sessions.append({
                    'name': name,
                    'model_type': model_type,
                    'display_name': display_name,
                    'checkpoints': n_ckpts,
                    'total_steps': summary.get('total_steps'),
                    'val_samples': summary.get('val_samples'),
                    'training_time': summary.get('training_time_sec'),
                    'final_cd_target': summary.get('final_train_cd_target'),
                    'final_cd_template': summary.get('final_train_cd_template'),
                })

        return jsonify({
            'success': True,
            'sessions': sessions,
            'enabled': list(enabled),
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/models/save', methods=['POST'])
def save_model_selection():
    """Save selected models to webapp.json config."""
    global _available_models
    try:
        data = request.get_json()
        models = data.get('available_models', [])

        config_path = PROJECT_ROOT / 'instance' / 'config' / 'webapp.json'
        config_path.parent.mkdir(parents=True, exist_ok=True)

        with open(config_path, 'w') as f:
            json.dump({'available_models': models}, f, indent=4)

        # Reset cache so changes take effect
        _available_models = None

        return jsonify({'success': True, 'saved': len(models)})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# ============== Alignment API ==============

@app.route('/api/align', methods=['POST'])
def align_mesh():
    """Align uploaded mesh and return both original and aligned geometries."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    # Get optional tooth number and model session
    tooth_num = request.form.get('tooth_num', None)
    model_session = request.form.get('model_session', None)

    try:
        # Load mesh directly from file stream
        suffix = Path(file.filename).suffix.lower()
        file_data = file.read()

        mesh = trimesh.load(
            io.BytesIO(file_data),
            file_type=suffix.lstrip('.'),
            process=False
        )

        # Get pipeline (switch model if requested)
        pipeline = get_pipeline(session=model_session)
        result = pipeline.align_mesh(mesh, tooth_num=tooth_num)

        # Prepare response
        response = {
            'success': True,
            'original': mesh_to_json(mesh),
            'aligned': mesh_to_json(result.mesh) if result.mesh else points_to_json(result.points),
            'transform': {
                'quaternion': result.quaternion.tolist() if result.quaternion is not None else None,
                'translation': result.translation.tolist() if result.translation is not None else None,
                'final_transform': result.final_transform.tolist(),
                'preprocess_transform': result.preprocess_transform.tolist() if result.preprocess_transform is not None else None,
                'alignment_transform': result.alignment_transform.tolist() if result.alignment_transform is not None else None,
            },
            'stats': {
                'num_vertices': len(mesh.vertices),
                'num_faces': len(mesh.faces) if hasattr(mesh, 'faces') else 0,
            },
            'pipeline': {
                'global_scale': pipeline.global_scale,
                'model_type': pipeline.model_type,
                'display_name': get_display_name(pipeline.model_type),
            },
            'metrics': {
                'cd_template': result.cd_template * 1000 if result.cd_template is not None else None,
            }
        }

        return jsonify(response)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/export', methods=['POST'])
def export_aligned():
    """Export aligned mesh to file format."""
    data = request.json
    if not data or 'vertices' not in data:
        return jsonify({'error': 'No mesh data provided'}), 400

    vertices = np.array(data['vertices']).reshape(-1, 3)

    if data.get('faces'):
        faces = np.array(data['faces']).reshape(-1, 3)
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    else:
        mesh = trimesh.points.PointCloud(vertices)

    format_type = data.get('format', 'obj')

    with tempfile.NamedTemporaryFile(suffix=f'.{format_type}', delete=False) as f:
        mesh.export(f.name)
        return send_file(
            f.name,
            as_attachment=True,
            download_name=f'aligned_mesh.{format_type}'
        )


@app.route('/api/status')
def status():
    """Check if the pipeline is ready."""
    try:
        pipeline = get_pipeline()
        processed_exists = PROCESSED_DATASET_PATH.exists()
        raw_exists = RAW_DATASET_PATH.exists()
        return jsonify({
            'ready': True,
            'device': str(pipeline.device),
            'global_scale': pipeline.global_scale,
            'model_type': pipeline.model_type,
            'display_name': get_display_name(pipeline.model_type),
            'processed_dataset': processed_exists,
            'raw_dataset': raw_exists,
        })
    except Exception as e:
        return jsonify({
            'ready': False,
            'error': str(e),
        })


# ============== Dataset Viewer API ==============

_processed_file: Optional[h5py.File] = None
_raw_file: Optional[h5py.File] = None

def get_processed_dataset():
    """Get or open the processed/aligned HDF5 dataset file."""
    global _processed_file
    if _processed_file is None:
        if not PROCESSED_DATASET_PATH.exists():
            raise FileNotFoundError(f"Processed dataset not found: {PROCESSED_DATASET_PATH}")
        _processed_file = h5py.File(str(PROCESSED_DATASET_PATH), 'r')
    return _processed_file


def get_raw_dataset():
    """Get or open the raw/initial HDF5 dataset file."""
    global _raw_file
    if _raw_file is None:
        if not RAW_DATASET_PATH.exists():
            raise FileNotFoundError(f"Raw dataset not found: {RAW_DATASET_PATH}")
        _raw_file = h5py.File(str(RAW_DATASET_PATH), 'r')
    return _raw_file


@app.route('/api/dataset/info')
def dataset_info():
    """Get dataset overview information."""
    try:
        f = get_processed_dataset()

        tooth_types = sorted(f['data'].keys(), key=lambda x: int(x))
        total_samples = sum(len(f[f'data/{t}']) for t in tooth_types)

        return jsonify({
            'success': True,
            'total_samples': total_samples,
            'num_tooth_types': len(tooth_types),
            'tooth_types': tooth_types[:50],
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/dataset/samples')
def dataset_samples():
    """List samples with pagination."""
    try:
        f = get_processed_dataset()

        offset = int(request.args.get('offset', 0))
        limit = int(request.args.get('limit', 20))
        tooth_filter = request.args.get('tooth', None)

        samples = []
        count = 0

        tooth_types = sorted(f['data'].keys(), key=lambda x: int(x))
        if tooth_filter:
            tooth_types = [t for t in tooth_types if t == tooth_filter]

        for tooth_type in tooth_types:
            for sample_id in sorted(f[f'data/{tooth_type}'].keys(), key=lambda x: int(x)):
                if count >= offset and len(samples) < limit:
                    sample_path = f'data/{tooth_type}/{sample_id}'
                    meta = dict(f[f'{sample_path}/metadata/processed'].attrs)
                    samples.append({
                        'tooth_type': tooth_type,
                        'sample_id': sample_id,
                        'path': sample_path,
                        'num_vertices': int(meta.get('num_vertices', 0)),
                        'num_faces': int(meta.get('num_faces', 0)),
                    })
                count += 1
                if len(samples) >= limit:
                    break
            if len(samples) >= limit:
                break

        return jsonify({
            'success': True,
            'samples': samples,
            'total': count,
            'offset': offset,
            'limit': limit,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


def _build_processed_index():
    """Build index mapping (tooth_class, stem) -> (person_idx, tooth_idx)."""
    f = get_processed_dataset()
    index = {}
    for person_idx in f['data'].keys():
        for tooth_idx in f[f'data/{person_idx}'].keys():
            sample = f[f'data/{person_idx}/{tooth_idx}']
            tooth_class = sample.attrs.get('tooth_class', '')
            stem = sample.attrs.get('person_stem', '')
            if tooth_class and stem:
                index[(str(tooth_class), stem)] = (person_idx, tooth_idx)
    return index

_processed_index = None

def get_processed_index():
    global _processed_index
    if _processed_index is None:
        _processed_index = _build_processed_index()
    return _processed_index


@app.route('/api/processed/stems/<tooth_class>')
def processed_stems(tooth_class):
    """List all stems for a tooth class in processed dataset (uses cache)."""
    try:
        cache = get_stems_cache()
        stems = cache.get(tooth_class, [])
        return jsonify({
            'success': True,
            'tooth_class': tooth_class,
            'stems': stems,
            'count': len(stems),
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/processed/sample/<tooth_class>/<stem>')
def processed_sample(tooth_class, stem):
    """Get a sample from processed dataset by tooth_class and stem."""
    try:
        index = get_processed_index()
        key = (tooth_class, stem)
        if key not in index:
            return jsonify({'error': f'Sample {tooth_class}/{stem} not found'}), 404

        person_idx, tooth_idx = index[key]
        f = get_processed_dataset()
        sample = f[f'data/{person_idx}/{tooth_idx}']

        vertices = sample['vertices'][:].astype(np.float32)
        faces = sample['faces'][:].astype(np.int32)

        return jsonify({
            'success': True,
            'tooth_class': tooth_class,
            'stem': stem,
            'person_idx': person_idx,
            'tooth_idx': tooth_idx,
            'vertices': vertices.flatten().tolist(),
            'faces': faces.flatten().tolist(),
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/dataset/sample/<tooth_type>/<sample_id>')
def dataset_sample(tooth_type, sample_id):
    """Get a specific sample with original and processed mesh."""
    try:
        f = get_processed_dataset()
        sample_path = f'data/{tooth_type}/{sample_id}'

        if sample_path not in f:
            return jsonify({'error': 'Sample not found'}), 404

        sample = f[sample_path]

        vertices_processed = sample['vertices'][:].astype(np.float32)
        faces = sample['faces'][:].astype(np.int32)
        transform_matrix = sample['transformation_matrix'][:].astype(np.float64)

        T_inv = np.linalg.inv(transform_matrix)

        ones = np.ones((len(vertices_processed), 1), dtype=np.float32)
        vertices_h = np.hstack([vertices_processed, ones])
        vertices_original = (T_inv @ vertices_h.T).T[:, :3].astype(np.float32)

        meta_original = dict(sample['metadata/original'].attrs)
        meta_processed = dict(sample['metadata/processed'].attrs)

        return jsonify({
            'success': True,
            'tooth_type': tooth_type,
            'sample_id': sample_id,
            'original': {
                'vertices': vertices_original.flatten().tolist(),
                'faces': faces.flatten().tolist(),
                'metadata': {k: float(v) if isinstance(v, (np.floating, float)) else int(v)
                            for k, v in meta_original.items()},
            },
            'processed': {
                'vertices': vertices_processed.flatten().tolist(),
                'faces': faces.flatten().tolist(),
                'metadata': {k: float(v) if isinstance(v, (np.floating, float)) else int(v)
                            for k, v in meta_processed.items()},
            },
            'transform': {
                'matrix': transform_matrix.tolist(),
            }
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/dataset/random')
def dataset_random():
    """Get a random sample from the dataset."""
    try:
        f = get_processed_dataset()

        tooth_types = list(f['data'].keys())
        tooth_type = np.random.choice(tooth_types)
        sample_ids = list(f[f'data/{tooth_type}'].keys())
        sample_id = np.random.choice(sample_ids)

        return dataset_sample(tooth_type, sample_id)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/dataset/templates')
def dataset_templates():
    """List all alignment templates."""
    try:
        f = get_processed_dataset()
        templates = []

        template_group = f['alignment_templates/0']
        for template_id in sorted(template_group.keys(), key=lambda x: int(x)):
            t = template_group[template_id]
            templates.append({
                'id': template_id,
                'tooth_class': t.attrs.get('tooth_class', ''),
                'pair_class': t.attrs.get('pair_class', ''),
                'person_stem': t.attrs.get('person_stem', ''),
                'num_vertices': len(t['vertices']),
                'num_faces': len(t['faces']),
            })

        return jsonify({
            'success': True,
            'templates': templates,
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/dataset/template/<template_id>')
def dataset_template(template_id):
    """Get a specific alignment template mesh."""
    try:
        f = get_processed_dataset()
        template_path = f'alignment_templates/0/{template_id}'

        if template_path not in f:
            return jsonify({'error': 'Template not found'}), 404

        template = f[template_path]

        vertices = template['vertices'][:].astype(np.float32)
        faces = template['faces'][:].astype(np.int32)

        meta = {
            'tooth_class': template.attrs.get('tooth_class', ''),
            'pair_class': template.attrs.get('pair_class', ''),
            'person_stem': template.attrs.get('person_stem', ''),
        }

        meta['centroid_x'] = float(vertices[:, 0].mean())
        meta['centroid_y'] = float(vertices[:, 1].mean())
        meta['centroid_z'] = float(vertices[:, 2].mean())
        meta['num_vertices'] = len(vertices)
        meta['num_faces'] = len(faces)

        return jsonify({
            'success': True,
            'template_id': template_id,
            'vertices': vertices.flatten().tolist(),
            'faces': faces.flatten().tolist(),
            'metadata': meta,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/dataset/sample_with_template/<tooth_type>/<sample_id>')
def dataset_sample_with_template(tooth_type, sample_id):
    """Get a sample along with its corresponding alignment template."""
    try:
        f = get_processed_dataset()
        sample_path = f'data/{tooth_type}/{sample_id}'

        if sample_path not in f:
            return jsonify({'error': 'Sample not found'}), 404

        sample = f[sample_path]

        vertices_processed = sample['vertices'][:].astype(np.float32)
        faces = sample['faces'][:].astype(np.int32)
        meta_processed = dict(sample['metadata/processed'].attrs)

        template_idx = int(tooth_type) % 7
        template_path = f'alignment_templates/0/{template_idx}'

        template = f[template_path]
        template_vertices = template['vertices'][:].astype(np.float32)
        template_faces = template['faces'][:].astype(np.int32)
        template_meta = {
            'tooth_class': template.attrs.get('tooth_class', ''),
            'pair_class': template.attrs.get('pair_class', ''),
        }

        return jsonify({
            'success': True,
            'tooth_type': tooth_type,
            'sample_id': sample_id,
            'sample': {
                'vertices': vertices_processed.flatten().tolist(),
                'faces': faces.flatten().tolist(),
                'metadata': {k: float(v) if isinstance(v, (np.floating, float)) else int(v)
                            for k, v in meta_processed.items()},
            },
            'template': {
                'id': template_idx,
                'vertices': template_vertices.flatten().tolist(),
                'faces': template_faces.flatten().tolist(),
                'metadata': template_meta,
            }
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


# ============== Raw Dataset API ==============

@app.route('/api/raw/info')
def raw_info():
    """Get raw dataset overview."""
    try:
        f = get_raw_dataset()
        tooth_types = sorted(f.keys(), key=lambda x: int(x))
        total_samples = sum(len(f[t]) for t in tooth_types)

        return jsonify({
            'success': True,
            'total_samples': total_samples,
            'num_tooth_types': len(tooth_types),
            'tooth_types': tooth_types[:50],
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/raw/samples/<tooth_type>')
def raw_samples(tooth_type):
    """List raw samples for a tooth type."""
    try:
        f = get_raw_dataset()
        if tooth_type not in f:
            return jsonify({'error': 'Tooth type not found'}), 404

        samples = []
        for stem in sorted(f[tooth_type].keys()):
            sample = f[f'{tooth_type}/{stem}']
            samples.append({
                'tooth_type': tooth_type,
                'stem': stem,
                'num_vertices': len(sample['vertices']),
                'num_faces': len(sample['faces']),
            })

        return jsonify({
            'success': True,
            'tooth_type': tooth_type,
            'samples': samples,
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/raw/sample/<tooth_type>/<stem>')
def raw_sample(tooth_type, stem):
    """Get a specific raw sample mesh."""
    try:
        f = get_raw_dataset()
        sample_path = f'{tooth_type}/{stem}'

        if sample_path not in f:
            return jsonify({'error': 'Sample not found'}), 404

        sample = f[sample_path]
        vertices = sample['vertices'][:].astype(np.float32)
        faces = sample['faces'][:].astype(np.int32)

        tooth_num = int(tooth_type)
        needs_mirror = (21 <= tooth_num <= 28) or (31 <= tooth_num <= 38)

        return jsonify({
            'success': True,
            'tooth_type': tooth_type,
            'stem': stem,
            'vertices': vertices.flatten().tolist(),
            'faces': faces.flatten().tolist(),
            'needs_mirror': needs_mirror,
            'metadata': {
                'num_vertices': len(vertices),
                'num_faces': len(faces),
                'centroid_x': float(vertices[:, 0].mean()),
                'centroid_y': float(vertices[:, 1].mean()),
                'centroid_z': float(vertices[:, 2].mean()),
            }
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/raw/random')
def raw_random():
    """Get a random raw sample."""
    try:
        f = get_raw_dataset()
        tooth_types = list(f.keys())
        tooth_type = np.random.choice(tooth_types)
        stems = list(f[tooth_type].keys())
        stem = np.random.choice(stems)

        return raw_sample(tooth_type, stem)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# ============== Pipeline Visualization API ==============

@app.route('/api/pipeline/process/<tooth_type>/<stem>')
def pipeline_process(tooth_type, stem):
    """Process a raw sample through the full alignment pipeline.

    Returns all stages: raw, preprocessed, aligned.
    """
    try:
        f = get_raw_dataset()
        sample_path = f'{tooth_type}/{stem}'

        if sample_path not in f:
            return jsonify({'error': 'Sample not found'}), 404

        sample = f[sample_path]
        raw_vertices = sample['vertices'][:].astype(np.float32)
        faces = sample['faces'][:].astype(np.int32)

        if 'sampled_points_15k' in sample:
            raw_points = sample['sampled_points_15k'][:].astype(np.float32)
        else:
            mesh = trimesh.Trimesh(vertices=raw_vertices, faces=faces)
            raw_points, _ = trimesh.sample.sample_surface(mesh, 15000)
            raw_points = raw_points.astype(np.float32)

        pipeline = get_pipeline()

        tooth_num = int(tooth_type)
        is_left = (21 <= tooth_num <= 28) or (31 <= tooth_num <= 38)

        # === Stage 1: Raw ===
        raw_data = {
            'vertices': raw_vertices.flatten().tolist(),
            'points': raw_points.flatten().tolist(),
            'faces': faces.flatten().tolist(),
        }

        # === Stage 2: Preprocessed (center + scale + flip) ===
        from alignment.utils.preprocessing import normalize_point_cloud, apply_sagittal_flip

        preprocessed_points, preprocess_T = normalize_point_cloud(raw_points, pipeline.global_scale)

        if is_left:
            preprocessed_points, preprocess_T = apply_sagittal_flip(preprocessed_points, preprocess_T)

        ones = np.ones((len(raw_vertices), 1), dtype=np.float32)
        verts_h = np.hstack([raw_vertices, ones])
        preprocessed_vertices = (preprocess_T @ verts_h.T).T[:, :3].astype(np.float32)

        preprocessed_data = {
            'vertices': preprocessed_vertices.flatten().tolist(),
            'points': preprocessed_points.flatten().tolist(),
            'faces': faces.flatten().tolist(),
        }

        # === Stage 3: Aligned (run through pipeline) ===
        result = pipeline.align_points(raw_points, tooth_num=str(tooth_type))

        # Apply final transform to mesh vertices for display
        ones_v = np.ones((len(raw_vertices), 1), dtype=np.float32)
        v_h = np.hstack([raw_vertices, ones_v])
        aligned_vertices = (result.final_transform @ v_h.T).T[:, :3].astype(np.float32)

        aligned_data = {
            'vertices': aligned_vertices.flatten().tolist(),
            'points': result.points.flatten().tolist(),
            'faces': faces.flatten().tolist(),
        }

        return jsonify({
            'success': True,
            'tooth_type': tooth_type,
            'stem': stem,
            'is_left': is_left,
            'raw': raw_data,
            'preprocessed': preprocessed_data,
            'aligned': aligned_data,
            'transforms': {
                'preprocess': preprocess_T.tolist(),
                'alignment': result.alignment_transform.tolist() if result.alignment_transform is not None else None,
                'final': result.final_transform.tolist(),
                'quaternion': result.quaternion.tolist() if result.quaternion is not None else None,
                'translation': result.translation.tolist() if result.translation is not None else None,
            },
            'metadata': {
                'num_vertices': len(raw_vertices),
                'num_faces': len(faces),
                'global_scale': pipeline.global_scale,
                'model_type': pipeline.model_type,
                'display_name': get_display_name(pipeline.model_type),
            },
            'metrics': {
                'cd_template': result.cd_template * 1000 if result.cd_template is not None else None,
            }
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/pipeline/random')
def pipeline_random():
    """Process a random sample through the pipeline."""
    try:
        f = get_raw_dataset()

        requested_type = request.args.get('tooth_type', None)

        if requested_type and requested_type in f:
            tooth_type = requested_type
        else:
            upper_teeth = [str(t) for t in list(range(11, 18)) + list(range(21, 28))]
            available = [t for t in upper_teeth if t in f]

            if not available:
                available = list(f.keys())

            tooth_type = np.random.choice(available)

        stems = list(f[tooth_type].keys())
        stem = np.random.choice(stems)

        return pipeline_process(tooth_type, stem)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# ============== Checkpoint API (legacy, kept for backward compat) ==============

@app.route('/api/checkpoints')
def list_checkpoints():
    """List all available training sessions and their checkpoints."""
    try:
        sessions = []

        if not SESSIONS_DIR.exists():
            return jsonify({'success': True, 'sessions': [], 'current': None})

        for session_dir in sorted(SESSIONS_DIR.iterdir(), reverse=True):
            if not session_dir.is_dir():
                continue

            checkpoint_dir = session_dir / 'checkpoints'
            if not checkpoint_dir.exists():
                continue

            pt_files = sorted(checkpoint_dir.glob('*.pt'))
            if not pt_files:
                continue

            name = session_dir.name
            data_pct = None
            if '_data_' in name and '_pct' in name:
                try:
                    data_pct = int(name.split('_data_')[1].split('_pct')[0])
                except (ValueError, IndexError):
                    pass

            model_type = parse_model_type_from_session(name)

            sessions.append({
                'name': name,
                'data_pct': data_pct,
                'model_type': model_type,
                'display_name': get_display_name(model_type),
                'checkpoints': [f.name for f in pt_files],
                'count': len(pt_files),
                'latest': pt_files[-1].name if pt_files else None,
            })

        return jsonify({
            'success': True,
            'sessions': sessions,
            'current': str(get_pipeline().checkpoint_path) if _pipeline and _pipeline.checkpoint_path else None,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/checkpoint/<path:name>')
def checkpoint_info(name):
    """Get detailed info about a specific checkpoint."""
    try:
        import torch
        import yaml

        if name == 'auto:latest':
            for session_dir in sorted(SESSIONS_DIR.iterdir(), reverse=True):
                if session_dir.is_dir():
                    checkpoint_dir = session_dir / 'checkpoints'
                    if checkpoint_dir.exists():
                        pt_files = sorted(checkpoint_dir.glob('step_*.pt'),
                                          key=lambda p: int(p.stem.split('_')[1]),
                                          reverse=True)
                        if pt_files:
                            pt_file = pt_files[0]
                            session_dir = session_dir
                            break
            else:
                return jsonify({'error': 'No checkpoint found'}), 404
        elif '/' in name:
            session_name, file_name = name.split('/', 1)
            session_dir = SESSIONS_DIR / session_name
            pt_file = session_dir / 'checkpoints' / file_name
        else:
            session_dir = SESSIONS_DIR / name
            checkpoint_dir = session_dir / 'checkpoints'
            pt_files = sorted(checkpoint_dir.glob('step_*.pt'),
                              key=lambda p: int(p.stem.split('_')[1]),
                              reverse=True)
            pt_file = pt_files[0] if pt_files else None

        if not pt_file or not pt_file.exists():
            return jsonify({'error': f'Checkpoint not found: {pt_file}'}), 404

        ckpt = torch.load(str(pt_file), map_location='cpu', weights_only=False)

        info = {
            'name': name,
            'path': str(pt_file),
            'step': ckpt.get('step', 'N/A'),
            'val_loss': float(ckpt.get('val_loss', 0)) if ckpt.get('val_loss') else None,
            'train_loss': float(ckpt.get('train_loss', 0)) if ckpt.get('train_loss') else None,
            'global_scale': ckpt.get('global_scale', 0.08075978808631606),
        }

        config_yaml = session_dir / 'config.yaml'
        if config_yaml.exists():
            with open(config_yaml, 'r') as f:
                info['config'] = yaml.safe_load(f)

        checkpoint_dir = session_dir / 'checkpoints'
        checkpoints = []
        for ckpt_file in sorted(checkpoint_dir.glob('step_*.pt')):
            checkpoints.append(ckpt_file.name)
        info['available_checkpoints'] = checkpoints

        return jsonify({
            'success': True,
            'checkpoint': info,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/checkpoint/load/<path:name>', methods=['POST'])
def load_checkpoint(name):
    """Load a specific checkpoint into the pipeline (legacy endpoint)."""
    global _pipeline, _current_session
    try:
        if name == 'auto:latest':
            for session_dir in sorted(SESSIONS_DIR.iterdir(), reverse=True):
                if session_dir.is_dir():
                    checkpoint_dir = session_dir / 'checkpoints'
                    if checkpoint_dir.exists():
                        pt_files = sorted(checkpoint_dir.glob('step_*.pt'),
                                          key=lambda p: int(p.stem.split('_')[1]),
                                          reverse=True)
                        if pt_files:
                            checkpoint_path = pt_files[0]
                            break
            else:
                return jsonify({'error': 'No checkpoint found'}), 404
        elif '/' in name:
            session_name, file_name = name.split('/', 1)
            checkpoint_path = SESSIONS_DIR / session_name / 'checkpoints' / file_name
        else:
            session_dir = SESSIONS_DIR / name
            checkpoint_dir = session_dir / 'checkpoints'
            pt_files = sorted(checkpoint_dir.glob('step_*.pt'),
                              key=lambda p: int(p.stem.split('_')[1]),
                              reverse=True)
            checkpoint_path = pt_files[0] if pt_files else None

        if not checkpoint_path or not checkpoint_path.exists():
            return jsonify({'error': f'Checkpoint not found: {checkpoint_path}'}), 404

        # Reinitialize pipeline with new checkpoint
        _pipeline = AlignmentPipeline(checkpoint=str(checkpoint_path))
        _current_session = _pipeline.session_dir.name

        return jsonify({
            'success': True,
            'loaded': str(checkpoint_path.relative_to(SESSIONS_DIR)),
            'global_scale': _pipeline.global_scale,
            'model_type': _pipeline.model_type,
            'display_name': get_display_name(_pipeline.model_type),
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


# ============== Export API ==============

@app.route('/api/export/obj', methods=['POST'])
def export_obj():
    """Export mesh data as OBJ file."""
    try:
        data = request.json
        if not data or 'vertices' not in data:
            return jsonify({'error': 'No mesh data provided'}), 400

        vertices = np.array(data['vertices']).reshape(-1, 3)
        faces = np.array(data.get('faces', [])).reshape(-1, 3) if data.get('faces') else None

        if faces is not None and len(faces) > 0:
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        else:
            mesh = trimesh.points.PointCloud(vertices)

        filename = data.get('filename', 'aligned_mesh.obj')
        if not filename.endswith('.obj'):
            filename += '.obj'

        with tempfile.NamedTemporaryFile(suffix='.obj', delete=False) as f:
            mesh.export(f.name, file_type='obj')
            return send_file(
                f.name,
                as_attachment=True,
                download_name=filename
            )
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


# ============== Data Listing API ==============

@app.route('/api/data/tooth_types')
def list_tooth_types():
    """List all available tooth types from raw dataset."""
    try:
        f = get_raw_dataset()
        tooth_types = sorted(f.keys(), key=lambda x: int(x))

        result = []
        for t in tooth_types:
            num = int(t)
            count = len(f[t])
            result.append({
                'type': t,
                'count': count,
                'is_upper': 10 <= num <= 28,
                'is_left': 20 <= num <= 28 or 30 <= num <= 38,
            })

        return jsonify({
            'success': True,
            'tooth_types': result,
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/data/stems/<tooth_type>')
def list_stems(tooth_type):
    """List all stems (samples) for a tooth type from RAW dataset."""
    try:
        f = get_raw_dataset()
        if tooth_type not in f:
            return jsonify({'error': 'Tooth type not found'}), 404

        stems = sorted(list(f[tooth_type].keys()))
        return jsonify({
            'success': True,
            'tooth_type': tooth_type,
            'stems': stems,
            'total': len(stems),
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# ============== Settings API ==============
_settings_cache = {'display': {}, 'camera': {}}


@app.route('/api/settings')
def get_settings():
    """Get all saved settings (in-memory)."""
    return jsonify(_settings_cache)


@app.route('/api/settings/display', methods=['POST'])
def save_display_settings():
    """Save display settings (in-memory)."""
    try:
        _settings_cache['display'] = request.get_json()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/settings/camera', methods=['POST'])
def save_camera_settings():
    """Save camera settings (in-memory)."""
    try:
        _settings_cache['camera'] = request.get_json()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


def main():
    """Run the Flask server."""
    import argparse

    parser = argparse.ArgumentParser(description='Tooth alignment web server')
    parser.add_argument('--host', type=str, default='127.0.0.1',
                        help='Host to bind to (default: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=5000,
                        help='Port to listen on (default: 5000)')
    parser.add_argument('--debug', dest='debug', action='store_true', default=True,
                        help='Enable debug + auto-reload (default: on)')
    parser.add_argument('--no-debug', dest='debug', action='store_false',
                        help='Disable debug + auto-reload')

    args = parser.parse_args()

    print(f"\n{'='*60}")
    print("ToothGenNet Alignment - Web Visualization")
    print(f"{'='*60}")
    print(f"Server: http://{args.host}:{args.port}")
    print(f"Debug: {args.debug}")
    print(f"{'='*60}\n")

    template_dir = Path(__file__).parent / 'templates'
    static_dir = Path(__file__).parent / 'static'
    extra_files = [str(p) for p in template_dir.rglob('*.html')]
    extra_files += [str(p) for p in static_dir.rglob('*.js')]
    extra_files += [str(p) for p in static_dir.rglob('*.css')]

    app.run(host=args.host, port=args.port, debug=args.debug, extra_files=extra_files)


if __name__ == '__main__':
    main()
