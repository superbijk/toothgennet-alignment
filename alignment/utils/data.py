#!/usr/bin/env python3
"""
Data loading utilities for ToothGenNet Alignment.

Provides shared functions for loading models, templates, and sessions.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import h5py
import yaml
import torch

from .preprocessing import subsample_points


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent.parent.parent


def get_sessions_dir() -> Path:
    """Get the sessions directory path."""
    from alignment.config_loader import cfg
    return cfg.project.output.sessions


def get_template_dataset_path() -> Path:
    """Get the default template dataset path."""
    from alignment.config_loader import cfg
    return cfg.project.datasets.templates


def get_training_dataset_path() -> Path:
    """Get the training dataset path."""
    from alignment.config_loader import cfg
    return cfg.project.datasets.training


def get_fdi16_dataset_path() -> Path:
    """Get the FDI16 dataset path."""
    from alignment.config_loader import cfg
    return cfg.project.datasets.fdi16


def get_analysis_output_dir() -> Path:
    """Get the analysis output directory."""
    from alignment.config_loader import cfg
    return cfg.project.output.analysis


def compute_mesh_area(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Compute total mesh surface area from triangulated mesh vertices+faces.

    Triangle area is half the magnitude of the cross product of two edge
    vectors. Vectorized over all faces. Units match the input vertex units.
    """
    if len(faces) == 0:
        return 0.0
    tris = vertices[faces]                      # (N, 3, 3)
    a = tris[:, 1] - tris[:, 0]
    b = tris[:, 2] - tris[:, 0]
    cross = np.cross(a, b)
    return 0.5 * float(np.linalg.norm(cross, axis=1).sum())


def compute_mesh_area_per_sample(hdf5_path: Path = None,
                                  dataset: str = 'training') -> Dict[str, float]:
    """Walk the underlying HDF5(s) and return {sample_id: mesh_area_mm2}.

    The returned sample IDs match the keys used by ``load_eval_pkl`` so
    the output joins directly with eval data. For the training dataset
    this requires a two-step join: the canonicalized HDF5 holds the
    sample_id → (tooth_class, person_stem) mapping, while the unprocessed
    HDF5 holds the raw vertices+faces needed to compute area in mm².
    """
    from collections import OrderedDict

    result: "OrderedDict[str, float]" = OrderedDict()

    if dataset == 'training':
        from alignment.config_loader import cfg
        canon_path = cfg.project.datasets.training
        unproc_path = (canon_path.parent.parent / 'base' /
                       '3dteethseg_unprocessed' / 'tooth_instances_sampled_15k_points.hdf5')
        if not (canon_path.exists() and unproc_path.exists()):
            print(f"  WARN: missing HDF5(s): canon={canon_path.exists()}, unproc={unproc_path.exists()}")
            return result
        # Step 1: build sample_id → (tooth_class, person_stem) from canonicalized HDF5
        sid_to_key = {}
        with h5py.File(str(canon_path), 'r') as f:
            for sid in f.keys():
                if not sid.isdigit():
                    continue
                attrs = dict(f[sid].attrs)
                tc = str(attrs.get('tooth_class', ''))
                ps = str(attrs.get('person_stem', ''))
                if tc and ps:
                    sid_to_key[sid] = (tc, ps)
        # Step 2: compute area per (tc, ps) from unprocessed HDF5
        area_by_key = {}
        with h5py.File(str(unproc_path), 'r') as f:
            for tc in f.keys():
                grp = f[tc]
                if not hasattr(grp, 'keys'):
                    continue
                for ps in grp.keys():
                    sub = grp[ps]
                    if 'vertices' not in sub or 'faces' not in sub:
                        continue
                    verts = sub['vertices'][:]
                    faces = sub['faces'][:]
                    area_by_key[(tc, ps)] = compute_mesh_area(verts, faces)
        # Emit eval-pkl-compatible sample IDs
        for sid, key in sid_to_key.items():
            if key in area_by_key:
                result[sid] = area_by_key[key]
    elif dataset == 'fdi16':
        # FDI16 layout: /{sample_id}/{vertices, faces}
        if hdf5_path is None:
            from alignment.config_loader import cfg
            hdf5_path = cfg.project.datasets.fdi16
        if not hdf5_path.exists():
            return result
        with h5py.File(str(hdf5_path), 'r') as f:
            for sid in f.keys():
                grp = f[sid]
                if 'vertices' not in grp or 'faces' not in grp:
                    continue
                verts = grp['vertices'][:]
                faces = grp['faces'][:]
                area = compute_mesh_area(verts, faces)
                result[sid] = area
    else:
        raise ValueError(f"unknown dataset {dataset!r}; expected 'training' or 'fdi16'")

    return result


def load_all_templates(
    n_points: int = None,
    dataset_path: Path = None,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Load all templates from default_dataset.hdf5.

    Args:
        n_points: Number of points to subsample. If None, use all 15k points.
        dataset_path: Path to template dataset. If None, uses default path.
        seed: Random seed for subsampling.

    Returns:
        Dict mapping pair_class (e.g., 'U1', 'U6') to template points (N, 3).
    """
    if dataset_path is None:
        dataset_path = get_template_dataset_path()

    templates = {}
    with h5py.File(dataset_path, 'r') as f:
        for idx in f['alignment_templates']['0'].keys():
            pair_class = f['alignment_templates']['0'][idx].attrs['pair_class']
            template = f['alignment_templates']['0'][idx]['sampled_points_15k'][:].astype(np.float32)
            if n_points is not None:
                template = subsample_points(template, n_points, seed=seed)
            templates[pair_class] = template
    return templates


def find_session_for_model(
    model_type: str,
    sessions_dir: Path = None,
) -> Optional[Path]:
    """Find the latest session for a model type.

    Args:
        model_type: Model type string (e.g., 'pointnet', 'pointnet2', 'pointnetvae')
        sessions_dir: Sessions directory. If None, uses default path.

    Returns:
        Path to latest session directory, or None if not found.
    """
    if sessions_dir is None:
        sessions_dir = get_sessions_dir()

    if not sessions_dir.exists():
        return None

    # Match exact model type (e.g., "_model_pointnet" but not "_model_pointnet2")
    # Skip deprecated sessions (prefixed with "deprecated__")
    suffix = f"_model_{model_type}"
    sessions = sorted([
        d for d in sessions_dir.iterdir()
        if d.is_dir() and d.name.endswith(suffix) and not d.name.startswith('deprecated')
    ], key=lambda x: x.name, reverse=True)

    if sessions:
        return sessions[0]

    # Fallback: try with _official suffix (e.g., pointnetlk -> pointnetlk_official)
    suffix_official = f"_model_{model_type}_official"
    sessions = sorted([
        d for d in sessions_dir.iterdir()
        if d.is_dir() and d.name.endswith(suffix_official) and not d.name.startswith('deprecated')
    ], key=lambda x: x.name, reverse=True)

    return sessions[0] if sessions else None


def load_model(
    session_dir: Path,
    device: torch.device = None,
) -> Tuple[torch.nn.Module, dict, str]:
    """Load model from session checkpoint.

    Args:
        session_dir: Path to session directory.
        device: Torch device. If None, uses CUDA if available.

    Returns:
        Tuple of (model, config, checkpoint_name)
    """
    # Import here to avoid circular imports
    from alignment.models.networks import build_model

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    config_path = session_dir / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    checkpoint_dir = session_dir / "checkpoints"
    step_files = sorted(
        checkpoint_dir.glob("step_*.pt"),
        key=lambda p: int(p.stem.split('_')[1]),
        reverse=True
    )
    if not step_files:
        raise FileNotFoundError(f"No checkpoints in {checkpoint_dir}")

    checkpoint_path = step_files[0]
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model_config = config.get('model', {})
    model_type = model_config.get('type', 'pointnet')
    build_kwargs = dict(
        feature_dim=model_config.get('feature_dim', 1024),
        dropout=0.0,  # No dropout for inference
        use_6d_rotation=model_config.get('use_6d_rotation', True),
        num_classes=model_config.get('num_classes', 7),
        class_embedding_dim=model_config.get('class_embedding_dim', 64),
    )
    if model_type == 'pointnetlk':
        build_kwargs['n_iters'] = model_config.get('n_iters', 5)

    model = build_model(model_type=model_type, **build_kwargs).to(device)

    # For models with templates (e.g., PointNetLK), register dummy buffers
    # before load_state_dict so buffer shapes exist in the model
    if hasattr(model, 'set_templates') and not getattr(model, '_templates_set', False):
        n_pts = config.get('data', {}).get('n_points', 2048)
        templates = load_all_templates(n_points=n_pts)
        model.set_templates(templates)
        model = model.to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.train(False)

    return model, config, checkpoint_path.name


def load_model_for_method(
    method: str,
    session_id: str = None,
    device: torch.device = None,
) -> Tuple[Optional[torch.nn.Module], dict, str, Optional[Path]]:
    """Load model for a given method, or return ICP config.

    Args:
        method: Alignment method ('pointnet', 'pointnet2', 'pointnetvae', 'icp')
        session_id: Optional specific session ID
        device: Torch device

    Returns:
        Tuple of (model, config, title_prefix, session_dir)
        - For ICP: model=None, config contains global_scale
        - For neural networks: model is loaded, session_dir is path to session
    """
    from alignment.models.config import DEFAULT_GLOBAL_SCALE

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if method == 'icp':
        return None, {'data': {'global_scale': DEFAULT_GLOBAL_SCALE}}, "ICP Baseline", None

    # Find session for neural network model
    sessions_dir = get_sessions_dir()
    if session_id:
        session_dir = sessions_dir / session_id
    else:
        session_dir = find_session_for_model(method)

    if not session_dir or not session_dir.exists():
        raise FileNotFoundError(f"No session found for model '{method}'")

    model, config, checkpoint_name = load_model(session_dir, device)
    title_prefix = f"{session_dir.name} | {checkpoint_name}"

    return model, config, title_prefix, session_dir


# Model type extracted from session folder name
_SESSION_SUFFIX_TO_METHOD = {
    'pointnet': 'pointnet',
    'pointnet2': 'pointnet2',
    'pointnetvae': 'pointnetvae',
    'pointnet_icppca': 'pointnet_icppca',
    'pointnet_icppca_correction': 'pointnet_icppca_correction',
    'pointnetlk': 'pointnetlk',
    'pointnetlk_official': 'pointnetlk',
    'pcaicp_pointnet': 'pcaicp_pointnet',
    'pcaicp_pointnet_refine': 'pcaicp_pointnet_refine',
    'icp': 'icp',
    'icppca': 'icppca',
}


def _parse_method_from_session(session_name: str) -> str:
    """Extract method name from session folder name."""
    if '__model_' in session_name:
        suffix = session_name.split('__model_', 1)[1]
        return _SESSION_SUFFIX_TO_METHOD.get(suffix, suffix)
    return session_name


def list_active_sessions(sessions_dir: Path = None):
    """List all active (non-deprecated) sessions with metadata.

    Returns list of dicts with keys:
        session_id, method, session_dir, has_eval_training, has_eval_fdi16
    """
    if sessions_dir is None:
        sessions_dir = get_sessions_dir()

    from alignment.utils.eval_store import eval_pkl_exists

    results = []
    for d in sorted(sessions_dir.iterdir()):
        if not d.is_dir() or not d.name[0].isdigit():
            continue
        if d.name.startswith('deprecated'):
            continue

        results.append({
            'session_id': d.name,
            'method': _parse_method_from_session(d.name),
            'session_dir': d,
            'has_eval_val': eval_pkl_exists(d, 'val'),
            'has_eval_fdi16': eval_pkl_exists(d, 'fdi16'),
        })

    return results


def get_method_to_session_map(sessions_dir: Path = None):
    """Build mapping from method name to session directory.

    For methods with multiple sessions, uses the latest (by name sort).
    """
    sessions = list_active_sessions(sessions_dir)
    mapping = {}
    for s in sessions:
        mapping[s['method']] = s['session_dir']
    return mapping
