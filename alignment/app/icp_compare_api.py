"""
ICP Comparison API - Flask Blueprint for ICP parameter comparison.

Properly compares:
- UNSCALED: Raw data (mm) from unprocessed HDF5 -> ICP to raw template with mm params
- SCALED: Normalized data from aligned HDF5 -> ICP to canonical template with scaled params

Both use the SAME mesh (via person_stem + tooth_class mapping).
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional
import json

from flask import Blueprint, jsonify, request
import numpy as np
import h5py
import open3d as o3d
import trimesh

# Project paths (app is now at alignment/app/, so need 3 parents to reach project root)
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from alignment.models.config import get_icp_params, ICP_MAX_ITERATIONS, DEFAULT_GLOBAL_SCALE
from alignment.utils.preprocessing import (
    subsample_points,
    fdi_to_pair_class,
    PAIR_CLASS_TO_IDX,
)
from alignment.utils.registration import (
    icp_align,
    pca_prealign,
    chamfer_distance,
    random_rotation_perturbation,
)

# Dataset paths
ALIGNED_DATASET = PROJECT_ROOT / "instance" / "datasets" / "base" / "3dteethseg_aligned" / "default_dataset.hdf5"
UNPROCESSED_DATASET = PROJECT_ROOT / "instance" / "datasets" / "base" / "3dteethseg_unprocessed" / "tooth_instances_sampled_15k_points.hdf5"
FDI16_VAL_DIR = PROJECT_ROOT / "instance" / "datasets" / "base" / "fdi16_dataset" / "val"

# Blueprint
icp_compare_bp = Blueprint('icp_compare', __name__, url_prefix='/api/icp-compare')


def run_icp_multiple(
    source_pts: np.ndarray,
    template_pts: np.ndarray,
    params: dict,
    n_runs: int = 3,
    n_points: int = 2048,
    random_init: bool = True,
    center_for_icp: bool = False,
) -> List[Dict]:
    """Run ICP multiple times with random subsampling for variance.

    Args:
        random_init: If True, apply small random rotation before ICP.
        center_for_icp: If True, center both point clouds before ICP (for raw mm data).
                        The aligned result is returned in centered coordinates.
    """
    results = []
    for i in range(n_runs):
        rng = np.random.default_rng()
        n_src = len(source_pts)
        n_tgt = len(template_pts)

        # Subsample source
        if n_src >= n_points:
            src_idx = rng.choice(n_src, n_points, replace=False)
        else:
            src_idx = rng.choice(n_src, n_points, replace=True)
        run_source = source_pts[src_idx].astype(np.float32)

        # Subsample template
        if n_tgt >= n_points:
            tgt_idx = rng.choice(n_tgt, n_points, replace=False)
        else:
            tgt_idx = rng.choice(n_tgt, n_points, replace=True)
        run_template = template_pts[tgt_idx].astype(np.float32)

        # Center for ICP if needed (raw mm data has different origins)
        if center_for_icp:
            src_centroid = run_source.mean(axis=0)
            tgt_centroid = run_template.mean(axis=0)
            run_source = run_source - src_centroid
            run_template = run_template - tgt_centroid

        result = icp_align(
            run_source, run_template,
            max_correspondence=params['max_correspondence'],
            voxel_size=params['voxel_size'],
            random_init=random_init,
            compute_cd=True,
        )
        results.append({
            'run': i + 1,
            'aligned': result.aligned_points.tolist(),
            'cd': result.chamfer_distance,
            'fitness': result.fitness,
            'rmse': result.inlier_rmse,
        })
    return results


# Caches
_template_cache = {}
_aligned_index = None
_fdi16_index = None


def get_aligned_index():
    """Build index of aligned dataset: maps (person_stem, tooth_class) -> data path."""
    global _aligned_index
    if _aligned_index is not None:
        return _aligned_index

    _aligned_index = {
        'instances': {},  # (person_stem, tooth_class) -> (group_idx, sub_idx)
        'templates': {},  # pair_class -> template info
        'by_pair_class': {},  # pair_class -> list of (person_stem, tooth_class)
    }

    with h5py.File(ALIGNED_DATASET, 'r') as f:
        # Index templates
        templates = f['alignment_templates']['0']
        for idx in templates.keys():
            attrs = {k: v.decode() if isinstance(v, bytes) else v
                     for k, v in templates[idx].attrs.items()}
            pair_class = attrs.get('pair_class', '')
            _aligned_index['templates'][pair_class] = {
                'idx': idx,
                'person_stem': attrs.get('person_stem', ''),
                'tooth_class': attrs.get('tooth_class', ''),
            }

        # Index data instances
        data = f['data']
        for group_idx in data.keys():
            group = data[group_idx]
            for sub_idx in group.keys():
                inst = group[sub_idx]
                attrs = {k: v.decode() if isinstance(v, bytes) else v
                         for k, v in inst.attrs.items()}
                person_stem = attrs.get('person_stem', '')
                tooth_class = attrs.get('tooth_class', '')
                pair_class = attrs.get('pair_class', '')

                key = (person_stem, tooth_class)
                _aligned_index['instances'][key] = (group_idx, sub_idx, pair_class)

                if pair_class not in _aligned_index['by_pair_class']:
                    _aligned_index['by_pair_class'][pair_class] = []
                _aligned_index['by_pair_class'][pair_class].append(key)

    return _aligned_index


def get_fdi16_index() -> List[str]:
    """Build index of FDI16 val dataset: list of sample IDs."""
    global _fdi16_index
    if _fdi16_index is not None:
        return _fdi16_index

    _fdi16_index = []
    for ply_path in FDI16_VAL_DIR.glob("*_fdi16_mesh.ply"):
        sample_id = ply_path.stem.replace('_fdi16_mesh', '')
        _fdi16_index.append(sample_id)
    return _fdi16_index


def load_fdi16_mesh(sample_id: str, n_points: int = 15000) -> np.ndarray:
    """Load FDI16 PLY mesh and Poisson sample points."""
    cache_key = f"fdi16_{sample_id}"
    if cache_key in _template_cache:
        return _template_cache[cache_key]

    ply_path = FDI16_VAL_DIR / f"{sample_id}_fdi16_mesh.ply"
    mesh = trimesh.load(str(ply_path), process=False)

    # Poisson disk sampling (same as analyze.py)
    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
    o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)
    pcd = o3d_mesh.sample_points_poisson_disk(number_of_points=n_points)
    pts = np.asarray(pcd.points, dtype=np.float32)

    _template_cache[cache_key] = pts
    return pts


def load_unprocessed_template(pair_class: str) -> np.ndarray:
    """Load raw template from unprocessed dataset using config's template_person/tooth."""
    cache_key = f"unproc_tmpl_{pair_class}"
    if cache_key in _template_cache:
        return _template_cache[cache_key]

    params = get_icp_params(pair_class, scaled=False)
    person_stem = params.get('template_person', '')
    tooth_class = params.get('template_tooth', '')

    with h5py.File(UNPROCESSED_DATASET, 'r') as f:
        pts = f[tooth_class][person_stem]['sampled_points_15k'][:].astype(np.float32)

    _template_cache[cache_key] = pts
    return pts


def load_aligned_template(pair_class: str) -> np.ndarray:
    """Load canonical template from aligned dataset."""
    cache_key = f"aligned_tmpl_{pair_class}"
    if cache_key in _template_cache:
        return _template_cache[cache_key]

    idx = get_aligned_index()['templates'].get(pair_class, {}).get('idx', '0')

    with h5py.File(ALIGNED_DATASET, 'r') as f:
        pts = f['alignment_templates']['0'][idx]['sampled_points_15k'][:].astype(np.float32)

    _template_cache[cache_key] = pts
    return pts


@icp_compare_bp.route('/info')
def icp_info():
    """Get ICP configuration info."""
    from alignment.models.config import get_icp_config
    config = get_icp_config()
    return jsonify({
        'success': True,
        'global_scale': config['global_scale'],
        'max_iterations': config['max_iterations'],
        'tooth_classes': list(config['tooth_classes'].keys()),
    })


@icp_compare_bp.route('/random')
def random_sample():
    """Get a random sample from the specified dataset."""
    try:
        pair_class_filter = request.args.get('pair_class', None)
        # Treat empty string as None (no filter)
        if pair_class_filter == '':
            pair_class_filter = None
        dataset = request.args.get('dataset', '3dteethseg')

        if dataset == 'fdi16':
            # FDI16 dataset - return random sample ID
            fdi16_samples = get_fdi16_index()
            if not fdi16_samples:
                return jsonify({'error': 'No FDI16 samples found'}), 404

            sample_id = np.random.choice(fdi16_samples)
            return jsonify({
                'success': True,
                'dataset': 'fdi16',
                'sample_id': sample_id,
                'pair_class': 'U6',  # FDI16 is all first molars
            })

        # 3DTeethSeg dataset (default)
        index = get_aligned_index()

        # Get candidates from aligned dataset
        if pair_class_filter:
            candidates = index['by_pair_class'].get(pair_class_filter, [])
        else:
            candidates = list(index['instances'].keys())

        if not candidates:
            return jsonify({'error': 'No matching samples found'}), 404

        # Pick random and verify it exists in unprocessed
        np.random.shuffle(candidates)

        for person_stem, tooth_class in candidates[:100]:
            # Check if exists in unprocessed
            with h5py.File(UNPROCESSED_DATASET, 'r') as f:
                if tooth_class in f and person_stem in f[tooth_class]:
                    group_idx, sub_idx, pair_class = index['instances'][(person_stem, tooth_class)]
                    return jsonify({
                        'success': True,
                        'dataset': '3dteethseg',
                        'person_stem': person_stem,
                        'tooth_class': tooth_class,
                        'pair_class': pair_class,
                        'aligned_path': f"data/{group_idx}/{sub_idx}",
                        'unprocessed_path': f"{tooth_class}/{person_stem}",
                    })

        return jsonify({'error': 'No sample found in both datasets'}), 404

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@icp_compare_bp.route('/compare', methods=['POST'])
def run_comparison():
    """Run ICP comparison on a sample.

    UNSCALED: Raw source -> Raw template (mm units)
    SCALED: Aligned source -> Canonical template (normalized units)

    Methods:
        icp: ICP only (no pre-alignment)
        icppca: PCA pre-alignment + ICP
    """
    try:
        data = request.get_json()
        dataset = data.get('dataset', '3dteethseg')
        n_runs = data.get('n_runs', 3)
        method = data.get('method', 'icp')

        # Validate method - only ICP-based methods supported in this tool
        supported_methods = ['icp', 'icppca']
        if method not in supported_methods:
            return jsonify({
                'error': f'Method "{method}" not supported in ICP Compare tool. '
                         f'Supported methods: {", ".join(supported_methods)}. '
                         f'Use /process-mesh for neural network models.'
            }), 400

        use_pca = (method == 'icppca')

        # ========================================
        # Load source data based on dataset
        # ========================================
        if dataset == 'fdi16':
            sample_id = data.get('sample_id')
            if not sample_id:
                return jsonify({'error': 'sample_id required for FDI16 dataset'}), 400

            # FDI16 is all first molars (U6)
            pair_class = 'U6'
            # Use a fake tooth_class for preprocessing (16 = FDI for upper right first molar)
            tooth_class_for_preprocess = '16'

            # Load raw mesh via Poisson sampling
            source_raw_original = load_fdi16_mesh(sample_id)

            # PCA pre-alignment if method is icppca
            template_for_pca = load_unprocessed_template(pair_class)
            if use_pca:
                source_raw = pca_prealign(source_raw_original, template_for_pca)
                print(f"[FDI16 {method.upper()}] Loaded {sample_id} with {len(source_raw)} points (PCA pre-aligned)", file=sys.stderr, flush=True)
            else:
                source_raw = source_raw_original
                print(f"[FDI16 {method.upper()}] Loaded {sample_id} with {len(source_raw)} points (no pre-alignment)", file=sys.stderr, flush=True)

            sample_identifier = sample_id

        else:
            # 3DTeethSeg dataset
            person_stem = data.get('person_stem')
            tooth_class = data.get('tooth_class')

            if not person_stem or not tooth_class:
                return jsonify({'error': 'person_stem and tooth_class required'}), 400

            pair_class = fdi_to_pair_class(tooth_class)
            if not pair_class:
                return jsonify({'error': f'Invalid tooth_class: {tooth_class} - could not determine pair_class'}), 400
            tooth_class_for_preprocess = tooth_class

            with h5py.File(UNPROCESSED_DATASET, 'r') as f:
                source_raw_original = f[tooth_class][person_stem]['sampled_points_15k'][:].astype(np.float32)

            # PCA pre-alignment if method is icppca
            if use_pca:
                template_for_pca = load_unprocessed_template(pair_class)
                source_raw = pca_prealign(source_raw_original, template_for_pca)
                print(f"[3DTeethSeg {method.upper()}] {person_stem}/{tooth_class} (PCA pre-aligned)", file=sys.stderr, flush=True)
            else:
                source_raw = source_raw_original
                print(f"[3DTeethSeg {method.upper()}] {person_stem}/{tooth_class} (no pre-alignment)", file=sys.stderr, flush=True)

            sample_identifier = f"{person_stem}/{tooth_class}"

        # ========================================
        # UNSCALED: Raw data, raw template, mm params
        # ========================================
        template_raw = load_unprocessed_template(pair_class)
        params_unscaled = get_icp_params(pair_class, scaled=False)

        print(f"[{method.upper()} UNSCALED] {sample_identifier} -> template, params={params_unscaled['max_correspondence']:.2f}mm, {params_unscaled['voxel_size']:.3f}mm", file=sys.stderr, flush=True)

        results_unscaled = run_icp_multiple(
            source_raw, template_raw, params_unscaled, n_runs=n_runs,
            random_init=False, center_for_icp=True
        )

        # ========================================
        # SCALED: Preprocessed data, canonical template, scaled params
        # ========================================
        if dataset == 'fdi16':
            # FDI16: preprocess raw data to get scaled version
            from alignment.models.training.dataset import PairedAlignmentDataset
            source_scaled = PairedAlignmentDataset.preprocess_single(
                source_raw.copy(), tooth_class_for_preprocess, DEFAULT_GLOBAL_SCALE
            )
        else:
            # 3DTeethSeg: try to load pre-aligned data (already pre-aligned in dataset)
            # For icppca method, we still need to preprocess since PCA was applied to raw
            index = get_aligned_index()
            inst_info = index['instances'].get((person_stem, tooth_class))

            if inst_info and not use_pca:
                # Use pre-aligned data from dataset (only for icp method)
                group_idx, sub_idx, _ = inst_info
                with h5py.File(ALIGNED_DATASET, 'r') as f:
                    source_scaled = f['data'][group_idx][sub_idx]['sampled_points_15k'][:].astype(np.float32)
            else:
                # Preprocess from source_raw (which may have PCA applied)
                from alignment.models.training.dataset import PairedAlignmentDataset
                source_scaled = PairedAlignmentDataset.preprocess_single(
                    source_raw.copy(), tooth_class, DEFAULT_GLOBAL_SCALE
                )

        # For icppca, also apply PCA to scaled data before ICP
        template_scaled = load_aligned_template(pair_class)
        if use_pca:
            source_scaled = pca_prealign(source_scaled, template_scaled)

        params_scaled = get_icp_params(pair_class, scaled=True)

        print(f"[{method.upper()} SCALED] {sample_identifier} -> canonical template, params={params_scaled['max_correspondence']:.4f}, {params_scaled['voxel_size']:.6f}", file=sys.stderr, flush=True)

        results_scaled = run_icp_multiple(
            source_scaled, template_scaled, params_scaled, n_runs=n_runs
        )

        # ========================================
        # Prepare response
        # ========================================
        # Subsample for display (fixed seed)
        source_raw_display = subsample_points(source_raw, 2048, seed=42)
        source_scaled_display = subsample_points(source_scaled, 2048, seed=42)
        template_raw_display = subsample_points(template_raw, 2048, seed=42)
        template_scaled_display = subsample_points(template_scaled, 2048, seed=42)

        # Center raw display to match what ICP sees (centered coordinates)
        source_raw_display = source_raw_display - source_raw_display.mean(axis=0)
        template_raw_display = template_raw_display - template_raw_display.mean(axis=0)

        cds_scaled = [r['cd'] for r in results_scaled]
        cds_unscaled = [r['cd'] for r in results_unscaled]

        # Build response based on dataset
        index = get_aligned_index()
        response = {
            'success': True,
            'dataset': dataset,
            'method': method,
            'pair_class': pair_class,
            'params': {
                'scaled': {
                    'max_correspondence': params_scaled['max_correspondence'],
                    'voxel_size': params_scaled['voxel_size'],
                },
                'unscaled': {
                    'max_correspondence': params_unscaled['max_correspondence'],
                    'voxel_size': params_unscaled['voxel_size'],
                },
            },
            'scaled': {
                'source_points': source_scaled_display.tolist(),
                'template_points': template_scaled_display.tolist(),
                'template_info': index['templates'].get(pair_class, {}),
                'results': results_scaled,
                'statistics': {
                    'mean_cd': float(np.mean(cds_scaled)),
                    'std_cd': float(np.std(cds_scaled)),
                    'min_cd': float(np.min(cds_scaled)),
                    'max_cd': float(np.max(cds_scaled)),
                },
            },
            'unscaled': {
                'source_points': source_raw_display.tolist(),
                'template_points': template_raw_display.tolist(),
                'template_info': {
                    'person_stem': params_unscaled.get('template_person', ''),
                    'tooth_class': params_unscaled.get('template_tooth', ''),
                },
                'results': results_unscaled,
                'statistics': {
                    'mean_cd': float(np.mean(cds_unscaled)),
                    'std_cd': float(np.std(cds_unscaled)),
                    'min_cd': float(np.min(cds_unscaled)),
                    'max_cd': float(np.max(cds_unscaled)),
                },
            },
        }

        # Add dataset-specific identifiers
        if dataset == 'fdi16':
            response['sample_id'] = sample_id
        else:
            response['person_stem'] = person_stem
            response['tooth_class'] = tooth_class

        return jsonify(response)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@icp_compare_bp.route('/batch', methods=['POST'])
def run_batch_comparison():
    """Run ICP comparison on multiple random samples.

    Returns summary statistics for both UNSCALED and SCALED modes.
    """
    try:
        data = request.get_json()
        dataset = data.get('dataset', '3dteethseg')
        pair_class_filter = data.get('pair_class', '')
        # Treat empty string as None (no filter)
        if pair_class_filter == '':
            pair_class_filter = None
        n_samples = min(data.get('n_samples', 10), 50)  # Cap at 50
        n_runs_per_sample = data.get('n_runs', 1)  # Runs per sample

        results = []

        if dataset == 'fdi16':
            # FDI16 dataset
            fdi16_samples = get_fdi16_index()
            if len(fdi16_samples) < n_samples:
                n_samples = len(fdi16_samples)
            selected_ids = np.random.choice(fdi16_samples, n_samples, replace=False)

            # Load template once for PCA pre-alignment
            pair_class = 'U6'
            template_raw = load_unprocessed_template(pair_class)

            for sample_id in selected_ids:
                try:
                    source_raw_original = load_fdi16_mesh(sample_id)
                    tooth_class_for_preprocess = '16'

                    # PCA pre-alignment for FDI16
                    source_raw = pca_prealign(source_raw_original, template_raw)

                    # UNSCALED
                    params_unscaled = get_icp_params(pair_class, scaled=False)
                    icp_results_unscaled = run_icp_multiple(
                        source_raw, template_raw, params_unscaled,
                        n_runs=n_runs_per_sample, random_init=False, center_for_icp=True
                    )
                    cd_unscaled = np.mean([r['cd'] for r in icp_results_unscaled])

                    # SCALED
                    from alignment.models.training.dataset import PairedAlignmentDataset
                    source_scaled = PairedAlignmentDataset.preprocess_single(
                        source_raw.copy(), tooth_class_for_preprocess, DEFAULT_GLOBAL_SCALE
                    )
                    template_scaled = load_aligned_template(pair_class)
                    params_scaled = get_icp_params(pair_class, scaled=True)
                    icp_results_scaled = run_icp_multiple(
                        source_scaled, template_scaled, params_scaled, n_runs=n_runs_per_sample
                    )
                    cd_scaled = np.mean([r['cd'] for r in icp_results_scaled])

                    results.append({
                        'sample_id': sample_id,
                        'pair_class': pair_class,
                        'cd_unscaled': cd_unscaled,
                        'cd_scaled': cd_scaled,
                    })
                    print(f"[BATCH] FDI16 {sample_id}: unscaled={cd_unscaled:.4f}, scaled={cd_scaled:.4f}", file=sys.stderr, flush=True)

                except Exception as e:
                    print(f"[BATCH] Error processing FDI16 {sample_id}: {e}", file=sys.stderr, flush=True)
                    continue

        else:
            # 3DTeethSeg dataset
            index = get_aligned_index()
            if pair_class_filter:
                candidates = index['by_pair_class'].get(pair_class_filter, [])
            else:
                candidates = list(index['instances'].keys())

            # Filter to samples that exist in both datasets
            valid_candidates = []
            with h5py.File(UNPROCESSED_DATASET, 'r') as f:
                for person_stem, tooth_class in candidates:
                    if tooth_class in f and person_stem in f[tooth_class]:
                        valid_candidates.append((person_stem, tooth_class))

            if len(valid_candidates) < n_samples:
                n_samples = len(valid_candidates)

            selected = [valid_candidates[i] for i in np.random.choice(len(valid_candidates), n_samples, replace=False)]

            for person_stem, tooth_class in selected:
                try:
                    pair_class = fdi_to_pair_class(tooth_class)

                    # Load raw data
                    with h5py.File(UNPROCESSED_DATASET, 'r') as f:
                        source_raw = f[tooth_class][person_stem]['sampled_points_15k'][:].astype(np.float32)

                    # UNSCALED
                    template_raw = load_unprocessed_template(pair_class)
                    params_unscaled = get_icp_params(pair_class, scaled=False)
                    icp_results_unscaled = run_icp_multiple(
                        source_raw, template_raw, params_unscaled,
                        n_runs=n_runs_per_sample, random_init=False, center_for_icp=True
                    )
                    cd_unscaled = np.mean([r['cd'] for r in icp_results_unscaled])

                    # SCALED
                    inst_info = index['instances'].get((person_stem, tooth_class))
                    if inst_info:
                        group_idx, sub_idx, _ = inst_info
                        with h5py.File(ALIGNED_DATASET, 'r') as f:
                            source_scaled = f['data'][group_idx][sub_idx]['sampled_points_15k'][:].astype(np.float32)
                    else:
                        from alignment.models.training.dataset import PairedAlignmentDataset
                        source_scaled = PairedAlignmentDataset.preprocess_single(
                            source_raw.copy(), tooth_class, DEFAULT_GLOBAL_SCALE
                        )

                    template_scaled = load_aligned_template(pair_class)
                    params_scaled = get_icp_params(pair_class, scaled=True)
                    icp_results_scaled = run_icp_multiple(
                        source_scaled, template_scaled, params_scaled, n_runs=n_runs_per_sample
                    )
                    cd_scaled = np.mean([r['cd'] for r in icp_results_scaled])

                    results.append({
                        'person_stem': person_stem,
                        'tooth_class': tooth_class,
                        'pair_class': pair_class,
                        'cd_unscaled': cd_unscaled,
                        'cd_scaled': cd_scaled,
                    })
                    print(f"[BATCH] {person_stem}/{tooth_class}: unscaled={cd_unscaled:.4f}, scaled={cd_scaled:.4f}", file=sys.stderr, flush=True)

                except Exception as e:
                    print(f"[BATCH] Error processing {person_stem}/{tooth_class}: {e}", file=sys.stderr, flush=True)
                    continue

        if not results:
            return jsonify({'success': False, 'error': 'No samples processed successfully'}), 500

        # Compute summary statistics
        cds_unscaled = [r['cd_unscaled'] for r in results]
        cds_scaled = [r['cd_scaled'] for r in results]

        return jsonify({
            'success': True,
            'dataset': dataset,
            'pair_class': pair_class_filter or 'all',
            'n_samples': len(results),
            'n_runs_per_sample': n_runs_per_sample,
            'results': results,
            'summary': {
                'unscaled': {
                    'mean': float(np.mean(cds_unscaled)),
                    'std': float(np.std(cds_unscaled)),
                    'min': float(np.min(cds_unscaled)),
                    'max': float(np.max(cds_unscaled)),
                    'median': float(np.median(cds_unscaled)),
                },
                'scaled': {
                    'mean': float(np.mean(cds_scaled)),
                    'std': float(np.std(cds_scaled)),
                    'min': float(np.min(cds_scaled)),
                    'max': float(np.max(cds_scaled)),
                    'median': float(np.median(cds_scaled)),
                },
            },
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500
