#!/usr/bin/env python3
"""
API for inspecting alignment results in 3D.

Loads pre-computed alignment results from the analysis cache
and returns point cloud data for Three.js visualization.

Note: Uses pickle for loading trusted local cache files created by
the analysis scripts. This is consistent with other parts of the codebase.
"""

import pickle
from pathlib import Path
from typing import Dict, Optional

from flask import Blueprint, jsonify, request
import numpy as np

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
CACHE_PATH = PROJECT_ROOT / "instance" / "temp" / "caches" / "model_alignment.pkl"

inspect_bp = Blueprint('inspect', __name__, url_prefix='/api/inspect')

# Cache (lazy loaded)
_alignment_cache = None
_alignment_cache_mtime = None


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


@inspect_bp.route('/sample', methods=['GET'])
def get_sample_data():
    """Get point cloud data for a sample.

    Query params:
        dataset: Dataset name (training_dataset, fdi16_dataset)
        method: Method name (icp, icppca, pointnet, pointnet_icppca)
        sample_id: Sample ID (e.g., '003267')

    Returns:
        JSON with target_points, aligned_points, and metadata
    """
    try:
        dataset = request.args.get('dataset')
        method = request.args.get('method')
        sample_id = request.args.get('sample_id')

        if not all([dataset, method, sample_id]):
            return jsonify({
                'success': False,
                'error': 'Missing required params: dataset, method, sample_id'
            }), 400

        # Load cache
        cache = get_alignment_cache()
        if cache is None:
            return jsonify({
                'success': False,
                'error': 'Alignment cache not found. Run analysis first.'
            }), 404

        # Navigate cache: cache[dataset][method][sample_id]
        if dataset not in cache:
            return jsonify({
                'success': False,
                'error': f'Dataset "{dataset}" not in cache'
            }), 404

        if method not in cache[dataset]:
            return jsonify({
                'success': False,
                'error': f'Method "{method}" not in cache for {dataset}'
            }), 404

        if sample_id not in cache[dataset][method]:
            return jsonify({
                'success': False,
                'error': f'Sample "{sample_id}" not in cache for {dataset}/{method}'
            }), 404

        sample = cache[dataset][method][sample_id]

        # Get points
        target_pts = sample.get('target_points')
        aligned_pts = sample.get('aligned_points')

        if target_pts is None or aligned_pts is None:
            return jsonify({
                'success': False,
                'error': 'Sample missing point cloud data'
            }), 404

        # Convert to lists for JSON
        return jsonify({
            'success': True,
            'sample_id': sample_id,
            'dataset': dataset,
            'method': method,
            'target_points': target_pts.tolist(),
            'aligned_points': aligned_pts.tolist(),
            'cd': sample.get('cd', 0),
            'tooth_class': sample.get('tooth_class', ''),
            'pair_class': sample.get('pair_class', ''),
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@inspect_bp.route('/methods', methods=['GET'])
def get_available_methods():
    """Get available datasets and methods from cache."""
    try:
        cache = get_alignment_cache()
        if cache is None:
            return jsonify({
                'success': True,
                'datasets': []
            })

        datasets = []
        for dataset_name in sorted(cache.keys()):
            methods = sorted(cache[dataset_name].keys())
            datasets.append({
                'name': dataset_name,
                'methods': methods
            })

        return jsonify({
            'success': True,
            'datasets': datasets
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500
