"""
Model configuration constants for alignment project.

Loads ICP parameters, global scale, and derived constants
from instance/config/project.yaml via config_loader.
"""

from alignment.config_loader import cfg

# Global scale (1 / max_span_centroid from training data)
DEFAULT_GLOBAL_SCALE = cfg.project.constants.global_scale

# ICP parameters per tooth class (from project.yaml icp_params section)
_icp_raw = cfg.project.get('icp_params', None)
ICP_PARAMS_REAL = _icp_raw.to_dict() if _icp_raw is not None else {}
ICP_MAX_ITERATIONS = cfg.project.constants.get('icp_max_iterations', 100)

# Derived: CD normalized -> mm^2 conversion factor
# CD_mm = CD_normalized / s^2 = CD_normalized * CD_SCALE_FACTOR
CD_SCALE_FACTOR = 1.0 / (DEFAULT_GLOBAL_SCALE ** 2)  # ~153.4


def get_icp_params(pair_class: str, scaled: bool = True) -> dict:
    """Get ICP parameters for a tooth class.

    Args:
        pair_class: Tooth pair class (e.g., 'U1', 'U6')
        scaled: If True, return params scaled for normalized coordinates
    """
    params = ICP_PARAMS_REAL.get(
        pair_class, {'max_correspondence': 2, 'voxel_size': 0.125})

    if scaled:
        return {
            'max_correspondence': params['max_correspondence'] * DEFAULT_GLOBAL_SCALE,
            'voxel_size': params['voxel_size'] * DEFAULT_GLOBAL_SCALE,
        }
    return params


__all__ = [
    'DEFAULT_GLOBAL_SCALE',
    'ICP_PARAMS_REAL',
    'ICP_MAX_ITERATIONS',
    'CD_SCALE_FACTOR',
    'get_icp_params',
]
