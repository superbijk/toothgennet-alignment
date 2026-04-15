"""
Networks entry point.

Provides a unified interface for building alignment models.

All alignment methods (classical and neural) are registered here:

Classical models (no training):
- icp: Point-to-point ICP alignment
- icppca: PCA pre-alignment + ICP refinement

Neural models (trainable):
- pointnet: PointNet encoder + pose regression
- pointnet2: PointNet++ encoder + pose regression
- pointnetvae: VAE with probabilistic pose estimation
- pointnet_icppca: ICPPCA pre-alignment + PointNet residual correction

Usage:
    from alignment.models.networks import build_model, list_models

    # Build any model
    model = build_model('icp')          # Classical ICP
    model = build_model('icppca')       # PCA + ICP
    model = build_model('pointnet')     # Neural network
    model = build_model('pointnet_icppca')  # Hybrid

    # List available models
    print(list_models())  # ['icp', 'icppca', 'pointnet', ...]

    # Check model type
    from alignment.models.networks import CLASSICAL_MODELS, NEURAL_MODELS
    if 'icp' in CLASSICAL_MODELS:
        model.compute_transform(source, target, pair_class)
"""

from typing import Dict, Type, Union

from .base import AlignmentModelBase

# Import neural model classes
from .pointnet import AlignmentPointNet
from .pointnet2 import AlignmentPointNet2
from .pointnetvae import AlignmentPointNetVAE
from .pointnet_icppca import PointNetICPPCA
from .pointnetlk import AlignmentPointNetLK
from .pointnet_pcaicp_refine import PointNetPCAICPRefine
from .pcaicp_pointnet import PCAICPPointNet

# Import classical model classes
from .icp import ICPAlignment
from .icppca import ICPPCAAlignment

# Model registry - all alignment methods
_MODELS: Dict[str, Type] = {
    # Classical methods (no training)
    'icp': ICPAlignment,
    'icppca': ICPPCAAlignment,
    # Neural methods (trainable)
    'pointnet': AlignmentPointNet,
    'pointnet2': AlignmentPointNet2,
    'pointnetvae': AlignmentPointNetVAE,
    'pointnet_icppca': PointNetICPPCA,
    'pointnetlk': AlignmentPointNetLK,
    'pcaicp_pointnet_refine': PointNetPCAICPRefine,
    'pcaicp_pointnet': PCAICPPointNet,
}

# Model categories
CLASSICAL_MODELS = {'icp', 'icppca', 'pcaicp_pointnet'}
NEURAL_MODELS = {'pointnet', 'pointnet2', 'pointnetvae', 'pointnet_icppca', 'pointnetlk', 'pcaicp_pointnet_refine'}
HYBRID_MODELS = {'pointnet_icppca', 'pcaicp_pointnet_refine', 'pcaicp_pointnet'}


def build_model(model_type: str, **kwargs) -> Union[AlignmentModelBase, ICPAlignment, ICPPCAAlignment]:
    """
    Build alignment model by type.

    Supports both classical (ICP, ICPPCA) and neural (PointNet, etc.) models.

    Args:
        model_type: Model type from registry. Options:
            Classical: 'icp', 'icppca'
            Neural: 'pointnet', 'pointnet2', 'pointnetvae', 'pointnet_icppca'
        **kwargs: Model-specific arguments:
            - For classical/hybrid: global_scale, templates (optional)
            - For neural: feature_dim, dropout, use_6d_rotation, num_classes, class_embedding_dim
            - templates: Dict[str, np.ndarray] mapping pair_class ('U1'-'U7') to template points.
              If provided, model becomes self-sufficient and can align without explicit target.
              Use load_all_templates() from alignment.utils.data to get these.

    Returns:
        Model instance (AlignmentModelBase for neural, ICPAlignment/ICPPCAAlignment for classical)

    Raises:
        ValueError: Unknown model type

    Example:
        >>> model = build_model('icp')  # Classical (requires explicit target)
        >>> model = build_model('icp', templates=load_all_templates())  # Self-sufficient
        >>> model = build_model('pointnet', feature_dim=1024)  # Neural
    """
    if model_type not in _MODELS:
        raise ValueError(f"Unknown model: {model_type}. Available: {list(_MODELS.keys())}")

    model_cls = _MODELS[model_type]
    return model_cls(**kwargs)


def list_models() -> list:
    """Return list of available model types."""
    return list(_MODELS.keys())


def register_model(name: str, model_cls: Type):
    """
    Register a custom model class.

    Args:
        name: Model type name
        model_cls: Model class
    """
    _MODELS[name] = model_cls


def is_classical(model_type: str) -> bool:
    """Check if model type is classical (no training needed)."""
    return model_type in CLASSICAL_MODELS


def is_neural(model_type: str) -> bool:
    """Check if model type is neural (trainable)."""
    return model_type in NEURAL_MODELS


# Exports
__all__ = [
    # Base class
    'AlignmentModelBase',
    # Classical model classes
    'ICPAlignment',
    'ICPPCAAlignment',
    # Neural model classes
    'AlignmentPointNet',
    'AlignmentPointNet2',
    'AlignmentPointNetVAE',
    'PointNetICPPCA',
    'AlignmentPointNetLK',
    # Factory functions
    'build_model',
    'list_models',
    'register_model',
    # Model categories
    'CLASSICAL_MODELS',
    'NEURAL_MODELS',
    'HYBRID_MODELS',
    # Helper functions
    'is_classical',
    'is_neural',
]
