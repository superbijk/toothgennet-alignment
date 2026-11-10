#!/usr/bin/env python3
"""
Mesh Alignment Pipeline.

Simple interface for aligning tooth meshes to canonical pose.
Supports all model types: classical (ICP, PCA+ICP), neural (PointNet, PointNetLK),
and hybrid (rPointNet, gPCA, gPCA-rPointNet).

Usage:
    # CLI
    python -m app.pipeline.align_mesh input.obj --output aligned.obj

    # Python API
    from app.pipeline import align_mesh
    result = align_mesh("tooth.obj")
    result.save("aligned.obj")
"""

import os
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Union, Tuple, Dict
import numpy as np
import yaml

# Add project root to path (pipeline is at alignment/app/pipeline/, need 4 parents)
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import trimesh
import open3d as o3d

from alignment.models.networks import build_model, AlignmentModelBase, CLASSICAL_MODELS, NEURAL_MODELS
from alignment.utils.preprocessing import (
    normalize_point_cloud,
    subsample_points,
    is_left_tooth,
    apply_sagittal_flip,
    fdi_to_pair_class,
    PAIR_CLASS_TO_IDX,
)
from alignment.utils.transforms import apply_transform_numpy
from alignment.utils.registration import pca_prealign, icp_align
from alignment.utils.data import load_all_templates
from alignment.utils.metrics import compute_chamfer_numpy
from alignment.models.config import ICP_PARAMS_REAL, DEFAULT_GLOBAL_SCALE


# Default configuration
DEFAULT_N_SAMPLE_POINTS = 15000
DEFAULT_NETWORK_POINTS = 2048

# Display names for model types
MODEL_DISPLAY_NAMES = {
    'pointnet': 'PointNet',
    'pointnet2': 'PointNet++',
    'pointnetvae': 'PointNet VAE',
    'pointnet_icppca': 'rPointNet (PCA+NN)',
    'pointnet_icppca_correction': 'rPointNet Correction',
    'pointnetlk': 'PointNetLK',
    'pcaicp_pointnet': 'gPCA (NN-guided)',
    'pcaicp_pointnet_refine': 'gPCA-rPointNet',
    'icp': 'ICP (Classical)',
    'icppca': 'PCA+ICP (Classical)',
}

# Session name suffix -> registry model type
SESSION_SUFFIX_TO_MODEL_TYPE = {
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
    # Sessions retrained on proper-rotation pre-alignments (README, Notes)
    'pointnet_icppca_proper': 'pointnet_icppca',
    'pcaicp_pointnet_refine_proper': 'pcaicp_pointnet_refine',
}


def parse_model_type_from_session(session_name: str) -> str:
    """Extract model type from session folder name like '20260324_194924__model_pointnet'.

    Returns the registry model type string.
    """
    if '__model_' in session_name:
        suffix = session_name.split('__model_', 1)[1]
        return SESSION_SUFFIX_TO_MODEL_TYPE.get(suffix, suffix)
    return 'pointnet'  # fallback


def get_display_name(model_type: str) -> str:
    """Get human-readable display name for a model type."""
    return MODEL_DISPLAY_NAMES.get(model_type, model_type)


@dataclass
class AlignmentResult:
    """Result of mesh alignment."""

    # Aligned mesh (if input was mesh)
    mesh: Optional[trimesh.Trimesh] = None

    # Aligned point cloud
    points: np.ndarray = None

    # Original input
    original_points: np.ndarray = None
    original_mesh: Optional[trimesh.Trimesh] = None

    # Transformations
    preprocess_transform: np.ndarray = None  # 4x4, centers and scales
    alignment_transform: np.ndarray = None   # 4x4, learned rotation+translation
    final_transform: np.ndarray = None       # 4x4, combined

    # Metrics
    cd_template: float = None  # Chamfer distance to class template (x10^-3)

    # Network outputs (only for neural models)
    quaternion: np.ndarray = None  # (w, x, y, z)
    translation: np.ndarray = None  # (x, y, z)

    def save(self, output_path: str, format: str = None):
        """Save aligned mesh or points."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        suffix = format or output_path.suffix.lower()

        if suffix in ['.obj', '.ply', '.stl', '.off']:
            if self.mesh is not None:
                self.mesh.export(output_path)
            else:
                cloud = trimesh.points.PointCloud(self.points)
                cloud.export(output_path)
        elif suffix == '.npy':
            np.save(output_path, self.points)
        elif suffix == '.npz':
            np.savez(
                output_path,
                points=self.points,
                final_transform=self.final_transform,
                quaternion=self.quaternion,
                translation=self.translation,
            )
        else:
            raise ValueError(f"Unsupported format: {suffix}")

        return output_path


class AlignmentPipeline:
    """Model-type-aware mesh alignment pipeline.

    Supports all model types through a unified interface:
    - Classical: ICP, PCA+ICP, gPCA
    - Neural: PointNet, PointNet++, PointNetVAE, PointNetLK
    - Hybrid: rPointNet, gPCA-rPointNet

    Example:
        pipeline = AlignmentPipeline()  # Uses latest checkpoint
        result = pipeline.align("tooth.obj", tooth_num="11")
        result.save("aligned.obj")
    """

    def __init__(
        self,
        checkpoint: str = None,
        session: str = None,
        global_scale: float = DEFAULT_GLOBAL_SCALE,
        device: str = None,
        flip_left_teeth: bool = True,
    ):
        """Initialize the alignment pipeline.

        Args:
            checkpoint: Path to model checkpoint (.pt file). If None, auto-discovers.
            session: Session folder name (e.g. '20260324_194924__model_pointnet').
                     Overrides checkpoint if provided.
            global_scale: Normalization scale factor (1/max_span)
            device: Compute device ('cpu', 'cuda', or None for auto)
            flip_left_teeth: Apply sagittal flip to left-side teeth
        """
        self.global_scale = global_scale
        self.flip_left_teeth = flip_left_teeth

        # Determine device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # Resolve session and checkpoint
        if session:
            self.session_dir = self._resolve_session(session)
            self.checkpoint_path = self._find_checkpoint_in_session(self.session_dir)
        elif checkpoint:
            self.checkpoint_path = Path(checkpoint)
            if not self.checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
            self.session_dir = self.checkpoint_path.parent.parent
        else:
            self.checkpoint_path = self._find_checkpoint(None)
            self.session_dir = self.checkpoint_path.parent.parent

        # Determine model type from session name or config
        self.model_type = self._determine_model_type()

        # Load templates (needed by most model types)
        self.templates = load_all_templates(n_points=DEFAULT_NETWORK_POINTS)

        # Load model with type-specific setup
        self.model, self.config = self._load_model()

        print(f"Pipeline initialized:")
        print(f"  Device: {self.device}")
        print(f"  Model type: {self.model_type} ({get_display_name(self.model_type)})")
        print(f"  Session: {self.session_dir.name}")
        if self.checkpoint_path:
            print(f"  Checkpoint: {self.checkpoint_path.name}")

    def _resolve_session(self, session: str) -> Path:
        """Resolve session name to session directory."""
        sessions_dir = PROJECT_ROOT / "instance" / "sessions"
        session_dir = sessions_dir / session
        if session_dir.exists():
            return session_dir
        raise FileNotFoundError(f"Session not found: {session_dir}")

    def _find_checkpoint_in_session(self, session_dir: Path) -> Optional[Path]:
        """Find the best checkpoint in a session. Returns None for classical models."""
        checkpoint_dir = session_dir / "checkpoints"
        if not checkpoint_dir.exists():
            return None

        # Prefer highest step checkpoint
        step_files = sorted(
            checkpoint_dir.glob("step_*.pt"),
            key=lambda p: int(p.stem.split('_')[1]),
            reverse=True
        )
        if step_files:
            return step_files[0]

        pt_files = sorted(checkpoint_dir.glob("*.pt"), reverse=True)
        return pt_files[0] if pt_files else None

    def _determine_model_type(self) -> str:
        """Determine model type from session folder name, with config as fallback.

        Session folder name is the primary source because some models (e.g. rPointNet)
        use a generic architecture type in config (e.g. 'pointnet') but the session
        name captures the full pipeline type ('pointnet_icppca').
        """
        # Primary: session folder name (most reliable)
        if '__model_' in self.session_dir.name:
            return parse_model_type_from_session(self.session_dir.name)

        # Fallback: config.yaml
        config_path = self.session_dir / 'config.yaml'
        if config_path.exists():
            with open(config_path) as f:
                config = yaml.safe_load(f)
            model_type = config.get('model', {}).get('type', '')
            if model_type:
                return model_type

        return 'pointnet'  # last resort

    def _load_model(self):
        """Load model with type-specific setup.

        Returns:
            (model, config) tuple
        """
        config = {}

        # Read session config
        config_path = self.session_dir / 'config.yaml'
        if config_path.exists():
            with open(config_path) as f:
                config = yaml.safe_load(f)

        model_config = config.get('model', {})

        # --- Classical models: ICP, ICPPCA ---
        if self.model_type in ('icp', 'icppca'):
            model = build_model(
                model_type=self.model_type,
                global_scale=self.global_scale,
                templates=self.templates,
            )
            return model, config

        # --- gPCA (classical wrapper around frozen PointNet) ---
        if self.model_type == 'pcaicp_pointnet':
            model = build_model(
                model_type='pcaicp_pointnet',
                global_scale=self.global_scale,
                templates=self.templates,
            )
            # Load the frozen PointNet -- find it from the pointnet session
            pointnet_ckpt = self._find_pointnet_checkpoint(config)
            if pointnet_ckpt:
                model.load_pointnet(str(pointnet_ckpt), device=self.device)
                print(f"  gPCA: loaded PointNet from {pointnet_ckpt.name}")
            else:
                print("  WARNING: gPCA has no PointNet checkpoint")
            return model, config

        # --- Neural and hybrid models that need checkpoint loading ---
        if self.checkpoint_path is None:
            raise FileNotFoundError(
                f"Model type '{self.model_type}' requires a checkpoint but none found "
                f"in session {self.session_dir.name}"
            )

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        ckpt_config = checkpoint.get('config', {})
        ckpt_model_config = ckpt_config.get('model', {})

        # Use checkpoint config if session config is sparse
        if not model_config:
            model_config = ckpt_model_config

        # --- gPCA-rPointNet (3-stage hybrid) ---
        if self.model_type == 'pcaicp_pointnet_refine':
            model = build_model(
                model_type='pcaicp_pointnet_refine',
                feature_dim=model_config.get('feature_dim', 1024),
                dropout=0.0,  # No dropout at inference
                use_6d_rotation=model_config.get('use_6d_rotation', True),
                num_classes=model_config.get('num_classes', 7),
                class_embedding_dim=model_config.get('class_embedding_dim', 64),
                global_scale=self.global_scale,
                templates=self.templates,
            )

            # Load Stage 1 (frozen coarse PointNet)
            stage1_ckpt = self._find_stage1_checkpoint(config, model_config)
            if stage1_ckpt:
                model.load_stage1(str(stage1_ckpt))
                print(f"  Stage 1: loaded from {stage1_ckpt.name}")

            # Load Stage 3 (trained refinement) from the session checkpoint
            # The checkpoint contains stage3 weights prefixed with 'stage3.'
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)

            # Ensure templates are propagated to internal icppca
            model.templates = self.templates
            model.icppca.templates = self.templates

            model = model.to(self.device)
            model.stage1.train(False)
            model.stage3.train(False)
            return model, config

        # --- PointNetLK ---
        if self.model_type == 'pointnetlk':
            model = build_model(
                model_type='pointnetlk',
                feature_dim=model_config.get('feature_dim', 1024),
                num_classes=model_config.get('num_classes', 7),
                delta=model_config.get('delta', 0.01),
                learn_delta=model_config.get('learn_delta', False),
                max_iter=model_config.get('max_iter', 10),
            )
            # Register template buffers before loading state_dict
            # (state_dict contains template_0..6 as registered buffers)
            model.set_templates(self.templates)
            model.load_state_dict(checkpoint['model_state_dict'])
            model = model.to(self.device)
            model.train(False)
            return model, config

        # --- Standard neural models: pointnet, pointnet2, pointnetvae,
        #     pointnet_icppca, pointnet_icppca_correction ---
        model = build_model(
            model_type=self.model_type,
            feature_dim=model_config.get('feature_dim', 1024),
            dropout=0.0,
            use_6d_rotation=model_config.get('use_6d_rotation', True),
            num_classes=model_config.get('num_classes', 7),
            class_embedding_dim=model_config.get('class_embedding_dim', 64),
        )

        state_dict = checkpoint['model_state_dict']

        # For pointnet_icppca: the checkpoint was saved as a bare PointNet
        # (keys like 'encoder.stn...') but PointNetICPPCA wraps it under
        # self.pointnet (expecting 'pointnet.encoder.stn...'). Remap keys.
        if self.model_type in ('pointnet_icppca', 'pointnet_icppca_correction'):
            model_keys = set(model.state_dict().keys())
            if not any(k.startswith('pointnet.') for k in state_dict):
                state_dict = {f'pointnet.{k}': v for k, v in state_dict.items()}

        model.load_state_dict(state_dict, strict=False)
        model = model.to(self.device)
        model.train(False)
        return model, config

    def _find_pointnet_checkpoint(self, config: dict) -> Optional[Path]:
        """Find the PointNet checkpoint for gPCA or gPCA-rPointNet models.

        Looks in: (1) config stage1_checkpoint, (2) any pointnet session.
        """
        # Check config for explicit path
        stage1_path = config.get('model', {}).get('stage1_checkpoint', '')
        if stage1_path:
            full_path = PROJECT_ROOT / stage1_path
            if full_path.exists():
                return full_path

        # Search for a pointnet session
        sessions_dir = PROJECT_ROOT / "instance" / "sessions"
        for session_dir in sorted(sessions_dir.iterdir(), reverse=True):
            if ('__model_pointnet' in session_dir.name
                    and 'icppca' not in session_dir.name
                    and 'lk' not in session_dir.name
                    and 'pcaicp' not in session_dir.name):
                ckpt = self._find_checkpoint_in_session(session_dir)
                if ckpt:
                    return ckpt
        return None

    def _find_stage1_checkpoint(self, config: dict, model_config: dict) -> Optional[Path]:
        """Find Stage 1 checkpoint for gPCA-rPointNet."""
        # Check model config
        stage1_path = (model_config.get('stage1_checkpoint', '')
                       or config.get('model', {}).get('stage1_checkpoint', ''))
        if stage1_path:
            full_path = PROJECT_ROOT / stage1_path
            if full_path.exists():
                return full_path

        # Fallback: find pointnet session
        return self._find_pointnet_checkpoint(config)

    def _find_checkpoint(self, checkpoint: str = None) -> Path:
        """Find checkpoint file (legacy auto-discovery)."""
        if checkpoint:
            path = Path(checkpoint)
            if path.exists():
                return path
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

        sessions_dir = PROJECT_ROOT / "instance" / "sessions"
        if not sessions_dir.exists():
            raise FileNotFoundError(
                f"No sessions found. Train a model first with:\n"
                f"  ./run.sh train"
            )

        for session in sorted(sessions_dir.iterdir(), key=lambda x: x.name, reverse=True):
            if not session.is_dir() or not session.name[0].isdigit():
                continue
            ckpt = self._find_checkpoint_in_session(session)
            if ckpt:
                return ckpt

        raise FileNotFoundError(
            f"No checkpoints found in any session under {sessions_dir}."
        )

    def align(
        self,
        input_path: Union[str, Path],
        tooth_num: str = None,
        n_sample_points: int = DEFAULT_N_SAMPLE_POINTS,
    ) -> AlignmentResult:
        """Align a mesh file."""
        input_path = Path(input_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        mesh = trimesh.load(input_path, process=False)
        return self.align_mesh(mesh, tooth_num, n_sample_points)

    def align_mesh(
        self,
        mesh: trimesh.Trimesh,
        tooth_num: str = None,
        n_sample_points: int = DEFAULT_N_SAMPLE_POINTS,
    ) -> AlignmentResult:
        """Align a trimesh object."""
        # Sample points from mesh surface using Poisson disk sampling (Open3D)
        if hasattr(mesh, 'vertices') and hasattr(mesh, 'faces'):
            try:
                o3d_mesh = o3d.geometry.TriangleMesh()
                o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
                o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)
                o3d_mesh.compute_vertex_normals()

                pcd = o3d_mesh.sample_points_poisson_disk(n_sample_points)
                points = np.array(pcd.points, dtype=np.float32)
                np.random.shuffle(points)
            except Exception:
                n = len(mesh.vertices)
                if n >= n_sample_points:
                    idx = np.random.choice(n, n_sample_points, replace=False)
                else:
                    idx = np.random.choice(n, n_sample_points, replace=True)
                points = mesh.vertices[idx]
        else:
            points = np.array(mesh.vertices)

        points = points.astype(np.float32)
        original_points = points.copy()

        result = self.align_points(points, tooth_num)

        # Apply transformation to mesh
        if hasattr(mesh, 'faces') and len(mesh.faces) > 0:
            aligned_mesh = mesh.copy()
            aligned_mesh.apply_transform(result.final_transform)
            result.mesh = aligned_mesh
            result.original_mesh = mesh

        result.original_points = original_points
        return result

    def align_points(
        self,
        points: np.ndarray,
        tooth_num: str = None,
    ) -> AlignmentResult:
        """Align a point cloud. Dispatches to the correct pipeline based on model type."""
        points = np.asarray(points, dtype=np.float32)

        # Step 1: Preprocessing (center + scale)
        normalized, preprocess_T = normalize_point_cloud(points, self.global_scale)

        # Step 2: Handle left-side teeth (mirror to right-side reference)
        if self.flip_left_teeth and tooth_num and is_left_tooth(tooth_num):
            normalized, preprocess_T = apply_sagittal_flip(normalized, preprocess_T)

        # Step 3: Get class info from tooth number
        if tooth_num:
            pair_class = fdi_to_pair_class(tooth_num)
            class_idx = PAIR_CLASS_TO_IDX.get(pair_class, 0)
        else:
            pair_class = 'U1'
            class_idx = 0

        # Step 4: Dispatch to model-type-specific alignment
        if self.model_type in ('icp', 'icppca'):
            result = self._align_classical(points, normalized, preprocess_T, pair_class)
        elif self.model_type == 'pcaicp_pointnet':
            result = self._align_gpca(points, normalized, preprocess_T, pair_class)
        elif self.model_type in ('pointnet_icppca', 'pointnet_icppca_correction'):
            result = self._align_icppca_then_nn(
                points, normalized, preprocess_T, pair_class, class_idx)
        else:
            result = self._align_neural(
                points, normalized, preprocess_T, pair_class, class_idx)

        # Step 5: Compute CD template metric
        template = self.templates.get(pair_class)
        if template is not None and result.points is not None:
            aligned_sub = subsample_points(result.points, DEFAULT_NETWORK_POINTS, seed=42)
            template_sub = subsample_points(template, DEFAULT_NETWORK_POINTS, seed=42)
            result.cd_template = float(compute_chamfer_numpy(aligned_sub, template_sub))

        return result

    def _align_classical(
        self, original_points, normalized, preprocess_T, pair_class
    ) -> AlignmentResult:
        """Alignment for classical models (ICP, PCA+ICP).

        These models take normalized numpy points and return a 4x4 transformation.
        """
        # Subsample for registration
        sampled = subsample_points(normalized, DEFAULT_NETWORK_POINTS, seed=42)

        # compute_transform returns a 4x4 numpy matrix
        alignment_T = self.model.compute_transform(
            source=sampled,
            pair_class=pair_class,
        )
        alignment_T = alignment_T.astype(np.float32)

        # Combined transform: alignment @ preprocess
        final_T = alignment_T @ preprocess_T

        # Apply to original points
        aligned_points = apply_transform_numpy(original_points, final_T)

        return AlignmentResult(
            points=aligned_points,
            preprocess_transform=preprocess_T,
            alignment_transform=alignment_T,
            final_transform=final_T,
            quaternion=np.zeros(4, dtype=np.float32),
            translation=alignment_T[:3, 3],
        )

    def _align_gpca(
        self, original_points, normalized, preprocess_T, pair_class
    ) -> AlignmentResult:
        """Alignment for gPCA (NN-guided PCA selection + ICP).

        Classical model that uses a frozen PointNet internally.
        """
        # Subsample for registration
        sampled = subsample_points(normalized, DEFAULT_NETWORK_POINTS, seed=42)

        # compute_transform handles: PointNet coarse -> PCA snap -> ICP refine
        alignment_T = self.model.compute_transform(
            source=sampled,
            pair_class=pair_class,
        )
        alignment_T = alignment_T.astype(np.float32)

        final_T = alignment_T @ preprocess_T
        aligned_points = apply_transform_numpy(original_points, final_T)

        return AlignmentResult(
            points=aligned_points,
            preprocess_transform=preprocess_T,
            alignment_transform=alignment_T,
            final_transform=final_T,
            quaternion=np.zeros(4, dtype=np.float32),
            translation=alignment_T[:3, 3],
        )

    def _align_icppca_then_nn(
        self, original_points, normalized, preprocess_T, pair_class, class_idx
    ) -> AlignmentResult:
        """Alignment for rPointNet (PCA+ICP preprocessing, then NN residual).

        The NN was trained on PCA+ICP pre-aligned data, so we must replicate
        that preprocessing before running the network.
        """
        # PCA+ICP preprocessing (on subsampled points for computation)
        icppca_T = np.eye(4, dtype=np.float32)
        template = self.templates.get(pair_class)
        if template is not None:
            normalized_sub = subsample_points(normalized, DEFAULT_NETWORK_POINTS, seed=42)
            template_sub = subsample_points(template, DEFAULT_NETWORK_POINTS, seed=42)

            # PCA pre-alignment
            pca_result = pca_prealign(normalized_sub, template_sub, return_transform=True)
            pca_T = pca_result.transformation

            # ICP refinement
            params = ICP_PARAMS_REAL.get(
                pair_class, {'max_correspondence': 2, 'voxel_size': 0.125})
            max_corr_scaled = params['max_correspondence'] * self.global_scale
            voxel_size_scaled = params['voxel_size'] * self.global_scale

            icp_result = icp_align(
                pca_result.aligned_points, template_sub,
                max_correspondence=max_corr_scaled,
                voxel_size=voxel_size_scaled,
                compute_cd=False
            )
            icp_T = icp_result.transformation
            icppca_T = (icp_T @ pca_T).astype(np.float32)

            # Apply to full normalized cloud
            normalized = apply_transform_numpy(normalized, icppca_T)

        # Subsample for network
        sampled = subsample_points(normalized, DEFAULT_NETWORK_POINTS)

        # Run neural network
        with torch.no_grad():
            input_tensor = (torch.from_numpy(sampled).float()
                            .unsqueeze(0).to(self.device))
            class_idx_tensor = torch.tensor(
                [class_idx], dtype=torch.long, device=self.device)

            result = self.model(input_tensor, class_idx_tensor)

            quaternion = result['rotation'][0].cpu().numpy()
            translation = result['translation'][0].cpu().numpy()
            nn_T = result['transform'][0].cpu().numpy()

        # Combined: nn @ icppca @ preprocess
        final_T = nn_T @ icppca_T @ preprocess_T
        aligned_points = apply_transform_numpy(original_points, final_T)

        return AlignmentResult(
            points=aligned_points,
            preprocess_transform=preprocess_T,
            alignment_transform=nn_T @ icppca_T,
            final_transform=final_T,
            quaternion=quaternion,
            translation=translation,
        )

    def _align_neural(
        self, original_points, normalized, preprocess_T, pair_class, class_idx
    ) -> AlignmentResult:
        """Alignment for standard neural models.

        Works for: pointnet, pointnet2, pointnetvae, pointnetlk, pcaicp_pointnet_refine.

        For pcaicp_pointnet_refine, the model's forward() runs all 3 stages
        (Stage 1: frozen PointNet -> Stage 2: PCA snap+ICP -> Stage 3: NN refine)
        internally, so we just call forward() like any other neural model.
        """
        sampled = subsample_points(normalized, DEFAULT_NETWORK_POINTS)

        with torch.no_grad():
            input_tensor = (torch.from_numpy(sampled).float()
                            .unsqueeze(0).to(self.device))
            class_idx_tensor = torch.tensor(
                [class_idx], dtype=torch.long, device=self.device)

            result = self.model(input_tensor, class_idx_tensor)

            quaternion = result['rotation'][0].cpu().numpy()
            translation = result['translation'][0].cpu().numpy()
            alignment_T = result['transform'][0].cpu().numpy()

        final_T = alignment_T @ preprocess_T
        aligned_points = apply_transform_numpy(original_points, final_T)

        return AlignmentResult(
            points=aligned_points,
            preprocess_transform=preprocess_T,
            alignment_transform=alignment_T,
            final_transform=final_T,
            quaternion=quaternion,
            translation=translation,
        )


def align_mesh(
    input_path: Union[str, Path],
    output_path: Union[str, Path] = None,
    checkpoint: str = None,
    session: str = None,
    tooth_num: str = None,
    global_scale: float = DEFAULT_GLOBAL_SCALE,
) -> AlignmentResult:
    """Convenience function to align a mesh file."""
    pipeline = AlignmentPipeline(
        checkpoint=checkpoint,
        session=session,
        global_scale=global_scale,
    )

    result = pipeline.align(input_path, tooth_num=tooth_num)

    if output_path:
        result.save(output_path)
        print(f"Saved aligned mesh to: {output_path}")

    return result


def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Align tooth mesh to canonical pose',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument('input', type=str,
                        help='Input mesh file (OBJ, PLY, STL, etc.)')
    parser.add_argument('-o', '--output', type=str, default=None,
                        help='Output file path (default: input_aligned.obj)')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Model checkpoint (default: latest)')
    parser.add_argument('--session', type=str, default=None,
                        help='Session name (e.g. 20260324_194924__model_pointnet)')
    parser.add_argument('--tooth', type=str, default=None,
                        help='Tooth number in FDI notation (e.g., 11, 21, 36)')
    parser.add_argument('--global-scale', type=float, default=DEFAULT_GLOBAL_SCALE,
                        help=f'Normalization scale (default: {DEFAULT_GLOBAL_SCALE})')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU inference')

    args = parser.parse_args()

    if args.output is None:
        input_path = Path(args.input)
        args.output = (input_path.parent
                       / f"{input_path.stem}_aligned{input_path.suffix}")

    result = align_mesh(
        input_path=args.input,
        output_path=args.output,
        checkpoint=args.checkpoint,
        session=args.session,
        tooth_num=args.tooth,
        global_scale=args.global_scale,
    )

    print(f"\nAlignment complete!")
    if result.quaternion is not None:
        print(f"  Quaternion: [{', '.join(f'{x:.4f}' for x in result.quaternion)}]")
    if result.translation is not None:
        print(f"  Translation: [{', '.join(f'{x:.4f}' for x in result.translation)}]")


if __name__ == '__main__':
    main()
