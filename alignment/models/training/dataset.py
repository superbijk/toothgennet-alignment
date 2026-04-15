"""
PyTorch Dataset for tooth alignment training.

This module provides the SINGLE SOURCE OF TRUTH for point cloud preprocessing.
ALL preprocessing (center, scale, sagittal flip) MUST go through Dataset class methods.

Architecture:
- Dataset class: handles ALL preprocessing via class methods
  - preprocess_single(): single point cloud (numpy) → preprocessed (numpy)
  - preprocess_batch(): batched point clouds (tensor) → preprocessed (tensor)
- Model class: handles ONLY alignment prediction
  - forward(): preprocessed points → rotation, translation, transform

Usage:
    # Training (standard)
    source_preprocessed = PairedAlignmentDataset.preprocess_batch(
        source_raw, is_left_mask, global_scale
    )
    result = model(source_preprocessed)

    # Training (with pre-computed transforms, e.g., for pointnet_icppca)
    dataset = PairedAlignmentDataset(
        hdf5_path=...,
        transforms_path=session_dir / 'data' / 'transforms.pkl',  # Load cached
        model=icppca_model,  # For computing new transforms if cache missing
    )

    # Inference
    preprocessed = PairedAlignmentDataset.preprocess_single(
        raw_points, tooth_class, global_scale
    )
    result = model(preprocessed)
"""

import numpy as np
import h5py
import torch
import pickle
from torch.utils.data import Dataset
from pathlib import Path
from typing import Dict, Tuple, List, Union, Optional, Callable, Any

from alignment.utils.preprocessing import (
    subsample_points,
    is_left_tooth,
    fdi_to_pair_class,
    PAIR_CLASS_TO_IDX,
)

# Default global scale (from training data: 1 / max_span_centroid)
DEFAULT_GLOBAL_SCALE = 0.08075978808631606


class PairedAlignmentDataset(Dataset):
    """
    Dataset for pre-built training dataset (3dteethseg_canonicalized_u1to7_dataset.hdf5).

    This class is the SINGLE SOURCE OF TRUTH for point cloud preprocessing.
    ALL preprocessing MUST go through the class methods below.

    Dataset HDF5 contains:
    - source_points: RAW sampled_points_15k (NOT preprocessed)
    - target_points: aligned points from processed dataset (AS-IS, already canonical)
    - tooth_class, person_stem: metadata

    Preprocessing Pipeline (via class methods):
    1. Center at origin: points - centroid
    2. Scale: points * global_scale
    3. Sagittal flip: X *= -1 for left-side teeth

    Class Methods (use these for ALL preprocessing):
    - preprocess_single(): single point cloud (numpy) → preprocessed (numpy)
    - preprocess_batch(): batched point clouds (tensor) → preprocessed (tensor)

    Training Loop:
    1. source_preprocessed = cls.preprocess_batch(source_raw, is_left, global_scale)
    2. source_aug = source_preprocessed @ aug_rotation.T
    3. result = model(source_aug)
    4. aligned = model.apply_transform(source_aug, result['transform'])
    5. loss = CD(aligned, target)
    """

    # =========================================================================
    # CLASS METHODS - SINGLE SOURCE OF TRUTH FOR PREPROCESSING
    # =========================================================================

    @classmethod
    def preprocess_single(
        cls,
        points: np.ndarray,
        tooth_class: str,
        global_scale: float = DEFAULT_GLOBAL_SCALE,
    ) -> np.ndarray:
        """
        Preprocess a single point cloud (numpy).

        This is the ONE-STOP preprocessing method for inference/visualization.
        Applies: center → scale → sagittal flip (if left tooth)

        Args:
            points: (N, 3) raw point cloud
            tooth_class: FDI tooth number (e.g., '11', '21', '16')
            global_scale: Scale factor (default: 1/max_span_centroid)

        Returns:
            preprocessed: (N, 3) centered, scaled, and flipped point cloud
        """
        # 1. Center at origin
        centroid = points.mean(axis=0)
        centered = points - centroid

        # 2. Scale
        scaled = centered * global_scale

        # 3. Sagittal flip for left-side teeth
        if is_left_tooth(tooth_class):
            scaled[:, 0] *= -1

        return scaled.astype(np.float32)

    @classmethod
    def preprocess_batch(
        cls,
        points: torch.Tensor,
        is_left_mask: torch.Tensor,
        global_scale: float = DEFAULT_GLOBAL_SCALE,
    ) -> torch.Tensor:
        """
        Preprocess a batch of point clouds (tensor).

        This is the ONE-STOP preprocessing method for training.
        Applies: center → scale → sagittal flip (based on mask)

        Args:
            points: (B, N, 3) raw point clouds
            is_left_mask: (B,) boolean tensor, True for left-side teeth
            global_scale: Scale factor (default: 1/max_span_centroid)

        Returns:
            preprocessed: (B, N, 3) centered, scaled, and flipped point clouds
        """
        # 1. Center at origin
        centroid = points.mean(dim=1, keepdim=True)  # (B, 1, 3)
        centered = points - centroid

        # 2. Scale
        scaled = centered * global_scale

        # 3. Sagittal flip for left-side teeth (flip X-axis where mask is True)
        if is_left_mask.any():
            # Create flip multiplier: -1 for left teeth, +1 for right teeth
            flip_x = torch.ones(points.shape[0], 1, 1, device=points.device)
            flip_x[is_left_mask] = -1
            scaled = scaled * torch.cat([flip_x, torch.ones_like(flip_x), torch.ones_like(flip_x)], dim=2)

        return scaled

    @classmethod
    # =========================================================================
    # DATASET IMPLEMENTATION
    # =========================================================================

    def __init__(
        self,
        hdf5_path: Union[str, Path],
        n_points: int = 2048,
        global_scale: float = DEFAULT_GLOBAL_SCALE,
        augment: bool = False,
        augment_rotation_range: float = np.pi,  # Full SO(3) by default
        augment_translation_range: float = 0.1,
        transforms_path: Optional[Path] = None,
        model: Optional[Any] = None,
        sample_ids: Optional[List[str]] = None,
        templates: Optional[Dict[str, np.ndarray]] = None,
    ):
        """
        Args:
            hdf5_path: Path to 3dteethseg_canonicalized_u1to7_dataset.hdf5
            n_points: Number of points to sample
            global_scale: Scale factor for preprocessing (stored for preprocess_batch)
            augment: Whether to generate augmentation rotation matrix
            augment_rotation_range: Max rotation in radians (default: π for full SO(3))
            augment_translation_range: Max translation magnitude
            transforms_path: Path to load/save pre-computed transforms (transforms.pkl)
            model: Model with compute_transform() method for computing new transforms
            sample_ids: Optional list of sample IDs to use (for subset loading)
            templates: Dict mapping pair_class (e.g., 'U1') to template points (N, 3).
                       Required when using transforms_path with a model to ensure
                       training uses the same alignment target as inference.
        """
        self.hdf5_path = Path(hdf5_path)
        self.n_points = n_points
        self.global_scale = global_scale
        self.augment = augment
        self.augment_rotation_range = augment_rotation_range
        self.augment_translation_range = augment_translation_range
        self.transforms_path = Path(transforms_path) if transforms_path else None

        # Load sample IDs
        with h5py.File(self.hdf5_path, 'r') as f:
            all_sample_ids = sorted([k for k in f.keys() if k.isdigit()])

        # Use provided sample_ids or all
        self.sample_ids = sample_ids if sample_ids is not None else all_sample_ids

        print(f"Loaded {len(self.sample_ids)} samples")
        if augment:
            print(f"Augmentation: rotation_range={augment_rotation_range:.4f} rad ({np.degrees(augment_rotation_range):.1f}°)")

        # Transform cache for pre-alignment (e.g., ICPPCA)
        self._transforms: Dict[str, np.ndarray] = {}
        self._use_transforms = False
        self._templates = templates  # Store templates for transform computation

        # Load or compute transforms if path provided
        if self.transforms_path:
            self._use_transforms = True
            if self.transforms_path.exists():
                self._load_transforms()
            elif model is not None and hasattr(model, 'compute_transform'):
                if templates is None:
                    print(f"  WARNING: No templates provided for transform computation.")
                    print(f"           Transforms will be computed against per-sample targets,")
                    print(f"           which may cause training/inference mismatch.")
                self._precompute_transforms(model)
            else:
                print(f"  Transform cache not found and no model provided")

    def _load_transforms(self):
        """Load pre-computed transforms from disk."""
        try:
            with open(self.transforms_path, 'rb') as f:
                self._transforms = pickle.load(f)
            print(f"  Loaded {len(self._transforms)} transforms from cache")
        except Exception as e:
            print(f"  Warning: Could not load transforms: {e}")
            self._transforms = {}

    def _precompute_transforms(self, model):
        """Compute transforms for all samples using model.

        IMPORTANT: When templates are provided, transforms are computed against
        the canonical template for each pair class. This ensures training and
        inference use the same alignment target distribution.

        Without templates, transforms are computed against per-sample targets,
        which can cause training/inference mismatch for hybrid models like
        pointnet_icppca.
        """
        from tqdm import tqdm

        # Check which samples need computation
        missing = [sid for sid in self.sample_ids if sid not in self._transforms]

        if not missing:
            print(f"  All {len(self.sample_ids)} transforms ready")
            return

        # Log alignment target mode
        if self._templates:
            print(f"  Computing {len(missing)} transforms (aligned to TEMPLATES)...")
        else:
            print(f"  Computing {len(missing)} transforms (aligned to per-sample targets)...")

        with h5py.File(self.hdf5_path, 'r') as f:
            for i, sample_id in enumerate(tqdm(missing, desc="  Computing transforms")):
                grp = f[sample_id]
                source_raw = grp['source_points'][:].astype(np.float32)
                tooth_class = grp.attrs['tooth_class']

                # Preprocess source
                source_pp = self.preprocess_single(source_raw, tooth_class, self.global_scale)
                pair_class = fdi_to_pair_class(tooth_class)

                # Subsample source for transform computation (fixed seed for consistency)
                source_sub = subsample_points(source_pp, self.n_points, seed=42)

                # Use template if available, otherwise fall back to per-sample target
                if self._templates and pair_class in self._templates:
                    # Align to canonical template (matches inference)
                    template = self._templates[pair_class]
                    target_sub = subsample_points(template, self.n_points, seed=42)
                else:
                    # Fall back to per-sample target (legacy behavior)
                    target = grp['target_points'][:].astype(np.float32)
                    target_sub = subsample_points(target, self.n_points, seed=42)

                # Compute transform using model
                T = model.compute_transform(source_sub, target_sub, pair_class)
                self._transforms[sample_id] = T

                # Save periodically
                if (i + 1) % 500 == 0:
                    self._save_transforms()

        # Final save
        self._save_transforms()
        print(f"  Computed and cached {len(missing)} transforms")

    def _save_transforms(self):
        """Save transform cache to disk."""
        if not self.transforms_path:
            return
        try:
            self.transforms_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.transforms_path, 'wb') as f:
                pickle.dump(self._transforms, f)
        except Exception as e:
            print(f"  Warning: Could not save transforms: {e}")

    def _apply_transform(self, points: np.ndarray, T: np.ndarray) -> np.ndarray:
        """Apply 4x4 transformation to points."""
        R = T[:3, :3]
        t = T[:3, 3]
        return (points @ R.T + t).astype(np.float32)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a training sample.

        Behavior depends on whether transforms are configured:

        WITHOUT transforms (standard training):
            Returns RAW source points (only subsampled, NO preprocessing).
            Preprocessing (center, scale, flip) is done via preprocess_batch() in train loop.

        WITH transforms (e.g., pointnet_icppca):
            Returns pre-aligned source points with cached transform applied.
            Source is preprocessed + transformed, ready for NN.

        Returns:
            source_raw or source_points: (N, 3) points (raw or pre-aligned)
            target_points: (N, 3) canonical pose points
            is_left: bool, True if left-side tooth (for preprocessing)
            aug_rotation: (3, 3) rotation matrix for augmentation
            aug_translation: (3,) translation for augmentation
            tooth_class: FDI tooth number
            pair_class: Tooth pair class (U1-U7)
            class_idx: Index for class conditioning
            person_stem: sample identifier
            sample_id: sample ID in HDF5
            idx: sample index
        """
        sample_id = self.sample_ids[idx]

        with h5py.File(self.hdf5_path, 'r') as f:
            grp = f[sample_id]

            # Load RAW source points (NOT preprocessed)
            # Shape: (15000, 3), units: mm, range: e.g. X=[3,12], Y=[-23,-15], Z=[-91,-82]
            source_points = grp['source_points'][:].astype(np.float32)
            # Load target points (AS-IS from processed dataset, already canonical)
            # Shape: (15000, 3), units: normalized, range: ~[-0.5, 0.6], centroid ~[0, 0, 0.3]
            target_points = grp['target_points'][:].astype(np.float32)

            tooth_class = grp.attrs['tooth_class']
            person_stem = grp.attrs['person_stem']

            # Load transformation_matrix if available (maps raw mm → canonical normalized)
            # Shape: (4, 4), R block = global_scale * R_pure, det(R) = scale^3
            # Example: column norms ≈ 0.08076, t = [-0.23, 3.46, 6.48]
            T_stored = None
            if 'transformation_matrix' in grp:
                T_stored = grp['transformation_matrix'][:].astype(np.float64)

        # Get class info
        pair_class = fdi_to_pair_class(tooth_class)
        class_idx = PAIR_CLASS_TO_IDX.get(pair_class, 0)
        is_left = is_left_tooth(tooth_class)

        # Check if using pre-computed transforms (e.g., for pointnet_icppca)
        if self._use_transforms and sample_id in self._transforms:
            # =================================================================
            # MODE: Pre-aligned source (for hybrid models like pointnet_icppca)
            #
            # Transform chain:
            #   raw (mm) → preprocess (center+scale+flip) → T_icppca → pre-aligned
            #   T_stored maps: raw → target (bundles preprocess + alignment)
            #
            # T_gt (residual correction) = T_alignment @ inv(T_icppca)
            #   where T_alignment = T_stored @ inv(T_preprocess)
            #   maps pre-aligned → target, verified: ~1-2° rotation, ~0.005 translation
            # =================================================================

            # 1. Preprocess full source (center, scale, flip)
            # Output: (15000, 3), centered at origin, scaled by global_scale, flipped if left
            source_pp = self.preprocess_single(source_points, tooth_class, self.global_scale)

            # 2. Apply cached PCA-ICP transform to full point cloud
            # T_icppca: (4, 4), maps preprocessed → pre-aligned (close to canonical)
            T_icppca = self._transforms[sample_id]
            source_aligned = self._apply_transform(source_pp, T_icppca)
            # source_aligned: (15000, 3), range ~[-0.5, 0.6], close to target

            # 3. Random subsample (augmentation via point selection, different each epoch)
            source_aligned = subsample_points(source_aligned, self.n_points)
            # source_aligned: (n_points, 3)

            target_for_loss = subsample_points(target_points, self.n_points)
            # target_for_loss: (n_points, 3)

            # 4. Compute T_gt (residual correction: pre-aligned → target)
            #    T_gt = T_alignment @ inv(T_icppca)
            #    where T_alignment = T_stored @ inv(T_preprocess)
            T_gt = np.eye(4, dtype=np.float32)
            if T_stored is not None:
                centroid = source_points.mean(axis=0).astype(np.float64)
                flip_vec = np.array([-1.0, 1.0, 1.0]) if is_left else np.array([1.0, 1.0, 1.0])
                D = np.diag(self.global_scale * flip_vec)
                T_preprocess = np.eye(4)
                T_preprocess[:3, :3] = D
                T_preprocess[:3, 3] = -D @ centroid

                T_alignment = T_stored @ np.linalg.inv(T_preprocess)
                T_gt = (T_alignment @ np.linalg.inv(T_icppca.astype(np.float64))).astype(np.float32)

            # No rotation augmentation for pre-aligned data
            aug_rotation = np.eye(3, dtype=np.float32)
            aug_translation = np.zeros(3, dtype=np.float32)

            return {
                'source_points': torch.from_numpy(source_aligned).float(),  # (N,3) pre-aligned
                'target_points': torch.from_numpy(target_for_loss).float(),  # (N,3) canonical
                'T_gt': torch.from_numpy(T_gt).float(),  # (4,4) residual: pre-aligned → target
                'is_left': torch.tensor(is_left, dtype=torch.bool),
                'aug_rotation': torch.from_numpy(aug_rotation).float(),
                'aug_translation': torch.from_numpy(aug_translation).float(),
                'tooth_class': tooth_class,
                'pair_class': pair_class,
                'class_idx': torch.tensor(class_idx, dtype=torch.long),
                'person_stem': person_stem,
                'sample_id': sample_id,
                'idx': idx,
            }
        else:
            # MODE: Standard training (raw source, preprocessing in train loop)
            # ONLY SUBSAMPLE - NO PREPROCESSING HERE
            source_points = subsample_points(source_points, self.n_points)
            target_points = subsample_points(target_points, self.n_points)

            # AUGMENTATION (rotation matrix, applied in train loop)
            if self.augment:
                aug_rotation, aug_translation = self._generate_augmentation()
            else:
                aug_rotation = np.eye(3, dtype=np.float32)
                aug_translation = np.zeros(3, dtype=np.float32)

            return {
                'source_raw': torch.from_numpy(source_points).float(),  # Raw, needs preprocessing
                'target_points': torch.from_numpy(target_points).float(),
                'is_left': torch.tensor(is_left, dtype=torch.bool),
                'aug_rotation': torch.from_numpy(aug_rotation).float(),
                'aug_translation': torch.from_numpy(aug_translation).float(),
                'tooth_class': tooth_class,
                'pair_class': pair_class,
                'class_idx': torch.tensor(class_idx, dtype=torch.long),
                'person_stem': person_stem,
                'sample_id': sample_id,
                'idx': idx,
            }

    def _generate_augmentation(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generate random rotation matrix and translation for augmentation.

        Uses uniform random rotation sampling on SO(3) for full rotation coverage.

        Returns:
            rotation: (3, 3) rotation matrix
            translation: (3,) translation vector
        """
        # Uniform random rotation using axis-angle
        if self.augment_rotation_range >= np.pi * 0.9:
            # Full rotation: sample uniformly from SO(3)
            axis = np.random.randn(3)
            axis = axis / (np.linalg.norm(axis) + 1e-8)
            angle = np.random.uniform(0, np.pi)
        else:
            # Limited rotation: random axis with bounded angle
            axis = np.random.randn(3)
            axis = axis / (np.linalg.norm(axis) + 1e-8)
            angle = np.random.uniform(0, self.augment_rotation_range)

        # Rodrigues' rotation formula: R = I + sin(θ)K + (1-cos(θ))K²
        K = np.array([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0]
        ])
        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
        R = R.astype(np.float32)

        # Random translation
        translation = np.random.uniform(
            -self.augment_translation_range,
            self.augment_translation_range,
            size=3
        ).astype(np.float32)

        return R, translation



class PrealignedDataset(Dataset):
    """
    Dataset for pre-aligned ICPPCA data.

    The source points are already ICP-aligned to target.
    Training just loads, subsamples, and feeds to NN.
    No preprocessing or augmentation - data is ready to use.
    """

    def __init__(
        self,
        hdf5_path: Union[str, Path],
        n_points: int = 2048,
    ):
        self.hdf5_path = Path(hdf5_path)
        self.n_points = n_points

        with h5py.File(self.hdf5_path, 'r') as f:
            self.sample_ids = sorted([k for k in f.keys() if k.isdigit()])

        print(f"PrealignedDataset: {len(self.sample_ids)} samples")

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample_id = self.sample_ids[idx]

        with h5py.File(self.hdf5_path, 'r') as f:
            grp = f[sample_id]
            source_points = grp['source_points'][:].astype(np.float32)
            target_points = grp['target_points'][:].astype(np.float32)
            tooth_class = grp.attrs['tooth_class']

        # Random subsample (augmentation via point selection)
        source_points = subsample_points(source_points, self.n_points)
        target_points = subsample_points(target_points, self.n_points)

        pair_class = fdi_to_pair_class(tooth_class)
        class_idx = PAIR_CLASS_TO_IDX.get(pair_class, 0)

        return {
            'source_points': torch.from_numpy(source_points).float(),
            'target_points': torch.from_numpy(target_points).float(),
            'class_idx': torch.tensor(class_idx, dtype=torch.long),
            'tooth_class': tooth_class,
            'pair_class': pair_class,
        }


def create_stratified_split(
    hdf5_path: str,
    train_percent: float = 1.0,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[str], List[str], Dict]:
    """
    Create stratified train/val split with percentage of training data.

    Samples are split per-class to ensure balanced representation.
    The split is deterministic and incremental: 10% is subset of 20%, etc.

    Args:
        hdf5_path: Path to 3dteethseg_canonicalized_u1to7_dataset.hdf5
        train_percent: Fraction of training data to use (0.1 to 1.0)
        val_ratio: Fraction for validation (fixed across all experiments)
        seed: Random seed for reproducibility

    Returns:
        train_ids: List of sample IDs for training
        val_ids: List of sample IDs for validation
        split_info: Dict with per-class counts, sample IDs, and metadata
    """
    from collections import defaultdict

    with h5py.File(hdf5_path, 'r') as f:
        # Group samples by tooth class
        by_class = defaultdict(list)
        for sample_id in f.keys():
            if not sample_id.isdigit():
                continue
            tooth_class = f[sample_id].attrs['tooth_class']
            by_class[tooth_class].append(sample_id)

    train_ids = []
    val_ids = []

    # Store IDs by class for unified dataset.json
    entire_by_class = {}
    train_by_class = {}
    val_by_class = {}

    split_info = {
        'per_class': {},
        'seed': seed,
        'train_percent': train_percent,
        'val_ratio': val_ratio,
    }

    for tooth_class in sorted(by_class.keys(), key=int):
        samples = by_class[tooth_class]
        n_total = len(samples)

        # Store entire set (before shuffle, sorted for consistency)
        entire_by_class[tooth_class] = sorted(samples, key=int)

        # Deterministic shuffle per class
        np.random.seed(seed + int(tooth_class))
        shuffled = np.random.permutation(samples).tolist()

        # Fixed validation set (last val_ratio%)
        n_val = int(n_total * val_ratio)
        class_val = shuffled[-n_val:] if n_val > 0 else []
        class_train_full = shuffled[:-n_val] if n_val > 0 else shuffled

        # Take train_percent of training data (from the beginning for incrementality)
        n_train = int(len(class_train_full) * train_percent)
        class_train = class_train_full[:n_train]

        train_ids.extend(class_train)
        val_ids.extend(class_val)

        # Store IDs by class
        train_by_class[tooth_class] = class_train
        val_by_class[tooth_class] = class_val

        split_info['per_class'][tooth_class] = {
            'total': n_total,
            'train_full': len(class_train_full),
            'train_used': len(class_train),
            'val': len(class_val),
        }

    split_info['train_total'] = len(train_ids)
    split_info['val_total'] = len(val_ids)

    # Add IDs by class for dataset.json
    split_info['entire_by_class'] = entire_by_class
    split_info['train_by_class'] = train_by_class
    split_info['val_by_class'] = val_by_class

    return train_ids, val_ids, split_info


def create_stratified_dataloaders(
    hdf5_path: str,
    train_percent: float = 1.0,
    batch_size: int = 32,
    n_points: int = 2048,
    global_scale: float = DEFAULT_GLOBAL_SCALE,
    val_ratio: float = 0.2,
    num_workers: int = 4,
    seed: int = 42,
    augment_rotation_range: float = np.pi,
    augment_translation_range: float = 0.1,
    use_icp_prealign: bool = False,
    data_is_prealigned: bool = False,
    transform_cache_path: Optional[Path] = None,
    prealign_model: Optional[Any] = None,
    templates: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, Dict]:
    """
    Create training and validation dataloaders with stratified sampling.

    Args:
        hdf5_path: Path to 3dteethseg_canonicalized_u1to7_dataset.hdf5
        train_percent: Fraction of training data per class (0.1 to 1.0)
        batch_size: Batch size
        n_points: Points per sample
        global_scale: Scale factor for preprocessing
        val_ratio: Fraction for validation
        num_workers: DataLoader workers
        seed: Random seed
        augment_rotation_range: Max rotation angle (radians), π for full SO(3)
        augment_translation_range: Max translation magnitude
        use_icp_prealign: If True, use PairedAlignmentDataset with transform caching
        data_is_prealigned: If True, use PrealignedDataset (source already ICP-aligned)
        transform_cache_path: Path to save/load PCA+ICP transforms
        prealign_model: Model with compute_transform() for computing new transforms
        templates: Dict mapping pair_class to template points. Required for
                   use_icp_prealign to ensure training/inference consistency.

    Returns:
        train_loader, val_loader, split_info
    """
    # Get stratified split
    train_ids, val_ids, split_info = create_stratified_split(
        hdf5_path, train_percent, val_ratio, seed
    )

    # Create datasets
    if data_is_prealigned:
        # Use PrealignedDataset for pre-aligned ICPPCA data
        # Source is already ICP-aligned, just load and subsample
        train_dataset = PrealignedDataset(hdf5_path=hdf5_path, n_points=n_points)
        val_dataset = PrealignedDataset(hdf5_path=hdf5_path, n_points=n_points)

        # Map sample IDs to indices
        id_to_idx = {sid: idx for idx, sid in enumerate(train_dataset.sample_ids)}
        train_indices = [id_to_idx[sid] for sid in train_ids if sid in id_to_idx]
        val_indices = [id_to_idx[sid] for sid in val_ids if sid in id_to_idx]

    elif use_icp_prealign:
        # Use PairedAlignmentDataset with transform caching (unified approach)
        # This replaces HybridAlignmentDataset

        # Create train dataset with transform support
        train_dataset = PairedAlignmentDataset(
            hdf5_path=hdf5_path,
            n_points=n_points,
            global_scale=global_scale,
            augment=False,  # No rotation augmentation for pre-aligned data
            transforms_path=transform_cache_path,
            model=prealign_model,
            sample_ids=train_ids,  # Only train samples
            templates=templates,  # Use templates for training/inference consistency
        )

        # Create val dataset (shares same transform cache)
        val_dataset = PairedAlignmentDataset(
            hdf5_path=hdf5_path,
            n_points=n_points,
            global_scale=global_scale,
            augment=False,
            transforms_path=transform_cache_path,
            model=prealign_model,
            sample_ids=val_ids,  # Only val samples
            templates=templates,  # Use templates for training/inference consistency
        )

        # Datasets already have correct sample_ids, use sequential indices
        train_indices = list(range(len(train_dataset)))
        val_indices = list(range(len(val_dataset)))

    else:
        # Use standard PairedAlignmentDataset
        train_dataset = PairedAlignmentDataset(
            hdf5_path=hdf5_path,
            n_points=n_points,
            global_scale=global_scale,
            augment=True,
            augment_rotation_range=augment_rotation_range,
            augment_translation_range=augment_translation_range,
        )

        val_dataset = PairedAlignmentDataset(
            hdf5_path=hdf5_path,
            n_points=n_points,
            global_scale=global_scale,
            augment=False,
        )

        # Map sample IDs to indices
        id_to_idx = {sid: idx for idx, sid in enumerate(train_dataset.sample_ids)}
        train_indices = [id_to_idx[sid] for sid in train_ids if sid in id_to_idx]
        val_indices = [id_to_idx[sid] for sid in val_ids if sid in id_to_idx]

    # Create samplers
    train_sampler = torch.utils.data.SubsetRandomSampler(train_indices)
    val_sampler = torch.utils.data.SubsetRandomSampler(val_indices)

    # Create loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True,
    )

    # Add loader sizes to split_info
    split_info['train_batches'] = len(train_loader)
    split_info['val_batches'] = len(val_loader)
    split_info['steps_per_epoch'] = len(train_loader)

    return train_loader, val_loader, split_info
