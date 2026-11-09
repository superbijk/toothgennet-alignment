"""
Point cloud registration utilities (ICP, PCA pre-alignment).

Single source of truth for alignment operations used by both webapp and analysis scripts.

Usage:
    from models.utils.registration import icp_align, pca_prealign, ICPResult

    # Basic ICP alignment
    result = icp_align(source, target, max_correspondence=0.16, voxel_size=0.01)
    print(f"CD after alignment: {result.chamfer_distance:.4f}")

    # PCA pre-alignment (useful for data with different coordinate systems)
    aligned = pca_prealign(source, target)
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from alignment.config_loader import cfg
ICP_MAX_ITERATIONS = cfg.project.constants.get('icp_max_iterations', 100)


@dataclass
class ICPResult:
    """Result of ICP alignment.

    Attributes:
        aligned_points: (N, 3) aligned source points
        transformation: (4, 4) rigid transformation matrix
        fitness: Fraction of inlier correspondences
        inlier_rmse: RMSE of inlier correspondences
        chamfer_distance: Chamfer Distance after alignment (optional)
    """
    aligned_points: np.ndarray
    transformation: np.ndarray
    fitness: float
    inlier_rmse: float
    chamfer_distance: Optional[float] = None


def chamfer_distance(source: np.ndarray, target: np.ndarray) -> float:
    """Compute bidirectional Chamfer Distance using squared L2 distances.

    This matches the standard formula used in literature and training loss:
    CD = mean(dist²_source_to_target) + mean(dist²_target_to_source)

    Args:
        source: (N, 3) source point cloud
        target: (M, 3) target point cloud

    Returns:
        Chamfer Distance (bidirectional, squared L2 distances)
    """
    tree_target = cKDTree(target)
    dist_s2t, _ = tree_target.query(source)

    tree_source = cKDTree(source)
    dist_t2s, _ = tree_source.query(target)

    return float(np.mean(dist_s2t ** 2) + np.mean(dist_t2s ** 2))


def random_rotation_perturbation(max_angle_deg: float = 15.0) -> np.ndarray:
    """Generate small random rotation for ICP initialization variance.

    Creates a rotation by composing random rotations around each axis,
    with angles uniformly sampled from [-max_angle, +max_angle].

    Args:
        max_angle_deg: Maximum rotation angle in degrees (default: 15)

    Returns:
        (3, 3) rotation matrix
    """
    max_rad = np.radians(max_angle_deg)
    angles = np.random.uniform(-max_rad, max_rad, 3)
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)

    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])

    return (Rz @ Ry @ Rx).astype(np.float32)


def random_so3_rotation() -> np.ndarray:
    """Generate uniform random rotation on SO(3).

    Uses axis-angle representation with uniform random axis and angle.
    This is useful for testing model robustness under arbitrary rotations.

    Returns:
        (3, 3) rotation matrix uniformly sampled from SO(3)
    """
    # Random axis (normalized)
    axis = np.random.randn(3)
    axis = axis / (np.linalg.norm(axis) + 1e-8)

    # Random angle [0, pi]
    angle = np.random.uniform(0, np.pi)

    # Rodrigues' rotation formula
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    return R.astype(np.float32)


def icp_align(
    source: np.ndarray,
    target: np.ndarray,
    max_correspondence: float,
    voxel_size: float,
    max_iterations: int = ICP_MAX_ITERATIONS,
    init_transform: np.ndarray = None,
    random_init: bool = False,
    compute_cd: bool = True,
) -> ICPResult:
    """Align source to target using ICP with voxel downsampling.

    Uses Open3D's point-to-point ICP with voxel downsampling for efficiency.
    The transformation is computed on downsampled clouds but applied to the
    full source point cloud.

    Args:
        source: (N, 3) source points
        target: (M, 3) target points
        max_correspondence: Maximum correspondence distance for ICP
        voxel_size: Voxel size for downsampling before ICP
        max_iterations: Maximum ICP iterations (default from config)
        init_transform: (4, 4) initial transformation (optional)
        random_init: If True, apply small random rotation before ICP
        compute_cd: If True, compute Chamfer Distance after alignment

    Returns:
        ICPResult with aligned points, transformation, and metrics
    """
    # Convert to Open3D point clouds
    pcd_src = o3d.geometry.PointCloud()
    pcd_src.points = o3d.utility.Vector3dVector(source)
    pcd_tgt = o3d.geometry.PointCloud()
    pcd_tgt.points = o3d.utility.Vector3dVector(target)

    # Voxel downsample for faster ICP
    pcd_src_down = pcd_src.voxel_down_sample(voxel_size)
    pcd_tgt_down = pcd_tgt.voxel_down_sample(voxel_size)

    # Initialize transformation
    if init_transform is not None:
        trans_init = init_transform.copy()
    else:
        trans_init = np.identity(4)

    if random_init:
        trans_init[:3, :3] = random_rotation_perturbation()

    # Run ICP
    reg = o3d.pipelines.registration.registration_icp(
        pcd_src_down, pcd_tgt_down,
        max_correspondence_distance=max_correspondence,
        init=trans_init,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iterations)
    )

    # Apply transformation to full source (not downsampled)
    transformation = reg.transformation
    R = transformation[:3, :3]
    t = transformation[:3, 3]
    aligned = (source @ R.T + t).astype(np.float32)

    # Compute CD if requested
    cd = chamfer_distance(aligned, target) if compute_cd else None

    return ICPResult(
        aligned_points=aligned,
        transformation=transformation,
        fitness=reg.fitness,
        inlier_rmse=reg.inlier_rmse,
        chamfer_distance=cd,
    )


@dataclass
class PCAResult:
    """Result of PCA pre-alignment.

    Attributes:
        aligned_points: (N, 3) aligned source points (centered)
        transformation: (4, 4) transformation matrix to apply alignment
        rotation: (3, 3) rotation matrix component
        src_centroid: (3,) source centroid that was subtracted
    """
    aligned_points: np.ndarray
    transformation: np.ndarray
    rotation: np.ndarray
    src_centroid: np.ndarray


def pca_prealign(
    source: np.ndarray,
    target: np.ndarray,
    n_test_points: int = 2048,
    return_transform: bool = False,
    return_all_candidates: bool = False,
) -> np.ndarray:
    """Align source to target using PCA with the best proper axis-sign combination.

    PCA alignment is useful when source and target have different coordinate
    systems (e.g., FDI16 vs 3DTeethSeg). This function:
    1. Centers both point clouds
    2. Computes principal axes via SVD
    3. Tries the 4 axis-sign combinations that give a proper rotation (det +1)
       to handle sign ambiguity; the other 4 sign combinations are reflections
       (mirror images) and are not considered
    4. Returns the alignment with lowest Chamfer Distance (or all 4 if requested)

    The result is centered (zero mean). Apply translation separately if needed.

    Args:
        source: (N, 3) source points
        target: (M, 3) target points
        n_test_points: Number of points to use for CD evaluation (for speed)
        return_transform: If True, return PCAResult with transformation matrix
        return_all_candidates: If True, return the 4 proper candidates as a list of
            dicts with 'R', 'T', 'aligned', 'cd' and 'signs' (the axis-sign pattern)

    Returns:
        If return_transform=False: (N, 3) aligned source points (centered)
        If return_transform=True: PCAResult with aligned points and transformation
    """
    # Center both
    src_mean = source.mean(axis=0)
    src_centered = source - src_mean
    tgt_centered = target - target.mean(axis=0)

    # Compute principal axes via SVD
    _, _, Vs = np.linalg.svd(src_centered, full_matrices=False)
    _, _, Vt = np.linalg.svd(tgt_centered, full_matrices=False)

    # Try the axis-sign combinations that give a proper rotation.
    # R = Vt.T @ diag(s) @ Vs, so det(R) = s_x * s_y * s_z * det(Vt) * det(Vs).
    # det(Vt) and det(Vs) are each +1 or -1 (an SVD basis can itself be a
    # reflection), so R is a rotation exactly when s_x * s_y * s_z equals
    # det(Vt) * det(Vs). The other 4 sign patterns are reflections and are skipped.
    basis_sign = 1 if np.linalg.det(Vt) * np.linalg.det(Vs) > 0 else -1
    best_cd = float('inf')
    best_aligned = src_centered
    best_R = np.eye(3)
    all_candidates = []

    for flip_x in [1, -1]:
        for flip_y in [1, -1]:
            for flip_z in [1, -1]:
                if flip_x * flip_y * flip_z != basis_sign:
                    continue  # reflection (det -1)
                Vs_flip = Vs.copy()
                Vs_flip[0] *= flip_x
                Vs_flip[1] *= flip_y
                Vs_flip[2] *= flip_z

                # Rotation from source PCA to target PCA
                R = Vt.T @ Vs_flip
                assert np.linalg.det(R) > 0, "PCA candidate is not a proper rotation"
                aligned = src_centered @ R.T

                # Quick CD check on subset
                cd = chamfer_distance(aligned[:n_test_points], tgt_centered[:n_test_points])

                if return_all_candidates:
                    T = np.eye(4, dtype=np.float32)
                    T[:3, :3] = R
                    T[:3, 3] = -src_mean @ R.T
                    all_candidates.append({
                        'R': R.astype(np.float32),
                        'T': T,
                        'aligned': aligned.astype(np.float32),
                        'cd': cd,
                        'signs': (flip_x, flip_y, flip_z),
                    })

                if cd < best_cd:
                    best_cd = cd
                    best_aligned = aligned
                    best_R = R

    if return_all_candidates:
        return all_candidates

    if return_transform:
        # Build 4x4 transformation matrix
        # aligned = (source - src_mean) @ R.T
        # apply_transform does: points @ T[:3,:3].T + T[:3,3]
        # We want: (points - src_mean) @ best_R.T = points @ best_R.T - src_mean @ best_R.T
        # So: T[:3,:3] = best_R (apply_transform transposes it)
        #     T[:3,3] = -src_mean @ best_R.T
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = best_R
        T[:3, 3] = -src_mean @ best_R.T
        return PCAResult(
            aligned_points=best_aligned.astype(np.float32),
            transformation=T,
            rotation=best_R.astype(np.float32),
            src_centroid=src_mean.astype(np.float32),
        )

    return best_aligned.astype(np.float32)


def poisson_disk_sample(mesh, n_points: int) -> np.ndarray:
    """Sample points from mesh surface using Poisson disk sampling.

    Poisson disk sampling produces well-distributed points across the surface,
    matching the method used to create training datasets.

    Args:
        mesh: trimesh mesh object with .vertices and .faces attributes
        n_points: Number of points to sample

    Returns:
        (n_points, 3) sampled points
    """
    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
    o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)
    pcd = o3d_mesh.sample_points_poisson_disk(number_of_points=n_points)
    return np.asarray(pcd.points, dtype=np.float32)
