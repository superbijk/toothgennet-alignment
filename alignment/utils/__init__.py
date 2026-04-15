from .transforms import (
    quaternion_to_rotation_matrix,
    rotation_matrix_to_quaternion,
    apply_transform_numpy,
    invert_transform,
)
from .metrics import compute_chamfer_numpy, evaluate_alignment
from .preprocessing import (
    normalize_point_cloud,
    compute_global_scale,
    subsample_points,
    is_left_tooth,
    apply_sagittal_flip,
)
from .registration import (
    ICPResult,
    icp_align,
    pca_prealign,
    chamfer_distance,
    random_rotation_perturbation,
    random_so3_rotation,
    poisson_disk_sample,
)
from .visualization import (
    set_equal_axis_limits,
    set_3d_equal_aspect,
    setup_style,
    create_figure,
    save_figure,
    plot_point_cloud_3d,
    get_color_gradient,
    TARGET_COLOR,
    INPUT_COLOR,
    ALIGNED_COLOR,
    ICP_COLOR,
    MODEL_COLOR,
    TEMPLATE_COLOR,
)
from .data import (
    get_project_root,
    get_sessions_dir,
    get_template_dataset_path,
    get_training_dataset_path,
    get_fdi16_dataset_path,
    get_analysis_output_dir,
    load_all_templates,
    find_session_for_model,
    load_model,
    load_model_for_method,
)

__all__ = [
    # transforms
    'quaternion_to_rotation_matrix',
    'rotation_matrix_to_quaternion',
    'apply_transform_numpy',
    'invert_transform',
    # metrics
    'compute_chamfer_numpy',
    'evaluate_alignment',
    # preprocessing
    'normalize_point_cloud',
    'compute_global_scale',
    'subsample_points',
    'is_left_tooth',
    'apply_sagittal_flip',
    # registration
    'ICPResult',
    'icp_align',
    'pca_prealign',
    'chamfer_distance',
    'random_rotation_perturbation',
    'random_so3_rotation',
    'poisson_disk_sample',
    # visualization
    'set_equal_axis_limits',
    'set_3d_equal_aspect',
    'setup_style',
    'create_figure',
    'save_figure',
    'plot_point_cloud_3d',
    'get_color_gradient',
    'TARGET_COLOR',
    'INPUT_COLOR',
    'ALIGNED_COLOR',
    'ICP_COLOR',
    'MODEL_COLOR',
    'TEMPLATE_COLOR',
    # data loading
    'get_project_root',
    'get_sessions_dir',
    'get_template_dataset_path',
    'get_training_dataset_path',
    'get_fdi16_dataset_path',
    'get_analysis_output_dir',
    'load_all_templates',
    'find_session_for_model',
    'load_model',
    'load_model_for_method',
]
