"""4B Collaborative Student, Packed INT4+LoRA, Teacher Solver, Distillation & Speculative Collab."""

from .config import INPUT_CHANNEL_NAMES, SEMANTIC_CLASSES, ModelConfig
from .teacher_solver import TeacherKernelSolver, TeacherTarget

try:
    from .speculative_collab import CollaborativeReconstructor, ReconFieldResult
    from .student_net import BauhiniaStudentNet, Int4QuantizedLinearWithLoRA
    from .train_distill import (
        SparseBlockBatch,
        compute_distill_losses,
        distill_step,
        extract_sparse_voxel_tokens,
        run_distillation,
        select_scale_adaptive_pitch,
    )
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

__all__ = [
    "INPUT_CHANNEL_NAMES",
    "ModelConfig",
    "SEMANTIC_CLASSES",
    "TeacherKernelSolver",
    "TeacherTarget",
]
if _HAS_TORCH:
    __all__ += [
        "BauhiniaStudentNet",
        "CollaborativeReconstructor",
        "Int4QuantizedLinearWithLoRA",
        "ReconFieldResult",
        "SparseBlockBatch",
        "compute_distill_losses",
        "distill_step",
        "extract_sparse_voxel_tokens",
        "run_distillation",
        "select_scale_adaptive_pitch",
    ]
