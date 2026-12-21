"""Model configuration for Bauhinia-4B collaborative student and distillation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict


SEMANTIC_CLASSES = (
    "empty",
    "ground_floor",
    "wall_facade",
    "roof_ceiling",
    "column_stem",
    "foliage_detail",
)

# 10-channel sparse voxel block input specification:
# 0: occupancy indicator (0 or 1)
# 1: log density log1p(point_count)
# 2..4: normalized relative centroid (dx, dy, dz) in [-0.5, 0.5]
# 5..7: local PCA eigen-ratios (lambda1 >= lambda2 >= lambda3, normalized to sum=1)
# 8: normalized intensity / luminance in [0, 1]
# 9: normalized chromatic / color contrast feature in [0, 1]
INPUT_CHANNEL_NAMES = (
    "occupancy",
    "log_density",
    "rel_dx",
    "rel_dy",
    "rel_dz",
    "pca_l1",
    "pca_l2",
    "pca_l3",
    "luma_intensity",
    "chroma_rg",
)


@dataclass
class ModelConfig:
    """Configuration for BauhiniaStudentNet (4B primary spec or 120M compact ablation)."""

    name: str = "bauhinia_4b_spec"
    embed_dim: int = 3072
    depth: int = 34
    heads: int = 24
    mlp_ratio: float = 4.0
    in_channels: int = 10
    num_sem_classes: int = 6
    grid_size: int = 32
    window_size: int = 64
    dropout: float = 0.0
    qkv_bias: bool = True
    mlp_bias: bool = True
    lora_rank: int = 16
    lora_alpha: float = 32.0
    quant_group_size: int = 64
    early_exit_layer: int = 8
    mid_exit_layer: int = 16
    tau_sdf_mult: float = 3.0
    tau_accept: float = 0.72
    tau_early: float = 0.58
    normal_div_thresh: float = 1.0
    grad_checkpointing: bool = True
    portable_cpu_init: bool = False
    seed: int = 42

    @classmethod
    def bauhinia_4b_spec(cls) -> "ModelConfig":
        """Primary ~3.86B-parameter collaborative student (3.6e9 <= numel <= 4.05e9)."""
        return cls(
            name="bauhinia_4b_spec",
            embed_dim=3072,
            depth=34,
            heads=24,
            mlp_ratio=4.0,
            lora_rank=16,
            lora_alpha=32.0,
            quant_group_size=64,
            grad_checkpointing=True,
        )

    @classmethod
    def bauhinia_compact_120m(cls) -> "ModelConfig":
        """Compact ~114M-parameter ablation student for capacity-vs-speed comparisons."""
        return cls(
            name="bauhinia_compact_120m",
            embed_dim=768,
            depth=16,
            heads=12,
            mlp_ratio=4.0,
            early_exit_layer=4,
            mid_exit_layer=8,
            lora_rank=16,
            lora_alpha=32.0,
            quant_group_size=64,
            grad_checkpointing=False,
        )

    @property
    def head_dim(self) -> int:
        if self.embed_dim % self.heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by heads ({self.heads})"
            )
        return self.embed_dim // self.heads

    def estimate_param_count(self) -> int:
        """Analytical parameter count for standard 2-linear FFN + MHA blocks + heads."""
        d = self.embed_dim
        mlp_hidden = int(d * self.mlp_ratio)
        # Per block: qkv (d -> 3d), proj (d -> d), fc1 (d -> 4d), fc2 (4d -> d), 2x LN
        attn_params = (d * 3 * d + (3 * d if self.qkv_bias else 0)) + (
            d * d + (d if self.qkv_bias else 0)
        )
        mlp_params = (d * mlp_hidden + (mlp_hidden if self.mlp_bias else 0)) + (
            mlp_hidden * d + (d if self.mlp_bias else 0)
        )
        ln_params = 4 * d
        blocks_total = self.depth * (attn_params + mlp_params + ln_params)
        stem_params = (self.in_channels * d + d) + (3 * d + d) + 2 * d
        head_params = (
            (d + 1)  # occ
            + (d + 1)  # sdf
            + (3 * d + 3)  # normal
            + (self.num_sem_classes * d + self.num_sem_classes)  # sem
            + (d + 1)  # confidence
            + 2 * d  # final norm
        )
        return blocks_total + stem_params + head_params

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)
