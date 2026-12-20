"""Confidence-Weighted Normalized Mask Fusion across Petals 1-5 (SPEC.md §3.2)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

from .petals import PetalOutput, SceneGrid


class PetalFusion:
    """Computes local geometric descriptors phi(x), softmax gating w_k(x),
    and strictly normalized sign-consistent truncated SDF fusion F^(t)(x)."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = float(eps)

    @staticmethod
    def compute_local_descriptor(
        pts: np.ndarray,
        grid: SceneGrid,
        petal2_out: Optional[PetalOutput] = None,
        collab_field: Optional[object] = None,
    ) -> np.ndarray:
        """Build 4-channel local descriptor phi(x) = [rho, sigma_n, planarity, gamma]
        of shape (Nx, Ny, Nz, 4).
        """
        nx, ny, nz = grid.shape
        counts = np.zeros((nx, ny, nz), dtype=np.float32)
        if pts.shape[0] > 0:
            ijk = grid.points_to_ijk(pts)
            np.add.at(counts, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), 1.0)
        rho = gaussian_filter(np.log1p(counts) / 3.5, sigma=0.9).astype(np.float32)
        rho = np.clip(rho, 0.0, 1.0)

        # Normal variance & planarity from Petal 2 gradient/normal field
        if petal2_out is not None and petal2_out.normals is not None:
            n_field = petal2_out.normals
            gx = np.gradient(n_field, axis=0)
            gy = np.gradient(n_field, axis=1)
            gz = np.gradient(n_field, axis=2)
            sigma_n = np.sqrt(np.sum(gx ** 2 + gy ** 2 + gz ** 2, axis=-1) / 3.0)
            sigma_n = np.clip(sigma_n, 0.0, 1.0).astype(np.float32)
            planarity = np.clip(1.0 - sigma_n, 0.0, 1.0).astype(np.float32)
        else:
            sigma_n = np.full((nx, ny, nz), 0.35, dtype=np.float32)
            planarity = np.full((nx, ny, nz), 0.65, dtype=np.float32)

        # Collaborative student confidence gamma(x)
        gamma = np.full((nx, ny, nz), 0.5, dtype=np.float32)
        if collab_field is not None and getattr(collab_field, "voxel_coords", None) is not None and len(collab_field.voxel_coords) > 0:
            c_ijk = grid.points_to_ijk(collab_field.voxel_coords)
            gamma[c_ijk[:, 0], c_ijk[:, 1], c_ijk[:, 2]] = np.clip(collab_field.confidence, 0.0, 1.0)
            gamma = gaussian_filter(gamma, sigma=0.8).astype(np.float32)

        return np.stack([rho, sigma_n, planarity, gamma], axis=-1)

    @staticmethod
    def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
        z = logits - np.max(logits, axis=axis, keepdims=True)
        e = np.exp(np.clip(z, -20.0, 20.0))
        return e / np.maximum(np.sum(e, axis=axis, keepdims=True), 1e-8)

    def fuse(
        self,
        petals: Dict[int, PetalOutput],
        phi: np.ndarray,
        enabled_petals: Sequence[int] = (1, 2, 3, 4),
        err_boost_mask: Optional[np.ndarray] = None,
        iteration: int = 0,
    ) -> Tuple[np.ndarray, Dict[int, float]]:
        """Fuse active petals F_1..F_4 (+ F_5 for t >= 1) via normalized mask gating."""
        nx, ny, nz, _ = phi.shape
        rho = phi[..., 0]
        sigma_n = phi[..., 1]
        planarity = phi[..., 2]
        gamma = phi[..., 3]

        # Gating logits g_psi(phi(x)) for Petals [1, 2, 3, 4, 5]
        # Petal 1 dominates dense regions; Petal 2 refines planar/normal regions;
        # Petal 3 activates specifically in low-density structural gaps (rho near 0);
        # Petal 4 carves empty free space outside the visual hull.
        l1 = 1.1 * rho + 0.3
        l2 = 2.4 * rho + 1.8 * planarity + 0.6 * gamma - 0.4 * sigma_n
        l3 = 2.0 * np.maximum(0.0, 0.25 - rho) + 0.4 * planarity - 1.2
        l4 = 1.4 * (1.0 - rho) + 0.2 * sigma_n - 0.4
        l5 = np.full((nx, ny, nz), -0.6 if iteration >= 1 else -10.0, dtype=np.float32)

        # Residual-guided adaptive boost in high-error zones toward Petal 2 (and mild Petal 3)
        if err_boost_mask is not None and np.any(err_boost_mask):
            l2 = np.where(err_boost_mask, l2 + 1.0, l2)
            l3 = np.where(err_boost_mask, l3 + 0.25, l3)

        active_ids = [k for k in (1, 2, 3, 4) if k in enabled_petals and k in petals]
        if iteration >= 1 and 5 in petals:
            active_ids.append(5)

        if not active_ids:
            raise ValueError("No active petals available for fusion.")

        logit_map = {1: l1, 2: l2, 3: l3, 4: l4, 5: l5}
        logits_stack = np.stack([logit_map[k] for k in active_ids], axis=-1)
        weights_stack = self._softmax(logits_stack, axis=-1)

        num = np.zeros((nx, ny, nz), dtype=np.float32)
        den = np.zeros((nx, ny, nz), dtype=np.float32)
        mean_weights: Dict[int, float] = {}

        for idx, k in enumerate(active_ids):
            p_out = petals[k]
            w_k = weights_stack[..., idx]
            mw_k = p_out.mask.astype(np.float32) * w_k
            num += mw_k * p_out.sdf.astype(np.float32)
            den += mw_k
            mean_weights[k] = float(np.mean(w_k))

        fused_sdf = num / np.maximum(den, self.eps)
        tau = float(max(abs(petals[active_ids[0]].sdf.max()), abs(petals[active_ids[0]].sdf.min()), 1e-3))
        fused_sdf = np.clip(fused_sdf, -tau, tau).astype(np.float32)
        # Guarantee outer shell strictly positive for watertight surface extraction
        fused_sdf[0, :, :] = tau
        fused_sdf[-1, :, :] = tau
        fused_sdf[:, 0, :] = tau
        fused_sdf[:, -1, :] = tau
        fused_sdf[:, :, 0] = tau
        fused_sdf[:, :, -1] = tau
        return fused_sdf, mean_weights
