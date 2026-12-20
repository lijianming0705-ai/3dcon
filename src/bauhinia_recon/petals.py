"""Multi-Path Bauhinia (5-Petal) Signed Distance Pathways & Topological Manifold Repair."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    generate_binary_structure,
)
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclass
class SceneGrid:
    """Regular 3D grid descriptor shared across Petals 1-5."""

    origin: np.ndarray  # (3,) float32 world/canonical min corner
    pitch: float
    shape: Tuple[int, int, int]  # (Nx, Ny, Nz)
    tau: float

    @classmethod
    def from_points(
        cls,
        pts: np.ndarray,
        voxel_pitch: float,
        pad_voxels: int = 3,
        max_axis_dim: int = 320,
        max_voxels: int = 3_800_000,
    ) -> Tuple["SceneGrid", float]:
        """Build an anisotropic/proportional 3D grid bounded by `max_axis_dim` and `max_voxels`."""
        p_min = pts.min(axis=0).astype(np.float32)
        p_max = pts.max(axis=0).astype(np.float32)
        span = np.maximum(p_max - p_min, voxel_pitch)
        eff_pitch = float(voxel_pitch)

        # Enforce max_axis_dim first
        max_needed = int(np.ceil(np.max(span) / eff_pitch)) + 2 * pad_voxels
        if max_needed > max_axis_dim:
            eff_pitch = float(np.max(span) / max(8, max_axis_dim - 2 * pad_voxels))

        # Enforce total voxel budget (enables high XY resolution on flat/macro scenes)
        est_dims = np.ceil(span / eff_pitch) + 2 * pad_voxels
        est_total = float(np.prod(est_dims))
        if est_total > float(max_voxels):
            scale_up = (est_total / float(max_voxels)) ** (1.0 / 3.0)
            eff_pitch = float(eff_pitch * scale_up)

        origin = (p_min - pad_voxels * eff_pitch).astype(np.float32)
        dims = np.ceil((p_max - origin) / eff_pitch).astype(int) + pad_voxels
        dims = np.clip(dims, 8, max_axis_dim)
        # Final exact product guard
        while int(dims[0]) * int(dims[1]) * int(dims[2]) > int(max_voxels * 1.15) and max(dims) > 16:
            eff_pitch *= 1.05
            origin = (p_min - pad_voxels * eff_pitch).astype(np.float32)
            dims = np.clip(np.ceil((p_max - origin) / eff_pitch).astype(int) + pad_voxels, 8, max_axis_dim)

        tau = 3.0 * eff_pitch
        return cls(origin=origin, pitch=eff_pitch, shape=(int(dims[0]), int(dims[1]), int(dims[2])), tau=tau), eff_pitch

    def ijk_to_world(self, ijk: np.ndarray) -> np.ndarray:
        return self.origin[None, :] + (ijk.astype(np.float32) + 0.5) * self.pitch

    def voxel_centers_flat(self) -> np.ndarray:
        nx, ny, nz = self.shape
        gx = self.origin[0] + (np.arange(nx, dtype=np.float32) + 0.5) * self.pitch
        gy = self.origin[1] + (np.arange(ny, dtype=np.float32) + 0.5) * self.pitch
        gz = self.origin[2] + (np.arange(nz, dtype=np.float32) + 0.5) * self.pitch
        X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
        return np.stack([X, Y, Z], axis=-1).reshape(-1, 3)

    def points_to_ijk(self, pts: np.ndarray) -> np.ndarray:
        ijk = np.floor((pts - self.origin[None, :]) / self.pitch).astype(np.int32)
        ijk[:, 0] = np.clip(ijk[:, 0], 1, self.shape[0] - 2)
        ijk[:, 1] = np.clip(ijk[:, 1], 1, self.shape[1] - 2)
        ijk[:, 2] = np.clip(ijk[:, 2], 1, self.shape[2] - 2)
        return ijk


@dataclass
class PetalOutput:
    """Sign-consistent truncated SDF field & validity mask produced by each Petal."""

    sdf: np.ndarray  # (Nx, Ny, Nz) float32 in [-tau, +tau], interior < 0, exterior > 0
    mask: np.ndarray  # (Nx, Ny, Nz) float32 in [0, 1]
    normals: Optional[np.ndarray] = None  # optional (Nx, Ny, Nz, 3) float32
    meta: Dict[str, Any] = field(default_factory=dict)


class Petal1_SparseOVoxel:
    """Petal 1: Multi-scale sparse voxel occupancy + 3D morphological hole-fill TSDF."""

    def evaluate(
        self,
        pts: np.ndarray,
        grid: SceneGrid,
        extra_occ_ijk: Optional[np.ndarray] = None,
        collab_field: Optional[Any] = None,
    ) -> PetalOutput:
        nx, ny, nz = grid.shape
        occ = np.zeros((nx, ny, nz), dtype=bool)
        ijk = grid.points_to_ijk(pts)
        occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
        if extra_occ_ijk is not None and extra_occ_ijk.shape[0] > 0:
            ex = np.clip(extra_occ_ijk, [1, 1, 1], [nx - 2, ny - 2, nz - 2])
            occ[ex[:, 0], ex[:, 1], ex[:, 2]] = True

        # Incorporate high-confidence occupied student/collaborative voxels
        c_ijk = None
        if (
            collab_field is not None
            and getattr(collab_field, "voxel_coords", None) is not None
            and len(collab_field.voxel_coords) > 0
        ):
            c_ijk = grid.points_to_ijk(collab_field.voxel_coords)
            c_occ = np.asarray(collab_field.occ_prob, dtype=np.float32) >= 0.65
            c_conf = np.asarray(collab_field.confidence, dtype=np.float32) >= 0.65
            c_valid = c_occ & c_conf
            if np.any(c_valid):
                occ[c_ijk[c_valid, 0], c_ijk[c_valid, 1], c_ijk[c_valid, 2]] = True

        # Estimate local point spacing to detect sparse ("方恨少") vs dense point regimes
        span_max = float(np.max(pts.max(axis=0) - pts.min(axis=0))) if len(pts) > 0 else 1.0
        is_sparse_cloud = False
        if len(pts) >= 16:
            samp = pts[:: max(1, len(pts) // 2000)][:2000]
            d_nn, _ = cKDTree(pts[:: max(1, len(pts) // 8000)]).query(samp, k=2, workers=-1)
            mean_nn = float(np.median(d_nn[:, 1]))
            is_sparse_cloud = mean_nn > 1.85 * grid.pitch

        # 6-connected morphological closing bridges surface pinholes (2 iters on sparse scans)
        struct_6 = generate_binary_structure(3, 1)
        close_iters = 2 if (is_sparse_cloud and span_max <= 40.0) else 1
        closed = binary_closing(occ, structure=struct_6, iterations=close_iters)
        if is_sparse_cloud and span_max <= 40.0:
            # Mild 6-connected 1-voxel closing after 1-step bridge keeps sparse walls continuous
            closed = binary_closing(binary_dilation(closed, structure=struct_6, iterations=1), structure=struct_6, iterations=1)
        closed[0, :, :] = False
        closed[-1, :, :] = False
        closed[:, 0, :] = False
        closed[:, -1, :] = False
        closed[:, :, 0] = False
        closed[:, :, -1] = False

        filled = binary_fill_holes(closed)
        # Keep outer boundary strictly exterior (>0)
        filled[0, :, :] = False
        filled[-1, :, :] = False
        filled[:, 0, :] = False
        filled[:, -1, :] = False
        filled[:, :, 0] = False
        filled[:, :, -1] = False

        # Detect hollow indoor/cavity scans vs closed solid objects:
        # Even if walls+ceiling close a room, if >35% of filled interior voxels have empty air
        # in the middle Z slice, preserve the hollow room cavity instead of solid-brick filling!
        z_lo = max(1, int(0.25 * nz))
        z_hi = max(z_lo + 1, int(0.75 * nz))
        mid_occ_frac = float(occ[:, :, z_lo:z_hi].mean()) if nz > 4 else 1.0
        is_hollow_cavity = (filled.sum() > 1.25 * max(1, int(occ.sum()))) and (mid_occ_frac < 0.08) and (span_max <= 60.0)
        is_volumetric = (filled.sum() > (1.25 * max(1, int(occ.sum())))) and (not is_hollow_cavity)

        # Adaptive shell thickness: crisp 0.48*pitch on dense indoor (pinhole-free via occ_for_edt),
        # 1.05*pitch on sparse scans, 0.58*pitch on macro sites
        if span_max > 40.0:
            shell_half = 0.58 * grid.pitch
        elif is_sparse_cloud:
            shell_half = 1.05 * grid.pitch
        else:
            shell_half = 0.45 * grid.pitch

        if is_volumetric:
            edt_out = distance_transform_edt(~filled).astype(np.float32) * grid.pitch
            edt_in = distance_transform_edt(filled).astype(np.float32) * grid.pitch
            sdf = np.where(filled, -np.maximum(edt_in - 0.5 * grid.pitch, 0.35 * grid.pitch), edt_out)
            dist_surf = np.minimum(edt_out, edt_in)
        else:
            # Narrow-band exact point-distance TSDF (fast even on 3.8M voxels, preserves hollow interiors!)
            occ_for_edt = closed
            edt_out = distance_transform_edt(~occ_for_edt).astype(np.float32) * grid.pitch
            sdf = np.clip(edt_out - shell_half, 0.0, grid.tau).astype(np.float32)
            band = binary_dilation(occ_for_edt, iterations=2)
            band[0, :, :] = False; band[-1, :, :] = False
            band[:, 0, :] = False; band[:, -1, :] = False
            band[:, :, 0] = False; band[:, :, -1] = False
            band_ijk = np.argwhere(band)
            if len(band_ijk) > 0 and len(pts) > 0:
                band_pts = grid.ijk_to_world(band_ijk)
                tree = cKDTree(pts)
                d_pts = np.empty((len(band_pts),), dtype=np.float32)
                for s0 in range(0, len(band_pts), 100_000):
                    s1 = min(len(band_pts), s0 + 100_000)
                    d_c, _ = tree.query(band_pts[s0:s1], k=1, workers=-1)
                    d_pts[s0:s1] = d_c.astype(np.float32)
                sdf[band_ijk[:, 0], band_ijk[:, 1], band_ijk[:, 2]] = d_pts - shell_half
            # Guarantee closed surface shell stays strictly negative without stair-stepping Petal 2 MLS
            sdf[occ_for_edt] = np.minimum(sdf[occ_for_edt], -0.22 * grid.pitch)
            dist_surf = np.abs(sdf)

        # Fuse collaborative SDF field weighted by student confidence
        if (
            c_ijk is not None
            and getattr(collab_field, "sdf", None) is not None
            and len(collab_field.sdf) == len(c_ijk)
        ):
            c_sdf = np.clip(np.asarray(collab_field.sdf, dtype=np.float32), -grid.tau, grid.tau)
            c_conf = np.clip(np.asarray(collab_field.confidence, dtype=np.float32), 0.0, 1.0)
            w_c = 0.35 * c_conf
            ci, cj, ck = c_ijk[:, 0], c_ijk[:, 1], c_ijk[:, 2]
            sdf[ci, cj, ck] = (1.0 - w_c) * sdf[ci, cj, ck] + w_c * c_sdf
            if not is_volumetric:
                sdf[occ_for_edt] = np.minimum(sdf[occ_for_edt], -0.22 * grid.pitch)

        sdf[0, :, :] = grid.tau
        sdf[-1, :, :] = grid.tau
        sdf[:, 0, :] = grid.tau
        sdf[:, -1, :] = grid.tau
        sdf[:, :, 0] = grid.tau
        sdf[:, :, -1] = grid.tau
        sdf = np.clip(sdf, -grid.tau, grid.tau).astype(np.float32)

        # Validity mask high near surface and filled interior
        mask = np.exp(-((dist_surf / max(grid.tau, 1e-4)) ** 2)).astype(np.float32)
        if is_volumetric:
            mask[filled] = np.maximum(mask[filled], 0.75)
        else:
            mask[occ_for_edt] = np.maximum(mask[occ_for_edt], 0.82)

        return PetalOutput(
            sdf=sdf,
            mask=np.clip(mask, 0.05, 1.0),
            meta={"occ_voxels": int(occ.sum()), "filled_voxels": int(filled.sum())},
        )


class Petal2_KernelNormalImplicit:
    """Petal 2: Compactly supported Wendland C2 / MLS implicit SDF guided by normals."""

    def __init__(self, knn: int = 12, support_mult: float = 3.5) -> None:
        self.knn = int(knn)
        self.support_mult = float(support_mult)

    @staticmethod
    def _estimate_normals_fast(pts: np.ndarray, k: int = 16) -> np.ndarray:
        n_pts = pts.shape[0]
        if n_pts < 4:
            n = np.zeros((n_pts, 3), dtype=np.float32)
            n[:, 2] = 1.0
            return n
        k_eff = min(k, n_pts)
        tree = cKDTree(pts)
        normals = np.empty((n_pts, 3), dtype=np.float32)
        center = np.median(pts, axis=0)
        chunk_sz = 32_768
        for start in range(0, n_pts, chunk_sz):
            end = min(n_pts, start + chunk_sz)
            q_chunk = pts[start:end]
            _, idx = tree.query(q_chunk, k=k_eff, workers=-1)
            if k_eff == 1:
                idx = idx[:, None]
            nbrs = pts[idx]
            diff = nbrs - nbrs.mean(axis=1, keepdims=True)
            cov = np.einsum("nki,nkj->nij", diff, diff) / max(1, k_eff - 1)
            _, evecs = np.linalg.eigh(cov)
            n_c = evecs[:, :, 0].astype(np.float32)
            dot_c = np.sum(n_c * (q_chunk - center[None, :]), axis=1)
            horiz = np.abs(n_c[:, 2]) < 0.5
            flip = np.where(horiz, dot_c < 0, n_c[:, 2] < 0)
            n_c[flip] *= -1.0
            normals[start:end] = n_c
        normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(min=1e-8)
        return normals

    def evaluate(
        self,
        pts: np.ndarray,
        grid: SceneGrid,
        normals: Optional[np.ndarray] = None,
        collab_field: Optional[Any] = None,
        base_sdf: Optional[np.ndarray] = None,
    ) -> PetalOutput:
        nx, ny, nz = grid.shape
        if pts.shape[0] == 0:
            return PetalOutput(
                sdf=np.full(grid.shape, grid.tau, dtype=np.float32),
                mask=np.zeros(grid.shape, dtype=np.float32),
            )

        # Subsample dense clouds for fast kernel evaluation while preserving geometry
        if pts.shape[0] > 60_000:
            stride = max(1, pts.shape[0] // 60_000)
            ref_pts = pts[::stride]
            ref_n = normals[::stride] if normals is not None and len(normals) == len(pts) else None
        else:
            ref_pts = pts
            ref_n = normals

        if ref_n is None or len(ref_n) != len(ref_pts):
            ref_n = self._estimate_normals_fast(ref_pts)

        # Orient PCA normals consistently with coarse Petal 1 gradient when base_sdf is provided
        if base_sdf is not None:
            gx, gy, gz = np.gradient(base_sdf, grid.pitch)
            p_ijk = grid.points_to_ijk(ref_pts)
            g_pts = np.stack(
                [
                    gx[p_ijk[:, 0], p_ijk[:, 1], p_ijk[:, 2]],
                    gy[p_ijk[:, 0], p_ijk[:, 1], p_ijk[:, 2]],
                    gz[p_ijk[:, 0], p_ijk[:, 1], p_ijk[:, 2]],
                ],
                axis=1,
            )
            g_norm = np.linalg.norm(g_pts, axis=1)
            valid_g = g_norm > 1e-4
            if np.any(valid_g):
                flip = valid_g & (np.sum(ref_n * g_pts, axis=1) < 0.0)
                if np.any(flip):
                    ref_n = ref_n.copy()
                    ref_n[flip] *= -1.0

        # Blend in collaborative student normals where available
        if collab_field is not None and getattr(collab_field, "voxel_coords", None) is not None and len(collab_field.voxel_coords) > 0:
            c_tree = cKDTree(collab_field.voxel_coords)
            c_dist, c_idx = c_tree.query(ref_pts, k=1, workers=-1)
            near_c = c_dist <= 2.0 * collab_field.voxel_pitch
            if np.any(near_c):
                stu_n = collab_field.normals[c_idx[near_c]]
                # Align sign with PCA normal before blending to preserve orientation
                sign = np.where(np.sum(stu_n * ref_n[near_c], axis=1, keepdims=True) < 0, -1.0, 1.0)
                blended = 0.55 * ref_n[near_c] + 0.45 * (stu_n * sign)
                blended /= np.linalg.norm(blended, axis=1, keepdims=True).clip(min=1e-8)
                ref_n = ref_n.copy()
                ref_n[near_c] = blended.astype(np.float32)

        if base_sdf is not None:
            band_mask_3d = np.abs(base_sdf) <= 1.25 * grid.tau
            band_ijk = np.argwhere(band_mask_3d)
            sdf_out = base_sdf.astype(np.float32).copy()
        else:
            band_ijk = np.argwhere(np.ones(grid.shape, dtype=bool))
            sdf_out = np.full(grid.shape, grid.tau, dtype=np.float32)

        mask_out = np.full(grid.shape, 0.05, dtype=np.float32)
        norm_out = np.zeros((nx, ny, nz, 3), dtype=np.float32)
        norm_out[:, :, :, 2] = 1.0

        span_max = float(np.max(pts.max(axis=0) - pts.min(axis=0))) if len(pts) > 0 else 1.0
        is_sparse_cloud = False
        if len(pts) >= 16:
            samp = pts[:: max(1, len(pts) // 2000)][:2000]
            d_nn, _ = cKDTree(pts[:: max(1, len(pts) // 8000)]).query(samp, k=2, workers=-1)
            is_sparse_cloud = float(np.median(d_nn[:, 1])) > 1.85 * grid.pitch
        if span_max > 40.0:
            shell_half = 0.58 * grid.pitch
        elif is_sparse_cloud:
            shell_half = 1.05 * grid.pitch
        else:
            shell_half = 0.46 * grid.pitch

        if len(band_ijk) > 0:
            tree = cKDTree(ref_pts)
            k = min(self.knn, ref_pts.shape[0])
            h = self.support_mult * grid.pitch
            is_volumetric = False
            if base_sdf is not None:
                z_lo = max(1, int(0.25 * nz))
                z_hi = max(z_lo + 1, int(0.75 * nz))
                mid_neg = float(np.mean(base_sdf[:, :, z_lo:z_hi] < -0.8 * grid.pitch)) if nz > 4 else 0.0
                is_volumetric = (float(np.mean(base_sdf < -0.8 * grid.pitch)) > 0.08) and (mid_neg > 0.12 or span_max > 60.0)

            chunk_sz = 65_536
            for start in range(0, len(band_ijk), chunk_sz):
                sl_ijk = band_ijk[start : start + chunk_sz]
                q_chunk = grid.ijk_to_world(sl_ijk)
                dists, idx = tree.query(q_chunk, k=k, workers=-1)
                if k == 1:
                    dists = dists[:, None]
                    idx = idx[:, None]
                dists = dists.astype(np.float32)
                r = np.clip(dists / max(h, 1e-6), 0.0, 1.0)
                w = ((1.0 - r) ** 4) * (4.0 * r + 1.0)
                w_sum = w.sum(axis=1)
                supported = w_sum > 1e-6
                w_norm = (w / np.maximum(w_sum[:, None], 1e-8)).astype(np.float32)

                nbr_pts = ref_pts[idx]
                nbr_n = ref_n[idx]
                proj = np.sum((q_chunk[:, None, :] - nbr_pts) * nbr_n, axis=-1)
                mls_signed = np.sum(w_norm * proj, axis=1)

                if is_volumetric:
                    mls_sdf = mls_signed
                else:
                    # Preserve full tangent-plane smoothing inside surface voxels (d <= 0.85*pitch),
                    # and clamp only far tangent extensions beyond object edges to avoid flare skirts.
                    d0 = dists[:, 0]
                    raw_shell = np.abs(mls_signed) - shell_half
                    clamped_shell = np.maximum(np.abs(mls_signed), d0 - 0.35 * grid.pitch) - shell_half
                    mls_sdf = np.where(d0 > 0.85 * grid.pitch, clamped_shell, raw_shell)

                ii, jj, kk = sl_ijk[:, 0], sl_ijk[:, 1], sl_ijk[:, 2]
                if base_sdf is not None:
                    mls_sdf = np.where(supported, mls_sdf, sdf_out[ii, jj, kk])
                else:
                    mls_sdf = np.where(supported, mls_sdf, dists[:, 0])

                sdf_out[ii, jj, kk] = np.clip(mls_sdf, -grid.tau, grid.tau)
                support_conf = np.clip(1.0 - dists[:, 0] / max(h, 1e-6), 0.0, 1.0)
                mask_out[ii, jj, kk] = np.where(supported, 0.25 + 0.75 * support_conf, 0.05)

                n_avg = np.sum(w_norm[:, :, None] * nbr_n, axis=1)
                n_avg /= np.linalg.norm(n_avg, axis=1, keepdims=True).clip(min=1e-8)
                norm_out[ii, jj, kk] = n_avg.astype(np.float32)

        # Keep border strictly positive
        sdf_out[0, :, :] = grid.tau
        sdf_out[-1, :, :] = grid.tau
        sdf_out[:, 0, :] = grid.tau
        sdf_out[:, -1, :] = grid.tau
        sdf_out[:, :, 0] = grid.tau
        sdf_out[:, :, -1] = grid.tau

        return PetalOutput(
            sdf=sdf_out,
            mask=mask_out,
            normals=norm_out,
            meta={"band_voxels": int(len(band_ijk))},
        )


class Petal3_AnalyticalStructuralCAD:
    """Petal 3: Analytical structural CAD & DEM/CHM primitives (walls, slabs, columns, terrain)."""

    def _detect_dominant_planes(self, pts: np.ndarray, grid: SceneGrid) -> Dict[str, Any]:
        z = pts[:, 2]
        z_min, z_max = float(z.min()), float(z.max())
        z_span = max(0.5, z_max - z_min)

        # Floor & Ceiling / Roof via 1D Z histogram
        bins_z = max(16, min(128, int(np.ceil(z_span / max(grid.pitch, 0.03)))))
        hist_z, edges_z = np.histogram(z, bins=bins_z)
        low_end = max(2, bins_z // 4)
        high_start = min(bins_z - 2, (3 * bins_z) // 4)
        i_floor = int(np.argmax(hist_z[:low_end]))
        i_ceil = int(high_start + np.argmax(hist_z[high_start:]))
        z_floor = float(0.5 * (edges_z[i_floor] + edges_z[i_floor + 1]))
        z_ceil = float(0.5 * (edges_z[i_ceil] + edges_z[i_ceil + 1]))
        has_ceil = bool(hist_z[i_ceil] > max(10, 0.015 * len(pts)) and (z_ceil - z_floor) > 1.2)

        # Mid-height points for Manhattan wall & cylindrical column/stem extraction
        mid_mask = (z > z_floor + 0.18 * z_span) & (z < z_ceil - 0.12 * z_span)
        mid_pts = pts[mid_mask] if np.sum(mid_mask) > 50 else pts

        # 2D XY Hough / orthogonal peak walls
        wall_segments: List[Tuple[float, float, float, float]] = []
        columns: List[Dict[str, Any]] = []
        xy_min = pts[:, :2].min(axis=0)
        xy_max = pts[:, :2].max(axis=0)
        xy_span = np.maximum(xy_max - xy_min, grid.pitch)
        res_2d = max(grid.pitch * 1.5, float(np.max(xy_span) / 160.0))
        w_img = int(np.clip(np.ceil(xy_span[0] / res_2d) + 4, 16, 256))
        h_img = int(np.clip(np.ceil(xy_span[1] / res_2d) + 4, 16, 256))
        occ_2d = np.zeros((h_img, w_img), dtype=np.uint8)
        ix = np.clip(np.floor((mid_pts[:, 0] - xy_min[0]) / res_2d).astype(int) + 2, 0, w_img - 1)
        iy = np.clip(np.floor((mid_pts[:, 1] - xy_min[1]) / res_2d).astype(int) + 2, 0, h_img - 1)
        occ_2d[iy, ix] = 255

        # Detect cylindrical columns / stems via 2D connected components + algebraic circle fit
        if z_span >= 1.2 and len(mid_pts) >= 80:
            num_lbl, lbl_img, stats_cc, _ = cv2.connectedComponentsWithStats(occ_2d, connectivity=8)
            archetype = "Column_Cylinder" if float(np.max(xy_span)) <= 45.0 else "Botanical_Stem"
            for cid in range(1, num_lbl):
                area_px = int(stats_cc[cid, cv2.CC_STAT_AREA])
                bw = int(stats_cc[cid, cv2.CC_STAT_WIDTH])
                bh = int(stats_cc[cid, cv2.CC_STAT_HEIGHT])
                if area_px < 2 or area_px > 64:
                    continue
                if max(bw, bh) / max(1, min(bw, bh)) > 2.4:
                    continue
                bx0 = xy_min[0] + (stats_cc[cid, cv2.CC_STAT_LEFT] - 2) * res_2d
                bx1 = bx0 + bw * res_2d
                by0 = xy_min[1] + (stats_cc[cid, cv2.CC_STAT_TOP] - 2) * res_2d
                by1 = by0 + bh * res_2d
                in_c = (
                    (mid_pts[:, 0] >= bx0) & (mid_pts[:, 0] <= bx1)
                    & (mid_pts[:, 1] >= by0) & (mid_pts[:, 1] <= by1)
                )
                c_pts = mid_pts[in_c]
                if len(c_pts) < 12 or float(np.ptp(c_pts[:, 2])) < 0.35 * z_span:
                    continue
                # Algebraic 2D circle fit: (x-cx)^2 + (y-cy)^2 = r^2
                A_c = np.column_stack([c_pts[:, 0], c_pts[:, 1], np.ones(len(c_pts), dtype=np.float32)])
                b_c = -(c_pts[:, 0] ** 2 + c_pts[:, 1] ** 2)
                sol, *_ = np.linalg.lstsq(A_c, b_c, rcond=None)
                cx = float(-0.5 * sol[0])
                cy = float(-0.5 * sol[1])
                r2 = max(0.0, cx * cx + cy * cy - float(sol[2]))
                r = float(np.sqrt(r2))
                if 0.08 <= r <= 1.25:
                    dists_c = np.sqrt((c_pts[:, 0] - cx) ** 2 + (c_pts[:, 1] - cy) ** 2)
                    rmse = float(np.sqrt(np.mean((dists_c - r) ** 2)))
                    if rmse <= max(0.10, 0.45 * r):
                        columns.append(
                            {
                                "archetype": archetype,
                                "center": [round(cx, 4), round(cy, 4), round(z_floor, 4)],
                                "radius": round(r, 4),
                                "height": round(float(z_ceil - z_floor if has_ceil else z_max - z_floor), 4),
                                "scale": [1.0, 1.0, 1.0],
                            }
                        )
                        if len(columns) >= 48:
                            break

        lines = cv2.HoughLinesP(
            occ_2d,
            rho=1.0,
            theta=np.pi / 180.0,
            threshold=max(10, min(w_img, h_img) // 8),
            minLineLength=max(6, min(w_img, h_img) // 10),
            maxLineGap=max(4, min(w_img, h_img) // 16),
        )
        if lines is not None:
            for line in lines[:24]:
                x1, y1, x2, y2 = line[0]
                wx1 = xy_min[0] + (x1 - 2 + 0.5) * res_2d
                wy1 = xy_min[1] + (y1 - 2 + 0.5) * res_2d
                wx2 = xy_min[0] + (x2 - 2 + 0.5) * res_2d
                wy2 = xy_min[1] + (y2 - 2 + 0.5) * res_2d
                wall_segments.append((float(wx1), float(wy1), float(wx2), float(wy2)))

        return {
            "z_floor": z_floor,
            "z_ceil": z_ceil,
            "has_ceil": has_ceil,
            "wall_segments": wall_segments,
            "columns": columns,
            "xy_min": xy_min,
            "xy_max": xy_max,
        }

    def evaluate(
        self,
        pts: np.ndarray,
        grid: SceneGrid,
    ) -> PetalOutput:
        nx, ny, nz = grid.shape
        if pts.shape[0] < 20:
            return PetalOutput(
                sdf=np.full(grid.shape, grid.tau, dtype=np.float32),
                mask=np.zeros(grid.shape, dtype=np.float32),
            )

        info = self._detect_dominant_planes(pts, grid)
        z_floor = info["z_floor"]
        z_ceil = info["z_ceil"]
        has_ceil = info["has_ceil"]
        wall_segments = info["wall_segments"]
        columns = info.get("columns", [])

        gx = grid.origin[0] + (np.arange(nx, dtype=np.float32) + 0.5) * grid.pitch
        gy = grid.origin[1] + (np.arange(ny, dtype=np.float32) + 0.5) * grid.pitch
        gz = grid.origin[2] + (np.arange(nz, dtype=np.float32) + 0.5) * grid.pitch

        # Strict distance-bounded 2D occupancy footprint (<= 2.5m from actual scanned points):
        # fills vehicle/pillar occlusions inside building footprint without extrapolating empty L-corners!
        xy_occ = np.zeros((nx, ny), dtype=bool)
        ijk = grid.points_to_ijk(pts)
        xy_occ[ijk[:, 0], ijk[:, 1]] = True
        xy_dist_m = distance_transform_edt(~xy_occ).astype(np.float32) * grid.pitch
        xy_footprint = xy_dist_m <= 2.5
        xy_support = binary_closing(xy_occ, iterations=1) & xy_footprint

        half_slab = max(0.48 * grid.pitch, 0.025)
        sdf = np.full((nx, ny, nz), grid.tau, dtype=np.float32)
        mask = np.full((nx, ny, nz), 0.02, dtype=np.float32)

        span_max = float(np.max(pts.max(axis=0) - pts.min(axis=0)))
        if span_max > 40.0:
            # Macro / outdoor continuous Ground DEM masked strictly to <= 2.5 m footprint
            dem = np.full((nx, ny), np.inf, dtype=np.float32)
            np.minimum.at(dem, (ijk[:, 0], ijk[:, 1]), pts[:, 2].astype(np.float32))
            valid_dem = np.isfinite(dem)
            if np.any(valid_dem):
                _, nearest_idx = distance_transform_edt(~valid_dem, return_indices=True)
                dem_filled = dem[nearest_idx[0], nearest_idx[1]]
                dem_smooth = gaussian_filter(dem_filled, sigma=1.0).astype(np.float32)
                dist_dem = np.abs(gz[None, None, :] - dem_smooth[:, :, None]) - half_slab
                dist_dem[~xy_footprint, :] = grid.tau
                in_dem = (np.abs(dist_dem) < grid.tau) & xy_footprint[:, :, None]
                sdf = np.minimum(sdf, dist_dem)
                mask[in_dem] = np.maximum(mask[in_dem], 0.45)

        # Floor slab SDF: only active where floor points exist nearby inside footprint
        floor_band = np.abs(pts[:, 2] - z_floor) <= 2.5 * grid.pitch
        if np.any(floor_band) and span_max <= 40.0:
            xy_floor = np.zeros((nx, ny), dtype=bool)
            f_ijk = grid.points_to_ijk(pts[floor_band])
            xy_floor[f_ijk[:, 0], f_ijk[:, 1]] = True
            xy_floor = binary_closing(xy_floor, iterations=2) & xy_footprint
            dist_floor = np.abs(gz[None, None, :] - z_floor) - half_slab
            sdf_floor = np.broadcast_to(dist_floor, (nx, ny, nz)).copy()
            sdf_floor[~xy_floor, :] = grid.tau
            in_floor = (np.abs(sdf_floor) < grid.tau) & xy_floor[:, :, None]
            sdf = np.minimum(sdf, sdf_floor)
            mask[in_floor] = np.maximum(mask[in_floor], 0.65)

        # Ceiling / Roof slab SDF: only active where ceiling points exist nearby inside footprint
        if has_ceil and span_max <= 40.0:
            ceil_band = np.abs(pts[:, 2] - z_ceil) <= 2.5 * grid.pitch
            if np.any(ceil_band):
                xy_ceil = np.zeros((nx, ny), dtype=bool)
                c_ijk = grid.points_to_ijk(pts[ceil_band])
                xy_ceil[c_ijk[:, 0], c_ijk[:, 1]] = True
                xy_ceil = binary_closing(xy_ceil, iterations=2) & xy_footprint
                dist_ceil = np.abs(gz[None, None, :] - z_ceil) - half_slab
                sdf_ceil = np.broadcast_to(dist_ceil, (nx, ny, nz)).copy()
                sdf_ceil[~xy_ceil, :] = grid.tau
                in_ceil = (np.abs(sdf_ceil) < grid.tau) & xy_ceil[:, :, None]
                sdf = np.minimum(sdf, sdf_ceil)
                mask[in_ceil] = np.maximum(mask[in_ceil], 0.60)

        # Wall segment SDFs between z_floor and z_ceil (or z_max), gated to observed XY support
        z_top = z_ceil if has_ceil else float(pts[:, 2].max())
        valid_z = (gz >= z_floor - half_slab) & (gz <= z_top + half_slab)
        if wall_segments and np.any(valid_z):
            X2, Y2 = np.meshgrid(gx, gy, indexing="ij")
            min_wall_d2 = np.full((nx, ny), 1e6, dtype=np.float32)
            for x1, y1, x2, y2 in wall_segments:
                vx, vy = x2 - x1, y2 - y1
                seg_len2 = vx * vx + vy * vy
                if seg_len2 < 1e-6:
                    continue
                t = np.clip(((X2 - x1) * vx + (Y2 - y1) * vy) / seg_len2, 0.0, 1.0)
                px = x1 + t * vx
                py = y1 + t * vy
                d = np.sqrt((X2 - px) ** 2 + (Y2 - py) ** 2)
                min_wall_d2 = np.minimum(min_wall_d2, d)

            wall_sdf_2d = min_wall_d2 - half_slab
            wall_mask_2d = (wall_sdf_2d < grid.tau) & binary_dilation(xy_support, iterations=2)
            sdf[:, :, valid_z] = np.where(
                wall_mask_2d[:, :, None],
                np.minimum(sdf[:, :, valid_z], wall_sdf_2d[:, :, None]),
                sdf[:, :, valid_z],
            )
            w_boost = np.where(wall_mask_2d, 0.65, 0.02)[:, :, None]
            mask[:, :, valid_z] = np.maximum(mask[:, :, valid_z], w_boost)

        if columns and np.any(valid_z):
            X2, Y2 = np.meshgrid(gx, gy, indexing="ij")
            for col in columns:
                cx_c, cy_c, _ = col["center"]
                rad_c = float(col["radius"])
                dist_cyl = np.sqrt((X2 - cx_c) ** 2 + (Y2 - cy_c) ** 2) - rad_c
                cyl_mask_2d = np.abs(dist_cyl) < grid.tau
                if np.any(cyl_mask_2d):
                    sdf[:, :, valid_z] = np.where(
                        cyl_mask_2d[:, :, None],
                        np.minimum(sdf[:, :, valid_z], dist_cyl[:, :, None]),
                        sdf[:, :, valid_z],
                    )
                    c_boost = np.where(cyl_mask_2d, 0.62, 0.02)[:, :, None]
                    mask[:, :, valid_z] = np.maximum(mask[:, :, valid_z], c_boost)

        sdf = np.clip(sdf, -grid.tau, grid.tau).astype(np.float32)
        sdf[0, :, :] = grid.tau
        sdf[-1, :, :] = grid.tau
        sdf[:, 0, :] = grid.tau
        sdf[:, -1, :] = grid.tau
        sdf[:, :, 0] = grid.tau
        sdf[:, :, -1] = grid.tau

        return PetalOutput(
            sdf=sdf,
            mask=np.clip(mask, 0.05, 1.0).astype(np.float32),
            meta={
                "z_floor": z_floor,
                "z_ceil": z_ceil if has_ceil else None,
                "num_wall_segments": len(wall_segments),
                "num_columns": len(columns),
                "instances": columns,
            },
        )

    def extract_structural_anchors(
        self,
        pts: np.ndarray,
        grid: SceneGrid,
        petal3_out: PetalOutput,
        max_anchor_ratio: float = 0.14,
        seed: int = 42,
    ) -> np.ndarray:
        """Sample structural completion anchors from Petal 3 zero-crossing (<15% of |P^(0)|)."""
        max_anchors = max(0, int(np.floor(max_anchor_ratio * len(pts))))
        if max_anchors == 0:
            return np.zeros((0, 3), dtype=np.float32)

        surface_band = (petal3_out.sdf <= 0.35 * grid.pitch) & (petal3_out.mask >= 0.60)
        idx = np.argwhere(surface_band)
        if idx.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float32)

        cand_pts = grid.origin[None, :] + (idx.astype(np.float32) + 0.5) * grid.pitch
        # Keep only anchors bridging tight local surface cracks/gaps near existing structure
        tree = cKDTree(pts)
        dists, _ = tree.query(cand_pts, k=1, workers=-1)
        gap_pts = cand_pts[(dists > 1.0 * grid.pitch) & (dists <= 1.6 * grid.pitch)]
        if gap_pts.shape[0] > max_anchors:
            rng = np.random.default_rng(seed)
            sel = rng.choice(gap_pts.shape[0], size=max_anchors, replace=False)
            gap_pts = gap_pts[sel]
        return gap_pts.astype(np.float32)


class Petal4_OrthoRadiancePrior:
    """Petal 4: Projective 5-view (top-down + 4 lateral) silhouette/depth visual-hull carving TSDF."""

    def evaluate(
        self,
        pts: np.ndarray,
        grid: SceneGrid,
        rgb: Optional[np.ndarray] = None,
    ) -> PetalOutput:
        nx, ny, nz = grid.shape
        if pts.shape[0] == 0:
            return PetalOutput(
                sdf=np.full(grid.shape, grid.tau, dtype=np.float32),
                mask=np.zeros(grid.shape, dtype=np.float32),
            )

        ijk = grid.points_to_ijk(pts)
        occ = np.zeros((nx, ny, nz), dtype=bool)
        occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True

        # 5-view orthographic projective silhouettes: top-down (XY) + 4 lateral thin-slab envelopes (+X/-X/+Y/-Y)
        sil_xy = binary_closing(occ.any(axis=2), iterations=1)
        mid_x = max(1, nx // 2)
        mid_y = max(1, ny // 2)
        sil_xz_neg = binary_closing(occ[:, :mid_y, :].any(axis=1), iterations=1)
        sil_xz_pos = binary_closing(occ[:, mid_y:, :].any(axis=1), iterations=1)
        sil_yz_neg = binary_closing(occ[:mid_x, :, :].any(axis=0), iterations=1)
        sil_yz_pos = binary_closing(occ[mid_x:, :, :].any(axis=0), iterations=1)

        # Depth envelopes along Z, and half-space lateral depths along +X/-X/+Y/-Y
        z_idx = np.broadcast_to(np.arange(nz)[None, None, :], (nx, ny, nz))
        z_min_map = np.where(occ, z_idx, nz).min(axis=2)
        z_max_map = np.where(occ, z_idx, -1).max(axis=2)

        y_idx = np.broadcast_to(np.arange(ny)[None, :, None], (nx, ny, nz))
        y_min_map = np.where(occ, y_idx, ny).min(axis=1)
        y_max_map = np.where(occ, y_idx, -1).max(axis=1)

        x_idx = np.broadcast_to(np.arange(nx)[:, None, None], (nx, ny, nz))
        x_min_map = np.where(occ, x_idx, nx).min(axis=0)
        x_max_map = np.where(occ, x_idx, -1).max(axis=0)

        in_xy = sil_xy[:, :, None] & (z_idx >= z_min_map[:, :, None] - 1) & (z_idx <= z_max_map[:, :, None] + 1)
        sil_xz = np.where(y_idx < mid_y, sil_xz_neg[:, None, :], sil_xz_pos[:, None, :])
        sil_yz = np.where(x_idx < mid_x, sil_yz_neg[None, :, :], sil_yz_pos[None, :, :])
        in_xz = sil_xz & (y_idx >= y_min_map[:, None, :] - 1) & (y_idx <= y_max_map[:, None, :] + 1)
        in_yz = sil_yz & (x_idx >= x_min_map[None, :, :] - 1) & (x_idx <= x_max_map[None, :, :] + 1)

        visual_hull = in_xy & in_xz & in_yz
        visual_hull[0, :, :] = False
        visual_hull[-1, :, :] = False
        visual_hull[:, 0, :] = False
        visual_hull[:, -1, :] = False
        visual_hull[:, :, 0] = False
        visual_hull[:, :, -1] = False

        # Outside visual hull -> carved free space (+TSDF); inside -> low neutral weight (never fill room air)
        edt_out = distance_transform_edt(~visual_hull).astype(np.float32) * grid.pitch
        sdf = np.where(visual_hull, -0.25 * grid.pitch, np.maximum(edt_out, 0.5 * grid.pitch))
        carved_free = ~visual_hull
        mask = np.where(carved_free, 0.80, 0.02).astype(np.float32)

        # Interior centroid-ray visibility carving for room/courtyard-scale cavities (span >= 2.6m)
        span_max = float(np.max(pts.max(axis=0) - pts.min(axis=0)))
        z_lo = max(1, int(0.25 * nz))
        z_hi = max(z_lo + 1, int(0.75 * nz))
        mid_occ_frac = float(occ[:, :, z_lo:z_hi].mean()) if nz > 4 else 1.0
        if span_max >= 2.6 and mid_occ_frac < 0.08 and pts.shape[0] >= 64 and nx * ny * nz <= 2_500_000:
            center_w = np.median(pts, axis=0).astype(np.float32)
            c_ijk = grid.points_to_ijk(center_w[None, :])[0]
            r0, r1, r2 = slice(max(0, c_ijk[0] - 1), min(nx, c_ijk[0] + 2)), slice(max(0, c_ijk[1] - 1), min(ny, c_ijk[1] + 2)), slice(max(0, c_ijk[2] - 1), min(nz, c_ijk[2] + 2))
            if not np.any(occ[r0, r1, r2]):
                n_az, n_el = 48, 24
                d_pts = pts.astype(np.float32) - center_w[None, :]
                r_pts = np.linalg.norm(d_pts, axis=1) + 1e-6
                az_p = np.clip(((np.arctan2(d_pts[:, 1], d_pts[:, 0]) + np.pi) / (2.0 * np.pi) * n_az).astype(np.int32), 0, n_az - 1)
                el_p = np.clip(((np.arcsin(np.clip(d_pts[:, 2] / r_pts, -1.0, 1.0)) + 0.5 * np.pi) / np.pi * n_el).astype(np.int32), 0, n_el - 1)
                ray_min_r = np.full((n_az, n_el), np.inf, dtype=np.float32)
                np.minimum.at(ray_min_r, (az_p, el_p), r_pts)
                valid_ray = np.isfinite(ray_min_r)
                if np.sum(valid_ray) >= 0.25 * n_az * n_el:
                    gx = grid.origin[0] + (np.arange(nx, dtype=np.float32) + 0.5) * grid.pitch - center_w[0]
                    gy = grid.origin[1] + (np.arange(ny, dtype=np.float32) + 0.5) * grid.pitch - center_w[1]
                    gz = grid.origin[2] + (np.arange(nz, dtype=np.float32) + 0.5) * grid.pitch - center_w[2]
                    rx = gx[:, None, None]
                    ry = gy[None, :, None]
                    rz = gz[None, None, :]
                    r_vox = np.sqrt(rx * rx + ry * ry + rz * rz) + 1e-6
                    az_v = np.clip(((np.arctan2(ry, rx) + np.pi) / (2.0 * np.pi) * n_az).astype(np.int32), 0, n_az - 1)
                    el_v = np.clip(((np.arcsin(np.clip(rz / r_vox, -1.0, 1.0)) + 0.5 * np.pi) / np.pi * n_el).astype(np.int32), 0, n_el - 1)
                    r_bound = ray_min_r[az_v, el_v]
                    safe_air = ~binary_dilation(occ, iterations=2)
                    interior_visible = np.isfinite(r_bound) & (r_vox < (r_bound - 2.5 * grid.pitch)) & safe_air
                    if np.any(interior_visible):
                        sdf = np.where(interior_visible, np.maximum(sdf, grid.tau), sdf)
                        mask = np.where(interior_visible, np.maximum(mask, 0.35), mask)
                        carved_free = carved_free | interior_visible

        sdf = np.clip(sdf, -grid.tau, grid.tau).astype(np.float32)

        # De-lit RGB consistency modulation if RGB provided
        if rgb is not None and len(rgb) == len(pts):
            rgb_f = rgb.astype(np.float32)
            if rgb_f.max() > 255.0:
                rgb_f /= 65535.0
            elif rgb_f.max() > 1.0:
                rgb_f /= 255.0
            # Reject blown-out sky/specular points from boosting interior mask
            sat = rgb_f.max(axis=1) - rgb_f.min(axis=1)
            luma = 0.299 * rgb_f[:, 0] + 0.587 * rgb_f[:, 1] + 0.114 * rgb_f[:, 2]
            sky_like = (luma > 0.90) & (sat < 0.08)
            if np.any(sky_like):
                s_ijk = ijk[sky_like]
                mask[s_ijk[:, 0], s_ijk[:, 1], s_ijk[:, 2]] = 0.15

        return PetalOutput(
            sdf=sdf,
            mask=mask,
            meta={"visual_hull_voxels": int(visual_hull.sum()), "carved_free_voxels": int(carved_free.sum())},
        )

    @staticmethod
    def filter_free_space_anchors(
        anchors: np.ndarray, grid: SceneGrid, petal4_out: PetalOutput
    ) -> np.ndarray:
        """Remove candidate Petal-3 anchors that fall inside Petal-4 carved free space."""
        if anchors.shape[0] == 0:
            return anchors
        ijk = grid.points_to_ijk(anchors)
        sdf_val = petal4_out.sdf[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        # Keep anchors not strongly carved out as empty space
        keep = sdf_val <= 1.2 * grid.pitch
        return anchors[keep]


class Petal5_TopologicalManifoldRepair:
    """Petal 5: Vectorized Surface-Nets isosurface extraction, topological repair, and feedback SDF."""

    @staticmethod
    def extract_surface(
        sdf: np.ndarray,
        origin: np.ndarray,
        pitch: float,
        level: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract watertight manifold triangle mesh from regular SDF grid via vectorized Surface Nets."""
        # Pad outer border with positive level + pitch to guarantee strictly closed manifold
        pad_val = max(float(abs(sdf.max())), float(pitch))
        F = np.pad(sdf.astype(np.float32) - float(level), 1, mode="constant", constant_values=pad_val)
        nx, ny, nz = F.shape

        # Resolve 2x2 checkerboard saddles deterministically (eliminates edge_count==4 pinch edges)
        eps_pos = np.float32(max(1e-4 * float(pitch), 1e-6))
        for _ in range(6):
            changed = False
            # XY faces
            s = F < 0.0
            c1 = s[:-1, :-1, :] & s[1:, 1:, :] & (~s[1:, :-1, :]) & (~s[:-1, 1:, :])
            c2 = s[1:, :-1, :] & s[:-1, 1:, :] & (~s[:-1, :-1, :]) & (~s[1:, 1:, :])
            if np.any(c1):
                # Carve shallower negative corner to +eps_pos
                a_lt_b = F[:-1, :-1, :][c1] <= F[1:, 1:, :][c1]
                ii, jj, kk = np.nonzero(c1)
                F[ii[a_lt_b] + 1, jj[a_lt_b] + 1, kk[a_lt_b]] = eps_pos
                F[ii[~a_lt_b], jj[~a_lt_b], kk[~a_lt_b]] = eps_pos
                changed = True
            if np.any(c2):
                s = F < 0.0
                c2 = s[1:, :-1, :] & s[:-1, 1:, :] & (~s[:-1, :-1, :]) & (~s[1:, 1:, :])
                if np.any(c2):
                    a_lt_b = F[1:, :-1, :][c2] <= F[:-1, 1:, :][c2]
                    ii, jj, kk = np.nonzero(c2)
                    F[ii[a_lt_b], jj[a_lt_b] + 1, kk[a_lt_b]] = eps_pos
                    F[ii[~a_lt_b] + 1, jj[~a_lt_b], kk[~a_lt_b]] = eps_pos
                    changed = True
            # XZ faces
            s = F < 0.0
            c1 = s[:-1, :, :-1] & s[1:, :, 1:] & (~s[1:, :, :-1]) & (~s[:-1, :, 1:])
            if np.any(c1):
                a_lt_b = F[:-1, :, :-1][c1] <= F[1:, :, 1:][c1]
                ii, jj, kk = np.nonzero(c1)
                F[ii[a_lt_b] + 1, jj[a_lt_b], kk[a_lt_b] + 1] = eps_pos
                F[ii[~a_lt_b], jj[~a_lt_b], kk[~a_lt_b]] = eps_pos
                changed = True
            s = F < 0.0
            c2 = s[1:, :, :-1] & s[:-1, :, 1:] & (~s[:-1, :, :-1]) & (~s[1:, :, 1:])
            if np.any(c2):
                a_lt_b = F[1:, :, :-1][c2] <= F[:-1, :, 1:][c2]
                ii, jj, kk = np.nonzero(c2)
                F[ii[a_lt_b], jj[a_lt_b], kk[a_lt_b] + 1] = eps_pos
                F[ii[~a_lt_b] + 1, jj[~a_lt_b], kk[~a_lt_b]] = eps_pos
                changed = True
            # YZ faces
            s = F < 0.0
            c1 = s[:, :-1, :-1] & s[:, 1:, 1:] & (~s[:, 1:, :-1]) & (~s[:, :-1, 1:])
            if np.any(c1):
                a_lt_b = F[:, :-1, :-1][c1] <= F[:, 1:, 1:][c1]
                ii, jj, kk = np.nonzero(c1)
                F[ii[a_lt_b], jj[a_lt_b] + 1, kk[a_lt_b] + 1] = eps_pos
                F[ii[~a_lt_b], jj[~a_lt_b], kk[~a_lt_b]] = eps_pos
                changed = True
            s = F < 0.0
            c2 = s[:, 1:, :-1] & s[:, :-1, 1:] & (~s[:, :-1, :-1]) & (~s[:, 1:, 1:])
            if np.any(c2):
                a_lt_b = F[:, 1:, :-1][c2] <= F[:, :-1, 1:][c2]
                ii, jj, kk = np.nonzero(c2)
                F[ii[a_lt_b], jj[a_lt_b], kk[a_lt_b] + 1] = eps_pos
                F[ii[~a_lt_b], jj[~a_lt_b] + 1, kk[~a_lt_b]] = eps_pos
                changed = True
            if not changed:
                break

        # Corners of each cell (i, j, k) in 0..nx-2, 0..ny-2, 0..nz-2
        c000 = F[:-1, :-1, :-1]
        c100 = F[1:, :-1, :-1]
        c010 = F[:-1, 1:, :-1]
        c110 = F[1:, 1:, :-1]
        c001 = F[:-1, :-1, 1:]
        c101 = F[1:, :-1, 1:]
        c011 = F[:-1, 1:, 1:]
        c111 = F[1:, 1:, 1:]

        c_stack = np.stack([c000, c100, c010, c110, c001, c101, c011, c111], axis=-1)
        inside = c_stack < 0.0
        any_in = inside.any(axis=-1)
        any_out = (~inside).any(axis=-1)
        active = any_in & any_out

        active_ijk = np.argwhere(active)
        n_verts = active_ijk.shape[0]
        if n_verts == 0:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)

        # Map (i, j, k) -> vertex index
        vert_idx_grid = np.full((nx - 1, ny - 1, nz - 1), -1, dtype=np.int32)
        vert_idx_grid[active_ijk[:, 0], active_ijk[:, 1], active_ijk[:, 2]] = np.arange(n_verts, dtype=np.int32)

        # 12 cube edges (local corner index a, b and local 3D coordinates)
        corner_offsets = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [1, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [0, 1, 1],
                [1, 1, 1],
            ],
            dtype=np.float32,
        )
        edges = np.array(
            [
                [0, 1], [2, 3], [4, 5], [6, 7],
                [0, 2], [1, 3], [4, 6], [5, 7],
                [0, 4], [1, 5], [2, 6], [3, 7],
            ],
            dtype=np.int32,
        )

        vals = c_stack[active]  # (V, 8)
        sum_pos = np.zeros((n_verts, 3), dtype=np.float32)
        cnt_cross = np.zeros((n_verts, 1), dtype=np.float32)
        for a, b in edges:
            va = vals[:, a]
            vb = vals[:, b]
            cross = (va < 0.0) != (vb < 0.0)
            if np.any(cross):
                denom = np.where(cross, va - vb, 1.0)
                t = np.clip(va / np.where(np.abs(denom) < 1e-8, 1e-8, denom), 0.0, 1.0)
                p = corner_offsets[a][None, :] + t[:, None] * (corner_offsets[b] - corner_offsets[a])[None, :]
                sum_pos[cross] += p[cross]
                cnt_cross[cross] += 1.0

        local_pos = sum_pos / np.maximum(cnt_cross, 1.0)
        # Convert padded cell coords back to world metric coordinates (padding shifted grid by -1)
        verts = (
            origin[None, :].astype(np.float64)
            + ((active_ijk.astype(np.float64) - 1.0 + local_pos.astype(np.float64)) * float(pitch))
        )

        # Build quads -> split into 2 tris for every sign-crossing interior grid edge
        tris_list: List[np.ndarray] = []

        # X-directed grid edges between (i, j, k) and (i+1, j, k) for j in 1..ny-2, k in 1..nz-2
        ex_a = F[:-1, 1:-1, 1:-1] < 0.0
        ex_b = F[1:, 1:-1, 1:-1] < 0.0
        ex_cross = ex_a != ex_b
        if np.any(ex_cross):
            ii, jj, kk = np.nonzero(ex_cross)
            jj = jj + 1
            kk = kk + 1
            v0 = vert_idx_grid[ii, jj - 1, kk - 1]
            v1 = vert_idx_grid[ii, jj, kk - 1]
            v2 = vert_idx_grid[ii, jj, kk]
            v3 = vert_idx_grid[ii, jj - 1, kk]
            flip = ex_a[ex_cross]  # True if F(i) < 0 -> F(i+1) >= 0 (normal along +X)
            q = np.stack([v0, v1, v2, v3], axis=1)
            q = np.where(flip[:, None], q, q[:, ::-1])
            tris_list.append(q[:, [0, 1, 2]])
            tris_list.append(q[:, [0, 2, 3]])

        # Y-directed grid edges between (i, j, k) and (i, j+1, k)
        ey_a = F[1:-1, :-1, 1:-1] < 0.0
        ey_b = F[1:-1, 1:, 1:-1] < 0.0
        ey_cross = ey_a != ey_b
        if np.any(ey_cross):
            ii, jj, kk = np.nonzero(ey_cross)
            ii = ii + 1
            kk = kk + 1
            v0 = vert_idx_grid[ii - 1, jj, kk - 1]
            v1 = vert_idx_grid[ii - 1, jj, kk]
            v2 = vert_idx_grid[ii, jj, kk]
            v3 = vert_idx_grid[ii, jj, kk - 1]
            flip = ey_a[ey_cross]
            q = np.stack([v0, v1, v2, v3], axis=1)
            q = np.where(flip[:, None], q, q[:, ::-1])
            tris_list.append(q[:, [0, 1, 2]])
            tris_list.append(q[:, [0, 2, 3]])

        # Z-directed grid edges between (i, j, k) and (i, j, k+1)
        ez_a = F[1:-1, 1:-1, :-1] < 0.0
        ez_b = F[1:-1, 1:-1, 1:] < 0.0
        ez_cross = ez_a != ez_b
        if np.any(ez_cross):
            ii, jj, kk = np.nonzero(ez_cross)
            ii = ii + 1
            jj = jj + 1
            v0 = vert_idx_grid[ii - 1, jj - 1, kk]
            v1 = vert_idx_grid[ii, jj - 1, kk]
            v2 = vert_idx_grid[ii, jj, kk]
            v3 = vert_idx_grid[ii - 1, jj, kk]
            flip = ez_a[ez_cross]
            q = np.stack([v0, v1, v2, v3], axis=1)
            q = np.where(flip[:, None], q, q[:, ::-1])
            tris_list.append(q[:, [0, 1, 2]])
            tris_list.append(q[:, [0, 2, 3]])

        if not tris_list:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)

        faces = np.vstack(tris_list).astype(np.int32)
        valid_f = (faces >= 0).all(axis=1)
        faces = faces[valid_f]
        return verts, faces

    @staticmethod
    def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
        if len(verts) == 0 or len(faces) == 0:
            return np.zeros((len(verts), 3), dtype=np.float32)
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        vn = np.zeros_like(verts, dtype=np.float64)
        np.add.at(vn, faces[:, 0], fn)
        np.add.at(vn, faces[:, 1], fn)
        np.add.at(vn, faces[:, 2], fn)
        norms = np.linalg.norm(vn, axis=1, keepdims=True)
        vn = np.where(norms > 1e-12, vn / np.maximum(norms, 1e-12), np.array([0.0, 0.0, 1.0]))
        return vn.astype(np.float32)

    @staticmethod
    def count_open_boundary_edges(faces: np.ndarray) -> int:
        if len(faces) == 0:
            return 0
        e0 = faces[:, [0, 1]]
        e1 = faces[:, [1, 2]]
        e2 = faces[:, [2, 0]]
        edges = np.sort(np.vstack([e0, e1, e2]), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        return int(np.sum(counts == 1))

    @staticmethod
    def _weld_vertices(verts: np.ndarray, faces: np.ndarray, tol: float = 1e-5) -> Tuple[np.ndarray, np.ndarray]:
        if len(verts) == 0:
            return verts, faces
        q = np.round(verts / max(tol, 1e-8)).astype(np.int64)
        _, first_idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        new_verts = verts[first_idx]
        new_faces = inv[faces].astype(np.int32)
        # Drop degenerate triangles
        keep = (
            (new_faces[:, 0] != new_faces[:, 1])
            & (new_faces[:, 1] != new_faces[:, 2])
            & (new_faces[:, 2] != new_faces[:, 0])
        )
        return new_verts, new_faces[keep]

    @staticmethod
    def _taubin_smooth(
        verts: np.ndarray,
        faces: np.ndarray,
        iterations: int = 6,
        lam: float = 0.45,
        mu: float = -0.48,
    ) -> np.ndarray:
        if len(verts) == 0 or len(faces) == 0 or iterations <= 0:
            return verts
        n_v = len(verts)
        # Build symmetric vertex adjacency edges once
        e_a = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
        e_b = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
        deg = np.bincount(e_a, minlength=n_v).clip(min=1).astype(np.float64)[:, None]

        v = verts.copy()
        for _ in range(iterations):
            for factor in (lam, mu):
                nbr_sum = np.zeros_like(v)
                np.add.at(nbr_sum, e_a, v[e_b])
                lap = (nbr_sum / deg) - v
                v = v + factor * lap
        return v

    def repair_mesh(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        taubin_iters: int = 6,
        weld_tol: float = 1e-5,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        """Apply Petal 5 topological manifold projection: weld, prune degenerates, Taubin smooth, orient."""
        if len(verts) == 0 or len(faces) == 0:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.int32),
                np.zeros((0, 3), dtype=np.float32),
                {"open_boundary_edges": 0, "ngon_faces": 0},
            )

        v, f = self._weld_vertices(verts, faces, tol=weld_tol)
        # Remove zero-area faces
        v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        area2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        f = f[area2 > 1e-12]

        # Prune only tiny disconnected floating noise speckles (< 40 faces and < 0.05% of total faces)
        if len(f) > 500:
            n_v_cur = len(v)
            rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
            cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
            adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_v_cur, n_v_cur))
            n_comp, v_labels = connected_components(adj, directed=False)
            if n_comp > 1:
                f_comp = v_labels[f[:, 0]]
                comp_counts = np.bincount(f_comp, minlength=n_comp)
                min_faces = min(40, max(12, int(0.0005 * len(f))))
                keep_comp = comp_counts >= min_faces
                keep_comp[int(np.argmax(comp_counts))] = True
                f = f[keep_comp[f_comp]]

        # Re-index only used vertices
        used, inv = np.unique(f, return_inverse=True)
        v = v[used]
        f = inv.reshape(-1, 3).astype(np.int32)

        # Taubin volume-preserving smoothing
        v = self._taubin_smooth(v, f, iterations=taubin_iters)

        # Ensure outward orientation via signed volume
        if len(f) > 0:
            signed_vol = np.sum(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]]))) / 6.0
            if signed_vol < 0.0:
                f = f[:, [0, 2, 1]]

        vn = self.compute_vertex_normals(v, f)
        open_edges = self.count_open_boundary_edges(f)
        return (
            v.astype(np.float64),
            f.astype(np.int32),
            vn,
            {"open_boundary_edges": open_edges, "ngon_faces": 0, "num_vertices": len(v), "num_faces": len(f)},
        )

    def compute_feedback_sdf(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        grid: SceneGrid,
        base_sdf: Optional[np.ndarray] = None,
    ) -> PetalOutput:
        """Compute narrow-band feedback SDF F_5^(t) from repaired mesh M^(t) onto SceneGrid."""
        if len(verts) == 0 or len(faces) == 0:
            return PetalOutput(
                sdf=np.full(grid.shape, grid.tau, dtype=np.float32),
                mask=np.zeros(grid.shape, dtype=np.float32),
            )
        vn = self.compute_vertex_normals(verts, faces)
        tree = cKDTree(verts)
        if base_sdf is not None:
            sdf_out = base_sdf.astype(np.float32).copy()
            mask_out = np.full(grid.shape, 0.1, dtype=np.float32)
            band_ijk = np.argwhere(np.abs(base_sdf) <= 1.25 * grid.tau)
            for s0 in range(0, len(band_ijk), 65_536):
                sl = band_ijk[s0 : s0 + 65_536]
                pts_q = grid.ijk_to_world(sl)
                dists, _ = tree.query(pts_q, k=1, workers=-1)
                dists = dists.astype(np.float32)
                ii, jj, kk = sl[:, 0], sl[:, 1], sl[:, 2]
                sign = np.where(base_sdf[ii, jj, kk] < 0.0, -1.0, 1.0).astype(np.float32)
                sdf_out[ii, jj, kk] = np.clip(sign * dists, -grid.tau, grid.tau)
                mask_out[ii, jj, kk] = np.clip(np.exp(-((dists / max(grid.tau, 1e-4)) ** 2)), 0.1, 0.9)
            return PetalOutput(sdf=sdf_out, mask=mask_out)

        centers = grid.voxel_centers_flat()
        dists, idx = tree.query(centers, k=1, workers=-1)
        dists = dists.astype(np.float32)
        nearest_v = verts[idx]
        nearest_n = vn[idx]
        sign = np.where(np.sum((centers - nearest_v) * nearest_n, axis=1) >= 0.0, 1.0, -1.0).astype(np.float32)
        sdf_flat = np.clip(sign * dists, -grid.tau, grid.tau).astype(np.float32)
        mask_flat = np.exp(-((dists / max(grid.tau, 1e-4)) ** 2)).astype(np.float32)
        return PetalOutput(
            sdf=sdf_flat.reshape(grid.shape),
            mask=np.clip(mask_flat.reshape(grid.shape), 0.1, 0.9),
        )
