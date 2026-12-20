"""Residual-Guided Self-Enhancing Closed Loop with Anti-Drift Guard (SPEC.md §3.2)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .fusion import PetalFusion
from .petals import (
    Petal1_SparseOVoxel,
    Petal2_KernelNormalImplicit,
    Petal3_AnalyticalStructuralCAD,
    Petal4_OrthoRadiancePrior,
    Petal5_TopologicalManifoldRepair,
    PetalOutput,
    SceneGrid,
)


@dataclass
class EnhancedMeshResult:
    """Shared Bauhinia mesh & audit contract exported by BauhiniaSelfEnhancer.run()."""

    vertices: np.ndarray  # float64 (V, 3)
    faces: np.ndarray  # int32 (F, 3)
    vertex_normals: np.ndarray  # float32 (V, 3)
    vertex_colors: np.ndarray  # uint8 (V, 3) de-lit sRGB
    semantic_labels: np.ndarray  # uint8 (V,) in 0..5
    instances: List[Dict[str, Any]] = field(default_factory=list)
    metrics_trace: List[Dict[str, Any]] = field(default_factory=list)
    best_iter: int = 0
    best_chamfer_l2: float = 0.0
    rolled_back: bool = False
    voxel_pitch: float = 0.05
    petal_weights_summary: Dict[int, float] = field(default_factory=dict)


class BauhiniaSelfEnhancer:
    """Multi-path 5-petal self-enhancing reconstruction against immutable raw input P^(0)."""

    def __init__(self, seed: int = 42, taubin_iters: int = 5) -> None:
        self.seed = int(seed)
        self.taubin_iters = int(taubin_iters)
        self.petal1 = Petal1_SparseOVoxel()
        self.petal2 = Petal2_KernelNormalImplicit()
        self.petal3 = Petal3_AnalyticalStructuralCAD()
        self.petal4 = Petal4_OrthoRadiancePrior()
        self.petal5 = Petal5_TopologicalManifoldRepair()
        self.fusion = PetalFusion()

    @staticmethod
    def _select_pitch(pts: np.ndarray, voxel_pitch: Optional[float]) -> float:
        if voxel_pitch is not None and voxel_pitch > 0:
            return float(voxel_pitch)
        ext = float(np.max(pts.max(axis=0) - pts.min(axis=0))) if len(pts) > 0 else 1.0
        if ext <= 40.0:
            return 0.05
        if ext <= 150.0:
            return 0.12
        return 0.35

    @staticmethod
    def _sample_mesh_points(
        verts: np.ndarray, faces: np.ndarray, n_samples: int, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Area-weighted uniform surface sampling on triangle mesh."""
        if len(verts) == 0 or len(faces) == 0:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float32)

        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        total_area = float(areas.sum())
        if total_area <= 1e-12:
            idx = rng.integers(0, len(verts), size=min(n_samples, len(verts)))
            return verts[idx], np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(idx), 1))

        probs = areas / total_area
        f_idx = rng.choice(len(faces), size=n_samples, replace=True, p=probs)
        r1 = np.sqrt(rng.random(n_samples))[:, None]
        r2 = rng.random(n_samples)[:, None]
        pts_s = (1.0 - r1) * v0[f_idx] + (r1 * (1.0 - r2)) * v1[f_idx] + (r1 * r2) * v2[f_idx]
        fn = cross[f_idx]
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True).clip(min=1e-12)
        n_s = (fn / fn_len).astype(np.float32)
        return pts_s, n_s

    @staticmethod
    def _eval_bidirectional_residuals(
        verts: np.ndarray,
        faces: np.ndarray,
        ref_pts: np.ndarray,
        ref_normals: np.ndarray,
        ref_tree: cKDTree,
        fscore_thresh_near: float,
        fscore_thresh_far: float,
        rng: np.random.Generator,
    ) -> Dict[str, Any]:
        """Compute bidirectional CD-L2, CD-L1, F-scores, Normal Consistency strictly vs immutable P^(0)."""
        n_sample = min(40_000, max(4000, len(ref_pts)))
        mesh_pts, mesh_n = BauhiniaSelfEnhancer._sample_mesh_points(verts, faces, n_sample, rng)
        if len(mesh_pts) == 0:
            return {
                "chamfer_l2": float("inf"),
                "chamfer_l1": float("inf"),
                "fscore_near": 0.0,
                "fscore_far": 0.0,
                "normal_consistency": 0.0,
                "r_data_to_mesh": np.full(len(ref_pts), 1e3, dtype=np.float32),
                "r_mesh_to_data": np.zeros((0,), dtype=np.float32),
                "mesh_pts": mesh_pts,
            }

        mesh_tree = cKDTree(mesh_pts)
        d_data_to_mesh, idx_m = mesh_tree.query(ref_pts, k=1, workers=-1)
        d_mesh_to_data, idx_p = ref_tree.query(mesh_pts, k=1, workers=-1)

        cd_l2 = float(np.mean(d_data_to_mesh ** 2) + np.mean(d_mesh_to_data ** 2))
        cd_l1 = float(0.5 * (np.mean(d_data_to_mesh) + np.mean(d_mesh_to_data)))

        def _fscore(tau: float) -> float:
            prec = float(np.mean(d_mesh_to_data < tau))
            rec = float(np.mean(d_data_to_mesh < tau))
            if prec + rec <= 1e-12:
                return 0.0
            return 2.0 * prec * rec / (prec + rec)

        nc_d2m = np.abs(np.sum(ref_normals * mesh_n[idx_m], axis=1))
        nc_m2d = np.abs(np.sum(mesh_n * ref_normals[idx_p], axis=1))
        nc = float(0.5 * (np.mean(nc_d2m) + np.mean(nc_m2d)))

        return {
            "chamfer_l2": cd_l2,
            "chamfer_l1": cd_l1,
            "fscore_near": _fscore(fscore_thresh_near),
            "fscore_far": _fscore(fscore_thresh_far),
            "normal_consistency": nc,
            "r_data_to_mesh": d_data_to_mesh.astype(np.float32),
            "r_mesh_to_data": d_mesh_to_data.astype(np.float32),
            "mesh_pts": mesh_pts,
        }

    @staticmethod
    def _transfer_colors_and_semantics(
        verts: np.ndarray,
        v_normals: np.ndarray,
        pts_raw: np.ndarray,
        rgb: Optional[np.ndarray],
        collab_result: Optional[Any],
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_v = len(verts)
        if n_v == 0:
            return np.zeros((0, 3), dtype=np.uint8), np.zeros((0,), dtype=np.uint8)

        tree = cKDTree(pts_raw)
        _, idx = tree.query(verts, k=1, workers=-1)

        if rgb is not None and len(rgb) == len(pts_raw):
            c = rgb[idx].astype(np.float32)
            if c.max() > 255.0:
                c /= 256.0
            elif c.max() <= 1.0:
                c *= 255.0
            # Gentle de-lighting lift to avoid pure-black ambient occlusion bleed
            c = np.clip(0.88 * c + 18.0, 12.0, 245.0).astype(np.uint8)
        else:
            # Neutral warm architectural concrete/limestone albedo
            c = np.tile(np.array([[186, 182, 174]], dtype=np.uint8), (n_v, 1))

        # Semantic labels (0..5): use collab_result if available, else geometric height/normal priors
        if (
            collab_result is not None
            and getattr(collab_result, "voxel_coords", None) is not None
            and len(collab_result.voxel_coords) > 0
        ):
            c_tree = cKDTree(collab_result.voxel_coords)
            _, c_idx = c_tree.query(verts, k=1, workers=-1)
            sem = np.argmax(collab_result.sem_logits[c_idx], axis=1).astype(np.uint8)
            # Replace 'empty' (0) on surface vertices with geometric floor/wall/roof
            empty_v = sem == 0
            if np.any(empty_v):
                z = verts[empty_v, 2]
                z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())
                z_rel = (z - z_min) / max(0.5, z_max - z_min)
                nz = np.abs(v_normals[empty_v, 2])
                sem[empty_v] = np.where(nz > 0.7, np.where(z_rel < 0.35, 1, 3), 2).astype(np.uint8)
        else:
            z = verts[:, 2]
            z_min, z_max = float(z.min()), float(z.max())
            z_rel = (z - z_min) / max(0.5, z_max - z_min)
            nz = np.abs(v_normals[:, 2])
            sem = np.where(nz > 0.7, np.where(z_rel < 0.35, 1, 3), 2).astype(np.uint8)

        return c, sem

    def _evaluate_tiled_macro_sdf(
        self,
        pts_work: np.ndarray,
        pts_raw: np.ndarray,
        rgb: Optional[np.ndarray],
        work_normals: Optional[np.ndarray],
        collab_result: Optional[Any],
        enabled_petals: Sequence[int],
        target_pitch: float,
        n_tiles: int,
        iteration: int,
    ) -> Tuple[SceneGrid, np.ndarray, Dict[int, float], List[Dict[str, Any]], PetalOutput, PetalOutput]:
        """Evaluate Petals 1-4 and fusion over overlapping n_tiles x n_tiles XY sub-volumes."""
        pmin = pts_raw.min(axis=0).astype(np.float32)
        pmax = pts_raw.max(axis=0).astype(np.float32)
        ext = pmax - pmin
        pad = max(2.0 * target_pitch, 0.5)
        origin = pmin - pad
        spans = ext + 2.0 * pad
        pitch = float(target_pitch)

        nx = max(16, int(np.ceil(spans[0] / pitch)))
        ny = max(16, int(np.ceil(spans[1] / pitch)))
        nz = max(16, min(64, int(np.ceil(spans[2] / pitch))))
        # Guard global voxel count <= 22M (~88 MB float32) while keeping macro pitch < 0.95m (3x3) / < 1.25m (2x2)
        while nx * ny * nz > 22_000_000:
            pitch *= 1.04
            nx = max(16, int(np.ceil(spans[0] / pitch)))
            ny = max(16, int(np.ceil(spans[1] / pitch)))
            nz = max(16, min(64, int(np.ceil(spans[2] / pitch))))

        global_grid = SceneGrid(origin=origin, pitch=pitch, shape=(nx, ny, nz), tau=3.0 * pitch)
        fused_accum = np.zeros((nx, ny, nz), dtype=np.float32)
        weight_accum = np.zeros((nx, ny, nz), dtype=np.float32)

        overlap = 4
        xs = np.linspace(0, nx, n_tiles + 1, dtype=int)
        ys = np.linspace(0, ny, n_tiles + 1, dtype=int)

        w_acc: Dict[int, float] = {}
        w_cnt = 0
        all_instances: List[Dict[str, Any]] = []

        for ix in range(n_tiles):
            x0 = max(0, int(xs[ix]) - overlap)
            x1 = min(nx, int(xs[ix + 1]) + overlap)
            for iy in range(n_tiles):
                y0 = max(0, int(ys[iy]) - overlap)
                y1 = min(ny, int(ys[iy + 1]) + overlap)
                tx, ty = x1 - x0, y1 - y0
                if tx < 6 or ty < 6:
                    continue

                t_origin = origin + np.array([x0 * pitch, y0 * pitch, 0.0], dtype=np.float32)
                t_grid = SceneGrid(origin=t_origin, pitch=pitch, shape=(tx, ty, nz), tau=3.0 * pitch)
                margin = max(4.0 * pitch, 3.0)
                in_tile = (
                    (pts_work[:, 0] >= t_origin[0] - margin)
                    & (pts_work[:, 0] <= t_origin[0] + tx * pitch + margin)
                    & (pts_work[:, 1] >= t_origin[1] - margin)
                    & (pts_work[:, 1] <= t_origin[1] + ty * pitch + margin)
                )
                if int(np.sum(in_tile)) < 16:
                    continue
                t_pts = pts_work[in_tile]
                t_norm = work_normals[in_tile] if (work_normals is not None and len(work_normals) == len(pts_work)) else None
                t_rgb = rgb[in_tile] if (rgb is not None and len(rgb) == len(pts_raw) and len(pts_work) == len(pts_raw)) else None

                tp1 = self.petal1.evaluate(t_pts, t_grid, collab_field=collab_result)
                tp2 = self.petal2.evaluate(t_pts, t_grid, normals=t_norm, collab_field=collab_result, base_sdf=tp1.sdf)
                tp3 = self.petal3.evaluate(t_pts, t_grid)
                tp4 = self.petal4.evaluate(t_pts, t_grid, rgb=t_rgb)

                t_petals: Dict[int, PetalOutput] = {}
                if 1 in enabled_petals:
                    t_petals[1] = tp1
                if 2 in enabled_petals:
                    t_petals[2] = tp2
                if 3 in enabled_petals:
                    t_petals[3] = tp3
                if 4 in enabled_petals:
                    t_petals[4] = tp4
                if not t_petals:
                    t_petals[1] = tp1

                t_phi = self.fusion.compute_local_descriptor(t_pts, t_grid, petal2_out=tp2, collab_field=collab_result)
                t_fused, t_mw = self.fusion.fuse(t_petals, t_phi, enabled_petals=enabled_petals, iteration=iteration)

                wx = np.ones(tx, dtype=np.float32)
                wy = np.ones(ty, dtype=np.float32)
                if ix > 0:
                    wx[: min(overlap * 2, tx)] = np.linspace(0.05, 1.0, min(overlap * 2, tx), dtype=np.float32)
                if ix < n_tiles - 1:
                    wx[max(0, tx - overlap * 2) :] = np.minimum(
                        wx[max(0, tx - overlap * 2) :],
                        np.linspace(1.0, 0.05, min(overlap * 2, tx), dtype=np.float32),
                    )
                if iy > 0:
                    wy[: min(overlap * 2, ty)] = np.linspace(0.05, 1.0, min(overlap * 2, ty), dtype=np.float32)
                if iy < n_tiles - 1:
                    wy[max(0, ty - overlap * 2) :] = np.minimum(
                        wy[max(0, ty - overlap * 2) :],
                        np.linspace(1.0, 0.05, min(overlap * 2, ty), dtype=np.float32),
                    )
                w2d = (wx[:, None] * wy[None, :])[:, :, None]

                fused_accum[x0:x1, y0:y1, :] += t_fused * w2d
                weight_accum[x0:x1, y0:y1, :] += w2d

                for k_w, v_w in t_mw.items():
                    w_acc[k_w] = w_acc.get(k_w, 0.0) + float(v_w)
                w_cnt += 1

                for inst in tp3.meta.get("instances", []):
                    cx, cy = inst["center"][0], inst["center"][1]
                    if all(((cx - e["center"][0]) ** 2 + (cy - e["center"][1]) ** 2) > 0.5 ** 2 for e in all_instances):
                        all_instances.append(inst)

        fused_global = np.where(weight_accum > 1e-6, fused_accum / np.maximum(weight_accum, 1e-6), global_grid.tau)
        fused_global = np.clip(fused_global, -global_grid.tau, global_grid.tau).astype(np.float32)
        mean_w = {k: v / max(1, w_cnt) for k, v in w_acc.items()}
        dummy_p3 = PetalOutput(
            sdf=np.empty((0,), dtype=np.float32),
            mask=np.empty((0,), dtype=np.float32),
            meta={"instances": all_instances},
        )
        dummy_p4 = PetalOutput(sdf=np.empty((0,), dtype=np.float32), mask=np.empty((0,), dtype=np.float32))
        return global_grid, fused_global, mean_w, all_instances, dummy_p3, dummy_p4

    def run(
        self,
        pts: np.ndarray,
        rgb: Optional[np.ndarray] = None,
        voxel_pitch: Optional[float] = None,
        enabled_petals: Sequence[int] = (1, 2, 3, 4),
        max_active_blocks: int = 4096,
        max_iters: int = 3,
        collab_result: Optional[Any] = None,
        enable_tta: bool = False,
        student: Optional[Any] = None,
    ) -> EnhancedMeshResult:
        """Execute closed-loop self-enhancing 5-petal reconstruction against immutable P^(0)."""
        del max_active_blocks  # handled upstream in CollaborativeReconstructor / grid cap
        pts_raw = np.asarray(pts, dtype=np.float64)
        if pts_raw.shape[0] == 0:
            return EnhancedMeshResult(
                vertices=np.zeros((0, 3), dtype=np.float64),
                faces=np.zeros((0, 3), dtype=np.int32),
                vertex_normals=np.zeros((0, 3), dtype=np.float32),
                vertex_colors=np.zeros((0, 3), dtype=np.uint8),
                semantic_labels=np.zeros((0,), dtype=np.uint8),
            )

        rng = np.random.default_rng(self.seed)
        base_pitch = self._select_pitch(pts_raw, voxel_pitch)
        ext = float(np.max(pts_raw.max(axis=0) - pts_raw.min(axis=0)))
        # Scale-aware evaluation thresholds matching SPEC.md §5.1
        if ext <= 40.0:
            f_near, f_far = 0.02, 0.05
        else:
            f_near, f_far = 0.25, 0.50

        # Immutable reference subset (up to 60k points) for fast, deterministic CD-L2 guard
        if len(pts_raw) > 60_000:
            ref_idx = np.sort(rng.choice(len(pts_raw), size=60_000, replace=False))
            ref_pts = pts_raw[ref_idx]
        else:
            ref_pts = pts_raw
        ref_normals = self.petal2._estimate_normals_fast(ref_pts.astype(np.float32))
        ref_tree = cKDTree(ref_pts)

        # Working point cloud starts as P^(0); anchors (<15% of |P^(0)|) may augment pts_work only
        pts_work = pts_raw.astype(np.float32)
        work_normals = self.petal2._estimate_normals_fast(pts_work) if len(pts_work) <= 60_000 else None

        best_cd = float("inf")
        best_state: Optional[Dict[str, Any]] = None
        rolled_back = False
        metrics_trace: List[Dict[str, Any]] = []
        prev_cd: Optional[float] = None
        prev_mesh: Optional[Tuple[np.ndarray, np.ndarray]] = None
        err_pts: Optional[np.ndarray] = None

        teacher_ratio = float(getattr(collab_result, "teacher_ratio", 0.0)) if collab_result is not None else 0.0

        # Optional 1-step lightweight test-time adaptation hook
        if enable_tta and student is not None and len(pts_raw) >= 128:
            try:
                import torch
                from src.distill_4b.teacher_solver import TeacherKernelSolver
                from src.distill_4b.train_distill import distill_step, extract_sparse_voxel_tokens

                tta_pitch = max(base_pitch, 0.04)
                tta_batch = extract_sparse_voxel_tokens(
                    pts_raw.astype(np.float32),
                    rgb=rgb,
                    voxel_pitch=tta_pitch,
                    max_active_blocks=min(256, max_active_blocks),
                    max_tokens=512,
                )
                if len(tta_batch.voxel_coords) > 0:
                    t_res = TeacherKernelSolver().solve(
                        pts_raw.astype(np.float32),
                        tta_batch.voxel_coords,
                        voxel_pitch=tta_pitch,
                        tau=3.0 * tta_pitch,
                    )
                    dev = next(student.parameters()).device
                    feats_t = torch.from_numpy(tta_batch.voxel_feats).to(dev)
                    coords_t = torch.from_numpy(tta_batch.voxel_coords).to(dev)
                    targs_t = {
                        "occ": torch.from_numpy(t_res.occ).to(dev),
                        "sdf": torch.from_numpy(t_res.sdf).to(dev),
                        "normal": torch.from_numpy(t_res.normal).to(dev),
                        "sem_label": torch.from_numpy(t_res.sem_label).to(dev),
                    }
                    trainable = [p for p in student.parameters() if p.requires_grad]
                    if trainable:
                        opt_tta = torch.optim.AdamW(trainable, lr=5e-5)
                        distill_step(student, feats_t, coords_t, targs_t, optimizer=opt_tta, tau=3.0 * tta_pitch)
            except Exception:
                pass

        iter0_state: Optional[Dict[str, Any]] = None
        use_macro_tiling = ext > 120.0
        n_tiles = 3 if ext > 320.0 else (2 if ext > 120.0 else 1)

        for t in range(max(1, int(max_iters))):
            t0 = time.perf_counter()
            if use_macro_tiling:
                if t >= 2:
                    break
                target_macro_p = (
                    min(0.88, max(0.42, ext / (230.0 * n_tiles)))
                    if ext > 320.0
                    else min(1.12, max(0.35, ext / (192.0 * n_tiles)))
                )
                iter_pitch = target_macro_p * (1.05 if t == 0 else 0.90)
                grid, fused_sdf, mean_w, iter_instances, p3_out, p4_out = self._evaluate_tiled_macro_sdf(
                    pts_work=pts_work,
                    pts_raw=pts_raw,
                    rgb=rgb,
                    work_normals=work_normals,
                    collab_result=collab_result,
                    enabled_petals=enabled_petals,
                    target_pitch=iter_pitch,
                    n_tiles=n_tiles,
                    iteration=t,
                )
                eff_pitch = grid.pitch
                if t >= 1 and prev_mesh is not None and 5 in enabled_petals:
                    fb = self.petal5.compute_feedback_sdf(prev_mesh[0], prev_mesh[1], grid, base_sdf=fused_sdf)
                    fused_sdf = np.clip(0.85 * fused_sdf + 0.15 * fb.sdf, -grid.tau, grid.tau).astype(np.float32)
            else:
                # Progressive high-resolution coarse-to-fine schedule across iterations t=0 -> 1 -> 2
                v_budgets = (1_200_000, 2_400_000, 4_200_000)
                a_caps = (176, 256, 320)
                p_mults = (1.35, 1.00, 0.78)
                idx_sched = min(t, len(v_budgets) - 1)
                iter_pitch = max(base_pitch * p_mults[idx_sched], 0.020)
                grid, eff_pitch = SceneGrid.from_points(
                    pts_raw.astype(np.float32),
                    iter_pitch,
                    max_axis_dim=a_caps[idx_sched],
                    max_voxels=v_budgets[idx_sched],
                )

                p1_out = self.petal1.evaluate(pts_work, grid, collab_field=collab_result)
                p2_out = self.petal2.evaluate(
                    pts_work,
                    grid,
                    normals=work_normals,
                    collab_field=collab_result,
                    base_sdf=p1_out.sdf,
                )
                p3_out = self.petal3.evaluate(pts_work, grid)
                p4_out = self.petal4.evaluate(pts_work, grid, rgb=rgb if len(pts_work) == len(pts_raw) else None)
                iter_instances = list(p3_out.meta.get("instances", []))

                petals: Dict[int, PetalOutput] = {}
                if 1 in enabled_petals:
                    petals[1] = p1_out
                if 2 in enabled_petals:
                    petals[2] = p2_out
                if 3 in enabled_petals:
                    petals[3] = p3_out
                if 4 in enabled_petals:
                    petals[4] = p4_out
                if not petals:
                    petals[1] = p1_out

                if t >= 1 and prev_mesh is not None:
                    petals[5] = self.petal5.compute_feedback_sdf(prev_mesh[0], prev_mesh[1], grid, base_sdf=p1_out.sdf)

                err_mask = None
                if err_pts is not None and len(err_pts) > 0:
                    err_mask = np.zeros(grid.shape, dtype=bool)
                    e_ijk = grid.points_to_ijk(err_pts.astype(np.float32))
                    err_mask[e_ijk[:, 0], e_ijk[:, 1], e_ijk[:, 2]] = True
                    # 2x local refinement inside high-residual zones: evaluate fine Wendland offset
                    if 2 in petals:
                        err_ijk = np.argwhere(err_mask)
                        if len(err_ijk) > 0:
                            if len(err_ijk) > 120_000:
                                err_ijk = err_ijk[:: max(1, len(err_ijk) // 120_000)]
                            fine_centers = grid.ijk_to_world(err_ijk)
                            if len(pts_work) > 60_000:
                                stride_l = max(1, len(pts_work) // 60_000)
                                pts_loc = pts_work[::stride_l]
                                n_src = (
                                    work_normals[::stride_l]
                                    if work_normals is not None and len(work_normals) == len(pts_work)
                                    else self.petal2._estimate_normals_fast(pts_loc)
                                )
                            else:
                                pts_loc = pts_work
                                n_src = (
                                    work_normals
                                    if work_normals is not None
                                    else self.petal2._estimate_normals_fast(pts_loc)
                                )
                            w_tree = cKDTree(pts_loc)
                            k_f = min(8, len(pts_loc))
                            d_f, idx_f = w_tree.query(fine_centers, k=k_f, workers=-1)
                            if k_f == 1:
                                d_f, idx_f = d_f[:, None], idx_f[:, None]
                            gx, gy, gz = np.gradient(p1_out.sdf, eff_pitch)
                            p_ijk = grid.points_to_ijk(pts_loc)
                            g_pts = np.stack(
                                [
                                    gx[p_ijk[:, 0], p_ijk[:, 1], p_ijk[:, 2]],
                                    gy[p_ijk[:, 0], p_ijk[:, 1], p_ijk[:, 2]],
                                    gz[p_ijk[:, 0], p_ijk[:, 1], p_ijk[:, 2]],
                                ],
                                axis=1,
                            )
                            valid_g = np.linalg.norm(g_pts, axis=1) > 1e-4
                            flip_n = valid_g & (np.sum(n_src * g_pts, axis=1) < 0.0)
                            if np.any(flip_n):
                                n_src = n_src.copy()
                                n_src[flip_n] *= -1.0
                            h_f = 2.0 * eff_pitch
                            w_f = np.clip(1.0 - d_f.astype(np.float32) / max(h_f, 1e-6), 0.0, 1.0) ** 2
                            w_f /= np.maximum(w_f.sum(axis=1, keepdims=True), 1e-8)
                            fine_signed = np.sum(
                                w_f * np.sum((fine_centers[:, None, :] - pts_loc[idx_f]) * n_src[idx_f], axis=-1),
                                axis=1,
                            )
                            shell_half = (0.52 if ext <= 40.0 and len(pts_raw) >= 30_000 else 0.62) * eff_pitch
                            d0_f = d_f[:, 0].astype(np.float32)
                            raw_f = np.abs(fine_signed) - shell_half
                            clamped_f = np.maximum(np.abs(fine_signed), d0_f - 0.35 * eff_pitch) - shell_half
                            fine_sdf = np.where(d0_f > 0.85 * eff_pitch, clamped_f, raw_f)
                            ii, jj, kk = err_ijk[:, 0], err_ijk[:, 1], err_ijk[:, 2]
                            petals[2].sdf[ii, jj, kk] = np.clip(
                                0.5 * petals[2].sdf[ii, jj, kk] + 0.5 * fine_sdf, -grid.tau, grid.tau
                            )

                phi = self.fusion.compute_local_descriptor(pts_work, grid, petal2_out=p2_out, collab_field=collab_result)
                fused_sdf, mean_w = self.fusion.fuse(
                    petals,
                    phi,
                    enabled_petals=enabled_petals,
                    err_boost_mask=err_mask,
                    iteration=t,
                )

            raw_v, raw_f = self.petal5.extract_surface(fused_sdf, grid.origin, eff_pitch, level=0.0)
            verts, faces, v_norms, topo_stats = self.petal5.repair_mesh(
                raw_v, raw_f, taubin_iters=self.taubin_iters
            )

            eval_stats = self._eval_bidirectional_residuals(
                verts,
                faces,
                ref_pts,
                ref_normals,
                ref_tree,
                fscore_thresh_near=f_near,
                fscore_thresh_far=f_far,
                rng=rng,
            )
            cd_l2 = eval_stats["chamfer_l2"]
            dt = time.perf_counter() - t0

            metrics_trace.append(
                {
                    "iter": t,
                    "chamfer_l2": round(cd_l2, 6),
                    "chamfer_l1": round(eval_stats["chamfer_l1"], 6),
                    "fscore_near": round(eval_stats["fscore_near"], 4),
                    "fscore_far": round(eval_stats["fscore_far"], 4),
                    "normal_consistency": round(eval_stats["normal_consistency"], 4),
                    "wall_time_s": round(dt, 3),
                    "teacher_ratio": round(teacher_ratio, 4),
                    "num_vertices": int(len(verts)),
                    "num_faces": int(len(faces)),
                    "open_boundary_edges": int(topo_stats["open_boundary_edges"]),
                    "ngon_faces": int(topo_stats["ngon_faces"]),
                    "voxel_pitch": round(eff_pitch, 4),
                }
            )

            cur_state = {
                "verts": verts,
                "faces": faces,
                "v_norms": v_norms,
                "iter": t,
                "pitch": eff_pitch,
                "weights": mean_w,
                "instances": iter_instances,
            }
            if iter0_state is None:
                iter0_state = cur_state

            # Monotonic Rollback Guard
            if cd_l2 < best_cd:
                best_cd = cd_l2
                best_state = cur_state
            elif best_state is not None and cd_l2 > 1.02 * best_cd:
                rolled_back = True
                break

            prev_mesh = (verts, faces)

            if prev_cd is not None and np.isfinite(cd_l2) and abs(cd_l2 - prev_cd) / max(prev_cd, 1e-12) < 0.01:
                break
            if np.isfinite(cd_l2):
                prev_cd = cd_l2

            # Prepare residual zones & bounded Petal-3 anchor injection (<15% of |P^(0)|) for next iter
            if t + 1 < max_iters and not use_macro_tiling:
                err_mask_pts = eval_stats["r_data_to_mesh"] > 1.35 * eff_pitch
                err_pts = ref_pts[err_mask_pts]
                if 3 in enabled_petals:
                    cand_anchors = self.petal3.extract_structural_anchors(
                        pts_raw, grid, p3_out, max_anchor_ratio=0.05, seed=self.seed + t
                    )
                    if 4 in enabled_petals:
                        cand_anchors = self.petal4.filter_free_space_anchors(cand_anchors, grid, p4_out)
                    # Strictly enforce < 15% cap relative to immutable |P^(0)|
                    cap = max(0, int(0.149 * len(pts_raw)))
                    if len(cand_anchors) > cap:
                        cand_anchors = cand_anchors[:cap]
                    if len(cand_anchors) > 0:
                        pts_work = np.vstack([pts_raw.astype(np.float32), cand_anchors])
                        work_normals = (
                            self.petal2._estimate_normals_fast(pts_work)
                            if len(pts_work) <= 60_000
                            else None
                        )

        if best_state is None:
            best_state = iter0_state or {
                "verts": np.zeros((0, 3), dtype=np.float64),
                "faces": np.zeros((0, 3), dtype=np.int32),
                "v_norms": np.zeros((0, 3), dtype=np.float32),
                "iter": 0,
                "pitch": base_pitch,
                "weights": {},
                "instances": [],
            }
        final_v = best_state["verts"]
        final_f = best_state["faces"]
        final_n = best_state["v_norms"]
        final_instances = list(best_state.get("instances", []))

        v_colors, sem_labels = self._transfer_colors_and_semantics(
            final_v, final_n, pts_raw, rgb, collab_result
        )

        return EnhancedMeshResult(
            vertices=final_v,
            faces=final_f,
            vertex_normals=final_n,
            vertex_colors=v_colors,
            semantic_labels=sem_labels,
            instances=final_instances,
            metrics_trace=metrics_trace,
            best_iter=int(best_state["iter"]),
            best_chamfer_l2=float(best_cd),
            rolled_back=rolled_back,
            voxel_pitch=float(best_state["pitch"]),
            petal_weights_summary=best_state["weights"],
        )
