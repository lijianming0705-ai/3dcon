"""
Reconstruction Evaluation Metrics & Classical Open3D Baselines (`src/pipeline/metrics.py`).

Implements:
- `evaluate_reconstruction`: fixed-seed (42) 100k uniform surface sampling against
  immutable raw `gt_pts`, bidirectional CD-L2 / CD-L1, scale-aware F-Score
  (`1cm/2cm/5cm` indoor; `10cm/25cm/50cm` macro/garage), Normal Consistency (`NC`),
  and watertightness / open boundary edge count.
- `run_open3d_baselines`: Open3D Screened Poisson (`depth=9`) and Ball-Pivoting
  Algorithm (BPA) with wall-clock timing and automatic evaluation.
"""
from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree


def _to_tri_faces_and_ngon_count(faces: Sequence[Sequence[int]] | np.ndarray) -> tuple[np.ndarray, int]:
    """Convert tri/quad/poly faces to `(T, 3)` triangles while counting N-gons (>4 verts)."""
    if isinstance(faces, np.ndarray):
        if faces.size == 0:
            return np.zeros((0, 3), dtype=np.int32), 0
        if faces.ndim == 2 and faces.shape[1] == 3:
            return faces.astype(np.int32, copy=False), 0
        if faces.ndim == 2 and faces.shape[1] == 4:
            f = faces.astype(np.int32, copy=False)
            t1 = f[:, [0, 1, 2]]
            t2 = f[:, [0, 2, 3]]
            return np.vstack([t1, t2]), 0

    tris = []
    ngon_count = 0
    for poly in faces:
        nv = len(poly)
        if nv < 3:
            continue
        if nv > 4:
            ngon_count += 1
        for k in range(1, nv - 1):
            tris.append((int(poly[0]), int(poly[k]), int(poly[k + 1])))
    if not tris:
        return np.zeros((0, 3), dtype=np.int32), ngon_count
    return np.asarray(tris, dtype=np.int32), ngon_count


def _count_boundary_edges(tris: np.ndarray) -> tuple[int, int]:
    if len(tris) == 0:
        return 0, 0
    e0 = np.sort(tris[:, [0, 1]], axis=1)
    e1 = np.sort(tris[:, [1, 2]], axis=1)
    e2 = np.sort(tris[:, [2, 0]], axis=1)
    edges = np.vstack([e0, e1, e2])
    # Pack 2 int32 indices into int64 for fast unique counting
    packed = (edges[:, 0].astype(np.int64) << 32) | edges[:, 1].astype(np.int64)
    _, counts = np.unique(packed, return_counts=True)
    open_edges = int(np.sum(counts == 1))
    non_manifold = int(np.sum(counts > 2))
    return open_edges, non_manifold


def _sample_mesh_surface(
    vertices: np.ndarray,
    tris: np.ndarray,
    sample_count: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform area-weighted surface sampling returning `(pts, unit_normals)`."""
    v0 = vertices[tris[:, 0]]
    v1 = vertices[tris[:, 1]]
    v2 = vertices[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    valid = dbl_area > 1e-14
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    v0 = v0[valid]
    v1 = v1[valid]
    v2 = v2[valid]
    areas = dbl_area[valid]
    face_normals = cross[valid] / areas[:, None]
    probs = areas / np.sum(areas)
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0

    rng = np.random.default_rng(seed)
    u = rng.random(sample_count)
    tri_idx = np.searchsorted(cdf, u, side="right")
    tri_idx = np.clip(tri_idx, 0, len(v0) - 1)

    r1 = np.sqrt(rng.random(sample_count))[:, None]
    r2 = rng.random(sample_count)[:, None]
    pts = (1.0 - r1) * v0[tri_idx] + r1 * (1.0 - r2) * v1[tri_idx] + (r1 * r2) * v2[tri_idx]
    normals = face_normals[tri_idx]
    return pts, normals


def _estimate_point_normals(pts: np.ndarray, k: int = 16) -> np.ndarray:
    """Estimate unit point normals via local k-NN PCA."""
    n = len(pts)
    if n < 4:
        out = np.zeros((n, 3), dtype=np.float64)
        if n > 0:
            out[:, 2] = 1.0
        return out
    tree = cKDTree(pts)
    kk = min(k, n)
    _, idx = tree.query(pts, k=kk, workers=-1)
    nbrs = pts[idx]
    nbrs_c = nbrs - np.mean(nbrs, axis=1, keepdims=True)
    covs = np.einsum("mki,mkj->mij", nbrs_c, nbrs_c) / max(1, kk - 1)
    _, vecs = np.linalg.eigh(covs)
    return vecs[:, :, 0]


def _format_tau_label(tau_m: float) -> str:
    cm = tau_m * 100.0
    if abs(cm - round(cm)) < 1e-6:
        return f"f@{int(round(cm))}cm"
    return f"f@{cm:.1f}cm"


def evaluate_reconstruction(
    pred_vertices: np.ndarray,
    pred_faces: np.ndarray | Sequence[Sequence[int]],
    gt_pts: np.ndarray,
    gt_normals: np.ndarray | None = None,
    thresholds: Sequence[float] | None = None,
    seed: int = 42,
    sample_count: int = 100_000,
) -> dict[str, Any]:
    """
    Evaluate predicted mesh `(pred_vertices, pred_faces)` against immutable `gt_pts`.

    Metrics:
      - `chamfer_l2`: `mean(d_gt2mesh^2) + mean(d_mesh2gt^2)` (m^2)
      - `chamfer_l1`: `0.5 * (mean(d_gt2mesh) + mean(d_mesh2gt))` (m)
      - `fscores`: scale-aware F-Score at thresholds (`1cm/2cm/5cm` indoor; `10cm/25cm/50cm` macro)
      - `normal_consistency`: mean `|dot(n_pred, n_gt)|`
      - `open_boundary_edges`, `non_manifold_edges`, `is_watertight`, `ngon_faces`
    """
    verts = np.asarray(pred_vertices, dtype=np.float64)
    tris, ngon_faces = _to_tri_faces_and_ngon_count(pred_faces)
    gt_raw = np.asarray(gt_pts, dtype=np.float64)  # read-only reference; never mutated

    if len(verts) == 0 or len(tris) == 0 or len(gt_raw) == 0:
        return {
            "valid": False,
            "chamfer_l2": float("inf"),
            "chamfer_l1": float("inf"),
            "chamfer_l1_cm": float("inf"),
            "rmse_m": float("inf"),
            "normal_consistency": 0.0,
            "fscore_near": 0.0,
            "fscore_mid": 0.0,
            "fscore_far": 0.0,
            "fscores": {},
            "thresholds_m": list(thresholds) if thresholds is not None else [],
            "vertex_count": int(len(verts)),
            "face_count": int(len(tris)),
            "ngon_faces": int(ngon_faces),
            "open_boundary_edges": 0,
            "non_manifold_edges": 0,
            "is_watertight": False,
        }

    open_edges, non_manifold = _count_boundary_edges(tris)
    sampled_pts, sampled_normals = _sample_mesh_surface(verts, tris, sample_count=sample_count, seed=seed)
    if len(sampled_pts) == 0:
        return {
            "valid": False,
            "chamfer_l2": float("inf"),
            "chamfer_l1": float("inf"),
            "chamfer_l1_cm": float("inf"),
            "rmse_m": float("inf"),
            "normal_consistency": 0.0,
            "fscore_near": 0.0,
            "fscore_mid": 0.0,
            "fscore_far": 0.0,
            "fscores": {},
            "thresholds_m": list(thresholds) if thresholds is not None else [],
            "vertex_count": int(len(verts)),
            "face_count": int(len(tris)),
            "ngon_faces": int(ngon_faces),
            "open_boundary_edges": open_edges,
            "non_manifold_edges": non_manifold,
            "is_watertight": False,
        }

    # Deterministically sub-index ultra-dense GT clouds (>1.5M pts) without mutating gt_pts
    max_gt_eval = 1_500_000
    if len(gt_raw) > max_gt_eval:
        rng = np.random.default_rng(seed)
        eval_idx = np.sort(rng.choice(len(gt_raw), size=max_gt_eval, replace=False))
        gt_eval = gt_raw[eval_idx]
        gt_eval_n = np.asarray(gt_normals, dtype=np.float64)[eval_idx] if gt_normals is not None else None
    else:
        gt_eval = gt_raw
        gt_eval_n = np.asarray(gt_normals, dtype=np.float64) if gt_normals is not None else None

    if len(gt_eval) > sample_count:
        rng_q = np.random.default_rng(seed + 1)
        q_idx = np.sort(rng_q.choice(len(gt_eval), size=sample_count, replace=False))
        gt_query = gt_eval[q_idx]
        gt_query_n = gt_eval_n[q_idx] if gt_eval_n is not None else None
    else:
        gt_query = gt_eval
        gt_query_n = gt_eval_n

    gt_tree = cKDTree(gt_eval)
    pred_tree = cKDTree(sampled_pts)

    d_mesh2gt, idx_m2g = gt_tree.query(sampled_pts, workers=-1)
    d_gt2mesh, idx_g2m = pred_tree.query(gt_query, workers=-1)

    cd_l2 = float(np.mean(d_gt2mesh ** 2) + np.mean(d_mesh2gt ** 2))
    mean_g2m = float(np.mean(d_gt2mesh))
    mean_m2g = float(np.mean(d_mesh2gt))
    cd_l1 = 0.5 * (mean_g2m + mean_m2g)
    rmse_m = float(np.sqrt(0.5 * (np.mean(d_gt2mesh ** 2) + np.mean(d_mesh2gt ** 2))))

    # Scale-aware F-Score thresholds
    if thresholds is None:
        step = max(1, len(gt_eval) // 100_000)
        sub_gt = gt_eval[::step]
        extent = float(np.max(np.percentile(sub_gt, 99.5, axis=0) - np.percentile(sub_gt, 0.5, axis=0)))
        taus = (0.01, 0.02, 0.05) if extent <= 50.0 else (0.10, 0.25, 0.50)
    else:
        taus = tuple(float(t) for t in thresholds)

    fscores: dict[str, dict[str, float]] = {}
    ordered_f: list[float] = []
    for tau in taus:
        prec = float(np.mean(d_mesh2gt <= tau))
        rec = float(np.mean(d_gt2mesh <= tau))
        fval = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        lbl = _format_tau_label(tau)
        fscores[lbl] = {"precision": round(prec, 6), "recall": round(rec, 6), "fscore": round(fval, 6)}
        ordered_f.append(fval)

    # Normal Consistency
    if gt_eval_n is not None and gt_query_n is not None:
        nc_m2g = np.abs(np.sum(sampled_normals * gt_eval_n[idx_m2g], axis=1))
        nc_g2m = np.abs(np.sum(gt_query_n * sampled_normals[idx_g2m], axis=1))
        nc = float(0.5 * (np.mean(nc_m2g) + np.mean(nc_g2m)))
    else:
        # Estimate normals on a deterministic 40k GT subset for fast NC
        n_est = min(len(gt_query), 40_000)
        gt_sub = gt_query[:n_est]
        gt_sub_n = _estimate_point_normals(gt_sub, k=16)
        _, idx_sub = pred_tree.query(gt_sub, workers=-1)
        nc = float(np.mean(np.abs(np.sum(gt_sub_n * sampled_normals[idx_sub], axis=1))))

    return {
        "valid": True,
        "chamfer_l2": round(cd_l2, 8),
        "chamfer_l1": round(cd_l1, 6),
        "chamfer_l1_cm": round(cd_l1 * 100.0, 4),
        "mean_gt2mesh_m": round(mean_g2m, 6),
        "mean_mesh2gt_m": round(mean_m2g, 6),
        "rmse_m": round(rmse_m, 6),
        "normal_consistency": round(nc, 6),
        "fscore_near": round(ordered_f[0], 6) if len(ordered_f) > 0 else 0.0,
        "fscore_mid": round(ordered_f[1], 6) if len(ordered_f) > 1 else 0.0,
        "fscore_far": round(ordered_f[2], 6) if len(ordered_f) > 2 else 0.0,
        "fscores": fscores,
        "thresholds_m": list(taus),
        "vertex_count": int(len(verts)),
        "face_count": int(len(tris)),
        "ngon_faces": int(ngon_faces),
        "open_boundary_edges": int(open_edges),
        "non_manifold_edges": int(non_manifold),
        "is_watertight": bool(open_edges == 0 and non_manifold == 0 and len(tris) > 0),
    }


def _extract_o3d_mesh_arrays(mesh: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.triangles, dtype=np.int32)
    if len(mesh.vertex_normals) == len(verts):
        vnorm = np.asarray(mesh.vertex_normals, dtype=np.float32)
    else:
        mesh.compute_vertex_normals()
        vnorm = np.asarray(mesh.vertex_normals, dtype=np.float32)
    if len(mesh.vertex_colors) == len(verts):
        vcol = np.clip(np.asarray(mesh.vertex_colors) * 255.0, 0, 255).astype(np.uint8)
    else:
        vcol = np.full((len(verts), 3), 180, dtype=np.uint8)
    return verts, faces, vnorm, vcol


def run_open3d_baselines(
    pts: np.ndarray,
    rgb: np.ndarray,
    voxel_pitch: float,
    poisson_depth: int = 9,
    gt_pts: np.ndarray | None = None,
    gt_normals: np.ndarray | None = None,
    thresholds: Sequence[float] | None = None,
    max_input_pts: int = 400_000,
) -> dict[str, Any]:
    """
    Run Open3D Screened Poisson (`depth=9`) and Ball-Pivoting Algorithm (BPA)
    with wall-clock timing and evaluation against `gt_pts` (defaults to `pts`).
    """
    import open3d as o3d

    ref_pts = gt_pts if gt_pts is not None else pts
    pcd = o3d.geometry.PointCloud()
    if len(pts) > max_input_pts:
        step = max(1, len(pts) // max_input_pts)
        work_pts = pts[::step]
        work_rgb = rgb[::step]
    else:
        work_pts = pts
        work_rgb = rgb

    pcd.points = o3d.utility.Vector3dVector(work_pts.astype(np.float64, copy=False))
    pcd.colors = o3d.utility.Vector3dVector(work_rgb.astype(np.float64, copy=False) / 255.0)

    t_prep0 = time.perf_counter()
    ds_voxel = max(float(voxel_pitch) * 0.35, 0.01)
    if len(work_pts) > 250_000:
        pcd = pcd.voxel_down_sample(voxel_size=ds_voxel)
    search_rad = max(float(voxel_pitch) * 2.5, 0.05)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=search_rad, max_nn=30))
    if len(pcd.points) <= 120_000:
        try:
            pcd.orient_normals_consistent_tangent_plane(16)
        except Exception:
            pcd.orient_normals_towards_camera_location(np.mean(np.asarray(pcd.points), axis=0) + np.array([0.0, 0.0, 5.0]))
    else:
        pcd.orient_normals_towards_camera_location(np.mean(np.asarray(pcd.points), axis=0) + np.array([0.0, 0.0, 5.0]))
    t_prep = time.perf_counter() - t_prep0

    results: dict[str, Any] = {"normal_prep_time_s": round(t_prep, 4), "baseline_input_pts": len(pcd.points)}

    # 1. Open3D Screened Poisson (depth=9)
    t0 = time.perf_counter()
    try:
        mesh_p, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=int(poisson_depth))
        dens = np.asarray(densities)
        if len(dens) > 0:
            thresh = np.quantile(dens, 0.02)
            mesh_p.remove_vertices_by_mask(dens < thresh)
        mesh_p.compute_vertex_normals()
        pv, pf, pn, pc = _extract_o3d_mesh_arrays(mesh_p)
        t_poisson = time.perf_counter() - t0 + t_prep
        m_poisson = evaluate_reconstruction(pv, pf, ref_pts, gt_normals=gt_normals, thresholds=thresholds)
        m_poisson["wall_time_s"] = round(t_poisson, 4)
        results["poisson"] = {"metrics": m_poisson, "vertices": pv, "faces": pf, "vertex_normals": pn, "vertex_colors": pc}
    except Exception as exc:
        results["poisson"] = {"metrics": {"valid": False, "error": str(exc), "wall_time_s": round(time.perf_counter() - t0, 4)}}

    # 2. Open3D Ball-Pivoting Algorithm (BPA)
    t0 = time.perf_counter()
    try:
        dists = np.asarray(pcd.compute_nearest_neighbor_distance())
        mean_nn = float(np.median(dists)) if len(dists) > 0 else float(voxel_pitch)
        r0 = max(mean_nn * 1.5, float(voxel_pitch) * 0.75, 0.015)
        radii = o3d.utility.DoubleVector([r0, r0 * 2.0, r0 * 4.0])
        mesh_b = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(pcd, radii)
        mesh_b.compute_vertex_normals()
        bv, bf, bn, bc = _extract_o3d_mesh_arrays(mesh_b)
        t_bpa = time.perf_counter() - t0 + t_prep
        m_bpa = evaluate_reconstruction(bv, bf, ref_pts, gt_normals=gt_normals, thresholds=thresholds)
        m_bpa["wall_time_s"] = round(t_bpa, 4)
        results["bpa"] = {"metrics": m_bpa, "vertices": bv, "faces": bf, "vertex_normals": bn, "vertex_colors": bc}
    except Exception as exc:
        results["bpa"] = {"metrics": {"valid": False, "error": str(exc), "wall_time_s": round(time.perf_counter() - t0, 4)}}

    return results
