"""
Point-Cloud Canonicalization & Ortho/Elevation Reference Helpers (`src/pipeline/canonicalize.py`).

Implements:
- 3D PCA upright / Z-up vs Y-up sanity check (preserving Z-up wide corridors/facades
  like `scan_test` `35.27 x 28.29 x 4.27 m` while fixing true Y-up scans)
- Adaptive-bin 1D projection sharpness + Hough Manhattan rotation alignment
- XY centering and `p5` ground-datum shifting (`Z_base -> 0`)
- Top-down RGB/height orthophoto and 4-wall thin-slab facade elevation renderers
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree


def _estimate_axis_upright(pts: np.ndarray) -> dict[str, Any]:
    """
    Validate Z-up vs Y-up via 3D PCA + local surface-normal floor-slab verification.

    Avoids misclassifying wide Z-up corridors/facades (e.g. `scan_test` 35.27 x 28.29 x 4.27 m)
    as Y-up by checking whether true horizontal floor/ceiling plane normals align with Y vs Z.
    """
    n = len(pts)
    if n < 64:
        return {"swap_yz": False, "pca_eigenvalues": [1.0, 1.0, 1.0], "f_z_up": 1.0, "f_y_up": 0.0}

    step = max(1, n // 40_000)
    sub = pts[::step].astype(np.float64, copy=False)
    centered = sub - np.mean(sub, axis=0, keepdims=True)
    cov = np.nan_to_num((centered.T @ centered) / max(1, len(sub) - 1), nan=0.0, posinf=0.0, neginf=0.0)
    eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]

    # Sample up to 12,000 points for fast k-NN local normal estimation
    n_step = max(1, len(sub) // 12_000)
    q_pts = sub[::n_step]
    tree = cKDTree(sub)
    k = min(16, len(sub))
    _, nn_idx = tree.query(q_pts, k=k)
    nbrs = sub[nn_idx]  # (M, k, 3)
    nbrs_c = nbrs - np.mean(nbrs, axis=1, keepdims=True)
    covs = np.einsum("mki,mkj->mij", nbrs_c, nbrs_c) / max(1, k - 1)
    _, vecs = np.linalg.eigh(covs)
    normals = vecs[:, :, 0]  # smallest eigenvector

    f_z_up = float(np.mean(np.abs(normals[:, 2]) > 0.85))
    f_y_up = float(np.mean(np.abs(normals[:, 1]) > 0.85))

    # Check lower-tail floor-slab support along Z vs Y
    z_lo, z_hi = np.percentile(q_pts[:, 2], [2.0, 15.0])
    y_lo, y_hi = np.percentile(q_pts[:, 1], [2.0, 15.0])
    m_z_floor = (q_pts[:, 2] >= z_lo) & (q_pts[:, 2] <= z_hi)
    m_y_floor = (q_pts[:, 1] >= y_lo) & (q_pts[:, 1] <= y_hi)
    floor_z_score = float(np.mean(np.abs(normals[m_z_floor, 2]) > 0.85)) if np.any(m_z_floor) else 0.0
    floor_y_score = float(np.mean(np.abs(normals[m_y_floor, 1]) > 0.85)) if np.any(m_y_floor) else 0.0

    ptp_y = float(np.percentile(sub[:, 1], 99.0) - np.percentile(sub[:, 1], 1.0))
    ptp_z = float(np.percentile(sub[:, 2], 99.0) - np.percentile(sub[:, 2], 1.0))

    swap_yz = bool(
        (f_y_up > max(0.18, 1.35 * f_z_up))
        and (floor_y_score > max(0.35, 1.35 * floor_z_score))
        and (ptp_y <= 1.25 * max(ptp_z, 1e-3) or f_z_up < 0.12)
    )
    return {
        "swap_yz": swap_yz,
        "pca_eigenvalues": [round(float(v), 4) for v in eigvals],
        "f_z_up": round(f_z_up, 4),
        "f_y_up": round(f_y_up, 4),
        "floor_z_score": round(floor_z_score, 4),
        "floor_y_score": round(floor_y_score, 4),
    }


def _find_manhattan_rotation(pts: np.ndarray) -> tuple[float, np.ndarray]:
    """Find dominant Manhattan XY rotation via coarse-to-fine 1D projection sharpness + Hough confirmation."""
    if len(pts) < 16:
        return 0.0, np.zeros(2, dtype=np.float64)

    z_p10, z_p95 = np.percentile(pts[:, 2], [10.0, 95.0])
    z_cap = min(float(z_p95), float(z_p10) + 25.0)
    m_band = (pts[:, 2] >= float(z_p10)) & (pts[:, 2] <= z_cap)
    sub = pts[m_band] if int(np.sum(m_band)) >= 100 else pts
    if len(sub) > 300_000:
        sub = sub[:: max(1, len(sub) // 300_000)]

    xy = sub[:, :2].astype(np.float64, copy=False)
    center = np.median(xy, axis=0)
    xy0 = xy - center

    span = float(np.max(np.percentile(xy0, 98.0, axis=0) - np.percentile(xy0, 2.0, axis=0)))
    span = max(span, 2.0)
    bin_w = 0.15 if span <= 40.0 else (0.30 if span <= 150.0 else 0.60)
    half_lim = min(max(span * 0.75, 10.0), 400.0)
    bins = np.arange(-half_lim, half_lim + bin_w, bin_w)

    def score_angle(deg: float) -> float:
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        u = xy0[:, 0] * c - xy0[:, 1] * s
        v = xy0[:, 0] * s + xy0[:, 1] * c
        hu, _ = np.histogram(u, bins=bins)
        hv, _ = np.histogram(v, bins=bins)
        return float(np.sum(hu.astype(np.float64) ** 2) + np.sum(hv.astype(np.float64) ** 2))

    degs = np.linspace(-45.0, 45.0, 91)
    best_deg = float(degs[int(np.argmax([score_angle(float(d)) for d in degs]))])
    fine_degs = np.linspace(best_deg - 2.0, best_deg + 2.0, 81)
    best_deg = float(fine_degs[int(np.argmax([score_angle(float(d)) for d in fine_degs]))])

    # Optional Hough line verification on 2D occupancy image
    px_res = max(bin_w * 0.5, span / 512.0)
    grid_n = int(np.clip(math.ceil((2.0 * half_lim) / px_res), 64, 640))
    ix = np.clip(((xy0[:, 0] + half_lim) / (2.0 * half_lim) * (grid_n - 1)).astype(np.int32), 0, grid_n - 1)
    iy = np.clip(((xy0[:, 1] + half_lim) / (2.0 * half_lim) * (grid_n - 1)).astype(np.int32), 0, grid_n - 1)
    occ = np.zeros((grid_n, grid_n), dtype=np.uint8)
    occ[iy, ix] = 255
    lines = cv2.HoughLinesP(occ, rho=1, theta=math.pi / 360.0, threshold=25, minLineLength=max(12, grid_n // 16), maxLineGap=6)
    hough_deg = None
    if lines is not None and len(lines) > 0:
        angles = []
        weights = []
        for l in lines[:, 0, :]:
            dx, dy = float(l[2] - l[0]), float(l[3] - l[1])
            length = math.hypot(dx, dy)
            if length < 8.0:
                continue
            ang = math.degrees(math.atan2(dy, dx))
            # Fold to [-45, 45] Manhattan equivalence
            ang = ((ang + 45.0) % 90.0) - 45.0
            angles.append(-ang)
            weights.append(length)
        if angles:
            # Weighted circular average in 4x angle space (90 deg period)
            ang4 = np.radians(np.array(angles) * 4.0)
            w = np.array(weights)
            hough_deg = math.degrees(math.atan2(np.sum(w * np.sin(ang4)), np.sum(w * np.cos(ang4)))) / 4.0
            # Accept Hough refinement if its 1D projection sharpness matches/beats best_deg
            if abs(hough_deg - best_deg) <= 2.5 and score_angle(hough_deg) >= 0.98 * score_angle(best_deg):
                best_deg = float(hough_deg)

    return math.radians(best_deg), center


def rotate_xy(pts: np.ndarray, theta: float, center: np.ndarray) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    dx = pts[:, 0].astype(np.float64, copy=False) - float(center[0])
    dy = pts[:, 1].astype(np.float64, copy=False) - float(center[1])
    out = pts.astype(np.float32, copy=True)
    out[:, 0] = (dx * c - dy * s).astype(np.float32)
    out[:, 1] = (dx * s + dy * c).astype(np.float32)
    return out


def canonicalize_pointcloud(pts: np.ndarray, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Canonicalize point cloud into metric Z-up, Manhattan-aligned, XY-centered, grounded frame.

    Returns:
      - `pts_canon`: `(N, 3)` `float32` canonical coordinates (`U >= V` horizontal span, `p5(Z) == 0.0`)
      - `rgb_canon`: `(N, 3)` `uint8` matching colors
      - `meta`: dict with `rotation_deg`, `center_xy`, `z_base_m`, `up_axis_check`, `bounds_m`, `extent_m`
    """
    pts_arr = np.asarray(pts)
    rgb_arr = np.asarray(rgb)
    if len(pts_arr) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8), {"empty": True, "rotation_deg": 0.0, "z_base_m": 0.0}

    finite_mask = np.all(np.isfinite(pts_arr), axis=1)
    dropped_nonfinite = int(len(pts_arr) - np.sum(finite_mask))
    pts_arr = pts_arr[finite_mask]
    rgb_arr = rgb_arr[finite_mask] if len(rgb_arr) == len(finite_mask) else np.full((len(pts_arr), 3), 180, dtype=np.uint8)
    if len(pts_arr) < 3:
        out_pts = pts_arr.astype(np.float32, copy=True)
        if len(out_pts) > 0:
            out_pts[:, 2] -= np.min(out_pts[:, 2])
        return out_pts, rgb_arr.astype(np.uint8, copy=True), {
            "empty": len(out_pts) == 0,
            "too_few_finite": True,
            "dropped_nonfinite": dropped_nonfinite,
            "rotation_deg": 0.0,
            "z_base_m": 0.0,
        }

    work_pts = np.ascontiguousarray(pts_arr, dtype=np.float32)
    work_rgb = np.ascontiguousarray(rgb_arr, dtype=np.uint8)

    upright = _estimate_axis_upright(work_pts)
    if upright["swap_yz"]:
        # Convert Y-up (X, Y_up, Z_depth) -> Z-up (X, -Z_depth, Y_up)
        swapped = work_pts.copy()
        swapped[:, 1] = -work_pts[:, 2]
        swapped[:, 2] = work_pts[:, 1]
        work_pts = swapped

    theta, center_xy = _find_manhattan_rotation(work_pts)
    rot_pts = rotate_xy(work_pts, theta, center_xy)

    # Ensure longest horizontal footprint is along U (X) so -V faces the primary facade
    p01_u, p99_u = np.percentile(rot_pts[:, 0], [1.0, 99.0])
    p01_v, p99_v = np.percentile(rot_pts[:, 1], [1.0, 99.0])
    if (p99_v - p01_v) > (p99_u - p01_u):
        theta += math.pi / 2.0
        rot_pts = rotate_xy(work_pts, theta, center_xy)
        p01_u, p99_u = np.percentile(rot_pts[:, 0], [1.0, 99.0])
        p01_v, p99_v = np.percentile(rot_pts[:, 1], [1.0, 99.0])

    u_mid = 0.5 * float(p01_u + p99_u)
    v_mid = 0.5 * float(p01_v + p99_v)
    rot_pts[:, 0] -= np.float32(u_mid)
    rot_pts[:, 1] -= np.float32(v_mid)

    z_base = float(np.percentile(rot_pts[:, 2], 5.0))
    rot_pts[:, 2] -= np.float32(z_base)

    b_min = rot_pts.min(axis=0)
    b_max = rot_pts.max(axis=0)
    extent = b_max - b_min
    meta = {
        "rotation_rad": float(theta),
        "rotation_deg": round(math.degrees(theta), 4),
        "raw_center_xy": [round(float(center_xy[0]), 4), round(float(center_xy[1]), 4)],
        "uv_shift": [round(u_mid, 4), round(v_mid, 4)],
        "z_base_m": round(z_base, 4),
        "up_axis_detected": "y->z" if upright["swap_yz"] else "z",
        "upright_diagnostics": upright,
        "bounds_min_m": [round(float(v), 4) for v in b_min],
        "bounds_max_m": [round(float(v), 4) for v in b_max],
        "extent_m": [round(float(v), 4) for v in extent],
        "span_u_m": round(float(p99_u - p01_u), 4),
        "span_v_m": round(float(p99_v - p01_v), 4),
    }
    return rot_pts, work_rgb, meta


def render_top_ortho(
    pts: np.ndarray,
    rgb: np.ndarray,
    u_lim: tuple[float, float],
    v_lim: tuple[float, float],
    px_per_m: float = 12.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Render Z-sorted top-down RGB and Turbo height orthophotos."""
    u0, u1 = u_lim
    v0, v1 = v_lim
    w = max(32, int(round((u1 - u0) * px_per_m)))
    h = max(32, int(round((v1 - v0) * px_per_m)))
    m = (pts[:, 0] >= u0) & (pts[:, 0] < u1) & (pts[:, 1] >= v0) & (pts[:, 1] < v1)
    p, c = pts[m], rgb[m]
    img_rgb = np.full((h, w, 3), 245, dtype=np.uint8)
    img_h = np.full((h, w, 3), 245, dtype=np.uint8)
    if len(p) == 0:
        return img_rgb, img_h
    order = np.argsort(p[:, 2])
    p, c = p[order], c[order]
    ix = np.clip(((p[:, 0] - u0) * px_per_m).astype(np.int32), 0, w - 1)
    iy = np.clip(((v1 - p[:, 1]) * px_per_m).astype(np.int32), 0, h - 1)
    img_rgb[iy, ix] = c
    z_map = np.full((h, w), np.nan, dtype=np.float32)
    z_map[iy, ix] = p[:, 2]
    z_max = max(float(np.nanpercentile(z_map, 99.0)) if np.any(np.isfinite(z_map)) else 1.0, 1.0)
    z_norm = np.clip(np.nan_to_num(z_map, nan=0.0) / z_max, 0.0, 1.0)
    img_h = cv2.cvtColor(cv2.applyColorMap((z_norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    img_h[np.isnan(z_map)] = (245, 245, 245)
    return img_rgb, img_h


def render_facade_slab(
    pts: np.ndarray,
    rgb: np.ndarray,
    horiz_col: int,
    depth_col: int,
    depth_min: float,
    depth_max: float,
    front_sign: int,
    h_lim: tuple[float, float],
    z_lim: tuple[float, float],
    px_per_m: float = 16.0,
) -> np.ndarray:
    """Render thin-slab facade elevation sorted by depth toward viewer."""
    h0, h1 = h_lim
    z0, z1 = z_lim
    w = max(32, int(round((h1 - h0) * px_per_m)))
    hh = max(32, int(round((z1 - z0) * px_per_m)))
    d, hr = pts[:, depth_col], pts[:, horiz_col]
    m = (d >= depth_min) & (d <= depth_max) & (hr >= h0) & (hr < h1) & (pts[:, 2] >= z0) & (pts[:, 2] < z1)
    img = np.full((hh, w, 3), 248, dtype=np.uint8)
    if not np.any(m):
        return img
    p, c, hvals, dvals = pts[m], rgb[m], hr[m], d[m]
    order = np.argsort(-dvals if front_sign < 0 else dvals)
    p, c, hvals = p[order], c[order], hvals[order]
    ix = np.clip(((hvals - h0) * px_per_m).astype(np.int32), 0, w - 1)
    iz = np.clip(((z1 - p[:, 2]) * px_per_m).astype(np.int32), 0, hh - 1)
    img[iz, ix] = c
    return img


def _draw_grid_and_save(img_arr: np.ndarray, x_range: tuple[float, float], y_range: tuple[float, float], px_per_m: float, title: str, path: Path) -> None:
    h, w = img_arr.shape[:2]
    pad_l, pad_t, pad_r, pad_b = 55, 36, 20, 40
    canvas = Image.new("RGB", (w + pad_l + pad_r, h + pad_t + pad_b), (255, 255, 255))
    canvas.paste(Image.fromarray(img_arr), (pad_l, pad_t))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad_l, 10), title, fill=(20, 20, 20))
    x0, x1 = x_range
    y0, y1 = y_range
    grid_step = 1 if (x1 - x0) <= 15 else (5 if (x1 - x0) <= 120 else 20)
    major_step = grid_step * 2
    for xm in range(int(math.ceil(x0 / grid_step)) * grid_step, int(math.floor(x1 / grid_step)) * grid_step + 1, grid_step):
        px = pad_l + int((xm - x0) * px_per_m)
        col = (60, 60, 60) if xm % major_step == 0 else (200, 200, 200)
        draw.line([(px, pad_t), (px, pad_t + h)], fill=col, width=1)
        if xm % major_step == 0:
            draw.text((px - 10, pad_t + h + 6), f"{xm}m", fill=(0, 0, 0))
    for ym in range(int(math.ceil(y0 / grid_step)) * grid_step, int(math.floor(y1 / grid_step)) * grid_step + 1, grid_step):
        py = pad_t + int((y1 - ym) * px_per_m)
        col = (60, 60, 60) if ym % major_step == 0 else (200, 200, 200)
        draw.line([(pad_l, py), (pad_l + w, py)], fill=col, width=1)
        if ym % major_step == 0:
            draw.text((8, py - 6), f"{ym}m", fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def save_canonical_orthos(
    pts: np.ndarray,
    rgb: np.ndarray,
    out_dir: str | Path,
    meta: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Generate and save meter-gridded top orthos and 4 thin-slab elevations."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if len(pts) == 0:
        return {}

    u0, u1 = np.percentile(pts[:, 0], [0.5, 99.5])
    v0, v1 = np.percentile(pts[:, 1], [0.5, 99.5])
    z0, z1 = np.percentile(pts[:, 2], [0.5, 99.5])
    pad_xy = max(1.0, 0.05 * max(float(u1 - u0), float(v1 - v0)))
    u_lim = (float(u0) - pad_xy, float(u1) + pad_xy)
    v_lim = (float(v0) - pad_xy, float(v1) + pad_xy)
    z_lim = (float(z0) - 0.5, float(z1) + 1.0)

    span = max(u_lim[1] - u_lim[0], v_lim[1] - v_lim[0], 1.0)
    px_top = float(np.clip(960.0 / span, 4.0, 64.0))
    px_elev = float(np.clip(960.0 / span, 4.0, 64.0))

    top_rgb, top_h = render_top_ortho(pts, rgb, u_lim, v_lim, px_per_m=px_top)
    p_top_rgb = out / "ortho_top_rgb.png"
    p_top_h = out / "ortho_top_height.png"
    _draw_grid_and_save(top_rgb, u_lim, v_lim, px_top, "Top Ortho RGB", p_top_rgb)
    _draw_grid_and_save(top_h, u_lim, v_lim, px_top, "Top Ortho Height", p_top_h)

    slab_v = max(2.0, 0.35 * (v_lim[1] - v_lim[0]))
    slab_u = max(2.0, 0.35 * (u_lim[1] - u_lim[0]))
    p_front = out / "clean_elev_front.png"
    p_rear = out / "clean_elev_rear.png"
    p_west = out / "clean_elev_west.png"
    p_east = out / "clean_elev_east.png"

    _draw_grid_and_save(
        render_facade_slab(pts, rgb, 0, 1, v_lim[0], v_lim[0] + slab_v, -1, u_lim, z_lim, px_elev),
        u_lim, z_lim, px_elev, "Front (-V) Elevation", p_front,
    )
    _draw_grid_and_save(
        render_facade_slab(pts, rgb, 0, 1, v_lim[1] - slab_v, v_lim[1], +1, u_lim, z_lim, px_elev),
        u_lim, z_lim, px_elev, "Rear (+V) Elevation", p_rear,
    )
    _draw_grid_and_save(
        render_facade_slab(pts, rgb, 1, 0, u_lim[0], u_lim[0] + slab_u, -1, v_lim, z_lim, px_elev),
        v_lim, z_lim, px_elev, "West (-U) Elevation", p_west,
    )
    _draw_grid_and_save(
        render_facade_slab(pts, rgb, 1, 0, u_lim[1] - slab_u, u_lim[1], +1, v_lim, z_lim, px_elev),
        v_lim, z_lim, px_elev, "East (+U) Elevation", p_east,
    )

    if meta is not None:
        (out / "canonical_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "ortho_top_rgb": str(p_top_rgb),
        "ortho_top_height": str(p_top_h),
        "elev_front": str(p_front),
        "elev_rear": str(p_rear),
        "elev_west": str(p_west),
        "elev_east": str(p_east),
    }
