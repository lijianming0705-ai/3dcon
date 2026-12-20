"""
Unclipped Streaming & Hybrid Point-Cloud Ingestion (`src/pipeline/ingest.py`).

Supports:
- Chunked `.las` / `.laz` (`1M` pts/chunk via `laspy`)
- Chunked binary (little/big endian) and ASCII `.ply` (`1M` pts/chunk, with `plyfile` fallback)
- Memory-mapped 3DGS `.splat` (`float32` xyz+scale + `uint8` rgba+quat, filtering `alpha > 140`, `max_scale < 1.5`)
- Robust MAD / quantile Z outlier filtering (zero hardcoded `z in [-50, 120]` clip)
- Scale-adaptive voxel pitch selection (`indoor`, `garage`, `macro`)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import laspy
import numpy as np

_PLY_TO_NUMPY_DTYPE = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}

_SPLAT_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("sx", "<f4"), ("sy", "<f4"), ("sz", "<f4"),
    ("r", "u1"), ("g", "u1"), ("b", "u1"), ("a", "u1"),
    ("q0", "u1"), ("q1", "u1"), ("q2", "u1"), ("q3", "u1"),
])


def _parse_ply_header(path: Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        fmt = "ascii"
        vertex_count = 0
        in_vertex = False
        vertex_props: list[tuple[str, str]] = []
        has_list_prop = False
        other_elements = False
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"Malformed PLY header (missing end_header): {path}")
            line = raw.decode("ascii", errors="replace").strip()
            if line == "end_header":
                header_end = f.tell()
                break
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format" and len(parts) >= 2:
                fmt = parts[1]
            elif parts[0] == "element" and len(parts) >= 3:
                if parts[1] == "vertex":
                    in_vertex = True
                    vertex_count = int(parts[2])
                else:
                    in_vertex = False
                    other_elements = True
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    has_list_prop = True
                elif len(parts) >= 3:
                    vertex_props.append((parts[1], parts[2]))
    return {
        "format": fmt,
        "vertex_count": vertex_count,
        "vertex_props": vertex_props,
        "has_list_prop": has_list_prop,
        "other_elements": other_elements,
        "header_end": header_end,
    }


def get_pointcloud_metadata(path: str | Path) -> dict[str, Any]:
    """Read lightweight header metadata (format, point count) without loading points."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".las", ".laz"):
        with laspy.open(p) as f:
            h = f.header
            return {
                "path": str(p),
                "format": ext.lstrip("."),
                "point_count": int(h.point_count),
                "point_format_id": int(h.point_format.id),
                "header_mins": [float(v) for v in h.mins],
                "header_maxs": [float(v) for v in h.maxs],
            }
    if ext == ".ply":
        hdr = _parse_ply_header(p)
        return {
            "path": str(p),
            "format": f"ply:{hdr['format']}",
            "point_count": int(hdr["vertex_count"]),
            "properties": [name for _, name in hdr["vertex_props"]],
        }
    if ext == ".splat":
        n = p.stat().st_size // _SPLAT_DTYPE.itemsize
        return {
            "path": str(p),
            "format": "splat",
            "point_count": int(n),
        }
    raise ValueError(f"Unsupported point cloud extension: {p}")


def _robust_z_bounds(z: np.ndarray) -> tuple[float, float]:
    """Compute unclipped MAD/quantile Z bounds preserving tall structures & elevated datums."""
    n = len(z)
    if n < 16:
        return -np.inf, np.inf
    step = max(1, n // 250_000)
    zs = z[::step]
    q01, q_med, q99 = np.percentile(zs, [0.1, 50.0, 99.9])
    mad = float(np.median(np.abs(zs - q_med)))
    mad_sigma = max(1.4826 * mad, 0.5)
    core_span = max(float(q99 - q01), 2.0)
    # Preserve genuine tall structures/elevated bridges while rejecting extreme sensor spikes
    half_band = max(15.0 * mad_sigma, 1.5 * core_span)
    z_lo = min(float(q01) - 0.25 * core_span, float(q_med) - half_band)
    z_hi = max(float(q99) + 0.25 * core_span, float(q_med) + half_band)
    return z_lo, z_hi


def _normalize_las_rgb(chunk: Any, sl: slice, mask: np.ndarray) -> np.ndarray:
    if hasattr(chunk, "red") and hasattr(chunk, "green") and hasattr(chunk, "blue"):
        r = np.asarray(chunk.red[sl], dtype=np.uint16)[mask]
        g = np.asarray(chunk.green[sl], dtype=np.uint16)[mask]
        b = np.asarray(chunk.blue[sl], dtype=np.uint16)[mask]
        if len(r) == 0:
            return np.zeros((0, 3), dtype=np.uint8)
        is_16bit = max(int(r.max()), int(g.max()), int(b.max())) > 255
        if is_16bit:
            return np.column_stack([(r >> 8).astype(np.uint8), (g >> 8).astype(np.uint8), (b >> 8).astype(np.uint8)])
        return np.column_stack([r.astype(np.uint8), g.astype(np.uint8), b.astype(np.uint8)])
    n = int(np.sum(mask))
    return np.full((n, 3), 180, dtype=np.uint8)


def _stream_las(path: Path, stride: int, max_range_m: float, max_points: int | None, chunk_size: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys, zs, rgbs = [], [], [], []
    xy_center: tuple[float, float] | None = None
    with laspy.open(path) as f:
        total_pts = int(f.header.point_count)
        eff_stride = max(1, int(stride))
        if max_points is not None and max_points > 0 and total_pts > 0:
            eff_stride = max(eff_stride, math.ceil(total_pts / max_points))
        for ch in f.chunk_iterator(chunk_size):
            sl = slice(None, None, eff_stride)
            x = np.asarray(ch.x[sl], dtype=np.float32)
            y = np.asarray(ch.y[sl], dtype=np.float32)
            z = np.asarray(ch.z[sl], dtype=np.float32)
            m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
            if not np.any(m):
                continue
            if max_range_m > 0.0:
                if xy_center is None:
                    xy_center = (float(np.median(x[m])), float(np.median(y[m])))
                m &= (np.abs(x - xy_center[0]) < max_range_m) & (np.abs(y - xy_center[1]) < max_range_m)
                if not np.any(m):
                    continue
            xs.append(x[m])
            ys.append(y[m])
            zs.append(z[m])
            rgbs.append(_normalize_las_rgb(ch, sl, m))
    if not xs:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    pts = np.column_stack([np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)]).astype(np.float32, copy=False)
    del xs, ys, zs
    rgb = np.vstack(rgbs)
    del rgbs
    return pts, rgb


def _extract_ply_rgb_from_struct(arr: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    r_name = "red" if "red" in names else ("r" if "r" in names else ("diffuse_red" if "diffuse_red" in names else None))
    g_name = "green" if "green" in names else ("g" if "g" in names else ("diffuse_green" if "diffuse_green" in names else None))
    b_name = "blue" if "blue" in names else ("b" if "b" in names else ("diffuse_blue" if "diffuse_blue" in names else None))
    if r_name and g_name and b_name:
        r = arr[r_name]
        g = arr[g_name]
        b = arr[b_name]
        if np.issubdtype(r.dtype, np.floating):
            scale = 255.0 if max(float(r.max(initial=0.0)), float(g.max(initial=0.0)), float(b.max(initial=0.0))) <= 1.0 else 1.0
            return np.column_stack([
                np.clip(r * scale, 0, 255).astype(np.uint8),
                np.clip(g * scale, 0, 255).astype(np.uint8),
                np.clip(b * scale, 0, 255).astype(np.uint8),
            ])
        if np.issubdtype(r.dtype, np.integer) and max(int(r.max(initial=0)), int(g.max(initial=0)), int(b.max(initial=0))) > 255:
            return np.column_stack([(r >> 8).astype(np.uint8), (g >> 8).astype(np.uint8), (b >> 8).astype(np.uint8)])
        return np.column_stack([r.astype(np.uint8), g.astype(np.uint8), b.astype(np.uint8)])
    return np.full((len(arr), 3), 180, dtype=np.uint8)


def _stream_ply(path: Path, stride: int, max_range_m: float, max_points: int | None, chunk_size: int) -> tuple[np.ndarray, np.ndarray]:
    hdr = _parse_ply_header(path)
    total_pts = int(hdr["vertex_count"])
    eff_stride = max(1, int(stride))
    if max_points is not None and max_points > 0 and total_pts > 0:
        eff_stride = max(eff_stride, math.ceil(total_pts / max_points))

    if hdr["format"] in ("binary_little_endian", "binary_big_endian") and not hdr["has_list_prop"]:
        endian = "<" if hdr["format"] == "binary_little_endian" else ">"
        fields = [(pname, endian + _PLY_TO_NUMPY_DTYPE[ptype]) for ptype, pname in hdr["vertex_props"]]
        row_dtype = np.dtype(fields)
        names = tuple(row_dtype.names or ())

        xs, ys, zs, rgbs = [], [], [], []
        xy_center: tuple[float, float] | None = None
        remaining = total_pts
        with open(path, "rb") as f:
            f.seek(hdr["header_end"])
            while remaining > 0:
                n_read = min(chunk_size, remaining)
                chunk = np.fromfile(f, dtype=row_dtype, count=n_read)
                if len(chunk) == 0:
                    break
                remaining -= len(chunk)
                sub = chunk[::eff_stride]
                x = np.asarray(sub["x"], dtype=np.float32)
                y = np.asarray(sub["y"], dtype=np.float32)
                z = np.asarray(sub["z"], dtype=np.float32)
                m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
                if not np.any(m):
                    continue
                if max_range_m > 0.0:
                    if xy_center is None:
                        xy_center = (float(np.median(x[m])), float(np.median(y[m])))
                    m &= (np.abs(x - xy_center[0]) < max_range_m) & (np.abs(y - xy_center[1]) < max_range_m)
                    if not np.any(m):
                        continue
                sub_m = sub[m]
                xs.append(x[m])
                ys.append(y[m])
                zs.append(z[m])
                rgbs.append(_extract_ply_rgb_from_struct(sub_m, names))
        if not xs:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
        pts = np.column_stack([np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)]).astype(np.float32, copy=False)
        del xs, ys, zs
        rgb = np.vstack(rgbs)
        del rgbs
        return pts, rgb

    # ASCII or complex list-property PLY fallback via plyfile
    from plyfile import PlyData

    ply = PlyData.read(str(path))
    v = ply["vertex"].data[::eff_stride]
    x = np.asarray(v["x"], dtype=np.float32)
    y = np.asarray(v["y"], dtype=np.float32)
    z = np.asarray(v["z"], dtype=np.float32)
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if max_range_m > 0.0 and np.any(m):
        cx, cy = float(np.median(x[m])), float(np.median(y[m]))
        m &= (np.abs(x - cx) < max_range_m) & (np.abs(y - cy) < max_range_m)
    if not np.any(m):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    pts = np.column_stack([x[m], y[m], z[m]]).astype(np.float32, copy=False)
    names = tuple(v.dtype.names or ())
    rgb = _extract_ply_rgb_from_struct(v[m], names)
    return pts, rgb


def _stream_splat(
    path: Path,
    stride: int,
    max_range_m: float,
    max_points: int | None,
    chunk_size: int,
    min_alpha: int = 140,
    max_scale: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    if path.stat().st_size < _SPLAT_DTYPE.itemsize:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    mm = np.memmap(path, dtype=_SPLAT_DTYPE, mode="r")
    total_pts = len(mm)
    eff_stride = max(1, int(stride))
    if max_points is not None and max_points > 0 and total_pts > 0:
        eff_stride = max(eff_stride, math.ceil(total_pts / max_points))

    pts_list, rgb_list = [], []
    xy_center: tuple[float, float] | None = None
    for i in range(0, total_pts, chunk_size):
        sp = mm[i : i + chunk_size : eff_stride]
        x, y, z = sp["x"], sp["y"], sp["z"]
        m = (
            np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
            & (sp["a"] > min_alpha)
            & (sp["sx"] < max_scale) & (sp["sy"] < max_scale) & (sp["sz"] < max_scale)
        )
        if not np.any(m):
            continue
        if max_range_m > 0.0:
            if xy_center is None:
                xy_center = (float(np.median(x[m])), float(np.median(y[m])))
            m &= (np.abs(x - xy_center[0]) < max_range_m) & (np.abs(y - xy_center[1]) < max_range_m)
            if not np.any(m):
                continue
        sub = sp[m]
        pts_list.append(np.column_stack([sub["x"], sub["y"], sub["z"]]).astype(np.float32))
        rgb_list.append(np.column_stack([sub["r"], sub["g"], sub["b"]]).astype(np.uint8))

    del mm
    if not pts_list:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    return np.vstack(pts_list), np.vstack(rgb_list)


def stream_pointcloud(
    path: str | Path,
    stride: int = 1,
    max_range_m: float = 0.0,
    max_points: int | None = None,
    chunk_size: int = 1_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Stream `.las`/`.laz`, binary/ASCII `.ply`, or 3DGS `.splat` into (pts_float32, rgb_uint8).

    Uses unclipped robust MAD/quantile Z filtering (no hardcoded `z in [-50, 120]`)
    and bounds host memory via `chunk_size` (default 1M pts) + `stride`/`max_points`.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Point cloud not found: {p}")

    ext = p.suffix.lower()
    if ext in (".las", ".laz"):
        pts, rgb = _stream_las(p, stride=stride, max_range_m=max_range_m, max_points=max_points, chunk_size=chunk_size)
    elif ext == ".ply":
        pts, rgb = _stream_ply(p, stride=stride, max_range_m=max_range_m, max_points=max_points, chunk_size=chunk_size)
    elif ext == ".splat":
        pts, rgb = _stream_splat(p, stride=stride, max_range_m=max_range_m, max_points=max_points, chunk_size=chunk_size)
    else:
        raise ValueError(f"Unsupported point cloud format '{ext}' for {p}")

    if len(pts) == 0:
        return pts, rgb

    # Robust unclipped MAD/quantile Z outlier rejection
    z_lo, z_hi = _robust_z_bounds(pts[:, 2])
    z_mask = (pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)
    if not np.all(z_mask):
        pts = pts[z_mask]
        rgb = rgb[z_mask]

    if max_points is not None and max_points > 0 and len(pts) > max_points:
        idx = np.linspace(0, len(pts) - 1, max_points, dtype=np.int64)
        pts = np.ascontiguousarray(pts[idx])
        rgb = np.ascontiguousarray(rgb[idx])

    return pts, rgb


def adaptive_voxel_pitch(pts: np.ndarray) -> tuple[float, str]:
    """
    Select scale-adaptive voxel pitch (meters) and scale tier from point cloud extent.

    Returns:
      - `extent <= 40 m`: `(0.04, "indoor")`
      - `40 < extent <= 150 m`: `(0.12, "garage")`
      - `extent > 150 m`: `(0.35, "macro")`
    """
    if len(pts) == 0:
        return 0.04, "indoor"
    step = max(1, len(pts) // 250_000)
    sub = pts[::step]
    q005 = np.percentile(sub, 0.5, axis=0)
    q995 = np.percentile(sub, 99.5, axis=0)
    extent = float(np.max(q995 - q005))
    if extent <= 40.0:
        return 0.04, "indoor"
    if extent <= 150.0:
        return 0.12, "garage"
    return 0.35, "macro"


def subsample_pointcloud(
    pts: np.ndarray,
    rgb: np.ndarray,
    ratio: float,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically subsample `(pts, rgb)` to `ratio` in `(0, 1]` for sparsity tests."""
    if ratio >= 1.0 or len(pts) == 0:
        return pts.copy(), rgb.copy()
    if ratio <= 0.0:
        raise ValueError(f"ratio must be > 0, got {ratio}")
    rng = np.random.default_rng(seed)
    n_keep = max(1, int(round(len(pts) * ratio)))
    idx = np.sort(rng.choice(len(pts), size=n_keep, replace=False))
    return np.ascontiguousarray(pts[idx]), np.ascontiguousarray(rgb[idx])
