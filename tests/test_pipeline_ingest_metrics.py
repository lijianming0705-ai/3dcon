"""Black-box acceptance tests for unclipped streaming ingest, canonicalization & metrics (CCR-01, CCR-02, CCR-10)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from tests import get_peak_rss_gb, has_module

OFFICE_SUB_LAS = Path(r"D:\Dev\python\manifold_scan2cad\02_office_sub.las")
TEST_CORRIDOR_LAS = Path(r"D:\Dev\python\manifold_scan2cad\test.las")
MEGA_LAS = Path(r"D:\MT20261007-110640-Opt.las")

HAS_LASPY = has_module("laspy")
HAS_SCIPY = has_module("scipy")


def _unpack_pointcloud(res):
    """Support (pts, rgb) or (pts, rgb, meta) or dict/object returns."""
    if isinstance(res, dict):
        return res["pts"], res["rgb"]
    if isinstance(res, (tuple, list)):
        return res[0], res[1]
    return res.pts, res.rgb


@unittest.skipUnless(HAS_LASPY and HAS_SCIPY, "Requires laspy and scipy")
class TestPipelineIngestAndMetrics(unittest.TestCase):
    """Verify real D:\\ dataset streaming, PCA upright canonicalization, and deterministic metrics."""

    @unittest.skipUnless(OFFICE_SUB_LAS.exists(), f"Missing {OFFICE_SUB_LAS}")
    def test_stream_pointcloud_office_sub_unclipped(self) -> None:
        from src.pipeline import stream_pointcloud

        res = stream_pointcloud(str(OFFICE_SUB_LAS), stride=4, max_range_m=0.0)
        pts, rgb = _unpack_pointcloud(res)

        self.assertEqual(pts.ndim, 2)
        self.assertEqual(pts.shape[1], 3)
        self.assertGreater(len(pts), 100_000)
        self.assertTrue(np.isfinite(pts).all(), "Streamed coordinates contain NaN/Inf")

        self.assertEqual(rgb.shape, (len(pts), 3))
        self.assertEqual(rgb.dtype, np.uint8)

    @unittest.skipUnless(MEGA_LAS.exists(), f"Missing {MEGA_LAS}")
    def test_stream_pointcloud_mega_las_memory_bound(self) -> None:
        from src.pipeline import stream_pointcloud

        # Strided chunked streaming over 352.49M-pt scan must keep host peak RSS < 8 GiB
        res = stream_pointcloud(str(MEGA_LAS), stride=200, max_range_m=0.0)
        pts, rgb = _unpack_pointcloud(res)

        peak_rss_gb = get_peak_rss_gb()
        self.assertLess(
            peak_rss_gb,
            8.0,
            f"Peak RSS {peak_rss_gb:.2f} GiB exceeded 8.0 GiB limit on mega_las",
        )
        self.assertGreater(len(pts), 1_000_000)
        self.assertTrue(np.isfinite(pts).all())
        self.assertEqual(rgb.shape, (len(pts), 3))

    @unittest.skipUnless(TEST_CORRIDOR_LAS.exists(), f"Missing {TEST_CORRIDOR_LAS}")
    def test_canonicalize_pointcloud_corridor_upright_sanity(self) -> None:
        from src.pipeline import canonicalize_pointcloud, stream_pointcloud

        pts_raw, rgb_raw = _unpack_pointcloud(
            stream_pointcloud(str(TEST_CORRIDOR_LAS), stride=5, max_range_m=0.0)
        )
        raw_extent = pts_raw.max(axis=0) - pts_raw.min(axis=0)

        canon_res = canonicalize_pointcloud(pts_raw, rgb_raw)
        pts_c, rgb_c = _unpack_pointcloud(canon_res)
        meta = canon_res[2] if isinstance(canon_res, (tuple, list)) and len(canon_res) >= 3 else {}

        self.assertEqual(pts_c.shape, pts_raw.shape)
        self.assertEqual(rgb_c.shape, rgb_raw.shape)
        self.assertTrue(np.isfinite(pts_c).all())

        # Ground datum p5(Z) == 0.0 (robust against sub-floor noise tails)
        z_p5 = float(np.percentile(pts_c[:, 2], 5.0))
        self.assertAlmostEqual(z_p5, 0.0, places=3)
        if isinstance(meta, dict) and "up_axis_detected" in meta:
            self.assertEqual(meta["up_axis_detected"], "z")

        # test.las is a wide corridor/facade (~35.3m x 4.3m x 28.3m or Z-height ~4.3m/28m);
        # PCA upright sanity check must NOT collapse horizontal width into Z or vice versa
        c_extent = pts_c.max(axis=0) - pts_c.min(axis=0)
        self.assertAlmostEqual(
            float(c_extent[2]),
            float(raw_extent[2]),
            delta=1.0,
            msg=(
                f"Corridor Z-extent changed unexpectedly from {raw_extent[2]:.2f}m "
                f"to {c_extent[2]:.2f}m (possible PCA axis flip)"
            ),
        )

    def test_evaluate_reconstruction_determinism_seed42(self) -> None:
        from src.pipeline import evaluate_reconstruction

        rng = np.random.default_rng(42)
        # Watertight unit box [0, 2]^3
        verts = np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 2.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 0.0, 2.0],
                [2.0, 0.0, 2.0],
                [2.0, 2.0, 2.0],
                [0.0, 2.0, 2.0],
            ],
            dtype=np.float64,
        )
        faces = np.array(
            [
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [1, 2, 6],
                [1, 6, 5],
                [2, 3, 7],
                [2, 7, 6],
                [3, 0, 4],
                [3, 4, 7],
            ],
            dtype=np.int32,
        )

        # Sample ground-truth points & normals directly on box faces
        n_gt = 24000
        gt_pts = rng.uniform(0.0, 2.0, size=(n_gt, 3))
        gt_normals = np.zeros_like(gt_pts)
        face_ids = rng.integers(0, 6, size=n_gt)
        for i, fid in enumerate(face_ids):
            axis = fid // 2
            val = 2.0 if (fid % 2 == 0) else 0.0
            gt_pts[i, axis] = val
            gt_normals[i, axis] = 1.0 if (fid % 2 == 0) else -1.0

        m1 = evaluate_reconstruction(
            pred_vertices=verts,
            pred_faces=faces,
            gt_pts=gt_pts,
            gt_normals=gt_normals,
            seed=42,
        )
        m2 = evaluate_reconstruction(
            pred_vertices=verts,
            pred_faces=faces,
            gt_pts=gt_pts,
            gt_normals=gt_normals,
            seed=42,
        )

        for key in ("chamfer_l2", "chamfer_l1", "normal_consistency"):
            self.assertIn(key, m1)
            self.assertEqual(
                float(m1[key]),
                float(m2[key]),
                f"Metric {key} is non-deterministic under seed=42",
            )

        self.assertLess(float(m1["chamfer_l2"]), 1e-3)
        self.assertGreater(float(m1["normal_consistency"]), 0.95)


if __name__ == "__main__":
    unittest.main()
