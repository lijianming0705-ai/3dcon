"""Black-box mathematical invariant tests for 5-Petal Bauhinia reconstruction (CCR-03, CCR-05, CCR-06)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from tests import has_module

HAS_TORCH = has_module("torch")


def _make_closed_box_pointcloud(
    n_pts: int = 2400, seed: int = 42, half_extent: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a clean closed box surface point cloud in metric coordinates (Z_min=0)."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-half_extent, half_extent, size=(n_pts, 3)).astype(np.float64)
    faces = rng.integers(0, 6, size=n_pts)
    for i, f in enumerate(faces):
        axis = f // 2
        sign = 1.0 if (f % 2 == 0) else -1.0
        pts[i, axis] = sign * half_extent
    pts[:, 2] += half_extent  # shift so Z_min == 0.0
    rgb = np.full((n_pts, 3), 160, dtype=np.uint8)
    return pts, rgb


def _make_closed_cube_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Return a clean watertight triangulated cube (8 verts, 12 tris)."""
    verts = np.array(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [-1.0, -1.0, 2.0],
            [1.0, -1.0, 2.0],
            [1.0, 1.0, 2.0],
            [-1.0, 1.0, 2.0],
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
    return verts, faces


def _count_open_boundary_edges(faces: np.ndarray) -> int:
    """Count directed edges whose twin appears != 1 time (open boundary or non-manifold)."""
    edge_counts: dict[tuple[int, int], int] = {}
    for tri in faces:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (min(u, v), max(u, v))
            edge_counts[key] = edge_counts.get(key, 0) + 1
    return sum(1 for cnt in edge_counts.values() if cnt != 2)


@unittest.skipUnless(
    HAS_TORCH or has_module("scipy"),
    "Requires numpy/scipy runtime",
)
class TestBauhiniaPetalsAndSelfEnhance(unittest.TestCase):
    """Verify sign-consistent SDFs, mask fusion, Petal 5 manifold repair, and rollback guard."""

    def test_petals_1_to_4_sign_consistent_sdf_and_masks(self) -> None:
        from src.bauhinia_recon import (
            Petal1_SparseOVoxel,
            Petal2_KernelNormalImplicit,
            Petal3_AnalyticalStructuralCAD,
            Petal4_OrthoRadiancePrior,
            SceneGrid,
        )

        # Dense closed box so Petal 1 morphological hole-fill seals interior cleanly
        pts, rgb = _make_closed_box_pointcloud(n_pts=8000, seed=42, half_extent=1.0)
        grid, eff_pitch = SceneGrid.from_points(pts, voxel_pitch=0.15, pad_voxels=4)
        tau = grid.tau

        # Interior voxel near box center (0, 0, 1.0) and near-surface interior (0.85, 0, 1.0)
        ix_in = int(round((0.0 - grid.origin[0]) / eff_pitch))
        iy_in = int(round((0.0 - grid.origin[1]) / eff_pitch))
        iz_in = int(round((1.0 - grid.origin[2]) / eff_pitch))
        ix_near = int(round((0.85 - grid.origin[0]) / eff_pitch))

        p1 = Petal1_SparseOVoxel()
        p1_out = p1.evaluate(pts=pts, grid=grid)

        petals = [
            ("Petal1_SparseOVoxel", p1_out),
            ("Petal2_KernelNormalImplicit", Petal2_KernelNormalImplicit().evaluate(pts=pts, grid=grid, base_sdf=p1_out.sdf)),
            ("Petal3_AnalyticalStructuralCAD", Petal3_AnalyticalStructuralCAD().evaluate(pts=pts, grid=grid)),
            ("Petal4_OrthoRadiancePrior", Petal4_OrthoRadiancePrior().evaluate(pts=pts, grid=grid, rgb=rgb)),
        ]

        for name, out in petals:
            with self.subTest(petal=name):
                sdf = np.asarray(out.sdf, dtype=np.float64)
                mask = np.asarray(out.mask, dtype=np.float64)

                self.assertEqual(sdf.shape, grid.shape)
                self.assertEqual(mask.shape, grid.shape)
                self.assertTrue(np.isfinite(sdf).all(), "SDF contains NaN/Inf")
                self.assertTrue(np.isfinite(mask).all(), "Mask contains NaN/Inf")

                # Truncation range [-tau, +tau]
                self.assertGreaterEqual(float(sdf.min()), -tau - 1e-5)
                self.assertLessEqual(float(sdf.max()), tau + 1e-5)

                # Mask range [0, 1]
                self.assertGreaterEqual(float(mask.min()), -1e-6)
                self.assertLessEqual(float(mask.max()), 1.0 + 1e-6)

                # Exterior border corner (0, 0, 0) must be strictly positive (> 0)
                self.assertGreater(
                    float(sdf[0, 0, 0]),
                    0.0,
                    f"{name} must have positive SDF at padded exterior border",
                )
                # Volumetric interior petals (1, 2, 4) must be negative inside box
                if name in ("Petal1_SparseOVoxel", "Petal4_OrthoRadiancePrior"):
                    self.assertLess(
                        float(sdf[ix_in, iy_in, iz_in]),
                        0.0,
                        f"{name} must have negative SDF at box center",
                    )
                elif name == "Petal2_KernelNormalImplicit":
                    self.assertLess(
                        float(sdf[ix_near, iy_in, iz_in]),
                        0.0,
                        f"{name} must have negative SDF inside near-surface band",
                    )

    def test_normalized_petal_fusion_preserves_bounds_and_handles_zero_masks(self) -> None:
        from src.bauhinia_recon import PetalFusion, PetalOutput, SceneGrid

        pts, _ = _make_closed_box_pointcloud(n_pts=800, seed=7, half_extent=1.0)
        grid, _ = SceneGrid.from_points(pts, voxel_pitch=0.25, pad_voxels=3)
        tau = grid.tau
        rng = np.random.default_rng(7)

        petals = {
            k: PetalOutput(
                sdf=rng.uniform(-tau, tau, size=grid.shape).astype(np.float32),
                mask=rng.uniform(0.0, 1.0, size=grid.shape).astype(np.float32),
            )
            for k in (1, 2, 3, 4)
        }
        # Force an interior voxel to have all-zero masks to test epsilon stability
        for k in (1, 2, 3, 4):
            petals[k].mask[2, 2, 2] = 0.0

        fusion = PetalFusion()
        phi = fusion.compute_local_descriptor(pts, grid)
        fused, weights_0 = fusion.fuse(petals, phi, enabled_petals=(1, 2, 3, 4), iteration=0)

        self.assertEqual(fused.shape, grid.shape)
        self.assertTrue(np.isfinite(fused).all())
        self.assertGreaterEqual(float(fused.min()), -tau - 1e-5)
        self.assertLessEqual(float(fused.max()), tau + 1e-5)
        self.assertAlmostEqual(float(fused[2, 2, 2]), 0.0, places=4)
        self.assertAlmostEqual(sum(weights_0.values()), 1.0, places=4)

        # With t >= 1 Petal 5 feedback SDF
        petals[5] = PetalOutput(
            sdf=np.full(grid.shape, -0.25, dtype=np.float32),
            mask=np.ones(grid.shape, dtype=np.float32),
        )
        fused_t1, weights_1 = fusion.fuse(petals, phi, enabled_petals=(1, 2, 3, 4), iteration=1)
        self.assertTrue(np.isfinite(fused_t1).all())
        self.assertIn(5, weights_1)
        self.assertGreaterEqual(float(fused_t1.min()), -tau - 1e-5)
        self.assertLessEqual(float(fused_t1.max()), tau + 1e-5)

    def test_petal5_manifold_repair_closed_mesh_has_zero_open_edges(self) -> None:
        from src.bauhinia_recon.petals import Petal5_TopologicalManifoldRepair

        verts, faces = _make_closed_cube_mesh()
        # Add near-duplicate vertex to verify welding + Taubin smoothing preserves closure
        verts_dup = np.vstack([verts, verts[0:1] + 1e-6])
        repair = Petal5_TopologicalManifoldRepair()
        repaired_verts, repaired_faces, vn, stats = repair.repair_mesh(verts_dup, faces)

        self.assertEqual(repaired_faces.ndim, 2)
        self.assertIn(repaired_faces.shape[1], (3, 4))
        self.assertEqual(vn.shape, (len(repaired_verts), 3))
        self.assertTrue(np.isfinite(repaired_verts).all())
        self.assertEqual(stats.get("open_boundary_edges"), 0)
        self.assertEqual(stats.get("ngon_faces"), 0)
        if repaired_faces.shape[1] == 3:
            open_edges = _count_open_boundary_edges(repaired_faces)
            self.assertEqual(
                open_edges,
                0,
                f"Closed test cube after Petal 5 repair has {open_edges} open/non-manifold edges",
            )

    def test_petal5_extract_surface_checkerboard_saddle_strictly_manifold(self) -> None:
        from src.bauhinia_recon import Petal5_TopologicalManifoldRepair

        # Construct an SDF grid containing a 2x2 checkerboard saddle that triggers pinch edges if unmitigated
        sdf = np.full((10, 10, 10), 0.5, dtype=np.float32)
        sdf[3:5, 3:5, 3:5] = -0.5
        sdf[5:7, 5:7, 3:5] = -0.5
        verts, faces = Petal5_TopologicalManifoldRepair.extract_surface(
            sdf=sdf, origin=np.zeros(3, dtype=np.float32), pitch=0.1
        )
        self.assertGreater(len(verts), 0)
        self.assertGreater(len(faces), 0)
        # Every edge must be shared by exactly 2 triangles (open_edges==0 and non_manifold==0)
        edge_counts: dict[tuple[int, int], int] = {}
        for tri in faces:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            for u, v in ((a, b), (b, c), (c, a)):
                key = (min(u, v), max(u, v))
                edge_counts[key] = edge_counts.get(key, 0) + 1
        bad_edges = {k: v for k, v in edge_counts.items() if v != 2}
        self.assertEqual(
            bad_edges,
            {},
            f"Checkerboard saddle produced non-manifold/open edges: {bad_edges}",
        )

    def test_self_enhancer_monotonic_rollback_guard_against_immutable_p0(self) -> None:
        from src.bauhinia_recon import BauhiniaSelfEnhancer

        pts, rgb = _make_closed_box_pointcloud(n_pts=3000, seed=42, half_extent=1.0)
        pts_copy = pts.copy()

        enhancer = BauhiniaSelfEnhancer(seed=42)
        result = enhancer.run(pts, rgb, voxel_pitch=0.15, max_iters=3)

        # Immutable P^(0) must not be mutated in place
        np.testing.assert_array_equal(pts, pts_copy)

        self.assertTrue(hasattr(result, "vertices"))
        self.assertTrue(hasattr(result, "faces"))
        self.assertTrue(hasattr(result, "metrics_trace"))
        self.assertGreater(len(result.vertices), 0)
        self.assertGreater(len(result.faces), 0)
        self.assertGreaterEqual(len(result.metrics_trace), 1)
        self.assertLessEqual(len(result.metrics_trace), 3)

        trace_cds = [float(entry["chamfer_l2"]) for entry in result.metrics_trace]
        self.assertTrue(all(np.isfinite(cd) and cd >= 0.0 for cd in trace_cds))

        # Verify rollback invariant: if a later step degraded > 1.02 * best_cd, loop stopped
        best_so_far = float("inf")
        for idx, cd in enumerate(trace_cds):
            if cd < best_so_far:
                best_so_far = cd
            elif cd > 1.02 * best_so_far:
                self.assertEqual(
                    idx,
                    len(trace_cds) - 1,
                    "Rollback guard must stop early when CD_L2 > 1.02 * CD*",
                )
                break

        # Returned best_chamfer_l2 (if exposed) must equal min(trace_cds) up to trace rounding
        if hasattr(result, "best_chamfer_l2"):
            self.assertAlmostEqual(float(result.best_chamfer_l2), min(trace_cds), places=5)

    def test_hollow_cavity_indoor_room_preserves_free_space(self) -> None:
        from src.bauhinia_recon import (
            BauhiniaSelfEnhancer,
            Petal1_SparseOVoxel,
            SceneGrid,
        )

        rng = np.random.default_rng(42)

        def _sample_box_faces(lo: tuple[float, float, float], hi: tuple[float, float, float], n: int) -> np.ndarray:
            pts = np.empty((n, 3), dtype=np.float64)
            for ax in range(3):
                pts[:, ax] = rng.uniform(lo[ax], hi[ax], size=n)
            fids = rng.integers(0, 6, size=n)
            for i, f in enumerate(fids):
                ax = f // 2
                pts[i, ax] = hi[ax] if (f % 2 == 0) else lo[ax]
            return pts

        # Outer shell [-1.5, 1.5] x [-1.5, 1.5] x [0.0, 2.4]
        outer_pts = _sample_box_faces((-1.5, -1.5, 0.0), (1.5, 1.5, 2.4), n=9000)
        # Inner room cavity [-1.2, 1.2] x [-1.2, 1.2] x [0.35, 2.05] (thick 0.30m walls, 0.35m slabs)
        inner_pts = _sample_box_faces((-1.2, -1.2, 0.35), (1.2, 1.2, 2.05), n=7000)
        pts = np.vstack([outer_pts, inner_pts])
        rgb = np.full((len(pts), 3), 190, dtype=np.uint8)

        # 1. Petal 1 SDF at interior room cavity center (0.0, 0.0, 1.2) must remain free space (SDF > 0)
        grid, eff_pitch = SceneGrid.from_points(pts.astype(np.float32), voxel_pitch=0.12, pad_voxels=4)
        p1_out = Petal1_SparseOVoxel().evaluate(pts.astype(np.float32), grid)
        ix_c = int(round((0.0 - grid.origin[0]) / eff_pitch))
        iy_c = int(round((0.0 - grid.origin[1]) / eff_pitch))
        iz_c = int(round((1.2 - grid.origin[2]) / eff_pitch))
        self.assertGreater(
            float(p1_out.sdf[ix_c, iy_c, iz_c]),
            0.0,
            "Hollow indoor room cavity center must remain free space (SDF > 0), not filled solid",
        )

        # 2. Full self-enhancing reconstruction preserves inner & outer wall surfaces without filling cavity
        enhancer = BauhiniaSelfEnhancer(seed=42)
        res = enhancer.run(pts, rgb, voxel_pitch=0.12, max_iters=2)
        verts = np.asarray(res.vertices, dtype=np.float64)
        self.assertGreater(len(verts), 100)

        mid_band = (verts[:, 2] >= 0.65) & (verts[:, 2] <= 1.75)
        mid_verts = verts[mid_band]
        self.assertGreater(len(mid_verts), 50)

        max_abs_xy = np.maximum(np.abs(mid_verts[:, 0]), np.abs(mid_verts[:, 1]))
        # Both inner wall (~1.2m) and outer wall (~1.5m) surfaces must be reconstructed
        has_inner_wall = bool(np.any((max_abs_xy >= 1.05) & (max_abs_xy <= 1.32)))
        has_outer_wall = bool(np.any((max_abs_xy >= 1.38) & (max_abs_xy <= 1.65)))
        self.assertTrue(has_inner_wall, "Inner room wall surface (~1.2m) missing from reconstruction")
        self.assertTrue(has_outer_wall, "Outer room wall surface (~1.5m) missing from reconstruction")

        # Deep cavity core (|x|, |y| < 0.7m, z in [0.7, 1.7]) must have zero spurious geometry
        deep_cavity = (
            (np.abs(verts[:, 0]) < 0.7)
            & (np.abs(verts[:, 1]) < 0.7)
            & (verts[:, 2] > 0.7)
            & (verts[:, 2] < 1.7)
        )
        self.assertEqual(
            int(np.sum(deep_cavity)),
            0,
            f"Found {int(np.sum(deep_cavity))} vertices inside hollow room cavity core",
        )


if __name__ == "__main__":
    unittest.main()
