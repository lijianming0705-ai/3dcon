"""Adversarial & boundary Gate 2 regression probes for Bauhinia-4B (do not weaken assertions)."""

from __future__ import annotations

import gc
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from tests import CACHE_ROOT, get_peak_rss_gb, has_module

HAS_TORCH = has_module("torch")
HAS_LASPY = has_module("laspy")
HAS_SCIPY = has_module("scipy")

OFFICE_SUB_LAS = Path(r"D:\Dev\python\manifold_scan2cad\02_office_sub.las")
MEGA_LAS = Path(r"D:\MT20261007-110640-Opt.las")
CKPT_4B = Path(r"D:\Dev\3dcon\outputs\benchmarks\checkpoints\bauhinia_4b_spec_lora.pt")


@unittest.skipUnless(HAS_TORCH, "Requires torch runtime")
class TestChallenger4BAndQuantizationProbes(unittest.TestCase):
    """Probe 1: 4B param count, uint8 2-weights/byte packing, VRAM, grad routing, extreme inputs."""

    def test_4b_meta_param_count_and_gpu_int4_packing(self) -> None:
        import torch
        from src.distill_4b import BauhiniaStudentNet, Int4QuantizedLinearWithLoRA, ModelConfig

        cfg = ModelConfig.bauhinia_4b_spec()
        with torch.device("meta"):
            meta_model = BauhiniaStudentNet(cfg)
            meta_numel = sum(p.numel() for p in meta_model.parameters())

        self.assertGreaterEqual(meta_numel, 3_600_000_000)
        self.assertLessEqual(meta_numel, 4_050_000_000)

        # Odd in_features packing & round-trip fidelity check
        torch.manual_seed(42)
        lin_odd = torch.nn.Linear(127, 65, bias=True)
        q_odd = Int4QuantizedLinearWithLoRA.from_linear(lin_odd, lora_rank=8, group_size=64)
        self.assertEqual(q_odd.qweight.dtype, torch.uint8)
        self.assertEqual(q_odd.qweight.shape, (65, 64))  # ceil(127/2) == 64 bytes
        y_odd = q_odd(torch.randn(2, 8, 127))
        self.assertEqual(y_odd.shape, (2, 8, 65))
        self.assertTrue(torch.isfinite(y_odd).all())
        deq_err = (q_odd.dequantize_weight(torch.float32) - lin_odd.weight.detach()).abs().max().item()
        self.assertLess(deq_err, 0.05)

        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable for 4B GPU footprint probe")

        torch.cuda.empty_cache()
        mem0 = torch.cuda.memory_allocated()
        m4b = None
        try:
            m4b = BauhiniaStudentNet.from_config(cfg, quantize_4bit=True, device="cuda", dtype=torch.bfloat16)
            mem1 = torch.cuda.memory_allocated()
            allocated_gb = (mem1 - mem0) / 1e9
            self.assertLess(allocated_gb, 2.5, f"4B INT4+LoRA footprint {allocated_gb:.3f} GB >= 2.5 GB")

            q_mods = [m for m in m4b.modules() if isinstance(m, Int4QuantizedLinearWithLoRA)]
            self.assertEqual(len(q_mods), 34 * 4)
            for qm in q_mods[:4]:
                self.assertEqual(qm.qweight.dtype, torch.uint8)
                self.assertEqual(qm.qweight.shape[1] * 2, qm.padded_in)
        finally:
            del m4b
            gc.collect()
            torch.cuda.empty_cache()

    def test_frozen_backbone_grad_flows_only_to_lora_norms_heads(self) -> None:
        import torch
        from src.distill_4b import BauhiniaStudentNet, Int4QuantizedLinearWithLoRA, ModelConfig

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        cfg = ModelConfig.bauhinia_4b_spec() if device == "cuda" else ModelConfig.bauhinia_compact_120m()
        model = None
        try:
            model = BauhiniaStudentNet.from_config(cfg, quantize_4bit=True, device=device, dtype=dtype)
            model.train()

            # Quantized weights must be non-trainable buffers
            for m in model.modules():
                if isinstance(m, Int4QuantizedLinearWithLoRA):
                    self.assertFalse(m.qweight.requires_grad)
                    self.assertFalse(m.scales.requires_grad)

            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
            feats = torch.randn(1, 32, cfg.in_channels, device=device, dtype=dtype)
            coords = torch.randn(1, 32, 3, device=device, dtype=dtype)

            # Two steps so zero-init lora_B propagates non-zero grad to lora_A on step 2
            for _ in range(2):
                opt.zero_grad()
                out = model(feats, coords=coords, tau=0.12)
                loss = sum(
                    out[k].float().pow(2).mean()
                    for k in ("occ_logit", "sdf", "normal", "sem_logits", "confidence")
                )
                if "early_preds" in out:
                    ep = out["early_preds"]
                    loss = loss + sum(
                        ep[k].float().pow(2).mean()
                        for k in ("occ_logit", "sdf", "normal", "sem_logits", "confidence")
                    )
                loss.backward()
                opt.step()

            frozen_with_grad = [
                n for n, p in model.named_parameters() if not p.requires_grad and p.grad is not None
            ]
            trainable_no_grad = [
                n
                for n, p in model.named_parameters()
                if p.requires_grad and (p.grad is None or p.grad.abs().sum().item() == 0.0)
            ]
            self.assertEqual(frozen_with_grad, [], f"Frozen params received grads: {frozen_with_grad}")
            self.assertEqual(trainable_no_grad, [], f"Trainable params missed grads: {trainable_no_grad[:10]}")
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def test_forward_early_exit_extreme_inputs_shapes_and_norms(self) -> None:
        import torch
        from src.distill_4b import BauhiniaStudentNet, ModelConfig

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        cfg = ModelConfig.bauhinia_compact_120m()
        model = BauhiniaStudentNet.from_config(cfg, quantize_4bit=True, device=device, dtype=dtype)
        model.eval()

        cases = [
            ("all_zeros", torch.zeros(1, 64, 10, device=device, dtype=dtype), torch.zeros(1, 64, 3, device=device, dtype=dtype)),
            ("large_coords_1e4", torch.randn(1, 65, 10, device=device, dtype=dtype), torch.full((1, 65, 3), 1e4, device=device, dtype=dtype)),
            ("single_token", torch.randn(1, 1, 10, device=device, dtype=dtype), torch.zeros(1, 1, 3, device=device, dtype=dtype)),
        ]
        for label, f_in, c_in in cases:
            with self.subTest(case=label):
                out = model.forward_early_exit(f_in, coords=c_in, tau=0.12)
                n_tok = f_in.shape[1]
                self.assertEqual(out["sdf"].shape, (1, n_tok, 1))
                self.assertEqual(out["normal"].shape, (1, n_tok, 3))
                self.assertEqual(out["sem_logits"].shape, (1, n_tok, cfg.num_sem_classes))
                for k in ("occ_logit", "sdf", "normal", "sem_logits", "confidence"):
                    self.assertTrue(torch.isfinite(out[k]).all(), f"{label}:{k} contains NaN/Inf")
                n_norm = out["normal"].float().norm(dim=-1)
                self.assertTrue(torch.allclose(n_norm, torch.ones_like(n_norm), atol=1e-2))

    def test_forward_early_exit_nan_inf_guarded(self) -> None:
        import torch
        from src.distill_4b import BauhiniaStudentNet, ModelConfig

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        cfg = ModelConfig.bauhinia_compact_120m()
        model = BauhiniaStudentNet.from_config(cfg, quantize_4bit=True, device=device, dtype=dtype)
        model.eval()

        for bad_val, label in ((float("nan"), "nan"), (float("inf"), "inf")):
            with self.subTest(input_type=label):
                f_bad = torch.full((1, 16, 10), bad_val, device=device, dtype=dtype)
                c_ok = torch.zeros((1, 16, 3), device=device, dtype=dtype)
                out = model.forward_early_exit(f_bad, coords=c_ok, tau=0.12)
                for k in ("occ_logit", "sdf", "normal", "sem_logits", "confidence"):
                    self.assertTrue(
                        torch.isfinite(out[k]).all(),
                        f"forward_early_exit propagated {label} into output '{k}'",
                    )


@unittest.skipUnless(HAS_TORCH and HAS_LASPY and HAS_SCIPY, "Requires torch, laspy, scipy")
class TestChallengerSpeculativeFairnessProbes(unittest.TestCase):
    """Probe 2: Target voxel equivalence, confidence-gate calibration (no silent cap), speedup."""

    @unittest.skipUnless(OFFICE_SUB_LAS.exists() and CKPT_4B.exists(), "Requires 02_office_sub.las and 4B ckpt")
    def test_teacher_and_collab_solve_exact_same_voxels_and_speedup_office_sub(self) -> None:
        import torch
        from src.distill_4b import CollaborativeReconstructor, ModelConfig
        from src.pipeline import adaptive_voxel_pitch, canonicalize_pointcloud, stream_pointcloud

        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable for 4B collaborative speedup probe")

        pts_raw, rgb_raw = stream_pointcloud(str(OFFICE_SUB_LAS), max_points=100_000)
        pts_c, rgb_c, _ = canonicalize_pointcloud(pts_raw, rgb_raw)
        pitch, _ = adaptive_voxel_pitch(pts_c)

        collab = None
        try:
            collab = CollaborativeReconstructor(
                cfg=ModelConfig.bauhinia_4b_spec(), quantize_4bit=True, checkpoint_path=CKPT_4B
            )
            # Warmup
            _ = collab.reconstruct(pts_c[:16384], rgb=rgb_c[:16384], voxel_pitch=pitch, mode="collab", max_tokens=4096)

            res_t = collab.reconstruct(pts_c, rgb=rgb_c, voxel_pitch=pitch, mode="teacher_only")
            res_c = collab.reconstruct(pts_c, rgb=rgb_c, voxel_pitch=pitch, mode="collab")

            np.testing.assert_array_equal(res_t.voxel_coords, res_c.voxel_coords)
            np.testing.assert_array_equal(res_t.ijk, res_c.ijk)
            self.assertLessEqual(res_c.teacher_ratio, 0.25)

            bm = collab.benchmark_collab_vs_teacher(pts_c, rgb=rgb_c, voxel_pitch=pitch)
            self.assertGreaterEqual(bm["measured_speedup"], 2.5)
        finally:
            if collab is not None:
                collab.release_fast_inference()
            del collab
            gc.collect()
            torch.cuda.empty_cache()

    def test_speculative_gate_respects_tau_accept_without_artificial_cap(self) -> None:
        """Per SPEC §3.1, blocks with mean confidence < tau_accept must all go to Teacher."""
        from src.distill_4b import BauhiniaStudentNet, CollaborativeReconstructor, ModelConfig, TeacherKernelSolver

        rng = np.random.default_rng(42)
        pts = rng.uniform(-1.0, 1.0, size=(2000, 3)).astype(np.float32)
        rgb = np.full((2000, 3), 180, dtype=np.uint8)

        cfg = ModelConfig(name="gate_probe", embed_dim=64, depth=2, heads=4, grad_checkpointing=False)
        student = BauhiniaStudentNet.from_config(cfg, quantize_4bit=True, device="cpu", dtype=__import__("torch").float32)
        # Strict gate tau_accept=0.9999 on untrained student: nearly 100% of blocks should fall back to Teacher
        collab = CollaborativeReconstructor(
            student=student, teacher=TeacherKernelSolver(), tau_accept=0.9999, normal_div_thresh=10.0
        )
        res = collab.reconstruct(pts, rgb=rgb, voxel_pitch=0.1)
        self.assertGreater(
            res.teacher_ratio,
            0.50,
            f"tau_accept=0.9999 yielded teacher_ratio={res.teacher_ratio:.4f}; gate is artificially capped!",
        )

    @unittest.skipUnless(CKPT_4B.exists(), "Requires 4B ckpt")
    def test_speculative_small_irregular_patch_speedup(self) -> None:
        import torch
        from src.distill_4b import CollaborativeReconstructor, ModelConfig

        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable for 4B irregular patch probe")

        rng = np.random.default_rng(123)
        xy = rng.uniform(-5.0, 5.0, size=(8_000, 2)).astype(np.float32)
        z = (0.8 * np.sin(1.7 * xy[:, 0]) * np.cos(1.3 * xy[:, 1]) + rng.normal(0, 0.15, size=8_000)).astype(np.float32)
        pts_irr = np.column_stack([xy, z])
        rgb_irr = rng.integers(50, 220, size=(8_000, 3), dtype=np.uint8)

        collab = None
        try:
            collab = CollaborativeReconstructor(
                cfg=ModelConfig.bauhinia_4b_spec(), quantize_4bit=True, checkpoint_path=CKPT_4B
            )
            bm = collab.benchmark_collab_vs_teacher(pts_irr, rgb=rgb_irr, voxel_pitch=0.05)
            self.assertGreaterEqual(
                bm["measured_speedup"],
                2.5,
                f"Irregular 8k-pt patch speedup {bm['measured_speedup']}x < 2.5x target",
            )
        finally:
            if collab is not None:
                collab.release_fast_inference()
            del collab
            gc.collect()
            torch.cuda.empty_cache()


@unittest.skipUnless(HAS_SCIPY, "Requires scipy")
class TestChallengerGeometryAntiDriftMemoryProbes(unittest.TestCase):
    """Probe 3: Degenerate geometries, unclipped Z, rollback guard, NaN/empty guards, mega_las RSS."""

    def test_degenerate_pointclouds_canon_enhance_export_watertight(self) -> None:
        from src.bauhinia_recon import BauhiniaSelfEnhancer
        from src.pipeline import canonicalize_pointcloud, export_all_formats

        rng = np.random.default_rng(77)
        cases = {
            "sparse_50pts": (
                rng.uniform(-2.0, 2.0, size=(50, 3)).astype(np.float32),
                np.full((50, 3), 180, dtype=np.uint8),
            ),
            "flat_2d_plane": (
                np.column_stack(
                    [rng.uniform(-2.0, 2.0, 800), rng.uniform(-2.0, 2.0, 800), np.full(800, 1.5)]
                ).astype(np.float32),
                np.full((800, 3), 180, dtype=np.uint8),
            ),
            "duplicate_pts": (
                np.tile(np.array([[1.0, 2.0, 3.0]], dtype=np.float32), (300, 1)),
                np.full((300, 3), 180, dtype=np.uint8),
            ),
            "extreme_z_500m": (
                np.column_stack(
                    [rng.uniform(-2.0, 2.0, 1000), rng.uniform(-2.0, 2.0, 1000), rng.uniform(500.0, 505.0, 1000)]
                ).astype(np.float32),
                np.full((1000, 3), 180, dtype=np.uint8),
            ),
        }

        with tempfile.TemporaryDirectory(dir=CACHE_ROOT / "tmp", prefix="challenger_p3_") as tmp_dir:
            out_root = Path(tmp_dir)
            enhancer = BauhiniaSelfEnhancer(seed=42)

            for name, (pts, rgb) in cases.items():
                with self.subTest(case=name):
                    pts_c, rgb_c, _ = canonicalize_pointcloud(pts, rgb)
                    self.assertTrue(np.isfinite(pts_c).all())
                    res = enhancer.run(pts_c, rgb_c, max_iters=2)
                    self.assertGreater(len(res.vertices), 0)
                    self.assertGreater(len(res.faces), 0)
                    self.assertTrue(all(m["open_boundary_edges"] == 0 for m in res.metrics_trace))
                    self.assertTrue(all(m["ngon_faces"] == 0 for m in res.metrics_trace))

                    exp = export_all_formats(res, out_root / name, bundle_name=name, build_3mf=True)
                    rep = exp.get("three_mf_report") or {}
                    self.assertAlmostEqual(float(rep.get("z_min_mm", -1.0)), 0.0, places=3)
                    for part in rep.get("parts", []):
                        self.assertEqual(part.get("open_boundary_edges"), 0)

    def test_stream_pointcloud_unclipped_z_500m(self) -> None:
        from src.pipeline import stream_pointcloud

        rng = np.random.default_rng(77)
        with tempfile.TemporaryDirectory(dir=CACHE_ROOT / "tmp", prefix="challenger_z500_") as tmp_dir:
            ply_path = Path(tmp_dir) / "challenger_z500.ply"
            n_p = 1500
            p500 = np.column_stack(
                [rng.uniform(-5, 5, n_p), rng.uniform(-5, 5, n_p), rng.uniform(500.0, 510.0, n_p)]
            ).astype(np.float32)
            hdr = (
                "ply\nformat binary_little_endian 1.0\n"
                f"element vertex {n_p}\n"
                "property float x\nproperty float y\nproperty float z\nend_header\n"
            ).encode("ascii")
            with open(ply_path, "wb") as fh:
                fh.write(hdr)
                p500.tofile(fh)

            pts_out, _ = stream_pointcloud(ply_path)
            self.assertEqual(len(pts_out), n_p)
            self.assertGreaterEqual(float(pts_out[:, 2].min()), 500.0)

    def test_self_enhancer_monotonic_rollback_guard_on_synthetic_perturbation(self) -> None:
        from src.bauhinia_recon import BauhiniaSelfEnhancer

        rng = np.random.default_rng(42)
        pts = rng.uniform(-1.0, 1.0, size=(2000, 3)).astype(np.float32)
        fids = rng.integers(0, 6, size=2000)
        for i, f in enumerate(fids):
            pts[i, f // 2] = 1.0 if (f % 2 == 0) else -1.0
        pts[:, 2] += 1.0
        rgb = np.full((2000, 3), 180, dtype=np.uint8)

        enh = BauhiniaSelfEnhancer(seed=42)
        orig_p2_eval = enh.petal2.evaluate
        calls = {"n": 0}

        def perturbed_p2(pts_in, grid, **kwargs):
            calls["n"] += 1
            out = orig_p2_eval(pts_in, grid, **kwargs)
            if calls["n"] >= 2:
                out.sdf = np.full_like(out.sdf, -grid.tau)
                out.sdf[0:2, :, :] = grid.tau
            return out

        enh.petal2.evaluate = perturbed_p2  # type: ignore[method-assign]
        res = enh.run(pts, rgb, voxel_pitch=0.15, max_iters=3)
        self.assertTrue(res.rolled_back)
        self.assertEqual(res.best_iter, 0)
        self.assertAlmostEqual(res.best_chamfer_l2, float(res.metrics_trace[0]["chamfer_l2"]), places=5)

    def test_canonicalize_pointcloud_nan_guarded(self) -> None:
        from src.pipeline import canonicalize_pointcloud

        rng = np.random.default_rng(7)
        pts = rng.uniform(-2.0, 2.0, size=(200, 3)).astype(np.float32)
        pts[0, 0] = np.nan
        rgb = np.full((200, 3), 180, dtype=np.uint8)
        pts_c, _, _ = canonicalize_pointcloud(pts, rgb)
        self.assertTrue(np.isfinite(pts_c).all())

    def test_self_enhancer_empty_surface_no_assertion_error(self) -> None:
        from src.bauhinia_recon import BauhiniaSelfEnhancer

        enh = BauhiniaSelfEnhancer(seed=42)
        enh.petal5.extract_surface = lambda sdf, origin, pitch, level=0.0: (  # type: ignore[method-assign]
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int32),
        )
        pts = np.random.default_rng(42).uniform(-1.0, 1.0, size=(400, 3)).astype(np.float32)
        rgb = np.full((400, 3), 180, dtype=np.uint8)
        res = enh.run(pts, rgb, voxel_pitch=0.15, max_iters=2)
        self.assertEqual(len(res.vertices), 0)
        self.assertEqual(len(res.faces), 0)

    @unittest.skipUnless(HAS_LASPY and MEGA_LAS.exists(), "Requires laspy and mega_las")
    def test_mega_las_352m_streaming_rss_under_8gb(self) -> None:
        from src.pipeline import stream_pointcloud

        pts, rgb = stream_pointcloud(str(MEGA_LAS), stride=1, max_range_m=0.0, max_points=500_000)
        peak_rss_gb = get_peak_rss_gb()
        self.assertLess(peak_rss_gb, 8.0, f"Peak RSS {peak_rss_gb:.3f} GiB >= 8.0 GiB")
        self.assertEqual(len(pts), len(rgb))
        self.assertGreater(len(pts), 100_000)
        self.assertTrue(np.isfinite(pts).all())


if __name__ == "__main__":
    unittest.main()
