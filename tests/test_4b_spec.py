"""Black-box acceptance & unit tests for Bauhinia-4B model spec & distillation (CCR-04)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from tests import CACHE_ROOT, has_module

HAS_TORCH = has_module("torch")


class TestEnvironmentCacheBoundary(unittest.TestCase):
    """Ensure C: drive is never used for temp or model caches."""

    def test_cache_env_vars_on_d_drive(self) -> None:
        for var in ("TMP", "TEMP", "PIP_CACHE_DIR", "TORCH_HOME", "HF_HOME"):
            val = os.environ.get(var, "")
            self.assertTrue(
                val.lower().startswith(str(CACHE_ROOT).lower()),
                f"{var}={val!r} must reside under {CACHE_ROOT}",
            )


@unittest.skipUnless(HAS_TORCH, "torch not installed in this runtime (expected under base)")
class TestBauhinia4BSpec(unittest.TestCase):
    """Verify CCR-04 4B parameter specification, INT4+LoRA layers, and speculative collab."""

    def test_4b_spec_meta_parameter_count(self) -> None:
        import torch
        from src.distill_4b import BauhiniaStudentNet, ModelConfig

        cfg = ModelConfig.bauhinia_4b_spec()
        self.assertEqual(cfg.embed_dim, 3072)
        self.assertEqual(cfg.depth, 34)
        self.assertEqual(cfg.heads, 24)
        self.assertAlmostEqual(float(cfg.mlp_ratio), 4.0, places=3)

        with torch.device("meta"):
            model = BauhiniaStudentNet(cfg)
            total_params = sum(p.numel() for p in model.parameters())

        self.assertGreaterEqual(
            total_params,
            3_600_000_000,
            f"bauhinia_4b_spec total params {total_params:,} < 3.6e9",
        )
        self.assertLessEqual(
            total_params,
            4_050_000_000,
            f"bauhinia_4b_spec total params {total_params:,} > 4.05e9",
        )

    def test_compact_120m_variant_is_distinct(self) -> None:
        import torch
        from src.distill_4b import BauhiniaStudentNet, ModelConfig

        cfg_4b = ModelConfig.bauhinia_4b_spec()
        cfg_compact = ModelConfig.bauhinia_compact_120m()
        self.assertNotEqual(cfg_4b.embed_dim, cfg_compact.embed_dim)
        self.assertEqual(cfg_compact.embed_dim, 768)
        self.assertEqual(cfg_compact.depth, 16)
        self.assertEqual(cfg_compact.heads, 12)

        with torch.device("meta"):
            compact_model = BauhiniaStudentNet(cfg_compact)
            compact_params = sum(p.numel() for p in compact_model.parameters())

        self.assertGreater(compact_params, 50_000_000)
        self.assertLess(compact_params, 250_000_000)

    def test_int4_quantized_linear_with_lora_forward_backward(self) -> None:
        import torch
        from src.distill_4b import Int4QuantizedLinearWithLoRA

        torch.manual_seed(42)
        in_features, out_features = 128, 256
        base = torch.nn.Linear(in_features, out_features, bias=True)
        layer = Int4QuantizedLinearWithLoRA.from_linear(base, lora_rank=16)

        # Verify packed 4-bit storage is present and requires no grad on base buffer
        uint8_buffers = [
            b for b in layer.buffers() if b.dtype == torch.uint8
        ]
        self.assertTrue(
            len(uint8_buffers) >= 1,
            "Int4QuantizedLinearWithLoRA must store packed uint8 quantized weights",
        )
        for name, param in layer.named_parameters():
            if "lora" in name.lower() or "bias" in name.lower():
                self.assertTrue(param.requires_grad, f"{name} should be trainable")

        x = torch.randn(4, 16, in_features, requires_grad=True)
        y = layer(x)
        self.assertEqual(y.shape, (4, 16, out_features))
        self.assertTrue(torch.isfinite(y).all())

        loss = y.pow(2).mean()
        loss.backward()

        lora_grads = [
            p.grad for n, p in layer.named_parameters()
            if "lora" in n.lower() and p.grad is not None
        ]
        self.assertTrue(len(lora_grads) >= 1, "LoRA parameters must receive gradients")
        self.assertTrue(
            any(g.abs().sum().item() > 0.0 for g in lora_grads),
            "At least one LoRA gradient must be non-zero",
        )

    def test_distill_step_and_speculative_confidence_gate(self) -> None:
        import torch
        from src.distill_4b import (
            BauhiniaStudentNet,
            CollaborativeReconstructor,
            ModelConfig,
            TeacherKernelSolver,
            distill_step,
        )
        from src.distill_4b.train_distill import extract_sparse_voxel_tokens

        torch.manual_seed(42)
        rng = np.random.default_rng(42)

        # Create a clean synthetic room/box surface point cloud
        n_pts = 1500
        pts = rng.uniform(-1.0, 1.0, size=(n_pts, 3)).astype(np.float32)
        # Snap points onto faces of unit cube for crisp planar teacher normals
        face_idx = rng.integers(0, 6, size=n_pts)
        for i, f in enumerate(face_idx):
            axis = f // 2
            sign = 1.0 if (f % 2 == 0) else -1.0
            pts[i, axis] = sign
        rgb = np.full((n_pts, 3), 180, dtype=np.uint8)

        # Use lightweight config for fast CPU/GPU unit check of distill_step
        small_cfg = ModelConfig(
            name="unit_test_tiny",
            embed_dim=64,
            depth=2,
            heads=4,
            mlp_ratio=4.0,
            lora_rank=8,
            grad_checkpointing=False,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        student = BauhiniaStudentNet.from_config(
            small_cfg, quantize_4bit=True, device=device, dtype=torch.float32
        )
        teacher = TeacherKernelSolver()
        optimizer = torch.optim.AdamW(
            [p for p in student.parameters() if p.requires_grad], lr=1e-3
        )

        batch = extract_sparse_voxel_tokens(pts, rgb, voxel_pitch=0.1, max_tokens=512)
        tau = 3.0 * batch.voxel_pitch
        targets = teacher.solve_queries(
            query_pts=batch.voxel_coords,
            ref_pts=pts,
            voxel_pitch=batch.voxel_pitch,
            tau=tau,
        )
        feats_t = torch.from_numpy(batch.features).unsqueeze(0).to(device)
        coords_t = torch.from_numpy(batch.norm_coords).unsqueeze(0).to(device)

        step_out = distill_step(
            student=student,
            features=feats_t,
            coords=coords_t,
            targets=targets,
            optimizer=optimizer,
            tau=tau,
        )
        loss_val = float(
            step_out["loss_total"]
            if isinstance(step_out, dict) and "loss_total" in step_out
            else (step_out["loss"] if isinstance(step_out, dict) else step_out)
        )
        self.assertTrue(np.isfinite(loss_val), f"distill_step loss not finite: {loss_val}")
        self.assertGreater(loss_val, 0.0)

        # Collaborative reconstructor speculative draft-verify gate check (no artificial cap)
        collab = CollaborativeReconstructor(
            student=student,
            teacher=teacher,
            tau_accept=0.0,  # threshold=0 tests gate bypass (< 1.0 teacher ratio)
            normal_div_thresh=10.0,
        )
        res_low_thresh = collab.reconstruct(pts, rgb)
        self.assertTrue(hasattr(res_low_thresh, "sdf"))
        self.assertTrue(hasattr(res_low_thresh, "teacher_ratio"))
        self.assertLess(
            float(res_low_thresh.teacher_ratio),
            0.05,
            "Speculative gate with tau_accept=0.0 must bypass teacher",
        )
        self.assertTrue(np.isfinite(res_low_thresh.sdf).all())

        # Verify absence of artificial cap: strict tau_accept=0.9999 must escalate uncertain blocks to teacher
        collab_strict = CollaborativeReconstructor(
            student=student,
            teacher=teacher,
            tau_accept=0.9999,
            normal_div_thresh=10.0,
        )
        res_high_thresh = collab_strict.reconstruct(pts, rgb)
        self.assertGreater(
            float(res_high_thresh.teacher_ratio),
            0.50,
            f"tau_accept=0.9999 yielded teacher_ratio={res_high_thresh.teacher_ratio:.4f}; gate appears artificially capped",
        )
        self.assertGreater(
            float(res_high_thresh.teacher_ratio),
            float(res_low_thresh.teacher_ratio),
        )

    def test_speculative_early_exit_routing_and_fast_inference_cache(self) -> None:
        import inspect
        import torch
        from src.distill_4b import (
            BauhiniaStudentNet,
            CollaborativeReconstructor,
            ModelConfig,
            TeacherKernelSolver,
        )

        # Re-verify 4B parameter count & non-trivial early_exit_layer >= 8
        cfg_4b = ModelConfig.bauhinia_4b_spec()
        self.assertGreaterEqual(
            cfg_4b.early_exit_layer,
            8,
            f"bauhinia_4b_spec().early_exit_layer={cfg_4b.early_exit_layer} must be >= 8",
        )
        with torch.device("meta"):
            m4b = BauhiniaStudentNet(cfg_4b)
            n_params = sum(p.numel() for p in m4b.parameters())
        self.assertGreaterEqual(n_params, 3_600_000_000)
        self.assertLessEqual(n_params, 4_050_000_000)

        torch.manual_seed(42)
        small_cfg = ModelConfig(
            name="unit_test_early_exit",
            embed_dim=64,
            depth=10,
            heads=4,
            mlp_ratio=4.0,
            early_exit_layer=8,
            lora_rank=8,
            grad_checkpointing=False,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        student = BauhiniaStudentNet.from_config(
            small_cfg, quantize_4bit=True, device=device, dtype=torch.float32
        )
        student.eval()

        # Construct mixed-confidence input patches so early confidences span a range
        x_patch_a = torch.zeros(1, 16, small_cfg.in_channels, device=device, dtype=torch.float32)
        x_patch_b = torch.randn(1, 16, small_cfg.in_channels, device=device, dtype=torch.float32) * 3.0 + 1.5
        x = torch.cat([x_patch_a, x_patch_b], dim=1)
        coords = torch.rand(1, 32, 3, device=device, dtype=torch.float32) * 2.0 - 1.0

        with torch.no_grad():
            out_base = student(x, coords=coords, tau=0.15)
        self.assertTrue(torch.isfinite(out_base["sdf"]).all())

        # Exercise prepare_fast_inference() / release_fast_inference() if exposed
        if hasattr(student, "prepare_fast_inference"):
            student.prepare_fast_inference()
            with torch.no_grad():
                out_fast = student(x, coords=coords, tau=0.15)
            self.assertEqual(out_fast["sdf"].shape, out_base["sdf"].shape)
            self.assertTrue(
                torch.allclose(out_fast["sdf"], out_base["sdf"], atol=1e-4, rtol=1e-3),
                "prepare_fast_inference() output diverged from standard INT4+LoRA forward",
            )
            if hasattr(student, "release_fast_inference"):
                student.release_fast_inference()
                with torch.no_grad():
                    out_released = student(x, coords=coords, tau=0.15)
                self.assertEqual(out_released["sdf"].shape, out_base["sdf"].shape)

        # Exercise BOTH early-exit and deep h_hard routing branches
        fwd_sig = inspect.signature(student.forward)
        self.assertIn("early_exit", fwd_sig.parameters)
        with torch.no_grad():
            out_all_early = student(x, coords=coords, tau=0.15, early_exit=True, early_exit_thresh=0.0)
            out_all_deep = student(x, coords=coords, tau=0.15, early_exit=True, early_exit_thresh=1.0)
        self.assertEqual(out_all_early["sdf"].shape, out_base["sdf"].shape)
        self.assertEqual(out_all_deep["sdf"].shape, out_base["sdf"].shape)
        self.assertAlmostEqual(float(out_all_early["early_exit_ratio"]), 1.0, places=4)
        self.assertAlmostEqual(float(out_all_deep["early_exit_ratio"]), 0.0, places=4)

        # Deep h_hard branch must produce distinct output from early heads
        self.assertFalse(
            torch.allclose(out_all_early["sdf"], out_all_deep["sdf"], atol=1e-5),
            "Deep h_hard branch produced identical SDF to early-exit branch",
        )

        # Midpoint threshold across mixed patches must split tokens: 0 < early_count < total
        early_confs = out_all_early["confidence"].reshape(-1)
        mid_thresh = float(0.5 * (early_confs.min().item() + early_confs.max().item()))
        with torch.no_grad():
            out_mixed = student(
                x, coords=coords, tau=0.15, early_exit=True, early_exit_thresh=mid_thresh
            )
        mixed_ratio = float(out_mixed["early_exit_ratio"])
        self.assertGreater(
            mixed_ratio,
            0.0,
            f"Mixed routing exited 0 tokens at mid_thresh={mid_thresh:.4f}",
        )
        self.assertLess(
            mixed_ratio,
            1.0,
            f"Mixed routing skipped deep h_hard branch completely at mid_thresh={mid_thresh:.4f}",
        )
        self.assertTrue(torch.isfinite(out_mixed["sdf"]).all())

        # Verify CollaborativeReconstructor runs cleanly end-to-end with early-exit-capable student
        rng = np.random.default_rng(42)
        pts = rng.uniform(-1.0, 1.0, size=(800, 3)).astype(np.float32)
        rgb = np.full((800, 3), 180, dtype=np.uint8)
        collab = CollaborativeReconstructor(
            student=student,
            teacher=TeacherKernelSolver(),
            tau_accept=0.0,
            normal_div_thresh=10.0,
        )
        res = collab.reconstruct(pts, rgb)
        self.assertLess(float(res.teacher_ratio), 1.0)
        self.assertTrue(np.isfinite(res.sdf).all())

    def test_portable_cpu_init_cross_device_determinism_and_checkpoint_roundtrip(self) -> None:
        import tempfile
        import torch
        from src.distill_4b import BauhiniaStudentNet, ModelConfig

        cfg = ModelConfig(
            name="unit_test_portable_cpu_init",
            embed_dim=64,
            depth=2,
            heads=4,
            mlp_ratio=4.0,
            early_exit_layer=1,
            mid_exit_layer=2,
            lora_rank=8,
            grad_checkpointing=False,
            portable_cpu_init=True,
            seed=123,
        )
        m_cpu = BauhiniaStudentNet.from_config(cfg, quantize_4bit=True, device="cpu", dtype=torch.float32)
        m_cpu.eval()

        target_dev = "cuda" if torch.cuda.is_available() else "cpu"
        target_dtype = torch.bfloat16 if target_dev == "cuda" else torch.float32
        m_other = BauhiniaStudentNet.from_config(cfg, quantize_4bit=True, device=target_dev, dtype=target_dtype)
        m_other.eval()

        cpu_sd = m_cpu.state_dict()
        other_sd = m_other.state_dict()
        qkeys = [k for k in cpu_sd if k.endswith(".qweight")]
        self.assertGreater(len(qkeys), 0)
        for k in qkeys:
            self.assertTrue(
                torch.equal(cpu_sd[k], other_sd[k].cpu()),
                f"qweight mismatch across CPU and {target_dev} for {k}",
            )
        for k in [k for k in cpu_sd if k.endswith(".scales")]:
            self.assertTrue(
                torch.allclose(cpu_sd[k].float(), other_sd[k].cpu().float(), atol=5e-3, rtol=2e-2),
                f"scales mismatch across CPU and {target_dev} for {k}",
            )

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "portable_lora.pt"
            # Populate non-zero LoRA_B weights in FP16 to verify real adapter roundtrip parity
            m_fp16 = BauhiniaStudentNet.from_config(cfg, quantize_4bit=True, device="cpu", dtype=torch.float16)
            with torch.no_grad():
                for mod in m_fp16.modules():
                    if hasattr(mod, "lora_B") and mod.lora_B is not None:
                        mod.lora_B.fill_(0.05)
            m_fp16.eval()
            torch.manual_seed(7)
            x_cpu = torch.randn(1, 8, cfg.in_channels, dtype=torch.float16)
            c_cpu = torch.zeros(1, 8, 3, dtype=torch.float16)
            with torch.no_grad():
                ref_out = m_fp16(x_cpu, coords=c_cpu, tau=0.15)
            m_fp16.save_lora_checkpoint(ckpt, extra_meta={"source": "unit_test_colab_fp16"})

            reloaded, meta = BauhiniaStudentNet.load_lora_checkpoint(
                ckpt, quantize_4bit=True, device=target_dev, dtype=target_dtype
            )
            self.assertEqual(meta.get("source"), "unit_test_colab_fp16")
            self.assertTrue(reloaded.cfg.portable_cpu_init)
            reloaded.eval()
            with torch.no_grad():
                out = reloaded(x_cpu.to(target_dev, dtype=target_dtype), coords=c_cpu.to(target_dev, dtype=target_dtype), tau=0.15)
            self.assertTrue(torch.isfinite(out["sdf"]).all())
            self.assertTrue(
                torch.allclose(out["sdf"].cpu().float(), ref_out["sdf"].float(), atol=1.5e-2, rtol=5e-2),
                "Reloaded FP16->target_dtype portable checkpoint diverged from pre-save forward output",
            )

            # Verify max_blocks caching and idempotent repeated prepare_fast_inference calls
            n1 = reloaded.prepare_fast_inference(max_blocks=1)
            self.assertEqual(n1, 1)
            self.assertTrue(reloaded._fast_inference_prepared)
            n2 = reloaded.prepare_fast_inference(max_blocks=1)
            self.assertEqual(n2, 1)
            self.assertTrue(reloaded._fast_inference_prepared)
            reloaded.release_fast_inference()
            self.assertFalse(reloaded._fast_inference_prepared)


if __name__ == "__main__":
    unittest.main()
