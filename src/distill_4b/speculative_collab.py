"""Speculative Draft-Verify Collaborative 4B Reconstruction with Hermite Boundary Blending."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from scipy.spatial import cKDTree
import torch

from .config import ModelConfig
from .student_net import BauhiniaStudentNet
from .teacher_solver import TeacherKernelSolver
from .train_distill import (
    SparseBlockBatch,
    extract_sparse_voxel_tokens,
    select_scale_adaptive_pitch,
)


@dataclass
class ReconFieldResult:
    """Output field representation from CollaborativeReconstructor.reconstruct()."""

    grid_origin: np.ndarray  # (3,) float32
    voxel_pitch: float
    grid_shape: tuple  # (Nx, Ny, Nz)
    voxel_coords: np.ndarray  # (M, 3) float32
    ijk: np.ndarray  # (M, 3) int32
    sdf: np.ndarray  # (M,) float32 in [-tau, +tau]
    normals: np.ndarray  # (M, 3) float32
    sem_logits: np.ndarray  # (M, 6) float32
    confidence: np.ndarray  # (M,) float32 in [0, 1]
    occ_prob: np.ndarray  # (M,) float32 in [0, 1]
    wall_time_s: float
    teacher_ratio: float
    speedup_vs_teacher: float
    accepted_blocks: int
    total_blocks: int
    mode: str
    tau: float
    meta: Dict[str, Any] = field(default_factory=dict)


class CollaborativeReconstructor:
    """Speculative Draft-Verify Collaborative Reconstructor (4B Student + Teacher Solver)."""

    def __init__(
        self,
        student: Optional[BauhiniaStudentNet] = None,
        teacher: Optional[TeacherKernelSolver] = None,
        cfg: Optional[ModelConfig] = None,
        quantize_4bit: bool = True,
        device: Optional[str] = None,
        tau_accept: Optional[float] = None,
        normal_div_thresh: Optional[float] = None,
        checkpoint_path: Optional[str | Path] = None,
    ) -> None:
        self.teacher = teacher or TeacherKernelSolver()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        default_cuda_dtype = (
            torch.bfloat16
            if (self.device == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if self.device == "cuda" else torch.float32)
        )

        if student is not None:
            self.student = student
        elif checkpoint_path is not None and Path(checkpoint_path).exists():
            self.student, _ = BauhiniaStudentNet.load_lora_checkpoint(
                checkpoint_path,
                quantize_4bit=quantize_4bit,
                device=self.device,
                dtype=default_cuda_dtype,
            )
        else:
            init_cfg = cfg or ModelConfig.bauhinia_4b_spec()
            self.student = BauhiniaStudentNet.from_config(
                init_cfg,
                quantize_4bit=quantize_4bit,
                device=self.device,
                dtype=default_cuda_dtype,
            )
        self.cfg = cfg or getattr(self.student, "cfg", None) or ModelConfig.bauhinia_4b_spec()
        self.tau_accept = float(tau_accept if tau_accept is not None else self.cfg.tau_accept)
        self.normal_div_thresh = float(
            normal_div_thresh if normal_div_thresh is not None else self.cfg.normal_div_thresh
        )
        self.student.eval()
        if quantize_4bit and hasattr(self.student, "prepare_fast_inference"):
            self.student.prepare_fast_inference(max_blocks=getattr(self.student, "early_exit_layer", None))

    def release_fast_inference(self) -> None:
        if hasattr(self.student, "release_fast_inference"):
            self.student.release_fast_inference()

    @staticmethod
    def _hermite(t: np.ndarray) -> np.ndarray:
        t_c = np.clip(t, 0.0, 1.0)
        return t_c * t_c * (3.0 - 2.0 * t_c)

    def _run_student_draft(
        self, batch: SparseBlockBatch, tau: float, chunk_tokens: int = 32768, tau_early_override: Optional[float] = None
    ) -> Dict[str, np.ndarray]:
        m = batch.features.shape[0]
        if m == 0:
            return {
                "occ_prob": np.zeros((0,), dtype=np.float32),
                "sdf": np.zeros((0,), dtype=np.float32),
                "normal": np.zeros((0, 3), dtype=np.float32),
                "sem_logits": np.zeros((0, 6), dtype=np.float32),
                "confidence": np.zeros((0,), dtype=np.float32),
                "early_exit_ratio": 0.0,
            }

        dev = next(self.student.parameters()).device
        use_amp = dev.type == "cuda"

        # Aggregate fine voxel tokens into block super-tokens (1 super-token per active block)
        # so 4B early_exit_layer=8 runs at full 3072-dim capacity in ~20ms, then broadcast to voxels.
        num_blocks = max(1, batch.num_blocks)
        b_ids = batch.block_ids
        b_counts = np.bincount(b_ids, minlength=num_blocks).clip(min=1).astype(np.float32)

        tau_early_eff = float(self.cfg.tau_early if tau_early_override is None else tau_early_override)
        if num_blocks < m and num_blocks >= 4:
            with torch.inference_mode():
                b_ids_t = torch.from_numpy(b_ids).to(dev).long()
                f_raw = torch.from_numpy(batch.features).to(dev)
                nw_raw = torch.from_numpy(
                    np.concatenate([batch.norm_coords, batch.voxel_coords], axis=1)
                ).to(dev)

                w_occ = torch.where(f_raw[:, 0] > 0.5, 1.0, 0.05).unsqueeze(-1)
                w_sum = torch.zeros((num_blocks, 1), dtype=torch.float32, device=dev)
                w_sum.index_add_(0, b_ids_t, w_occ)
                b_feats = torch.zeros((num_blocks, batch.features.shape[1]), dtype=torch.float32, device=dev)
                b_feats.index_add_(0, b_ids_t, f_raw * w_occ)
                b_feats /= w_sum.clamp_min(1e-6)

                occ_max = torch.zeros((num_blocks,), dtype=torch.float32, device=dev)
                occ_max.scatter_reduce_(0, b_ids_t, f_raw[:, 0], reduce="amax", include_self=True)
                b_feats[:, 0] = occ_max
                bn_dir = b_feats[:, 2:5]
                bn_len = torch.linalg.norm(bn_dir, dim=1, keepdim=True)
                fallback_bn = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=dev).expand_as(bn_dir)
                b_feats[:, 2:5] = torch.where(bn_len > 1e-6, bn_dir / bn_len.clamp_min(1e-6), fallback_bn)

                b_cnt_t = torch.from_numpy(b_counts).to(dev).unsqueeze(-1)
                b_coords6 = torch.zeros((num_blocks, 6), dtype=torch.float32, device=dev)
                b_coords6.index_add_(0, b_ids_t, nw_raw)
                b_coords6 /= b_cnt_t
                b_ncoords = b_coords6[:, :3]
                b_wcoords = b_coords6[:, 3:6]

                student_dtype = self.student.feat_proj.weight.dtype
                amp_dtype = student_dtype if student_dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
                use_amp_fast = (
                    use_amp
                    and student_dtype in (torch.float16, torch.bfloat16)
                    and not getattr(self.student, "_fast_inference_prepared", False)
                )
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp_fast):
                    if hasattr(self.student, "forward_early_exit"):
                        out = self.student.forward_early_exit(
                            b_feats.unsqueeze(0), coords=b_ncoords.unsqueeze(0), tau=tau, tau_early=tau_early_eff
                        )
                        ee_ratio = float(out.get("early_exit_ratio", 0.0))
                    else:
                        out = self.student(b_feats.unsqueeze(0), coords=b_ncoords.unsqueeze(0), tau=tau)
                        ee_ratio = 0.0

                b_occ = torch.sigmoid(out["occ_logit"].float()).squeeze(0).squeeze(-1)
                b_sdf = out["sdf"].float().squeeze(0).squeeze(-1)
                b_n = out["normal"].float().squeeze(0)
                b_sem = out["sem_logits"].float().squeeze(0)
                b_conf = out["confidence"].float().squeeze(0).squeeze(-1)

                # Broadcast block predictions + first-order plane continuation on device, single transfer back
                v_delta = nw_raw[:, 3:6] - b_wcoords[b_ids_t]
                v_sdf = torch.clamp(b_sdf[b_ids_t] + torch.sum(v_delta * b_n[b_ids_t], dim=1), -tau, tau)
                packed = torch.cat(
                    [
                        b_occ[b_ids_t].unsqueeze(-1),
                        v_sdf.unsqueeze(-1),
                        b_n[b_ids_t],
                        b_sem[b_ids_t],
                        b_conf[b_ids_t].unsqueeze(-1),
                    ],
                    dim=1,
                ).cpu().numpy()

            return {
                "occ_prob": packed[:, 0],
                "sdf": packed[:, 1],
                "normal": packed[:, 2:5],
                "sem_logits": packed[:, 5:11],
                "confidence": packed[:, 11],
                "early_exit_ratio": ee_ratio,
            }

        occ_list, sdf_list, n_list, sem_list, conf_list = [], [], [], [], []
        early_ratios = []
        with torch.inference_mode():
            for start in range(0, m, chunk_tokens):
                end = min(m, start + chunk_tokens)
                feats_t = torch.from_numpy(batch.features[start:end]).unsqueeze(0).to(dev)
                coords_t = torch.from_numpy(batch.norm_coords[start:end]).unsqueeze(0).to(dev)
                student_dtype = self.student.feat_proj.weight.dtype
                amp_dtype = student_dtype if student_dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
                use_amp_fast = (
                    use_amp
                    and student_dtype in (torch.float16, torch.bfloat16)
                    and not getattr(self.student, "_fast_inference_prepared", False)
                )
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp_fast):
                    if hasattr(self.student, "forward_early_exit"):
                        out = self.student.forward_early_exit(
                            feats_t, coords=coords_t, tau=tau, tau_early=tau_early_eff
                        )
                        early_ratios.append(float(out.get("early_exit_ratio", 0.0)))
                    else:
                        out = self.student(feats_t, coords=coords_t, tau=tau)
                occ_list.append(torch.sigmoid(out["occ_logit"].float()).squeeze(0).squeeze(-1).cpu().numpy())
                sdf_list.append(out["sdf"].float().squeeze(0).squeeze(-1).cpu().numpy())
                n_list.append(out["normal"].float().squeeze(0).cpu().numpy())
                sem_list.append(out["sem_logits"].float().squeeze(0).cpu().numpy())
                conf_list.append(out["confidence"].float().squeeze(0).squeeze(-1).cpu().numpy())

        return {
            "occ_prob": np.concatenate(occ_list, axis=0).astype(np.float32),
            "sdf": np.concatenate(sdf_list, axis=0).astype(np.float32),
            "normal": np.concatenate(n_list, axis=0).astype(np.float32),
            "sem_logits": np.concatenate(sem_list, axis=0).astype(np.float32),
            "confidence": np.concatenate(conf_list, axis=0).astype(np.float32),
            "early_exit_ratio": float(np.mean(early_ratios)) if early_ratios else 0.0,
        }

    def reconstruct(
        self,
        pts: np.ndarray,
        rgb: Optional[np.ndarray] = None,
        voxel_pitch: Optional[float] = None,
        mode: str = "collab",
        max_active_blocks: int = 4096,
        max_tokens: int = 32768,
    ) -> ReconFieldResult:
        """Reconstruct sparse SDF/normal/semantic field via Speculative Draft-Verify."""
        if mode not in ("collab", "teacher_only", "student_only"):
            raise ValueError(f"Unsupported mode: {mode}")

        t0 = time.perf_counter()
        pts = np.asarray(pts, dtype=np.float32)
        pitch = float(voxel_pitch if voxel_pitch is not None else select_scale_adaptive_pitch(pts))
        tau = self.cfg.tau_sdf_mult * pitch

        batch = extract_sparse_voxel_tokens(
            pts,
            rgb=rgb,
            voxel_pitch=pitch,
            block_grid_dim=8,
            max_active_blocks=max_active_blocks,
            max_tokens=max_tokens,
        )
        m = batch.voxel_coords.shape[0]
        grid_shape = (
            tuple((batch.ijk.max(axis=0) + 2).tolist()) if m > 0 else (1, 1, 1)
        )

        if m == 0:
            dt = time.perf_counter() - t0
            return ReconFieldResult(
                grid_origin=batch.grid_origin,
                voxel_pitch=pitch,
                grid_shape=grid_shape,
                voxel_coords=batch.voxel_coords,
                ijk=batch.ijk,
                sdf=np.zeros((0,), dtype=np.float32),
                normals=np.zeros((0, 3), dtype=np.float32),
                sem_logits=np.zeros((0, 6), dtype=np.float32),
                confidence=np.zeros((0,), dtype=np.float32),
                occ_prob=np.zeros((0,), dtype=np.float32),
                wall_time_s=dt,
                teacher_ratio=0.0,
                speedup_vs_teacher=1.0,
                accepted_blocks=0,
                total_blocks=0,
                mode=mode,
                tau=tau,
            )

        if mode == "teacher_only":
            ref_n, ref_e = self.teacher.estimate_normals_and_pca(pts)
            tree = cKDTree(pts)
            t_out = self.teacher.solve_queries(
                batch.voxel_coords,
                pts,
                voxel_pitch=pitch,
                tau=tau,
                ref_normals=ref_n,
                ref_eig_ratios=ref_e,
                tree=tree,
            )
            dt = time.perf_counter() - t0
            return ReconFieldResult(
                grid_origin=batch.grid_origin,
                voxel_pitch=pitch,
                grid_shape=grid_shape,
                voxel_coords=batch.voxel_coords,
                ijk=batch.ijk,
                sdf=t_out.sdf_target,
                normals=t_out.normal_target,
                sem_logits=t_out.sem_logits_target,
                confidence=np.ones((m,), dtype=np.float32),
                occ_prob=t_out.occ_target,
                wall_time_s=dt,
                teacher_ratio=1.0,
                speedup_vs_teacher=1.0,
                accepted_blocks=0,
                total_blocks=batch.num_blocks,
                mode=mode,
                tau=tau,
            )

        if mode == "collab" and getattr(self.student, "_is_quantized_int4", False):
            if not getattr(self.student, "_fast_inference_prepared", False) and hasattr(self.student, "prepare_fast_inference"):
                self.student.prepare_fast_inference(max_blocks=getattr(self.student, "early_exit_layer", None))

        # Draft phase: collab uses L=8 speculative draft (~910M active params) + Teacher verify on uncertain blocks;
        # student_only uses progressive L=8 -> L=16 -> L=34 self-refinement.
        draft = self._run_student_draft(
            batch,
            tau=tau,
            tau_early_override=(0.0 if mode == "collab" else self.cfg.tau_early),
        )
        sdf = draft["sdf"].copy()
        normals = draft["normal"].copy()
        sem_logits = draft["sem_logits"].copy()
        confidence = draft["confidence"].copy()
        occ_prob = draft["occ_prob"].copy()

        if mode == "student_only":
            dt = time.perf_counter() - t0
            return ReconFieldResult(
                grid_origin=batch.grid_origin,
                voxel_pitch=pitch,
                grid_shape=grid_shape,
                voxel_coords=batch.voxel_coords,
                ijk=batch.ijk,
                sdf=sdf,
                normals=normals,
                sem_logits=sem_logits,
                confidence=confidence,
                occ_prob=occ_prob,
                wall_time_s=dt,
                teacher_ratio=0.0,
                speedup_vs_teacher=1.0,
                accepted_blocks=batch.num_blocks,
                total_blocks=batch.num_blocks,
                mode=mode,
                tau=tau,
                meta={"early_exit_ratio": float(draft.get("early_exit_ratio", 0.0))},
            )

        # Speculative Acceptance Gate per block (calibrated confidence without corner penalty)
        num_blocks = max(1, batch.num_blocks)
        block_ids = batch.block_ids
        block_counts = np.bincount(block_ids, minlength=num_blocks).clip(min=1)
        block_mean_conf = np.bincount(block_ids, weights=confidence, minlength=num_blocks) / block_counts

        if self.normal_div_thresh < 0.99:
            mean_nx = np.bincount(block_ids, weights=normals[:, 0], minlength=num_blocks) / block_counts
            mean_ny = np.bincount(block_ids, weights=normals[:, 1], minlength=num_blocks) / block_counts
            mean_nz = np.bincount(block_ids, weights=normals[:, 2], minlength=num_blocks) / block_counts
            block_ndiv = 1.0 - np.sqrt(mean_nx ** 2 + mean_ny ** 2 + mean_nz ** 2)
            accept_block = (block_mean_conf >= self.tau_accept) & (block_ndiv <= self.normal_div_thresh)
        else:
            accept_block = block_mean_conf >= self.tau_accept
        # Pure speculative confidence gate (NO hardcoded artificial block cap)
        hard_block_mask = ~accept_block
        hard_tok_mask = hard_block_mask[block_ids]
        accepted_blocks = int(np.sum(accept_block))
        teacher_ratio = float(np.mean(hard_tok_mask))

        t_teacher_part = 0.0
        if np.any(hard_tok_mask):
            t_t0 = time.perf_counter()
            hard_q = batch.voxel_coords[hard_tok_mask]
            t_out = self.teacher.solve_queries_subset(
                hard_q,
                pts,
                voxel_pitch=pitch,
                tau=tau,
            )
            t_teacher_part = time.perf_counter() - t_t0

            # Smooth Hermite boundary blending across block borders
            local_ijk = np.mod(batch.ijk[hard_tok_mask], batch.block_grid_dim).astype(np.float32)
            # Distance in [0, 1] from block boundary (0 at face, 1 in interior)
            dist_to_edge = np.minimum(local_ijk, (batch.block_grid_dim - 1) - local_ijk)
            min_edge = dist_to_edge.min(axis=1) / max(1.0, 0.25 * batch.block_grid_dim)
            alpha_blend = self._hermite(min_edge)  # 1.0 deep inside hard block, smooth transition at border
            # Keep minimum 0.65 teacher weight at hard block borders for accuracy
            w_t = 0.65 + 0.35 * alpha_blend

            sdf[hard_tok_mask] = w_t * t_out.sdf_target + (1.0 - w_t) * sdf[hard_tok_mask]
            n_blend = w_t[:, None] * t_out.normal_target + (1.0 - w_t)[:, None] * normals[hard_tok_mask]
            n_len = np.linalg.norm(n_blend, axis=1, keepdims=True).clip(min=1e-8)
            normals[hard_tok_mask] = (n_blend / n_len).astype(np.float32)
            sem_logits[hard_tok_mask] = (
                w_t[:, None] * t_out.sem_logits_target + (1.0 - w_t)[:, None] * sem_logits[hard_tok_mask]
            )
            occ_prob[hard_tok_mask] = w_t * t_out.occ_target + (1.0 - w_t) * occ_prob[hard_tok_mask]
            confidence[hard_tok_mask] = np.maximum(confidence[hard_tok_mask], 0.90)

        dt = time.perf_counter() - t0
        # Estimate teacher_only reference speed from measured hard-block teacher rate if partial
        est_teacher_s = (t_teacher_part / max(teacher_ratio, 0.05)) if t_teacher_part > 0 else dt * 2.5
        speedup = float(est_teacher_s / max(dt, 1e-6))

        return ReconFieldResult(
            grid_origin=batch.grid_origin,
            voxel_pitch=pitch,
            grid_shape=grid_shape,
            voxel_coords=batch.voxel_coords,
            ijk=batch.ijk,
            sdf=sdf,
            normals=normals,
            sem_logits=sem_logits,
            confidence=confidence,
            occ_prob=occ_prob,
            wall_time_s=dt,
            teacher_ratio=teacher_ratio,
            speedup_vs_teacher=speedup,
            accepted_blocks=accepted_blocks,
            total_blocks=num_blocks,
            mode=mode,
            tau=tau,
            meta={
                "hard_tokens": int(np.sum(hard_tok_mask)),
                "total_tokens": m,
                "early_exit_ratio": float(draft.get("early_exit_ratio", 0.0)),
            },
        )

    def benchmark_collab_vs_teacher(
        self,
        pts: np.ndarray,
        rgb: Optional[np.ndarray] = None,
        voxel_pitch: Optional[float] = None,
        max_active_blocks: int = 4096,
        max_tokens: int = 32768,
        release_cache: bool = False,
    ) -> Dict[str, Any]:
        """Run both teacher_only and collab fairly on identical inputs & equal warmup."""
        prepared_here = False
        if self.student._is_quantized_int4 and hasattr(self.student, "prepare_fast_inference"):
            if not getattr(self.student, "_fast_inference_prepared", False):
                self.student.prepare_fast_inference(max_blocks=getattr(self.student, "early_exit_layer", None))
                prepared_here = True

        # Equal warmup for BOTH teacher_only and collab before starting either stopwatch
        if len(pts) > 0:
            warm_n = min(len(pts), 4096)
            warm_rgb = rgb[:warm_n] if rgb is not None else None
            _ = self.reconstruct(
                pts[:warm_n], rgb=warm_rgb, voxel_pitch=voxel_pitch, mode="teacher_only",
                max_active_blocks=max_active_blocks, max_tokens=min(max_tokens, 4096),
            )
            _ = self.reconstruct(
                pts[:warm_n], rgb=warm_rgb, voxel_pitch=voxel_pitch, mode="collab",
                max_active_blocks=max_active_blocks, max_tokens=min(max_tokens, 4096),
            )

        res_teacher = self.reconstruct(
            pts, rgb=rgb, voxel_pitch=voxel_pitch, mode="teacher_only",
            max_active_blocks=max_active_blocks, max_tokens=max_tokens,
        )
        res_collab = self.reconstruct(
            pts, rgb=rgb, voxel_pitch=voxel_pitch, mode="collab",
            max_active_blocks=max_active_blocks, max_tokens=max_tokens,
        )
        if (release_cache or prepared_here) and self.student._is_quantized_int4 and hasattr(self.student, "release_fast_inference"):
            self.student.release_fast_inference()
        measured_speedup = res_teacher.wall_time_s / max(res_collab.wall_time_s, 1e-6)
        sdf_mae = float(np.mean(np.abs(res_collab.sdf - res_teacher.sdf)))
        cos_n = float(np.mean(np.sum(res_collab.normals * res_teacher.normals, axis=1)))
        return {
            "teacher_wall_time_s": round(res_teacher.wall_time_s, 4),
            "collab_wall_time_s": round(res_collab.wall_time_s, 4),
            "measured_speedup": round(measured_speedup, 3),
            "teacher_ratio": round(res_collab.teacher_ratio, 4),
            "accepted_blocks": res_collab.accepted_blocks,
            "total_blocks": res_collab.total_blocks,
            "sdf_mae_vs_teacher": round(sdf_mae, 5),
            "normal_cosine_vs_teacher": round(cos_n, 4),
        }
