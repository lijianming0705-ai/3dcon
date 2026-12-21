"""Distillation training loop & sparse voxel block feature extraction for Bauhinia-4B."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from .config import ModelConfig
from .student_net import BauhiniaStudentNet
from .teacher_solver import TeacherKernelSolver, TeacherTarget


def select_scale_adaptive_pitch(pts: np.ndarray) -> float:
    """Select voxel pitch adaptively by bounding-box extent per SPEC.md §3.1."""
    if pts.shape[0] == 0:
        return 0.05
    ext = float(np.max(pts.max(axis=0) - pts.min(axis=0)))
    if ext <= 40.0:
        return 0.04
    if ext <= 150.0:
        return 0.10
    return 0.30


def _normalize_rgb(rgb: Optional[np.ndarray], n_pts: int) -> np.ndarray:
    if rgb is None or rgb.shape[0] != n_pts:
        return np.full((n_pts, 3), 0.5, dtype=np.float32)
    arr = rgb.astype(np.float32)
    mx = float(arr.max()) if arr.size > 0 else 1.0
    if mx > 255.0:
        arr = arr / 65535.0
    elif mx > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


@dataclass
class SparseBlockBatch:
    """Sparse voxel tokens & block partitioning ready for Student / Teacher."""

    voxel_coords: np.ndarray  # (M, 3) float32 metric voxel centers
    norm_coords: np.ndarray  # (M, 3) float32 normalized [-1, 1]
    features: np.ndarray  # (M, 10) float32
    block_ids: np.ndarray  # (M,) int32 block index in 0..num_blocks-1
    ijk: np.ndarray  # (M, 3) int32 integer voxel coords
    grid_origin: np.ndarray  # (3,) float32
    voxel_pitch: float
    num_blocks: int
    block_grid_dim: int


def extract_sparse_voxel_tokens(
    pts: np.ndarray,
    rgb: Optional[np.ndarray] = None,
    voxel_pitch: Optional[float] = None,
    block_grid_dim: int = 8,
    max_active_blocks: int = 4096,
    max_tokens: int = 8192,
    dilate_shell: bool = True,
    ref_eig_ratios: Optional[np.ndarray] = None,
    seed: int = 42,
) -> SparseBlockBatch:
    """Convert raw point cloud `(N, 3)` + optional `rgb` into 10-channel sparse voxel tokens."""
    pts = np.asarray(pts, dtype=np.float32)
    if pts.shape[0] == 0:
        return SparseBlockBatch(
            voxel_coords=np.zeros((0, 3), dtype=np.float32),
            norm_coords=np.zeros((0, 3), dtype=np.float32),
            features=np.zeros((0, 10), dtype=np.float32),
            block_ids=np.zeros((0,), dtype=np.int32),
            ijk=np.zeros((0, 3), dtype=np.int32),
            grid_origin=np.zeros((3,), dtype=np.float32),
            voxel_pitch=0.05,
            num_blocks=0,
            block_grid_dim=block_grid_dim,
        )

    pitch = float(voxel_pitch if voxel_pitch is not None else select_scale_adaptive_pitch(pts))
    origin = pts.min(axis=0) - 2.0 * pitch

    ijk_pts = np.floor((pts - origin[None, :]) / pitch).astype(np.int32)
    # Deduplicate occupied voxels cleanly via structured view / lexicographic packing
    max_c = ijk_pts.max(axis=0) + 4
    stride_y = int(max_c[2]) + 16
    stride_x = (int(max_c[1]) + 16) * stride_y
    keys = (
        ijk_pts[:, 0].astype(np.int64) * stride_x
        + ijk_pts[:, 1].astype(np.int64) * stride_y
        + ijk_pts[:, 2].astype(np.int64)
    )
    order = np.argsort(keys)
    keys_s = keys[order]
    uniq_mask = np.empty_like(keys_s, dtype=bool)
    uniq_mask[0] = True
    uniq_mask[1:] = keys_s[1:] != keys_s[:-1]
    split_idx = np.flatnonzero(uniq_mask)
    uniq_keys = keys_s[split_idx]
    occ_ijk = ijk_pts[order[split_idx]]

    counts = np.diff(np.append(split_idx, len(keys_s))).astype(np.float32)
    if rgb is not None:
        rgb_norm = _normalize_rgb(rgb, pts.shape[0])
        rgb_s = rgb_norm[order]
        sum_rgb = np.add.reduceat(rgb_s, split_idx, axis=0)
        mean_rgb = sum_rgb / counts[:, None]
    else:
        mean_rgb = None

    # Subsample occupied voxels to token budget BEFORE heavy PCA / shell dilation
    occ_budget = (max_tokens // 2) if dilate_shell else max_tokens
    if occ_ijk.shape[0] > occ_budget:
        keep_occ = np.linspace(0, occ_ijk.shape[0] - 1, occ_budget, dtype=np.int64)
        occ_ijk = occ_ijk[keep_occ]
        counts = counts[keep_occ]
        if mean_rgb is not None:
            mean_rgb = mean_rgb[keep_occ]
        split_idx_kept = split_idx[keep_occ]
    else:
        split_idx_kept = split_idx

    # Fast local PCA orientation & ratios per occupied voxel via neighbor voxel centers
    occ_centers = origin[None, :] + (occ_ijk.astype(np.float32) + 0.5) * pitch
    if occ_centers.shape[0] >= 8:
        k_v = min(12, occ_centers.shape[0])
        vtree = cKDTree(occ_centers, compact_nodes=False, balanced_tree=False)
        n_workers = 4 if occ_centers.shape[0] <= 16_384 else -1
        _, vidx = vtree.query(occ_centers, k=k_v, workers=n_workers)
        nbrs = occ_centers[vidx]
        mean_v = nbrs.mean(axis=1)
        cov = (np.matmul(nbrs.swapaxes(1, 2), nbrs) - float(k_v) * mean_v[:, :, None] * mean_v[:, None, :]) / max(1, k_v - 1)
        evals_raw, evecs_raw = np.linalg.eigh(cov)
        evals = np.maximum(evals_raw[:, ::-1], 1e-8)
        occ_eigs = (evals / evals.sum(axis=1, keepdims=True)).astype(np.float32)
        local_n = evecs_raw[:, :, 0].astype(np.float32)
        c_glob = occ_centers.mean(axis=0, keepdims=True)
        flip_ln = np.where(
            np.abs(local_n[:, 2]) < 0.5,
            np.sum(local_n * (occ_centers - c_glob), axis=1) < 0.0,
            local_n[:, 2] < 0.0,
        )
        local_n[flip_ln] *= -1.0
        local_n /= np.linalg.norm(local_n, axis=1, keepdims=True).clip(min=1e-8)
        # Fast Pass-2 sign-aligned neighbor smoothing (reuses vidx, eliminates single-voxel jitter)
        nbr_ln = local_n[vidx]
        align_ln = np.where(np.sum(nbr_ln * local_n[:, None, :], axis=-1, keepdims=True) < 0.0, -1.0, 1.0)
        local_n = np.sum(nbr_ln * align_ln, axis=1).astype(np.float32)
        local_n /= np.linalg.norm(local_n, axis=1, keepdims=True).clip(min=1e-8)
    else:
        occ_eigs = np.tile(np.array([[0.5, 0.3, 0.2]], dtype=np.float32), (occ_ijk.shape[0], 1))
        local_n = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (occ_ijk.shape[0], 1))
    if ref_eig_ratios is not None and ref_eig_ratios.shape[0] == pts.shape[0]:
        eig_s = ref_eig_ratios[order]
        occ_eigs_all = np.add.reduceat(eig_s, split_idx, axis=0) / np.diff(np.append(split_idx, len(keys_s))).astype(np.float32)[:, None]
        occ_eigs = occ_eigs_all[keep_occ] if len(split_idx_kept) != len(split_idx) else occ_eigs_all

    if mean_rgb is not None:
        luma = (0.299 * mean_rgb[:, 0] + 0.587 * mean_rgb[:, 1] + 0.114 * mean_rgb[:, 2])[:, None]
        chroma = (0.5 + 0.5 * (mean_rgb[:, 0] - mean_rgb[:, 2]))[:, None]
    else:
        luma = np.full((occ_ijk.shape[0], 1), 0.5, dtype=np.float32)
        chroma = np.full((occ_ijk.shape[0], 1), 0.5, dtype=np.float32)

    occ_feats = np.concatenate(
        [
            np.ones((occ_ijk.shape[0], 1), dtype=np.float32),
            (np.log1p(counts) / 5.0)[:, None],
            local_n.astype(np.float32),
            occ_eigs.astype(np.float32),
            luma.astype(np.float32),
            chroma.astype(np.float32),
        ],
        axis=1,
    )

    if dilate_shell and occ_ijk.shape[0] > 0:
        offsets = np.array(
            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
            dtype=np.int32,
        )
        cand_ijk = (occ_ijk[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
        cand_ijk = np.maximum(cand_ijk, 0)
        cand_keys = (
            cand_ijk[:, 0].astype(np.int64) * stride_x
            + cand_ijk[:, 1].astype(np.int64) * stride_y
            + cand_ijk[:, 2].astype(np.int64)
        )
        _, c_uniq_idx = np.unique(cand_keys, return_index=True)
        cand_ijk = cand_ijk[c_uniq_idx]
        cand_keys = cand_keys[c_uniq_idx]
        pos = np.searchsorted(uniq_keys, cand_keys)
        not_occ = (pos >= uniq_keys.shape[0]) | (
            uniq_keys[np.minimum(pos, max(0, uniq_keys.shape[0] - 1))] != cand_keys
        )
        shell_ijk = cand_ijk[not_occ]
        if shell_ijk.shape[0] > occ_ijk.shape[0]:
            keep = np.linspace(0, shell_ijk.shape[0] - 1, occ_ijk.shape[0], dtype=np.int64)
            shell_ijk = shell_ijk[keep]
        shell_feats = np.zeros((shell_ijk.shape[0], 10), dtype=np.float32)
        shell_feats[:, 5:8] = np.array([0.34, 0.33, 0.33], dtype=np.float32)
        shell_feats[:, 8] = 0.5
        shell_feats[:, 9] = 0.5
        all_ijk = np.vstack([occ_ijk, shell_ijk])
        all_feats = np.vstack([occ_feats, shell_feats])
    else:
        all_ijk = occ_ijk
        all_feats = occ_feats

    # Spatial block grouping
    b_ijk = np.floor_divide(all_ijk, block_grid_dim)
    b_keys = (
        b_ijk[:, 0].astype(np.int64) * 1_000_003
        + b_ijk[:, 1].astype(np.int64) * 1_009
        + b_ijk[:, 2].astype(np.int64)
    )
    uniq_b, inv_b, b_counts = np.unique(b_keys, return_inverse=True, return_counts=True)
    if len(uniq_b) > max_active_blocks:
        top_b = np.argsort(b_counts)[-max_active_blocks:]
        keep_mask = np.isin(inv_b, top_b)
        all_ijk = all_ijk[keep_mask]
        all_feats = all_feats[keep_mask]
        b_keys = b_keys[keep_mask]
        uniq_b, inv_b = np.unique(b_keys, return_inverse=True)

    # Cap total tokens if requested (stratified across blocks)
    if all_ijk.shape[0] > max_tokens:
        rng = np.random.default_rng(seed)
        sel = np.sort(rng.choice(all_ijk.shape[0], size=max_tokens, replace=False))
        all_ijk = all_ijk[sel]
        all_feats = all_feats[sel]
        b_keys = b_keys[sel]
        uniq_b, inv_b = np.unique(b_keys, return_inverse=True)

    # Sort tokens by block id + ijk via single int64 key so windowed attention groups intra-block tokens
    sort_key = (
        inv_b.astype(np.int64) * 1_000_000_000_000
        + all_ijk[:, 0].astype(np.int64) * 100_000_000
        + all_ijk[:, 1].astype(np.int64) * 10_000
        + all_ijk[:, 2].astype(np.int64)
    )
    sort_tok = np.argsort(sort_key)
    all_ijk = all_ijk[sort_tok]
    all_feats = all_feats[sort_tok]
    inv_b = inv_b[sort_tok].astype(np.int32)

    voxel_coords = (origin[None, :] + (all_ijk.astype(np.float32) + 0.5) * pitch).astype(np.float32)
    c_min = voxel_coords.min(axis=0)
    c_span = np.maximum(voxel_coords.max(axis=0) - c_min, pitch)
    norm_coords = (2.0 * (voxel_coords - c_min[None, :]) / c_span[None, :] - 1.0).astype(np.float32)

    return SparseBlockBatch(
        voxel_coords=voxel_coords,
        norm_coords=norm_coords,
        features=all_feats.astype(np.float32),
        block_ids=inv_b,
        ijk=all_ijk.astype(np.int32),
        grid_origin=origin.astype(np.float32),
        voxel_pitch=pitch,
        num_blocks=int(len(uniq_b)),
        block_grid_dim=int(block_grid_dim),
    )


def compute_distill_losses(
    preds: Dict[str, torch.Tensor],
    targets: TeacherTarget | Dict[str, torch.Tensor],
    tau: float = 0.12,
    sem_temp: float = 2.0,
    conf_delta: Optional[float] = None,
    weights: Optional[Dict[str, float]] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute 5-term distillation loss L_distill from SPEC.md §3.1."""
    device = preds["occ_logit"].device
    if isinstance(targets, TeacherTarget):
        occ_t = torch.from_numpy(targets.occ_target).to(device=device, dtype=torch.float32)
        sdf_t = torch.from_numpy(targets.sdf_target).to(device=device, dtype=torch.float32)
        n_t = torch.from_numpy(targets.normal_target).to(device=device, dtype=torch.float32)
        sem_t = torch.from_numpy(targets.sem_logits_target).to(device=device, dtype=torch.float32)
    else:
        occ_t = targets["occ_target"].to(device=device, dtype=torch.float32)
        sdf_t = targets["sdf_target"].to(device=device, dtype=torch.float32)
        n_t = targets["normal_target"].to(device=device, dtype=torch.float32)
        sem_t = targets["sem_logits_target"].to(device=device, dtype=torch.float32)

    occ_pred = preds["occ_logit"].reshape(-1).float()
    sdf_pred = preds["sdf"].reshape(-1).float()
    n_pred = preds["normal"].reshape(-1, 3).float()
    sem_pred = preds["sem_logits"].reshape(-1, 6).float()
    conf_pred = preds["confidence"].reshape(-1).float().clamp(1e-5, 1.0 - 1e-5)

    occ_t = occ_t.reshape(-1)
    sdf_t = sdf_t.reshape(-1)
    n_t = F.normalize(n_t.reshape(-1, 3), p=2, dim=-1, eps=1e-6)
    sem_t = sem_t.reshape(-1, 6)

    # 1. Occupancy BCE + Focal
    bce_occ = F.binary_cross_entropy_with_logits(occ_pred, occ_t, reduction="none")
    prob_occ = torch.sigmoid(occ_pred)
    pt = torch.where(occ_t > 0.5, prob_occ, 1.0 - prob_occ)
    focal_occ = ((1.0 - pt) ** 2.0) * bce_occ
    l_occ = 0.5 * bce_occ.mean() + 0.5 * focal_occ.mean()

    # 2. Normalized Truncated SDF L1 (scale-invariant in [-1, 1])
    inv_tau = 1.0 / max(1e-4, float(tau))
    sdf_pred_norm = sdf_pred * inv_tau
    sdf_t_norm = (sdf_t * inv_tau).clamp(-1.0, 1.0)
    sdf_err_norm = torch.abs(sdf_pred_norm.detach() - sdf_t_norm)
    l_sdf = F.l1_loss(sdf_pred_norm, sdf_t_norm)

    # 3. Cosine normal loss on near-surface / occupied voxels
    surf_mask = occ_t > 0.5
    cos_sim = torch.sum(n_pred * n_t, dim=-1).clamp(-1.0, 1.0)
    if torch.any(surf_mask):
        l_n = (1.0 - cos_sim[surf_mask]).mean()
    else:
        l_n = (1.0 - cos_sim).mean()

    # 4. Semantic KL divergence
    t_kl = float(sem_temp)
    p_teacher = F.softmax(sem_t / t_kl, dim=-1)
    log_p_student = F.log_softmax(sem_pred / t_kl, dim=-1)
    l_sem = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (t_kl * t_kl)

    # 5. Confidence calibration loss: gamma -> I[|s_hat - s_T|/tau < 0.25 and cos(n_hat, n_T) > 0.85]
    delta_norm = float(conf_delta * inv_tau) if conf_delta is not None else 0.25
    with torch.no_grad():
        norm_ok = torch.where(surf_mask, cos_sim.detach() > 0.85, torch.ones_like(cos_sim, dtype=torch.bool))
        conf_target = ((sdf_err_norm < delta_norm) & norm_ok).float()
    with torch.amp.autocast(device.type, enabled=False):
        conf_logit_safe = torch.logit(conf_pred.float().clamp(1e-5, 1.0 - 1e-5))
        l_conf = F.binary_cross_entropy_with_logits(conf_logit_safe, conf_target.float())

    w = {
        "occ": 1.0,
        "sdf": 2.2,
        "normal": 3.5,
        "sem": 0.5,
        "conf": 0.8,
    }
    if weights:
        w.update(weights)

    total = (
        w["occ"] * l_occ
        + w["sdf"] * l_sdf
        + w["normal"] * l_n
        + w["sem"] * l_sem
        + w["conf"] * l_conf
    )

    for key_ep, ep_w in (("early_preds", 0.90), ("mid_preds", 0.35)):
        early_preds = preds.get(key_ep)
        if isinstance(early_preds, dict):
            e_sdf_norm = early_preds["sdf"].reshape(-1).float() * inv_tau
            e_occ = early_preds["occ_logit"].reshape(-1).float()
            e_n = early_preds["normal"].reshape(-1, 3).float()
            e_sem = early_preds["sem_logits"].reshape(-1, 6).float()
            e_conf = early_preds["confidence"].reshape(-1).float().clamp(1e-5, 1.0 - 1e-5)
            l_e_occ = F.binary_cross_entropy_with_logits(e_occ, occ_t)
            l_e_sdf = F.l1_loss(e_sdf_norm, sdf_t_norm)
            e_cos = torch.sum(e_n * n_t, dim=-1).clamp(-1.0, 1.0)
            l_e_n = (1.0 - e_cos[surf_mask]).mean() if torch.any(surf_mask) else (1.0 - e_cos).mean()
            l_e_sem = F.kl_div(F.log_softmax(e_sem / t_kl, dim=-1), p_teacher, reduction="batchmean") * (t_kl * t_kl)
            with torch.no_grad():
                e_norm_ok = torch.where(surf_mask, e_cos.detach() > 0.85, torch.ones_like(e_cos, dtype=torch.bool))
                e_conf_tgt = ((torch.abs(e_sdf_norm.detach() - sdf_t_norm) < delta_norm) & e_norm_ok).float()
            with torch.amp.autocast(device.type, enabled=False):
                l_e_conf = F.binary_cross_entropy_with_logits(
                    torch.logit(e_conf.float().clamp(1e-5, 1.0 - 1e-5)), e_conf_tgt.float()
                )
            early_loss = w["occ"] * l_e_occ + w["sdf"] * l_e_sdf + w["normal"] * l_e_n + w["sem"] * l_e_sem + w["conf"] * l_e_conf
            total = total + ep_w * early_loss
    stats = {
        "loss_total": float(total.detach().item()),
        "loss_occ": float(l_occ.detach().item()),
        "loss_sdf": float(l_sdf.detach().item()),
        "loss_normal": float(l_n.detach().item()),
        "loss_sem": float(l_sem.detach().item()),
        "loss_conf": float(l_conf.detach().item()),
        "sdf_mae": float(torch.abs(sdf_pred.detach() - sdf_t).mean().item()),
        "sdf_mae_norm": float(sdf_err_norm.mean().item()),
        "conf_acc": float(((conf_pred.detach() >= 0.5) == (conf_target >= 0.5)).float().mean().item()),
    }
    return total, stats


def distill_step(
    student: BauhiniaStudentNet,
    features: torch.Tensor,
    coords: Optional[torch.Tensor],
    targets: TeacherTarget | Dict[str, torch.Tensor],
    optimizer: Optional[torch.optim.Optimizer] = None,
    tau: float = 0.12,
    weights: Optional[Dict[str, float]] = None,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    """Execute one forward + L_distill backward + optimizer step."""
    student.train(optimizer is not None)
    device = next(student.parameters()).device
    feats_t = features.to(device)
    coords_t = coords.to(device) if coords is not None else None

    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)

    student_dtype = student.feat_proj.weight.dtype
    amp_dtype = (
        student_dtype
        if student_dtype in (torch.float16, torch.bfloat16)
        else (torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16)
    )
    use_amp = device.type == "cuda" and student_dtype in (torch.float16, torch.bfloat16)
    if optimizer is not None:
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            preds = student(feats_t, coords=coords_t, tau=tau)
            loss, stats = compute_distill_losses(preds, targets, tau=tau, weights=weights)
        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in student.parameters() if p.requires_grad], grad_clip
            )
        scaler.step(optimizer)
        scaler.update()
    else:
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                preds = student(feats_t, coords=coords_t, tau=tau)
                _, stats = compute_distill_losses(preds, targets, tau=tau, weights=weights)
    return stats


def load_las_points(path: str | Path, max_points: int = 250_000, seed: int = 42) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Lightweight LAS loader for standalone distillation runs."""
    import laspy

    with laspy.open(str(path)) as fh:
        total = fh.header.point_count
        stride = max(1, total // max_points) if total > max_points else 1
        pts_list: List[np.ndarray] = []
        rgb_list: List[np.ndarray] = []
        for chunk in fh.chunk_iterator(500_000):
            sl = slice(None, None, stride)
            xyz = np.vstack([chunk.x[sl], chunk.y[sl], chunk.z[sl]]).T.astype(np.float32)
            pts_list.append(xyz)
            if hasattr(chunk, "red") and hasattr(chunk, "green") and hasattr(chunk, "blue"):
                c = np.vstack([chunk.red[sl], chunk.green[sl], chunk.blue[sl]]).T.astype(np.float32)
                rgb_list.append(c)
        pts = np.concatenate(pts_list, axis=0)
        rgb = np.concatenate(rgb_list, axis=0) if rgb_list else None
    if pts.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(pts.shape[0], size=max_points, replace=False))
        pts = pts[idx]
        if rgb is not None:
            rgb = rgb[idx]
    return pts, rgb


def _aggregate_block_pool(
    b_data: SparseBlockBatch, t_tgt: TeacherTarget
) -> Tuple[SparseBlockBatch, TeacherTarget]:
    """Pool voxel tokens into block super-tokens matching CollaborativeReconstructor._run_student_draft."""
    nb = max(1, b_data.num_blocks)
    b_ids = b_data.block_ids
    counts = np.bincount(b_ids, minlength=nb).clip(min=1).astype(np.float32)

    b_feats = np.zeros((nb, b_data.features.shape[1]), dtype=np.float32)
    w_occ = np.where(b_data.features[:, 0] > 0.5, 1.0, 0.05).astype(np.float32)
    w_sum = np.bincount(b_ids, weights=w_occ, minlength=nb).clip(min=1e-6).astype(np.float32)
    for c_i in range(1, b_data.features.shape[1]):
        b_feats[:, c_i] = np.bincount(b_ids, weights=b_data.features[:, c_i] * w_occ, minlength=nb) / w_sum
    occ_max = np.zeros((nb,), dtype=np.float32)
    np.maximum.at(occ_max, b_ids, b_data.features[:, 0])
    b_feats[:, 0] = occ_max
    bn_len = np.linalg.norm(b_feats[:, 2:5], axis=1, keepdims=True)
    b_feats[:, 2:5] = np.where(
        bn_len > 1e-6,
        b_feats[:, 2:5] / np.maximum(bn_len, 1e-6),
        np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
    )

    b_ncoords = np.zeros((nb, 3), dtype=np.float32)
    b_wcoords = np.zeros((nb, 3), dtype=np.float32)
    for ax in range(3):
        b_ncoords[:, ax] = np.bincount(b_ids, weights=b_data.norm_coords[:, ax], minlength=nb) / counts
        b_wcoords[:, ax] = np.bincount(b_ids, weights=b_data.voxel_coords[:, ax], minlength=nb) / counts

    b_occ = np.zeros((nb,), dtype=np.float32)
    np.maximum.at(b_occ, b_ids, t_tgt.occ_target)
    b_sdf = (np.bincount(b_ids, weights=t_tgt.sdf_target, minlength=nb) / counts).astype(np.float32)
    b_n = np.zeros((nb, 3), dtype=np.float32)
    b_sem = np.zeros((nb, 6), dtype=np.float32)
    for ax in range(3):
        b_n[:, ax] = np.bincount(b_ids, weights=t_tgt.normal_target[:, ax], minlength=nb) / counts
    b_n /= np.linalg.norm(b_n, axis=1, keepdims=True).clip(min=1e-8)
    for s_i in range(6):
        b_sem[:, s_i] = np.bincount(b_ids, weights=t_tgt.sem_logits_target[:, s_i], minlength=nb) / counts

    blk_batch = SparseBlockBatch(
        voxel_coords=b_wcoords,
        norm_coords=b_ncoords,
        features=b_feats,
        block_ids=np.arange(nb, dtype=np.int32),
        ijk=np.arange(nb, dtype=np.int32)[:, None].repeat(3, axis=1),
        grid_origin=b_data.grid_origin,
        voxel_pitch=b_data.voxel_pitch,
        num_blocks=nb,
        block_grid_dim=b_data.block_grid_dim,
    )
    blk_tgt = TeacherTarget(
        occ_target=b_occ,
        sdf_target=b_sdf,
        normal_target=b_n,
        sem_logits_target=b_sem,
    )
    return blk_batch, blk_tgt


def _calibrate_confidence_heads(
    student: BauhiniaStudentNet,
    val_pools: List[Tuple[SparseBlockBatch, TeacherTarget, float]],
    device: str,
    rng: np.random.Generator,
) -> Dict[str, Tuple[float, float]]:
    """Post-training Platt/logistic calibration of early & final confidence heads on held-out rotated blocks."""
    was_training = student.training
    student.eval()
    use_amp = device == "cuda"
    calib_stats: Dict[str, Tuple[float, float]] = {}

    for head_name, use_early in (("early_conf_head", True), ("conf_head", False)):
        logits_all: List[torch.Tensor] = []
        ok_all: List[torch.Tensor] = []
        with torch.inference_mode():
            for b_data, t_tgt, step_tau in val_pools:
                for theta in (0.0, 0.7853982):
                    f_np = b_data.features.copy()
                    c_np = b_data.norm_coords.copy()
                    n_np = t_tgt.normal_target.copy()
                    if theta != 0.0:
                        ct, st = float(np.cos(theta)), float(np.sin(theta))
                        rot2 = np.array([[ct, st], [-st, ct]], dtype=np.float32)
                        c_np[:, :2] = c_np[:, :2] @ rot2
                        f_np[:, 2:4] = f_np[:, 2:4] @ rot2
                        n_np[:, :2] = n_np[:, :2] @ rot2
                    if len(f_np) > 2048:
                        sel = np.arange(0, 2048)
                    else:
                        sel = np.arange(len(f_np))
                    feats_t = torch.from_numpy(f_np[sel]).unsqueeze(0).to(device)
                    coords_t = torch.from_numpy(c_np[sel]).unsqueeze(0).to(device)
                    student_dtype = student.feat_proj.weight.dtype
                    amp_dtype = student_dtype if student_dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(use_amp and student_dtype in (torch.float16, torch.bfloat16))):
                        if use_early:
                            out = student.forward_early_exit(feats_t, coords=coords_t, tau=step_tau, tau_early=0.0)
                        else:
                            out = student(feats_t, coords=coords_t, tau=step_tau, early_exit=False)
                    sdf_p = out["sdf"].reshape(-1).float().cpu()
                    n_p = out["normal"].reshape(-1, 3).float().cpu()
                    conf_p = out["confidence"].reshape(-1).float().cpu().clamp(1e-5, 1.0 - 1e-5)
                    raw_logit = torch.logit(conf_p)

                    sdf_t = torch.from_numpy(t_tgt.sdf_target[sel]).float()
                    n_t = F.normalize(torch.from_numpy(n_np[sel]).float(), p=2, dim=-1, eps=1e-6)
                    occ_t = torch.from_numpy(t_tgt.occ_target[sel]).float() > 0.5
                    err_norm = torch.abs(sdf_p - sdf_t) / max(1e-4, float(step_tau))
                    cos_sim = torch.sum(n_p * n_t, dim=-1).clamp(-1.0, 1.0)
                    norm_ok = torch.where(occ_t, cos_sim > 0.80, torch.ones_like(cos_sim, dtype=torch.bool))
                    y_ok = ((err_norm < 0.28) & norm_ok).float()
                    logits_all.append(raw_logit)
                    ok_all.append(y_ok)

        if logits_all:
            x_log = torch.cat(logits_all, dim=0)
            y_tgt = torch.cat(ok_all, dim=0)
            a_param = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
            b_param = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            opt_platt = torch.optim.Adam([a_param, b_param], lr=0.05)
            for _ in range(120):
                opt_platt.zero_grad()
                pred_l = a_param.clamp(0.6, 2.5) * x_log + b_param.clamp(-0.5, 1.5)
                loss_p = F.binary_cross_entropy_with_logits(pred_l, y_tgt)
                loss_p.backward()
                opt_platt.step()
            a_val = float(a_param.detach().clamp(0.6, 2.5).item())
            b_val = float(b_param.detach().clamp(-0.5, 1.5).item())
            head_mod = getattr(student, head_name, None)
            if isinstance(head_mod, torch.nn.Linear):
                with torch.no_grad():
                    head_mod.weight.mul_(a_val)
                    if head_mod.bias is not None:
                        head_mod.bias.copy_(head_mod.bias * a_val + b_val)
            calib_stats[head_name] = (round(a_val, 4), round(b_val, 4))

    if was_training:
        student.train()
    return calib_stats


def run_distillation(
    las_path: str | Path = r"D:\Dev\python\manifold_scan2cad\02_office_sub.las",
    out_dir: str | Path = r"D:\Dev\3dcon\outputs\distill_r1",
    model_variant: str = "bauhinia_4b_spec",
    quantize_4bit: bool = True,
    steps: int = 400,
    tokens_per_batch: int = 1536,
    lr: float = 3.0e-4,
    voxel_pitch: Optional[float] = 0.05,
    max_points: int = 200_000,
    pts: Optional[np.ndarray] = None,
    rgb: Optional[np.ndarray] = None,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Run multi-scale distillation on RTX 5090 D v2 (or CPU fallback) and save <100 MB LoRA checkpoint."""
    import math

    t0 = time.perf_counter()
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = (
        ModelConfig.bauhinia_4b_spec()
        if model_variant == "bauhinia_4b_spec"
        else ModelConfig.bauhinia_compact_120m()
    )

    if pts is None:
        pts, rgb = load_las_points(las_path, max_points=max_points)

    # Center canonically for training stability
    pts = pts - pts.mean(axis=0, keepdims=True)
    pitch = float(voxel_pitch if voxel_pitch is not None else select_scale_adaptive_pitch(pts))
    tau = cfg.tau_sdf_mult * pitch

    teacher = TeacherKernelSolver()
    ref_normals, ref_eigs = teacher.estimate_normals_and_pca(pts)
    tree = cKDTree(pts)

    # Build multi-regime training pool: full-res + 25%-sparse ("方恨少") + 2.5x coarse-scale jitter
    rng = np.random.default_rng(cfg.seed)
    pools: List[Tuple[SparseBlockBatch, TeacherTarget, float]] = []

    b_dense = extract_sparse_voxel_tokens(
        pts, rgb=rgb, voxel_pitch=pitch, max_tokens=max(tokens_per_batch * 8, 12288),
        ref_eig_ratios=ref_eigs, seed=cfg.seed,
    )
    t_dense = teacher.solve_queries(
        b_dense.voxel_coords, pts, voxel_pitch=pitch, tau=tau,
        ref_normals=ref_normals, ref_eig_ratios=ref_eigs, tree=tree,
    )
    pools.append((b_dense, t_dense, tau))
    if b_dense.num_blocks >= 8:
        pools.append((*_aggregate_block_pool(b_dense, t_dense), tau))

    # Match strided 100k-pt canonicalized adaptive_voxel_pitch (~0.78*pitch = 0.039m when pitch=0.05)
    pts_stride = pts[::2] if len(pts) >= 120_000 else pts
    rgb_stride = rgb[::2] if (rgb is not None and len(pts) >= 120_000) else rgb
    p_fine = 0.78 * pitch
    tau_fine = cfg.tau_sdf_mult * p_fine
    b_fine = extract_sparse_voxel_tokens(
        pts_stride, rgb=rgb_stride, voxel_pitch=p_fine, max_tokens=max(tokens_per_batch * 8, 12288),
        ref_eig_ratios=(ref_eigs[::2] if len(pts) >= 120_000 else ref_eigs), seed=cfg.seed + 5,
    )
    t_fine = teacher.solve_queries(
        b_fine.voxel_coords, pts_stride, voxel_pitch=p_fine, tau=tau_fine,
        ref_normals=(ref_normals[::2] if len(pts) >= 120_000 else ref_normals),
        ref_eig_ratios=(ref_eigs[::2] if len(pts) >= 120_000 else ref_eigs),
    )
    pools.append((b_fine, t_fine, tau_fine))
    if b_fine.num_blocks >= 8:
        pools.append((*_aggregate_block_pool(b_fine, t_fine), tau_fine))

    # Sparse 25% regime against full teacher ground truth
    if len(pts) > 8000:
        sp_idx = np.sort(rng.choice(len(pts), size=len(pts) // 4, replace=False))
        b_sp = extract_sparse_voxel_tokens(
            pts[sp_idx], rgb=rgb[sp_idx] if rgb is not None else None,
            voxel_pitch=pitch * 1.25, max_tokens=max(tokens_per_batch * 3, 3072),
            ref_eig_ratios=ref_eigs[sp_idx], seed=cfg.seed + 1,
        )
        t_sp = teacher.solve_queries(
            b_sp.voxel_coords, pts, voxel_pitch=pitch * 1.25, tau=tau * 1.25,
            ref_normals=ref_normals, ref_eig_ratios=ref_eigs, tree=tree,
        )
        pools.append((b_sp, t_sp, tau * 1.25))
        if b_sp.num_blocks >= 8:
            pools.append((*_aggregate_block_pool(b_sp, t_sp), tau * 1.25))

    # Coarse 2.5x scale regime (transfers cleanly to corridor/outdoor/macro pitches)
    b_coarse = extract_sparse_voxel_tokens(
        pts, rgb=rgb, voxel_pitch=pitch * 2.5, max_tokens=max(tokens_per_batch * 2, 2048),
        ref_eig_ratios=ref_eigs, seed=cfg.seed + 2,
    )
    t_coarse = teacher.solve_queries(
        b_coarse.voxel_coords, pts, voxel_pitch=pitch * 2.5, tau=tau * 2.5,
        ref_normals=ref_normals, ref_eig_ratios=ref_eigs, tree=tree,
    )
    pools.append((b_coarse, t_coarse, tau * 2.5))
    if b_coarse.num_blocks >= 8:
        pools.append((*_aggregate_block_pool(b_coarse, t_coarse), tau * 2.5))

    # If training standalone from D:\, include corridor/site patches too when available
    if Path(las_path).name.lower() == "02_office_sub.las":
        for extra_las in (r"D:\Dev\python\manifold_scan2cad\test.las", r"D:\Dev\pointcloud\opt.las"):
            if Path(extra_las).exists():
                ep, er = load_las_points(extra_las, max_points=100_000)
                ep = ep - ep.mean(axis=0, keepdims=True)
                ep_ext = float(np.max(ep.max(axis=0) - ep.min(axis=0)))
                ep_pitch = 0.90 if ep_ext > 150.0 else 0.12
                ep_tau = cfg.tau_sdf_mult * ep_pitch
                en, ee = teacher.estimate_normals_and_pca(ep)
                etree = cKDTree(ep)
                eb = extract_sparse_voxel_tokens(
                    ep, rgb=er, voxel_pitch=ep_pitch, max_tokens=3072, ref_eig_ratios=ee, seed=cfg.seed + 3
                )
                et = teacher.solve_queries(
                    eb.voxel_coords, ep, voxel_pitch=ep_pitch, tau=ep_tau,
                    ref_normals=en, ref_eig_ratios=ee, tree=etree,
                )
                pools.append((eb, et, ep_tau))
                if eb.num_blocks >= 8:
                    pools.append((*_aggregate_block_pool(eb, et), ep_tau))

    # Procedural curved/terrain relief regimes (teaches non-planar geometry & noise calibration)
    if len(pts) >= 2000:
        for p_idx, (sp_pitch, sp_noise) in enumerate(((0.06, 0.06), (0.05, 0.10))):
            s_xy = rng.uniform(-5.0, 5.0, size=(7000, 2)).astype(np.float32)
            s_z = (
                0.80 * np.sin(1.5 * s_xy[:, 0] + 0.3 * p_idx) * np.cos(1.2 * s_xy[:, 1] - 0.2)
                + 0.25 * np.cos(2.3 * s_xy[:, 0] - 1.8 * s_xy[:, 1])
                + rng.normal(0.0, sp_noise, size=7000)
            ).astype(np.float32)
            sp_pts = np.column_stack([s_xy, s_z]).astype(np.float32)
            sp_n, sp_e = teacher.estimate_normals_and_pca(sp_pts)
            sp_tree = cKDTree(sp_pts)
            sp_tau = cfg.tau_sdf_mult * sp_pitch
            sp_b = extract_sparse_voxel_tokens(
                sp_pts, voxel_pitch=sp_pitch, max_tokens=3072, ref_eig_ratios=sp_e, seed=cfg.seed + 7 + p_idx
            )
            sp_t = teacher.solve_queries(
                sp_b.voxel_coords, sp_pts, voxel_pitch=sp_pitch, tau=sp_tau,
                ref_normals=sp_n, ref_eig_ratios=sp_e, tree=sp_tree,
            )
            pools.append((sp_b, sp_t, sp_tau))
            if sp_b.num_blocks >= 8:
                pools.append((*_aggregate_block_pool(sp_b, sp_t), sp_tau))

    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    student = BauhiniaStudentNet.from_config(
        cfg,
        quantize_4bit=quantize_4bit,
        device=dev,
        dtype=torch.bfloat16 if dev == "cuda" else torch.float32,
    )
    head_params = [
        p
        for n, p in student.named_parameters()
        if p.requires_grad and ("head" in n or "feat_proj" in n or "coord_proj" in n)
    ]
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in student.parameters() if p.requires_grad and id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr, "base_lr": lr},
            {"params": head_params, "lr": lr * 2.0, "base_lr": lr * 2.0},
        ],
        weight_decay=1e-4,
    )

    history: List[Dict[str, float]] = []
    warmup_steps = max(2, min(6, steps // 5))

    for step in range(steps):
        if step < warmup_steps:
            lr_mult = float(step + 1) / float(warmup_steps)
        else:
            prog = float(step - warmup_steps) / float(max(1, steps - warmup_steps))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        b_data, t_tgt, step_tau = pools[step % len(pools)]
        n_tokens = b_data.features.shape[0]
        if n_tokens > tokens_per_batch:
            start = int(rng.integers(0, n_tokens - tokens_per_batch + 1))
            idx_sel = np.arange(start, start + tokens_per_batch)
        else:
            idx_sel = np.arange(n_tokens)

        f_np = b_data.features[idx_sel].copy()
        c_np = b_data.norm_coords[idx_sel].copy()
        n_np = t_tgt.normal_target[idx_sel].copy()
        # Continuous Z-axis SO(2) rotation + XY mirror augmentation (handles arbitrary Manhattan angles)
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        ct, st = float(np.cos(theta)), float(np.sin(theta))
        rot2 = np.array([[ct, st], [-st, ct]], dtype=np.float32)
        c_np[:, :2] = c_np[:, :2] @ rot2
        f_np[:, 2:4] = f_np[:, 2:4] @ rot2
        n_np[:, :2] = n_np[:, :2] @ rot2
        if rng.random() < 0.5:
            c_np[:, 0] *= -1.0
            f_np[:, 2] *= -1.0
            n_np[:, 0] *= -1.0

        feats_t = torch.from_numpy(f_np).unsqueeze(0)
        coords_t = torch.from_numpy(c_np).unsqueeze(0)
        step_target = TeacherTarget(
            occ_target=t_tgt.occ_target[idx_sel],
            sdf_target=t_tgt.sdf_target[idx_sel],
            normal_target=n_np,
            sem_logits_target=t_tgt.sem_logits_target[idx_sel],
        )
        stats = distill_step(
            student,
            feats_t,
            coords_t,
            step_target,
            optimizer=optimizer,
            tau=step_tau,
            grad_clip=0.5,
        )
        stats["step"] = step
        history.append(stats)

    # Post-training Platt/logistic confidence calibration on rotated multi-dataset block pools
    blk_val_pools = [(b, t, st) for (b, t, st) in pools if b.features.shape[0] == b.num_blocks and b.num_blocks >= 8]
    calib_stats = _calibrate_confidence_heads(student, blk_val_pools, dev, rng) if blk_val_pools else {}

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        if dev == "cuda"
        else 0.0
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / "lora_checkpoint.pt"
    student.save_lora_checkpoint(
        ckpt_path,
        extra_meta={"tau": tau, "voxel_pitch": pitch, "steps": steps},
    )
    ckpt_size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)

    metrics = {
        "model_variant": cfg.name,
        "quantize_4bit": quantize_4bit,
        "device": dev,
        "logical_param_count": student.logical_param_count(),
        "trainable_param_count": student.trainable_param_count(),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "checkpoint_size_mb": round(ckpt_size_mb, 2),
        "steps": steps,
        "initial_loss": history[0]["loss_total"] if history else None,
        "final_loss": history[-1]["loss_total"] if history else None,
        "initial_sdf_mae": history[0]["sdf_mae"] if history else None,
        "final_sdf_mae": history[-1]["sdf_mae"] if history else None,
        "initial_sdf_mae_norm": history[0]["sdf_mae_norm"] if history else None,
        "final_sdf_mae_norm": history[-1]["sdf_mae_norm"] if history else None,
        "wall_time_s": round(time.perf_counter() - t0, 3),
        "platt_calibration": calib_stats,
        "history": history,
    }
    (out_path / "distill_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    summary = run_distillation()
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
