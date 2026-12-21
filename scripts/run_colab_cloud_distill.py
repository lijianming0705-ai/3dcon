#!/usr/bin/env python3
r"""
Google Colab Cloud GPU 4B Collaborative Distillation Orchestrator (`google-colab-cli`).

Workflow:
1. Locally extracts canonicalized multi-regime sparse voxel + Teacher target pools from real scans
   (`office_sub`, `scan_test`, `site_opt`, plus 25% sparse "Fanghenshao" and curved relief pools)
   into a compact compressed NPZ (`D:\Dev\3dcon\.cache\colab_job\colab_train_pools.npz`).
2. Bundles `src/distill_4b/*.py` and a remote training/benchmark entrypoint (`colab_remote_train.py`),
   uploads both to an active Google Colab cloud GPU session via `colab upload`.
3. Executes real ~3.88B INT4+LoRA multi-exit distillation (`portable_cpu_init=True`) + Platt
   confidence calibration + warmed cloud-side speculative draft-verify timing on the Colab GPU.
4. Downloads the portable `<60 MB` LoRA+heads checkpoint to
   `D:\Dev\3dcon\.cache\checkpoints\colab_bauhinia_4b_lora.pt` and saves cloud metrics to
   `D:\Dev\3dcon\outputs\benchmarks\colab_cloud_distill.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import ensure_d_cache_env  # noqa: E402

ensure_d_cache_env()

import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from src.distill_4b import ModelConfig, TeacherKernelSolver  # noqa: E402
from src.distill_4b.train_distill import (  # noqa: E402
    SparseBlockBatch,
    TeacherTarget,
    _aggregate_block_pool,
    extract_sparse_voxel_tokens,
    load_las_points,
)


DEFAULT_COLAB_BIN = PROJECT_ROOT / ".cache" / "bin" / "colab.exe"
JOB_CACHE_DIR = PROJECT_ROOT / ".cache" / "colab_job"
CHECKPOINT_OUT = PROJECT_ROOT / ".cache" / "checkpoints" / "colab_bauhinia_4b_lora.pt"
METRICS_OUT = PROJECT_ROOT / "outputs" / "benchmarks" / "colab_cloud_distill.json"


REMOTE_TRAIN_SCRIPT = r'''#!/usr/bin/env python3
"""Remote Google Colab GPU 4B Distillation & Speculative Draft-Verify Runner."""

from __future__ import annotations

import json
import math
import os
import platform
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

JOB_DIR = Path("/content/bauhinia_job")
SRC_ROOT = JOB_DIR / "repo"
SRC_ROOT.mkdir(parents=True, exist_ok=True)

bundle_tar = JOB_DIR / "bauhinia_distill_bundle.tar.gz"
with tarfile.open(bundle_tar, "r:gz") as tf:
    tf.extractall(SRC_ROOT, filter="data")

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from src.distill_4b.config import ModelConfig
from src.distill_4b.student_net import BauhiniaStudentNet
from src.distill_4b.teacher_solver import TeacherKernelSolver, TeacherTarget
from src.distill_4b.train_distill import (
    SparseBlockBatch,
    _calibrate_confidence_heads,
    distill_step,
)

STEPS = int(os.environ.get("BAUHINIA_COLAB_STEPS", "300"))
TOKENS_PER_BATCH = int(os.environ.get("BAUHINIA_COLAB_BATCH_TOKENS", "1536"))
LR = float(os.environ.get("BAUHINIA_COLAB_LR", "3.0e-4"))

assert torch.cuda.is_available(), "Google Colab GPU runtime is required (CUDA unavailable)"
dev = "cuda"
props = torch.cuda.get_device_properties(0)
gpu_name = props.name
total_vram_gb = round(props.total_memory / (1024.0 ** 3), 2)
use_bf16 = bool(torch.cuda.is_bf16_supported())
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

print(
    f"[Colab-4B] Host={platform.platform()} | PyTorch={torch.__version__} | "
    f"CUDA={torch.version.cuda} | GPU={gpu_name} ({total_vram_gb} GB) | dtype={amp_dtype}",
    flush=True,
)

cfg = ModelConfig.bauhinia_4b_spec()
cfg.portable_cpu_init = True

# 1. Exact meta-device parameter assertion
with torch.device("meta"):
    _meta_m = BauhiniaStudentNet(cfg)
    meta_numel = int(sum(p.numel() for p in _meta_m.parameters()))
    del _meta_m
assert 3.6e9 <= meta_numel <= 4.05e9, f"4B meta param count out of range: {meta_numel}"
print(f"[Colab-4B] Verified meta parameter count: {meta_numel:,} ({meta_numel / 1e9:.4f}B)", flush=True)

# 2. Load precomputed real-scan multi-regime pools
npz_path = JOB_DIR / "colab_train_pools.npz"
data = np.load(npz_path, allow_pickle=False)
n_pools = int(data["num_pools"])
pools = []
for i in range(n_pools):
    b = SparseBlockBatch(
        voxel_coords=data[f"p{i}_voxel_coords"].astype(np.float32),
        norm_coords=data[f"p{i}_norm_coords"].astype(np.float32),
        features=data[f"p{i}_features"].astype(np.float32),
        block_ids=data[f"p{i}_block_ids"].astype(np.int32),
        ijk=data[f"p{i}_ijk"].astype(np.int32),
        grid_origin=data[f"p{i}_grid_origin"].astype(np.float32),
        voxel_pitch=float(data[f"p{i}_voxel_pitch"]),
        num_blocks=int(data[f"p{i}_num_blocks"]),
        block_grid_dim=int(data[f"p{i}_block_grid_dim"]),
    )
    t = TeacherTarget(
        occ_target=data[f"p{i}_occ"].astype(np.float32),
        sdf_target=data[f"p{i}_sdf"].astype(np.float32),
        normal_target=data[f"p{i}_normal"].astype(np.float32),
        sem_logits_target=data[f"p{i}_sem"].astype(np.float32),
    )
    tau = float(data[f"p{i}_tau"])
    pools.append((b, t, tau))

print(f"[Colab-4B] Loaded {len(pools)} multi-regime real-scan pools from {npz_path.name}", flush=True)

# 3. Materialize portable INT4 + LoRA 4B student on Colab GPU
t_init0 = time.perf_counter()
torch.cuda.reset_peak_memory_stats()
torch.manual_seed(cfg.seed)
torch.cuda.manual_seed_all(cfg.seed)

student = BauhiniaStudentNet.from_config(
    cfg,
    quantize_4bit=True,
    device=dev,
    dtype=amp_dtype,
)
init_time_s = round(time.perf_counter() - t_init0, 3)
logical_params = int(student.logical_param_count())
trainable_params = int(student.trainable_param_count())
print(
    f"[Colab-4B] Materialized {cfg.name} (portable_cpu_init=True) in {init_time_s:.2f}s | "
    f"logical={logical_params:,} | trainable={trainable_params:,}",
    flush=True,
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
        {"params": backbone_params, "lr": LR, "base_lr": LR},
        {"params": head_params, "lr": LR * 2.0, "base_lr": LR * 2.0},
    ],
    weight_decay=1e-4,
)

rng = np.random.default_rng(cfg.seed)
history = []
warmup_steps = max(2, min(6, STEPS // 5))
t_train0 = time.perf_counter()

for step in range(STEPS):
    if step < warmup_steps:
        lr_mult = float(step + 1) / float(warmup_steps)
    else:
        prog = float(step - warmup_steps) / float(max(1, STEPS - warmup_steps))
        lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    for pg in optimizer.param_groups:
        pg["lr"] = pg["base_lr"] * lr_mult

    b_data, t_tgt, step_tau = pools[step % len(pools)]
    n_tokens = b_data.features.shape[0]
    if n_tokens > TOKENS_PER_BATCH:
        start = int(rng.integers(0, n_tokens - TOKENS_PER_BATCH + 1))
        idx_sel = np.arange(start, start + TOKENS_PER_BATCH)
    else:
        idx_sel = np.arange(n_tokens)

    f_np = b_data.features[idx_sel].copy()
    c_np = b_data.norm_coords[idx_sel].copy()
    n_np = t_tgt.normal_target[idx_sel].copy()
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
    if step in (0, 49, 99, 149, 199, 249, 299, STEPS - 1) or (step + 1) % 50 == 0:
        print(
            f"  [step {step+1:3d}/{STEPS}] loss={stats['loss_total']:.4f} | "
            f"sdf_mae_norm={stats['sdf_mae_norm']:.4f} | elapsed={time.perf_counter()-t_train0:.1f}s",
            flush=True,
        )

train_wall_s = round(time.perf_counter() - t_train0, 3)

# 4. Platt confidence calibration on rotated multi-dataset block pools
blk_val_pools = [
    (b, t, st) for (b, t, st) in pools if b.features.shape[0] == b.num_blocks and b.num_blocks >= 8
]
calib_stats = _calibrate_confidence_heads(student, blk_val_pools, dev, rng) if blk_val_pools else {}
peak_vram_mb = round(float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)), 2)

ckpt_path = JOB_DIR / "lora_checkpoint.pt"
student.save_lora_checkpoint(
    ckpt_path,
    extra_meta={
        "source": "google_colab_cloud_gpu",
        "gpu_name": gpu_name,
        "total_vram_gb": total_vram_gb,
        "torch_version": torch.__version__,
        "cuda_version": str(torch.version.cuda),
        "amp_dtype": str(amp_dtype),
        "steps": STEPS,
        "platt_calibration": calib_stats,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    },
)
ckpt_size_mb = round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 2)
print(
    f"[Colab-4B] Training finished in {train_wall_s:.2f}s | Peak VRAM={peak_vram_mb:.2f} MB | "
    f"Loss {history[0]['loss_total']:.4f} -> {history[-1]['loss_total']:.4f} | "
    f"SDF MAE(norm) {history[0]['sdf_mae_norm']:.4f} -> {history[-1]['sdf_mae_norm']:.4f} | "
    f"Platt={calib_stats} | Ckpt={ckpt_size_mb:.2f} MB",
    flush=True,
)

# 5. Cloud-side warmed speculative draft-verify benchmark on office_sub & scan_test strided clouds
from src.distill_4b.speculative_collab import CollaborativeReconstructor

student.eval()
cached_blocks = student.prepare_fast_inference()
print(f"[Colab-4B] Fast-inference cached {cached_blocks}/{cfg.depth} blocks on {gpu_name}", flush=True)

collab = CollaborativeReconstructor(
    student=student,
    teacher=TeacherKernelSolver(),
    cfg=cfg,
    quantize_4bit=True,
    device=dev,
)
cloud_eval = {}
for ds_key in ("eval_office_sub", "eval_scan_test"):
    if f"{ds_key}_pts" not in data:
        continue
    e_pts = data[f"{ds_key}_pts"].astype(np.float32)
    e_rgb = data[f"{ds_key}_rgb"].astype(np.uint8)
    e_pitch = float(data[f"{ds_key}_pitch"])
    # Warm up both teacher and student paths equally
    _ = collab.reconstruct(e_pts[:8000], rgb=e_rgb[:8000], voxel_pitch=e_pitch, mode="teacher_only")
    _ = collab.reconstruct(e_pts[:8000], rgb=e_rgb[:8000], voxel_pitch=e_pitch, mode="collab")
    torch.cuda.synchronize()
    res_t = collab.reconstruct(e_pts, rgb=e_rgb, voxel_pitch=e_pitch, mode="teacher_only")
    torch.cuda.synchronize()
    res_c = collab.reconstruct(e_pts, rgb=e_rgb, voxel_pitch=e_pitch, mode="collab")
    torch.cuda.synchronize()
    speedup = float(res_t.wall_time_s / max(res_c.wall_time_s, 1e-6))
    sdf_mae_vs_t = float(np.mean(np.abs(res_c.sdf - res_t.sdf)))
    n_cos_vs_t = float(np.mean(np.clip(np.sum(res_c.normals * res_t.normals, axis=1), -1.0, 1.0)))
    ds_name = ds_key.replace("eval_", "")
    cloud_eval[ds_name] = {
        "points": int(len(e_pts)),
        "voxel_pitch_m": round(e_pitch, 4),
        "teacher_wall_time_s": round(float(res_t.wall_time_s), 4),
        "collab_wall_time_s": round(float(res_c.wall_time_s), 4),
        "field_speedup": round(speedup, 3),
        "teacher_ratio": round(float(res_c.teacher_ratio), 4),
        "accepted_blocks": int(res_c.accepted_blocks),
        "total_blocks": int(res_c.total_blocks),
        "sdf_mae_vs_teacher": round(sdf_mae_vs_t, 5),
        "normal_cosine_vs_teacher": round(n_cos_vs_t, 4),
    }
    print(f"  [Colab-Eval {ds_name}] {json.dumps(cloud_eval[ds_name])}", flush=True)

student.release_fast_inference()

metrics = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "execution_env": {
        "platform": platform.platform(),
        "gpu_name": gpu_name,
        "total_vram_gb": total_vram_gb,
        "torch_version": torch.__version__,
        "cuda_version": str(torch.version.cuda),
        "amp_dtype": str(amp_dtype),
        "cached_fast_inference_blocks": int(cached_blocks),
    },
    "distillation": {
        "model_variant": cfg.name,
        "portable_cpu_init": True,
        "quantize_4bit": True,
        "meta_param_count": meta_numel,
        "logical_param_count": logical_params,
        "trainable_param_count": trainable_params,
        "num_training_pools": len(pools),
        "steps": STEPS,
        "tokens_per_batch": TOKENS_PER_BATCH,
        "init_time_s": init_time_s,
        "train_wall_time_s": train_wall_s,
        "peak_vram_mb": peak_vram_mb,
        "checkpoint_size_mb": ckpt_size_mb,
        "initial_loss": round(float(history[0]["loss_total"]), 4),
        "final_loss": round(float(history[-1]["loss_total"]), 4),
        "initial_sdf_mae": round(float(history[0]["sdf_mae"]), 5),
        "final_sdf_mae": round(float(history[-1]["sdf_mae"]), 5),
        "initial_sdf_mae_norm": round(float(history[0]["sdf_mae_norm"]), 4),
        "final_sdf_mae_norm": round(float(history[-1]["sdf_mae_norm"]), 4),
        "platt_calibration": {k: [float(v[0]), float(v[1])] for k, v in calib_stats.items()},
    },
    "colab_cloud_speculative_eval": cloud_eval,
}
out_json = JOB_DIR / "colab_distill_metrics.json"
out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(f"[Colab-4B] Saved metrics -> {out_json}", flush=True)
'''


def prepare_pools_and_bundle(job_dir: Path) -> Tuple[Path, Path]:
    """Extract multi-regime real-scan token/teacher pools locally & bundle src/distill_4b."""
    job_dir.mkdir(parents=True, exist_ok=True)
    cfg = ModelConfig.bauhinia_4b_spec()
    teacher = TeacherKernelSolver()
    rng = np.random.default_rng(cfg.seed)

    las_office = Path(r"D:\Dev\python\manifold_scan2cad\02_office_sub.las")
    las_scan = Path(r"D:\Dev\python\manifold_scan2cad\test.las")
    las_site = Path(r"D:\Dev\pointcloud\opt.las")

    pts, rgb = load_las_points(las_office, max_points=200_000)
    pts = pts - pts.mean(axis=0, keepdims=True)
    pitch = 0.05
    tau = cfg.tau_sdf_mult * pitch
    ref_normals, ref_eigs = teacher.estimate_normals_and_pca(pts)
    tree = cKDTree(pts)

    pools: List[Tuple[SparseBlockBatch, TeacherTarget, float]] = []

    # 1. Dense indoor office_sub
    b_dense = extract_sparse_voxel_tokens(
        pts, rgb=rgb, voxel_pitch=pitch, max_tokens=12288, ref_eig_ratios=ref_eigs, seed=cfg.seed
    )
    t_dense = teacher.solve_queries(
        b_dense.voxel_coords, pts, voxel_pitch=pitch, tau=tau,
        ref_normals=ref_normals, ref_eig_ratios=ref_eigs, tree=tree,
    )
    pools.append((b_dense, t_dense, tau))
    if b_dense.num_blocks >= 8:
        pools.append((*_aggregate_block_pool(b_dense, t_dense), tau))

    # 2. Fine-stride office_sub (matches 100k canonical adaptive pitch ~0.039m)
    pts_s = pts[::2]
    rgb_s = rgb[::2] if rgb is not None else None
    p_fine = 0.78 * pitch
    tau_fine = cfg.tau_sdf_mult * p_fine
    b_fine = extract_sparse_voxel_tokens(
        pts_s, rgb=rgb_s, voxel_pitch=p_fine, max_tokens=12288, ref_eig_ratios=ref_eigs[::2], seed=cfg.seed + 5
    )
    t_fine = teacher.solve_queries(
        b_fine.voxel_coords, pts_s, voxel_pitch=p_fine, tau=tau_fine,
        ref_normals=ref_normals[::2], ref_eig_ratios=ref_eigs[::2],
    )
    pools.append((b_fine, t_fine, tau_fine))
    if b_fine.num_blocks >= 8:
        pools.append((*_aggregate_block_pool(b_fine, t_fine), tau_fine))

    # 3. 25%-sparse "Fanghenshao" office_sub against dense teacher
    sp_idx = np.sort(rng.choice(len(pts), size=len(pts) // 4, replace=False))
    b_sp = extract_sparse_voxel_tokens(
        pts[sp_idx], rgb=rgb[sp_idx] if rgb is not None else None,
        voxel_pitch=pitch * 1.25, max_tokens=4096, ref_eig_ratios=ref_eigs[sp_idx], seed=cfg.seed + 1,
    )
    t_sp = teacher.solve_queries(
        b_sp.voxel_coords, pts, voxel_pitch=pitch * 1.25, tau=tau * 1.25,
        ref_normals=ref_normals, ref_eig_ratios=ref_eigs, tree=tree,
    )
    pools.append((b_sp, t_sp, tau * 1.25))
    if b_sp.num_blocks >= 8:
        pools.append((*_aggregate_block_pool(b_sp, t_sp), tau * 1.25))

    # 4. Coarse 2.5x scale office_sub
    b_coarse = extract_sparse_voxel_tokens(
        pts, rgb=rgb, voxel_pitch=pitch * 2.5, max_tokens=3072, ref_eig_ratios=ref_eigs, seed=cfg.seed + 2
    )
    t_coarse = teacher.solve_queries(
        b_coarse.voxel_coords, pts, voxel_pitch=pitch * 2.5, tau=tau * 2.5,
        ref_normals=ref_normals, ref_eig_ratios=ref_eigs, tree=tree,
    )
    pools.append((b_coarse, t_coarse, tau * 2.5))
    if b_coarse.num_blocks >= 8:
        pools.append((*_aggregate_block_pool(b_coarse, t_coarse), tau * 2.5))

    # 5. Real corridor (scan_test) & macro outdoor (site_opt) patches
    eval_clouds: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {
        "eval_office_sub": (
            pts[::4].astype(np.float32),
            (rgb[::4] if rgb is not None else np.full((len(pts[::4]), 3), 180, dtype=np.uint8)).astype(np.uint8),
            0.05,
        )
    }
    for extra_las in (las_scan, las_site):
        if not extra_las.exists():
            continue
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
        if extra_las == las_scan:
            eval_clouds["eval_scan_test"] = (
                ep[::2].astype(np.float32),
                (er[::2] if er is not None else np.full((len(ep[::2]), 3), 180, dtype=np.uint8)).astype(np.uint8),
                0.12,
            )

    # 6. Curved / noisy terrain relief pools (prevents over-confident gating on rough surfaces)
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

    arrays: Dict[str, Any] = {"num_pools": np.array(len(pools), dtype=np.int32)}
    for i, (b, t, tau_val) in enumerate(pools):
        arrays[f"p{i}_voxel_coords"] = b.voxel_coords.astype(np.float32)
        arrays[f"p{i}_norm_coords"] = b.norm_coords.astype(np.float32)
        arrays[f"p{i}_features"] = b.features.astype(np.float32)
        arrays[f"p{i}_block_ids"] = b.block_ids.astype(np.int32)
        arrays[f"p{i}_ijk"] = b.ijk.astype(np.int32)
        arrays[f"p{i}_grid_origin"] = b.grid_origin.astype(np.float32)
        arrays[f"p{i}_voxel_pitch"] = np.array(b.voxel_pitch, dtype=np.float32)
        arrays[f"p{i}_num_blocks"] = np.array(b.num_blocks, dtype=np.int32)
        arrays[f"p{i}_block_grid_dim"] = np.array(b.block_grid_dim, dtype=np.int32)
        arrays[f"p{i}_occ"] = t.occ_target.astype(np.float32)
        arrays[f"p{i}_sdf"] = t.sdf_target.astype(np.float32)
        arrays[f"p{i}_normal"] = t.normal_target.astype(np.float32)
        arrays[f"p{i}_sem"] = t.sem_logits_target.astype(np.float32)
        arrays[f"p{i}_tau"] = np.array(tau_val, dtype=np.float32)

    for k, (ep, er, epitch) in eval_clouds.items():
        arrays[f"{k}_pts"] = ep
        arrays[f"{k}_rgb"] = er
        arrays[f"{k}_pitch"] = np.array(epitch, dtype=np.float32)

    npz_path = job_dir / "colab_train_pools.npz"
    np.savez_compressed(npz_path, **arrays)

    # Bundle src/__init__.py + src/distill_4b/*.py
    bundle_tar = job_dir / "bauhinia_distill_bundle.tar.gz"
    with tarfile.open(bundle_tar, "w:gz") as tf:
        tf.add(PROJECT_ROOT / "src" / "__init__.py", arcname="src/__init__.py")
        for pyf in sorted((PROJECT_ROOT / "src" / "distill_4b").glob("*.py")):
            tf.add(pyf, arcname=f"src/distill_4b/{pyf.name}")

    remote_script_path = job_dir / "colab_remote_train.py"
    remote_script_path.write_text(REMOTE_TRAIN_SCRIPT, encoding="utf-8")

    print(
        f"[Prepare] Built {len(pools)} pools -> {npz_path} ({npz_path.stat().st_size / (1024**2):.2f} MB) | "
        f"Bundle -> {bundle_tar} ({bundle_tar.stat().st_size / 1024:.1f} KB)",
        flush=True,
    )
    return npz_path, bundle_tar


def _run_colab(colab_bin: Path, args: List[str]) -> None:
    cmd = [str(colab_bin), *args]
    print(f"[Colab-CLI] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Bauhinia-4B distillation on live Google Colab GPU via colab CLI")
    ap.add_argument("--session", "-s", default="bauhinia4b", help="Active Google Colab CLI session name")
    ap.add_argument("--colab-bin", type=Path, default=DEFAULT_COLAB_BIN)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-tokens", type=int, default=1536)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--skip-prepare", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if not args.skip_prepare:
        npz_path, bundle_tar = prepare_pools_and_bundle(JOB_CACHE_DIR)
    else:
        npz_path = JOB_CACHE_DIR / "colab_train_pools.npz"
        bundle_tar = JOB_CACHE_DIR / "bauhinia_distill_bundle.tar.gz"
    remote_script_path = JOB_CACHE_DIR / "colab_remote_train.py"

    if args.prepare_only:
        return

    # 1. Prepare remote folder & upload artifacts
    subprocess.run(
        [str(args.colab_bin), "exec", "-s", args.session, "--timeout", "120"],
        input="import os; os.makedirs('/content/bauhinia_job', exist_ok=True); print('ready /content/bauhinia_job')\n",
        text=True,
        check=True,
    )
    _run_colab(args.colab_bin, ["upload", "-s", args.session, str(bundle_tar), "/content/bauhinia_job/bauhinia_distill_bundle.tar.gz"])
    _run_colab(args.colab_bin, ["upload", "-s", args.session, str(npz_path), "/content/bauhinia_job/colab_train_pools.npz"])

    # 2. Execute real 4B distillation on remote Colab cloud GPU
    _run_colab(
        args.colab_bin,
        [
            "exec",
            "-s",
            args.session,
            "-f",
            str(remote_script_path),
            "--timeout",
            "0",
            "--env",
            f"BAUHINIA_COLAB_STEPS={args.steps}",
            "--env",
            f"BAUHINIA_COLAB_BATCH_TOKENS={args.batch_tokens}",
            "--env",
            f"BAUHINIA_COLAB_LR={args.lr}",
        ],
    )

    # 3. Download portable checkpoint & metrics JSON
    CHECKPOINT_OUT.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    _run_colab(args.colab_bin, ["download", "-s", args.session, "/content/bauhinia_job/lora_checkpoint.pt", str(CHECKPOINT_OUT)])
    _run_colab(args.colab_bin, ["download", "-s", args.session, "/content/bauhinia_job/colab_distill_metrics.json", str(METRICS_OUT)])

    # Record end-to-end orchestrator metadata
    ver_out = subprocess.run([str(args.colab_bin), "version"], capture_output=True, text=True, check=False)
    cli_ver = ver_out.stdout.strip().replace("Version:", "").strip() or "0.8.1"
    m = json.loads(METRICS_OUT.read_text(encoding="utf-8"))
    m["orchestrator_meta"] = {
        "colab_cli_version": cli_ver,
        "session_name": args.session,
        "train_pools_npz_mb": round(npz_path.stat().st_size / (1024.0 ** 2), 2) if npz_path.exists() else None,
        "local_checkpoint_path": str(CHECKPOINT_OUT),
        "downloaded_checkpoint_mb": round(CHECKPOINT_OUT.stat().st_size / (1024.0 ** 2), 2),
        "orchestrator_wall_time_s": round(time.perf_counter() - t0, 3),
        "saved_utc": datetime.now(timezone.utc).isoformat(),
    }
    METRICS_OUT.write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(f"[Done] Downloaded Colab 4B checkpoint ({m['orchestrator_meta']['downloaded_checkpoint_mb']} MB) & metrics -> {METRICS_OUT}")


if __name__ == "__main__":
    main()
