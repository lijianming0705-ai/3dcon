#!/usr/bin/env python3
r"""
Cross-Platform Evaluation of Google Colab Cloud-Distilled Bauhinia-4B Checkpoint.

Loads `D:\Dev\3dcon\.cache\checkpoints\colab_bauhinia_4b_lora.pt` (distilled on a live
Google Colab cloud GPU with `portable_cpu_init=True`) into `CollaborativeReconstructor`
and `BauhiniaSelfEnhancer` (`max_iters=3`) locally on RTX 5090 D v2, runs unconfounded
`t=0` vs `Teacher-Only (t=0)` and `enh3` evaluations across `office_sub`, `scan_test`,
and `site_opt`, executes full Blender 5.3.1 GTA 5-Pillar + MANIFOLD 3MF audit on
`office_sub`, and merges all verified numbers into `outputs/benchmarks/colab_cloud_distill.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import (  # noqa: E402
    adaptive_voxel_pitch,
    canonicalize_pointcloud,
    ensure_d_cache_env,
    evaluate_reconstruction,
    get_peak_rss_bytes,
    stream_pointcloud,
)

ensure_d_cache_env()

import torch  # noqa: E402
from src.bauhinia_recon import BauhiniaSelfEnhancer  # noqa: E402
from src.distill_4b import CollaborativeReconstructor  # noqa: E402
from scripts.run_end_to_end import run_end_to_end  # noqa: E402


DATASETS: dict[str, dict[str, Any]] = {
    "office_sub": {
        "path": Path(r"D:\Dev\python\manifold_scan2cad\02_office_sub.las"),
        "stream_max_points": 500_000,
        "work_max_points": 100_000,
    },
    "scan_test": {
        "path": Path(r"D:\Dev\python\manifold_scan2cad\test.las"),
        "stream_max_points": 500_000,
        "work_max_points": 100_000,
    },
    "site_opt": {
        "path": Path(r"D:\Dev\pointcloud\opt.las"),
        "stream_max_points": 500_000,
        "work_max_points": 100_000,
    },
}


def _cap_points(pts: np.ndarray, rgb: np.ndarray, max_n: int) -> tuple[np.ndarray, np.ndarray]:
    if len(pts) <= max_n:
        return pts, rgb
    idx = np.linspace(0, len(pts) - 1, max_n, dtype=np.int64)
    return np.ascontiguousarray(pts[idx]), np.ascontiguousarray(rgb[idx])


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Colab-distilled Bauhinia-4B checkpoint locally")
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / ".cache" / "checkpoints" / "colab_bauhinia_4b_lora.pt",
    )
    ap.add_argument(
        "--metrics-json",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "benchmarks" / "colab_cloud_distill.json",
    )
    ap.add_argument(
        "--e2e-out-dir",
        type=Path,
        default=PROJECT_ROOT / ".cache" / "colab_e2e_office_sub",
    )
    ap.add_argument("--max-iters", type=int, default=3)
    ap.add_argument("--skip-blender", action="store_true")
    args = ap.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Missing Colab checkpoint: {args.checkpoint}")

    t_all0 = time.perf_counter()
    collab = CollaborativeReconstructor(
        quantize_4bit=True,
        checkpoint_path=args.checkpoint,
    )
    logical_params = int(collab.student.logical_param_count())
    assert 3.6e9 <= logical_params <= 4.05e9, f"Unexpected logical param count: {logical_params}"
    assert bool(getattr(collab.student.cfg, "portable_cpu_init", False)), "Expected portable_cpu_init=True"
    print(
        f"[Colab-Local-Eval] Loaded {args.checkpoint.name} | logical_params={logical_params:,} | "
        f"portable_cpu_init={collab.student.cfg.portable_cpu_init} | device={collab.device}",
        flush=True,
    )

    # Equal warmup on office_sub slice before timing
    pts_w, rgb_w = stream_pointcloud(DATASETS["office_sub"]["path"], max_points=10_000)
    pts_wc, rgb_wc, _ = canonicalize_pointcloud(pts_w, rgb_w)
    _ = collab.reconstruct(pts_wc, rgb=rgb_wc, voxel_pitch=0.05, mode="teacher_only", max_tokens=2048)
    _ = collab.reconstruct(pts_wc, rgb=rgb_wc, voxel_pitch=0.05, mode="collab", max_tokens=2048)
    del pts_w, rgb_w, pts_wc, rgb_wc
    gc.collect()

    enhancer = BauhiniaSelfEnhancer(seed=42)
    rows: list[dict[str, Any]] = []

    for ds_name, ds_cfg in DATASETS.items():
        pts_raw, rgb_raw = stream_pointcloud(
            ds_cfg["path"], stride=1, max_range_m=0.0, max_points=ds_cfg["stream_max_points"]
        )
        pts_canon, rgb_canon, _ = canonicalize_pointcloud(pts_raw, rgb_raw)
        pitch, scale_tier = adaptive_voxel_pitch(pts_canon)
        pts_work, rgb_work = _cap_points(pts_canon, rgb_canon, ds_cfg["work_max_points"])

        # 1. Direct field-level speedup & agreement vs Teacher
        sp = collab.benchmark_collab_vs_teacher(pts_work, rgb=rgb_work, voxel_pitch=pitch)

        # 2. Unconfounded Teacher-Only (t=0)
        t_to0 = time.perf_counter()
        f_teacher = collab.reconstruct(pts_work, rgb=rgb_work, voxel_pitch=pitch, mode="teacher_only")
        m_teacher_t0 = enhancer.run(pts_work, rgb=rgb_work, voxel_pitch=pitch, max_iters=1, collab_result=f_teacher)
        t_to_t0 = time.perf_counter() - t_to0
        eval_t0 = evaluate_reconstruction(m_teacher_t0.vertices, m_teacher_t0.faces, pts_canon)

        # 3. Unconfounded Colab-4B Collaborative (t=0)
        t_c0 = time.perf_counter()
        f_colab = collab.reconstruct(pts_work, rgb=rgb_work, voxel_pitch=pitch, mode="collab")
        t_field_c = time.perf_counter() - t_c0
        m_colab_t0 = enhancer.run(pts_work, rgb=rgb_work, voxel_pitch=pitch, max_iters=1, collab_result=f_colab)
        t_c_t0 = time.perf_counter() - t_c0
        eval_c_t0 = evaluate_reconstruction(m_colab_t0.vertices, m_colab_t0.faces, pts_canon)
        f_retention_t0 = float(eval_c_t0["fscore_far"] / max(eval_t0["fscore_far"], 1e-6))

        # 4. 5-Petal Bauhinia ("多路紫金花") Self-Enhancement (max_iters=3) with Colab-4B
        t_enh0 = time.perf_counter()
        m_colab_enh = enhancer.run(
            pts_work, rgb=rgb_work, voxel_pitch=pitch, max_iters=args.max_iters, collab_result=f_colab
        )
        t_c_enh = t_field_c + (time.perf_counter() - t_enh0)
        eval_c_enh = evaluate_reconstruction(m_colab_enh.vertices, m_colab_enh.faces, pts_canon)
        enh_gain_pct = 100.0 * (eval_c_t0["chamfer_l2"] - eval_c_enh["chamfer_l2"]) / max(eval_c_t0["chamfer_l2"], 1e-12)

        row = {
            "dataset": ds_name,
            "scale_tier": scale_tier,
            "voxel_pitch_m": round(float(pitch), 4),
            "field_speedup": round(float(sp["measured_speedup"]), 3),
            "teacher_ratio": round(float(f_colab.teacher_ratio), 4),
            "accepted_blocks": int(f_colab.accepted_blocks),
            "total_blocks": int(f_colab.total_blocks),
            "sdf_mae_vs_teacher": round(float(sp["sdf_mae_vs_teacher"]), 5),
            "normal_cosine_vs_teacher": round(float(sp["normal_cosine_vs_teacher"]), 4),
            "teacher_t0_wall_s": round(float(t_to_t0), 4),
            "colab_t0_wall_s": round(float(t_c_t0), 4),
            "colab_enh3_wall_s": round(float(t_c_enh), 4),
            "t0_fscore_retention": round(f_retention_t0, 4),
            "t0_chamfer_l2": round(float(eval_c_t0["chamfer_l2"]), 6),
            "enh3_chamfer_l2": round(float(eval_c_enh["chamfer_l2"]), 6),
            "enh3_chamfer_l1_cm": round(float(eval_c_enh["chamfer_l1_cm"]), 4),
            "enh3_fscore_near": round(float(eval_c_enh["fscore_near"]), 4),
            "enh3_fscore_mid": round(float(eval_c_enh["fscore_mid"]), 4),
            "enh3_fscore_far": round(float(eval_c_enh["fscore_far"]), 4),
            "enh3_normal_consistency": round(float(eval_c_enh["normal_consistency"]), 4),
            "enh3_cd_l2_gain_pct": round(float(enh_gain_pct), 2),
            "enh3_best_iter": int(m_colab_enh.best_iter),
            "open_boundary_edges": int(eval_c_enh["open_boundary_edges"]),
            "ngon_faces": int(eval_c_enh["ngon_faces"]),
        }
        rows.append(row)
        print(f"  [{ds_name}] {json.dumps(row)}", flush=True)

    # Free GPU memory before running end-to-end Blender 5.3.1 GTA + 3MF audit
    collab.release_fast_inference()
    del collab
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5. Full End-to-End Reconstruction + Headless Blender 5.3.1 GTA 5-Pillar + MANIFOLD 3MF Audit on office_sub
    e2e_summary = run_end_to_end(
        input_path=DATASETS["office_sub"]["path"],
        out_dir=args.e2e_out_dir,
        max_points=300_000,
        mode="collab",
        model_variant="bauhinia_4b_spec",
        checkpoint=args.checkpoint,
        max_iters=args.max_iters,
        export_ifc=False,
        skip_blender=args.skip_blender,
        save_orthos=True,
    )
    gta_rep = e2e_summary.get("gta_pipeline_report") or {}
    gta_audit = gta_rep.get("gta_audit") or {}
    three_mf = gta_rep.get("three_mf_report") or {}
    struct_part = next(
        (p for p in three_mf.get("parts", []) if p.get("name") == "StructureBody"),
        {},
    )

    local_eval_block = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "local_gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "checkpoint_file": args.checkpoint.name,
        "logical_param_count": logical_params,
        "peak_rss_gb": round(get_peak_rss_bytes() / (1024.0 ** 3), 4),
        "total_eval_wall_time_s": round(time.perf_counter() - t_all0, 3),
        "datasets": rows,
        "office_sub_e2e_gta": {
            "gta_passed": bool(gta_audit.get("passed", False)),
            "visual_faces": gta_audit.get("total_faces"),
            "ngon_faces": gta_audit.get("ngon_faces"),
            "alt_d_objects": gta_audit.get("visual_objects"),
            "alt_d_unique_meshes": gta_audit.get("unique_visual_meshes"),
            "alt_d_shared_instances": gta_audit.get("shared_mesh_instances"),
            "ucx_collision_count": gta_audit.get("ucx_collision_count"),
            "print_3mf_body_faces": struct_part.get("faces"),
            "print_3mf_z_min_mm": three_mf.get("z_min_mm"),
            "print_3mf_open_boundary_edges": struct_part.get("open_boundary_edges"),
            "e2e_chamfer_l2": e2e_summary["eval_metrics"]["chamfer_l2"],
            "e2e_fscore_far": e2e_summary["eval_metrics"]["fscore_far"],
            "e2e_open_boundary_edges": e2e_summary["eval_metrics"]["open_boundary_edges"],
            "e2e_wall_time_s": e2e_summary["total_wall_time_s"],
        },
    }

    if args.metrics_json.exists():
        doc = json.loads(args.metrics_json.read_text(encoding="utf-8"))
    else:
        doc = {}
    doc["cross_platform_local_reconstruction"] = local_eval_block
    args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_json.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"[Colab-Local-Eval] Merged results -> {args.metrics_json}", flush=True)


if __name__ == "__main__":
    main()
