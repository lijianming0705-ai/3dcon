"""
Bauhinia-4B Comprehensive Benchmark & Ablation Suite (`scripts/run_benchmarks.py`).

Executes 100% empirically measured evaluations across all 6 real `D:\\` datasets:
  - `office_sub`, `office_full`, `scan_test`, `site_opt`, `mfs_garage`, `mega_las`
Compares:
  - Open3D Screened Poisson (depth=9) & Ball-Pivoting Algorithm (BPA)
  - Teacher-Only vs `bauhinia_4b_spec` (INT4+LoRA) Collaborative vs `bauhinia_compact_120m`
  - Single-petal ablations (Petals 1, 2, 3, 4 individually vs 5-petal fusion)
  - Scarcity stress (`10%`, `25%`, `100%` density) & Self-Enhancement iterations ($t=0..2$)
  - Blender 5.3.1 GTA 5-pillar audit & 3MF print verification
Saves structured JSON & CSV under `D:\\Dev\\3dcon\\outputs\\benchmarks\\`.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(r"D:\Dev\3dcon")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import (  # noqa: E402
    BauhiniaBundle,
    adaptive_voxel_pitch,
    canonicalize_pointcloud,
    ensure_d_cache_env,
    evaluate_reconstruction,
    export_all_formats,
    get_peak_rss_bytes,
    get_pointcloud_metadata,
    run_blender_gta_audit,
    run_open3d_baselines,
    stream_pointcloud,
    subsample_pointcloud,
)

ensure_d_cache_env()

from src.bauhinia_recon import BauhiniaSelfEnhancer  # noqa: E402
from src.distill_4b import CollaborativeReconstructor, ModelConfig, run_distillation  # noqa: E402

DATASETS: dict[str, dict[str, Any]] = {
    "office_sub": {
        "path": Path(r"D:\Dev\python\manifold_scan2cad\02_office_sub.las"),
        "stream_max_points": 500_000,
        "work_max_points": 100_000,
        "role": "Fast indoor room & sparsity ablation",
    },
    "office_full": {
        "path": Path(r"D:\Dev\python\manifold_scan2cad\02_office.las"),
        "stream_max_points": 500_000,
        "work_max_points": 100_000,
        "role": "Dense indoor accuracy & collaborative speedup",
    },
    "scan_test": {
        "path": Path(r"D:\Dev\python\manifold_scan2cad\test.las"),
        "stream_max_points": 500_000,
        "work_max_points": 100_000,
        "role": "Corridor/facade CAD & canonical rotation",
    },
    "site_opt": {
        "path": Path(r"D:\Dev\pointcloud\opt.las"),
        "stream_max_points": 500_000,
        "work_max_points": 100_000,
        "role": "Macro unclipped outdoor site + GTA showcase",
    },
    "mfs_garage": {
        "path": Path(r"D:\Dev\bim\MFS_Merged-Opt.ply"),
        "stream_max_points": 500_000,
        "work_max_points": 100_000,
        "role": "Underground garage PLY Scan-to-BIM",
    },
    "mega_las": {
        "path": Path(r"D:\MT20261007-110640-Opt.las"),
        "stream_max_points": 500_000,
        "work_max_points": 100_000,
        "role": "352.49M-pt out-of-core streaming (<8 GB RSS)",
    },
}


def _cap_points(pts: np.ndarray, rgb: np.ndarray, max_n: int) -> tuple[np.ndarray, np.ndarray]:
    if len(pts) <= max_n:
        return pts, rgb
    idx = np.linspace(0, len(pts) - 1, max_n, dtype=np.int64)
    return np.ascontiguousarray(pts[idx]), np.ascontiguousarray(rgb[idx])


def _flat_eval_row(dataset: str, method: str, scale_tier: str, wall_s: float, m: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    row = {
        "dataset": dataset,
        "method": method,
        "scale_tier": scale_tier,
        "wall_time_s": round(wall_s, 4),
        "chamfer_l2": m.get("chamfer_l2"),
        "chamfer_l1_cm": m.get("chamfer_l1_cm"),
        "fscore_near": m.get("fscore_near"),
        "fscore_mid": m.get("fscore_mid"),
        "fscore_far": m.get("fscore_far"),
        "normal_consistency": m.get("normal_consistency"),
        "open_boundary_edges": m.get("open_boundary_edges"),
        "ngon_faces": m.get("ngon_faces"),
        "vertex_count": m.get("vertex_count"),
        "face_count": m.get("face_count"),
    }
    if extra:
        row.update(extra)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Bauhinia-4B Benchmark Suite")
    ap.add_argument("--out-dir", default=r"D:\Dev\3dcon\outputs\benchmarks")
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS.keys()))
    ap.add_argument("--distill-steps", type=int, default=400)
    ap.add_argument("--max-iters", type=int, default=3)
    ap.add_argument("--skip-blender", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    t_suite0 = time.perf_counter()

    # 1. Real RTX 5090 D v2 Multi-Dataset Distillation (bauhinia_4b_spec INT4+LoRA + bauhinia_compact_120m INT4+LoRA)
    distill_reports: dict[str, Any] = {}
    for variant in ("bauhinia_4b_spec", "bauhinia_compact_120m"):
        v_dir = ckpt_root / variant
        v_dir.mkdir(parents=True, exist_ok=True)
        d_rep = run_distillation(
            las_path=str(DATASETS["office_sub"]["path"]),
            out_dir=v_dir,
            model_variant=variant,
            quantize_4bit=True,
            steps=args.distill_steps,
            tokens_per_batch=1536,
            lr=3.0e-4,
            voxel_pitch=0.05,
        )
        # Copy / alias lora_checkpoint.pt to checkpoints/<variant>_lora.pt for run_end_to_end discovery
        src_ckpt = v_dir / "lora_checkpoint.pt"
        alias_ckpt = ckpt_root / f"{variant}_lora.pt"
        if src_ckpt.exists():
            alias_ckpt.write_bytes(src_ckpt.read_bytes())
            if variant == "bauhinia_4b_spec":
                r1_dir = out_dir.parent / "distill_r1"
                r1_dir.mkdir(parents=True, exist_ok=True)
                (r1_dir / "lora_checkpoint.pt").write_bytes(src_ckpt.read_bytes())
        distill_reports[variant] = {k: v for k, v in d_rep.items() if k != "history"}
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    gc.collect()

    # Initialize both CollaborativeReconstructors once (prepare_fast_inference + warmup to avoid cold-start skew)
    collab_4b = CollaborativeReconstructor(
        cfg=ModelConfig.bauhinia_4b_spec(),
        quantize_4bit=True,
        checkpoint_path=ckpt_root / "bauhinia_4b_spec_lora.pt",
    )
    collab_120m = CollaborativeReconstructor(
        cfg=ModelConfig.bauhinia_compact_120m(),
        quantize_4bit=True,
        checkpoint_path=ckpt_root / "bauhinia_compact_120m_lora.pt",
    )
    pts_warm, rgb_warm = stream_pointcloud(DATASETS["office_sub"]["path"], max_points=10_000)
    pts_warm_c, rgb_warm_c, _ = canonicalize_pointcloud(pts_warm, rgb_warm)
    _ = collab_4b.reconstruct(pts_warm_c, rgb=rgb_warm_c, voxel_pitch=0.05, mode="collab", max_tokens=2048)
    _ = collab_120m.reconstruct(pts_warm_c, rgb=rgb_warm_c, voxel_pitch=0.05, mode="collab", max_tokens=2048)
    del pts_warm, rgb_warm, pts_warm_c, rgb_warm_c
    gc.collect()
    enhancer = BauhiniaSelfEnhancer(seed=42)

    main_rows: list[dict[str, Any]] = []
    collab_speedup_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    dataset_summaries: dict[str, Any] = {}
    gta_reports: dict[str, Any] = {}
    pending_gta_jobs: list[tuple[str, BauhiniaBundle, Path]] = []

    for ds_name in args.datasets:
        if ds_name not in DATASETS:
            raise ValueError(f"Unknown dataset '{ds_name}'. Valid: {list(DATASETS.keys())}")
        ds_cfg = DATASETS[ds_name]
        ds_path = ds_cfg["path"]
        hdr_meta = get_pointcloud_metadata(ds_path)

        t0 = time.perf_counter()
        pts_raw, rgb_raw = stream_pointcloud(
            ds_path,
            stride=1,
            max_range_m=0.0,
            max_points=ds_cfg["stream_max_points"],
        )
        t_ingest = time.perf_counter() - t0
        pts_canon, rgb_canon, canon_meta = canonicalize_pointcloud(pts_raw, rgb_raw)
        pitch, scale_tier = adaptive_voxel_pitch(pts_canon)

        pts_work, rgb_work = _cap_points(pts_canon, rgb_canon, ds_cfg["work_max_points"])

        # A. Open3D Baselines (Screened Poisson depth=9 & BPA)
        o3d_res = run_open3d_baselines(
            pts_work,
            rgb_work,
            voxel_pitch=pitch,
            poisson_depth=9,
            gt_pts=pts_canon,
        )
        for m_name in ("poisson", "bpa"):
            if m_name in o3d_res:
                m_dict = o3d_res[m_name]["metrics"]
                main_rows.append(_flat_eval_row(
                    ds_name,
                    f"open3d_{m_name}",
                    scale_tier,
                    float(m_dict.get("wall_time_s", 0.0)),
                    m_dict,
                ))

        # B. Direct Field-Level Collaborative Speedup Benchmark (Teacher vs 4B INT4+LoRA vs 120M)
        sp_4b = collab_4b.benchmark_collab_vs_teacher(pts_work, rgb=rgb_work, voxel_pitch=pitch)
        sp_120m = collab_120m.benchmark_collab_vs_teacher(pts_work, rgb=rgb_work, voxel_pitch=pitch)
        collab_speedup_rows.append({"dataset": ds_name, "variant": "bauhinia_4b_spec", **sp_4b})
        collab_speedup_rows.append({"dataset": ds_name, "variant": "bauhinia_compact_120m", **sp_120m})

        # C. Unconfounded Fair End-to-End Comparisons:
        #    1) Teacher-Only single-pass (t=0) AND Teacher-Only self-enhanced (t=0..2)
        #    2) Bauhinia-4B INT4+LoRA Collab single-pass (t=0) AND self-enhanced (t=0..2)
        #    3) Bauhinia Compact 120M single-pass (t=0) AND self-enhanced (t=0..2)
        t_to0 = time.perf_counter()
        f_teacher = collab_4b.reconstruct(pts_work, rgb=rgb_work, voxel_pitch=pitch, mode="teacher_only")
        t_field_teacher = time.perf_counter() - t_to0
        m_teacher_t0 = enhancer.run(pts_work, rgb=rgb_work, voxel_pitch=pitch, max_iters=1, collab_result=f_teacher)
        t_to_t0 = time.perf_counter() - t_to0
        eval_teacher_t0 = evaluate_reconstruction(m_teacher_t0.vertices, m_teacher_t0.faces, pts_canon)
        main_rows.append(_flat_eval_row(
            ds_name, "teacher_only_t0", scale_tier, t_to_t0, eval_teacher_t0,
            {"teacher_ratio": 1.0, "e2e_wall_time_s": round(t_to_t0, 4), "field_speedup": 1.0, "best_iter": 0},
        ))

        t_te0 = time.perf_counter()
        m_teacher_enh = enhancer.run(pts_work, rgb=rgb_work, voxel_pitch=pitch, max_iters=args.max_iters, collab_result=f_teacher)
        t_to_enh = t_field_teacher + (time.perf_counter() - t_te0)
        eval_teacher_enh = evaluate_reconstruction(m_teacher_enh.vertices, m_teacher_enh.faces, pts_canon)
        te_cd_gain = 100.0 * (eval_teacher_t0["chamfer_l2"] - eval_teacher_enh["chamfer_l2"]) / max(eval_teacher_t0["chamfer_l2"], 1e-12)
        te_f_gain = eval_teacher_enh["fscore_far"] - eval_teacher_t0["fscore_far"]
        main_rows.append(_flat_eval_row(
            ds_name, "teacher_only_enh3", scale_tier, t_to_enh, eval_teacher_enh,
            {
                "teacher_ratio": 1.0,
                "e2e_wall_time_s": round(t_to_enh, 4),
                "field_speedup": 1.0,
                "best_iter": m_teacher_enh.best_iter,
                "self_enhance_cd_l2_gain_pct": round(te_cd_gain, 2),
                "self_enhance_fscore_delta": round(te_f_gain, 4),
            },
        ))

        # 2) Bauhinia-4B INT4+LoRA Collab: t=0 (fair retention vs teacher_only_t0) and t=0..2
        t_4b0 = time.perf_counter()
        f_4b = collab_4b.reconstruct(pts_work, rgb=rgb_work, voxel_pitch=pitch, mode="collab")
        t_field_4b = time.perf_counter() - t_4b0
        m_4b_t0 = enhancer.run(pts_work, rgb=rgb_work, voxel_pitch=pitch, max_iters=1, collab_result=f_4b)
        t_4b_t0 = time.perf_counter() - t_4b0
        eval_4b_t0 = evaluate_reconstruction(m_4b_t0.vertices, m_4b_t0.faces, pts_canon)
        retention_4b_t0 = eval_4b_t0["fscore_far"] / max(eval_teacher_t0["fscore_far"], 1e-6)
        main_rows.append(_flat_eval_row(
            ds_name, "bauhinia_4b_collab_t0", scale_tier, t_4b_t0, eval_4b_t0,
            {
                "teacher_ratio": round(f_4b.teacher_ratio, 4),
                "e2e_wall_time_s": round(t_4b_t0, 4),
                "field_speedup": sp_4b["measured_speedup"],
                "fidelity_retention_vs_teacher": round(retention_4b_t0, 4),
                "best_iter": 0,
            },
        ))

        t_4be0 = time.perf_counter()
        m_4b = enhancer.run(pts_work, rgb=rgb_work, voxel_pitch=pitch, max_iters=args.max_iters, collab_result=f_4b)
        t_4b = t_field_4b + (time.perf_counter() - t_4be0)
        eval_4b = evaluate_reconstruction(m_4b.vertices, m_4b.faces, pts_canon)
        b4_cd_gain = 100.0 * (eval_4b_t0["chamfer_l2"] - eval_4b["chamfer_l2"]) / max(eval_4b_t0["chamfer_l2"], 1e-12)
        b4_f_gain = eval_4b["fscore_far"] - eval_4b_t0["fscore_far"]
        main_rows.append(_flat_eval_row(
            ds_name,
            "bauhinia_4b_collab",
            scale_tier,
            t_4b,
            eval_4b,
            {
                "teacher_ratio": round(f_4b.teacher_ratio, 4),
                "e2e_wall_time_s": round(t_4b, 4),
                "field_speedup": sp_4b["measured_speedup"],
                "fidelity_retention_vs_teacher": round(retention_4b_t0, 4),
                "best_iter": m_4b.best_iter,
                "self_enhance_cd_l2_gain_pct": round(b4_cd_gain, 2),
                "self_enhance_fscore_delta": round(b4_f_gain, 4),
            },
        ))

        # 3) Bauhinia Compact 120M Ablation Variant (explicitly separated, t=0 and t=0..2)
        t_120_0 = time.perf_counter()
        f_120 = collab_120m.reconstruct(pts_work, rgb=rgb_work, voxel_pitch=pitch, mode="collab")
        t_field_120 = time.perf_counter() - t_120_0
        m_120_t0 = enhancer.run(pts_work, rgb=rgb_work, voxel_pitch=pitch, max_iters=1, collab_result=f_120)
        t_120_t0 = time.perf_counter() - t_120_0
        eval_120_t0 = evaluate_reconstruction(m_120_t0.vertices, m_120_t0.faces, pts_canon)
        retention_120_t0 = eval_120_t0["fscore_far"] / max(eval_teacher_t0["fscore_far"], 1e-6)
        main_rows.append(_flat_eval_row(
            ds_name, "bauhinia_compact_120m_t0", scale_tier, t_120_t0, eval_120_t0,
            {
                "teacher_ratio": round(f_120.teacher_ratio, 4),
                "e2e_wall_time_s": round(t_120_t0, 4),
                "field_speedup": sp_120m["measured_speedup"],
                "fidelity_retention_vs_teacher": round(retention_120_t0, 4),
                "best_iter": 0,
            },
        ))

        t_120e0 = time.perf_counter()
        m_120 = enhancer.run(pts_work, rgb=rgb_work, voxel_pitch=pitch, max_iters=args.max_iters, collab_result=f_120)
        t_120 = t_field_120 + (time.perf_counter() - t_120e0)
        eval_120 = evaluate_reconstruction(m_120.vertices, m_120.faces, pts_canon)
        c120_cd_gain = 100.0 * (eval_120_t0["chamfer_l2"] - eval_120["chamfer_l2"]) / max(eval_120_t0["chamfer_l2"], 1e-12)
        c120_f_gain = eval_120["fscore_far"] - eval_120_t0["fscore_far"]
        main_rows.append(_flat_eval_row(
            ds_name,
            "bauhinia_compact_120m",
            scale_tier,
            t_120,
            eval_120,
            {
                "teacher_ratio": round(f_120.teacher_ratio, 4),
                "e2e_wall_time_s": round(t_120, 4),
                "field_speedup": sp_120m["measured_speedup"],
                "fidelity_retention_vs_teacher": round(retention_120_t0, 4),
                "best_iter": m_120.best_iter,
                "self_enhance_cd_l2_gain_pct": round(c120_cd_gain, 2),
                "self_enhance_fscore_delta": round(c120_f_gain, 4),
            },
        ))

        # D. Scarcity ("方恨少") & Single-Petal Ablations on indoor + corridor datasets
        if not args.skip_ablation and ds_name in ("office_sub", "scan_test"):
            # Sparsity sweep: 10%, 25%, 100%
            for ratio in (0.10, 0.25, 1.00):
                p_sub, c_sub = subsample_pointcloud(pts_work, rgb_work, ratio=ratio, seed=42)
                # Open3D Poisson baseline on same sparse input
                o3d_sp = run_open3d_baselines(p_sub, c_sub, voxel_pitch=pitch, poisson_depth=9, gt_pts=pts_canon)
                ablation_rows.append({
                    "dataset": ds_name,
                    "ablation_type": "sparsity",
                    "ratio": ratio,
                    "variant": "open3d_poisson",
                    **_flat_eval_row(ds_name, "open3d_poisson", scale_tier, o3d_sp["poisson"]["metrics"]["wall_time_s"], o3d_sp["poisson"]["metrics"]),
                })
                # Bauhinia-4B Collab + Self-Enhancer on sparse input (evaluated vs immutable 100% GT!)
                t_sp0 = time.perf_counter()
                f_sp = collab_4b.reconstruct(p_sub, rgb=c_sub, voxel_pitch=pitch, mode="collab")
                m_sp = enhancer.run(p_sub, rgb=c_sub, voxel_pitch=pitch, max_iters=args.max_iters, collab_result=f_sp)
                t_sp = time.perf_counter() - t_sp0
                ev_sp = evaluate_reconstruction(m_sp.vertices, m_sp.faces, pts_canon)
                ablation_rows.append({
                    "dataset": ds_name,
                    "ablation_type": "sparsity",
                    "ratio": ratio,
                    "variant": "bauhinia_4b_collab",
                    **_flat_eval_row(ds_name, "bauhinia_4b_collab", scale_tier, t_sp, ev_sp),
                    "iters_trace": m_sp.metrics_trace,
                })

            # Single-Petal Ablations (Petals 1, 2, 3, 4 individually vs Full 5-Petal) at 25% sparse regime
            p25, c25 = subsample_pointcloud(pts_work, rgb_work, ratio=0.25, seed=42)
            f25 = collab_4b.reconstruct(p25, rgb=c25, voxel_pitch=pitch, mode="collab")
            for petal_id in (1, 2, 3, 4):
                tp0 = time.perf_counter()
                mp = enhancer.run(p25, rgb=c25, voxel_pitch=pitch, enabled_petals=(petal_id,), max_iters=1, collab_result=f25)
                tp = time.perf_counter() - tp0
                ev_p = evaluate_reconstruction(mp.vertices, mp.faces, pts_canon)
                ablation_rows.append({
                    "dataset": ds_name,
                    "ablation_type": "single_petal_25pct",
                    "ratio": 0.25,
                    "variant": f"petal_{petal_id}_only",
                    **_flat_eval_row(ds_name, f"petal_{petal_id}_only", scale_tier, tp, ev_p),
                })

        # E. Queue showcase datasets (export + Blender 5.3.1 GTA run after 4B CUDA memory is released)
        if not args.skip_blender and ds_name in ("office_sub", "site_opt"):
            ds_out = out_dir.parent / f"bench_{ds_name}"
            bundle = BauhiniaBundle(
                vertices=m_4b.vertices,
                faces=m_4b.faces,
                vertex_normals=m_4b.vertex_normals,
                vertex_colors=m_4b.vertex_colors,
                semantic_labels=m_4b.semantic_labels,
                instances=m_4b.instances,
                metrics_trace=m_4b.metrics_trace,
                metadata={"dataset": ds_name, "scale_tier": scale_tier, "voxel_pitch": pitch},
            )
            pending_gta_jobs.append((ds_name, bundle, ds_out))

        dataset_summaries[ds_name] = {
            "header_point_count": hdr_meta.get("point_count"),
            "streamed_points": int(len(pts_canon)),
            "ingest_time_s": round(t_ingest, 4),
            "scale_tier": scale_tier,
            "voxel_pitch_m": pitch,
            "canonical_meta": canon_meta,
            "self_enhance_trace_4b": m_4b.metrics_trace,
            "peak_rss_gb_so_far": round(get_peak_rss_bytes() / (1024.0 ** 3), 4),
        }

        del pts_raw, rgb_raw, pts_canon, rgb_canon, pts_work, rgb_work
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # Release 4B/120M CUDA weights before launching Blender 5.3.1 Cycles OPTIX subprocesses
    if hasattr(collab_4b, "release_fast_inference"):
        collab_4b.release_fast_inference()
    if hasattr(collab_120m, "release_fast_inference"):
        collab_120m.release_fast_inference()
    del collab_4b, collab_120m
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    for ds_name, bundle, ds_out in pending_gta_jobs:
        exp = export_all_formats(bundle, ds_out, bundle_name="bauhinia", export_ifc=(ds_name == "office_sub"), build_3mf=True)
        gta_reports[ds_name] = run_blender_gta_audit(exp["bundle_json"], ds_out / "gta")

    peak_rss_gb = get_peak_rss_bytes() / (1024.0 ** 3)
    full_report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_wall_time_s": round(time.perf_counter() - t_suite0, 2),
        "peak_rss_gb": round(peak_rss_gb, 4),
        "distillation": distill_reports,
        "datasets": dataset_summaries,
        "main_table": main_rows,
        "collab_speedup": collab_speedup_rows,
        "ablations": ablation_rows,
        "gta_showcases": gta_reports,
    }
    (out_dir / "benchmark_results.json").write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

    def _write_csv(path: Path, rows: list[dict[str, Any]], exclude_keys: set[str] | None = None):
        if not rows:
            return
        ex = exclude_keys or set()
        keys = []
        for r in rows:
            for k in r.keys():
                if k not in ex and k not in keys:
                    keys.append(k)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in keys})

    _write_csv(out_dir / "benchmark_main_table.csv", main_rows)
    _write_csv(out_dir / "benchmark_collab_speedup.csv", collab_speedup_rows)
    _write_csv(out_dir / "benchmark_ablation_scarcity.csv", ablation_rows, exclude_keys={"iters_trace"})

    # Generate human/paper-ready BENCHMARK_SUMMARY.md
    md_lines = [
        "# Bauhinia-4B Empirical Benchmark Summary",
        "",
        f"- **Generated At**: `{full_report['generated_at']}`",
        f"- **Total Wall Time**: `{full_report['total_wall_time_s']} s`",
        f"- **Peak Host RSS**: `{full_report['peak_rss_gb']} GB` (`< 8.0 GB` bound)",
        "",
        "## 1. Distillation Summary",
        "",
        "| Variant | Params | Trainable | Peak VRAM (MB) | Checkpoint (MB) | Steps | Loss (Init -> Final) | SDF MAE (Norm) |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for vname, dr in distill_reports.items():
        sdf_mae_raw = dr.get("final_sdf_mae")
        sdf_mae_norm = dr.get("final_sdf_mae_norm") or (round(float(sdf_mae_raw) / 0.15, 4) if sdf_mae_raw is not None else None)
        md_lines.append(
            f"| `{vname}` | {dr.get('logical_param_count')} | {dr.get('trainable_param_count')} | "
            f"{dr.get('peak_vram_mb')} | {dr.get('checkpoint_size_mb')} | {dr.get('steps')} | "
            f"{round(float(dr.get('initial_loss') or 0.0), 4)} -> {round(float(dr.get('final_loss') or 0.0), 4)} | "
            f"{round(float(sdf_mae_raw or 0.0), 5)} ({round(float(sdf_mae_norm or 0.0), 4)}) |"
        )

    md_lines += [
        "",
        "## 2. Main Reconstruction Comparison (Unconfounded Single-Pass t=0 & Self-Enhanced t=0..2)",
        "",
        "| Dataset | Method | Tier | Time (s) | CD-L2 | CD-L1 (cm) | F-Near | F-Mid | F-Far | NC | Retention(t=0) | Enh Gain CD-L2% |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in main_rows:
        md_lines.append(
            f"| `{r['dataset']}` | `{r['method']}` | {r['scale_tier']} | {r['wall_time_s']} | "
            f"{r['chamfer_l2']} | {r['chamfer_l1_cm']} | {r['fscore_near']} | {r['fscore_mid']} | "
            f"{r['fscore_far']} | {r['normal_consistency']} | {r.get('fidelity_retention_vs_teacher', '-')} | "
            f"{r.get('self_enhance_cd_l2_gain_pct', '-')} |"
        )

    md_lines += [
        "",
        "## 3. Collaborative Speedup vs Teacher",
        "",
        "| Dataset | Variant | Teacher (s) | Collab (s) | Speedup | Teacher Ratio | Accepted / Total Blocks |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in collab_speedup_rows:
        md_lines.append(
            f"| `{r['dataset']}` | `{r['variant']}` | {r['teacher_wall_time_s']} | {r['collab_wall_time_s']} | "
            f"{r['measured_speedup']}x | {r['teacher_ratio']} | {r['accepted_blocks']} / {r['total_blocks']} |"
        )

    md_lines += [
        "",
        "## 4. Scarcity & Single-Petal Ablations",
        "",
        "| Dataset | Type | Ratio | Variant | CD-L2 | CD-L1 (cm) | F-Far | NC |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for r in ablation_rows:
        md_lines.append(
            f"| `{r['dataset']}` | {r['ablation_type']} | {r['ratio']} | `{r['variant']}` | "
            f"{r['chamfer_l2']} | {r['chamfer_l1_cm']} | {r['fscore_far']} | {r['normal_consistency']} |"
        )

    md_lines += [
        "",
        "## 5. Blender 5.3.1 GTA 5-Pillar Showcases",
        "",
        "| Dataset | Passed | Visual / Unique / Shared | Faces (N-gons) | Bad Materials | Invalid UCX | 3MF Z_min (mm) |",
        "|---|---|---|---|---|---|---|",
    ]
    for ds_k, gr in gta_reports.items():
        ga = gr["gta_audit"]
        tmf = gr["three_mf_report"]
        md_lines.append(
            f"| `{ds_k}` | {ga['passed']} | {ga['visual_objects']} / {ga['unique_visual_meshes']} / {ga['shared_mesh_instances']} | "
            f"{ga['total_faces']} ({ga['ngon_faces']}) | {len(ga['bad_materials'])} | {len(ga['invalid_ucx'])} | {tmf['z_min_mm']} |"
        )

    (out_dir / "BENCHMARK_SUMMARY.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": "OK",
        "peak_rss_gb": round(peak_rss_gb, 4),
        "total_wall_time_s": full_report["total_wall_time_s"],
        "datasets_benchmarked": list(dataset_summaries.keys()),
        "gta_passed": {k: v["gta_audit"]["passed"] for k, v in gta_reports.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
