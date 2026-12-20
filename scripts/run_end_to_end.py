"""
End-to-End Bauhinia-4B Reconstruction, Export & Blender 5.3.1 GTA Audit Runner.

Runs in `3dgs_py312` and bridges cleanly to `base` (`ezdxf`/`ifcopenshell`/`pack_multicolor_3mf.py`)
and `Blender 5.3.1` (`blender_gta_audit.py` + `validate_gta_standards.py`) with all caches on `D:`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(r"D:\Dev\3dcon")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Enforce D:\Dev\3dcon\.cache BEFORE importing torch/open3d/tempfile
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
    save_canonical_orthos,
    stream_pointcloud,
)

ensure_d_cache_env()

from src.bauhinia_recon import BauhiniaSelfEnhancer  # noqa: E402
from src.distill_4b import CollaborativeReconstructor, ModelConfig  # noqa: E402


def run_end_to_end(
    input_path: str | Path,
    out_dir: str | Path,
    stride: int = 1,
    max_range_m: float = 0.0,
    max_points: int | None = 300_000,
    mode: str = "collab",
    model_variant: str = "bauhinia_4b_spec",
    checkpoint: str | Path | None = None,
    max_iters: int = 3,
    export_ifc: bool = False,
    skip_blender: bool = False,
    save_orthos: bool = True,
) -> dict:
    t_start = time.perf_counter()
    in_p = Path(input_path)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    meta_in = get_pointcloud_metadata(in_p)

    # 1. Stream & Unclipped MAD Filter
    t0 = time.perf_counter()
    cap = None if (max_points is not None and max_points <= 0) else max_points
    pts_raw, rgb_raw = stream_pointcloud(in_p, stride=stride, max_range_m=max_range_m, max_points=cap)
    t_ingest = time.perf_counter() - t0

    # 2. Canonicalize (Z-up sanity, Manhattan rotation, XY center, Z_base=0)
    t0 = time.perf_counter()
    pts_canon, rgb_canon, canon_meta = canonicalize_pointcloud(pts_raw, rgb_raw)
    t_canon = time.perf_counter() - t0

    if save_orthos:
        ortho_paths = save_canonical_orthos(pts_canon, rgb_canon, out_p / "orthos", meta=canon_meta)
    else:
        ortho_paths = {}

    pitch, scale_tier = adaptive_voxel_pitch(pts_canon)

    # 3. 4B Collaborative Draft-Verify Reconstruction
    cfg = ModelConfig.bauhinia_4b_spec() if model_variant == "bauhinia_4b_spec" else ModelConfig.bauhinia_compact_120m()
    ckpt_path = Path(checkpoint) if checkpoint else None
    if ckpt_path is None:
        default_ckpt = PROJECT_ROOT / "outputs" / "benchmarks" / "checkpoints" / f"{model_variant}_lora.pt"
        if default_ckpt.exists():
            ckpt_path = default_ckpt

    collab = CollaborativeReconstructor(cfg=cfg, quantize_4bit=True, checkpoint_path=ckpt_path)
    collab_res = collab.reconstruct(pts_canon, rgb=rgb_canon, voxel_pitch=pitch, mode=mode)

    # 4. Multi-Path 5-Petal Bauhinia Self-Enhancing Closed Loop
    enhancer = BauhiniaSelfEnhancer(seed=42)
    enh_res = enhancer.run(
        pts_canon,
        rgb=rgb_canon,
        voxel_pitch=pitch,
        max_iters=max_iters,
        collab_result=collab_res,
    )

    # Release 4B CUDA weights before spawning `base` / `blender.exe` subprocesses
    if hasattr(collab, "release_fast_inference"):
        collab.release_fast_inference()
    del collab
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    # 5. Quantitative Evaluation against Immutable Canonical Reference Points
    eval_metrics = evaluate_reconstruction(enh_res.vertices, enh_res.faces, pts_canon)

    # 6. Multi-Format Export (PLY, NPZ, JSON, DXF, optional IFC4, 3MF)
    bundle = BauhiniaBundle(
        vertices=enh_res.vertices,
        faces=enh_res.faces,
        vertex_normals=enh_res.vertex_normals,
        vertex_colors=enh_res.vertex_colors,
        semantic_labels=enh_res.semantic_labels,
        instances=enh_res.instances,
        metrics_trace=enh_res.metrics_trace,
        metadata={
            "dataset": in_p.name,
            "scale_tier": scale_tier,
            "voxel_pitch": pitch,
            "model_variant": model_variant,
            "mode": mode,
            "canonical": canon_meta,
        },
    )
    export_res = export_all_formats(bundle, out_p, bundle_name="bauhinia", export_ifc=export_ifc, build_3mf=True)

    # 7. Headless Blender 5.3.1 GTA 5-Pillar + 2K Bake + Cycles Render + MANIFOLD 3MF Audit
    gta_res = None
    if not skip_blender:
        gta_res = run_blender_gta_audit(export_res["bundle_json"], out_p / "gta")

    peak_rss_gb = get_peak_rss_bytes() / (1024.0 ** 3)
    summary = {
        "input": str(in_p),
        "input_point_count_header": meta_in.get("point_count"),
        "loaded_points": int(len(pts_canon)),
        "scale_tier": scale_tier,
        "voxel_pitch_m": pitch,
        "ingest_time_s": round(t_ingest, 4),
        "canonicalize_time_s": round(t_canon, 4),
        "canonical_meta": canon_meta,
        "collab": {
            "model_variant": model_variant,
            "mode": mode,
            "wall_time_s": round(collab_res.wall_time_s, 4),
            "teacher_ratio": round(collab_res.teacher_ratio, 4),
            "speedup_vs_teacher": round(collab_res.speedup_vs_teacher, 3),
            "accepted_blocks": collab_res.accepted_blocks,
            "total_blocks": collab_res.total_blocks,
        },
        "self_enhance": {
            "best_iter": enh_res.best_iter,
            "best_chamfer_l2": round(enh_res.best_chamfer_l2, 6),
            "rolled_back": enh_res.rolled_back,
            "petal_weights_summary": enh_res.petal_weights_summary,
            "metrics_trace": enh_res.metrics_trace,
        },
        "eval_metrics": eval_metrics,
        "exports": export_res,
        "orthos": ortho_paths,
        "gta_pipeline_report": gta_res,
        "peak_rss_gb": round(peak_rss_gb, 4),
        "total_wall_time_s": round(time.perf_counter() - t_start, 3),
    }
    (out_p / "e2e_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Bauhinia-4B End-to-End 3D Reconstruction & GTA Audit")
    ap.add_argument("--input", required=True, help="Path to .las/.laz/.ply/.splat input")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-range-m", type=float, default=0.0)
    ap.add_argument("--max-points", type=int, default=300000, help="<=0 disables cap")
    ap.add_argument("--mode", choices=["collab", "teacher_only", "student_only"], default="collab")
    ap.add_argument("--model-variant", choices=["bauhinia_4b_spec", "bauhinia_compact_120m"], default="bauhinia_4b_spec")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--max-iters", type=int, default=3)
    ap.add_argument("--export-ifc", action="store_true")
    ap.add_argument("--skip-blender", action="store_true")
    ap.add_argument("--no-orthos", action="store_true")
    args = ap.parse_args()

    res = run_end_to_end(
        input_path=args.input,
        out_dir=args.out_dir,
        stride=args.stride,
        max_range_m=args.max_range_m,
        max_points=args.max_points,
        mode=args.mode,
        model_variant=args.model_variant,
        checkpoint=args.checkpoint,
        max_iters=args.max_iters,
        export_ifc=args.export_ifc,
        skip_blender=args.skip_blender,
        save_orthos=not args.no_orthos,
    )
    print(json.dumps({
        "dataset": Path(args.input).name,
        "loaded_points": res["loaded_points"],
        "peak_rss_gb": res["peak_rss_gb"],
        "eval_metrics": res["eval_metrics"],
        "gta_passed": res["gta_pipeline_report"]["gta_audit"]["passed"] if res["gta_pipeline_report"] else None,
        "total_wall_time_s": res["total_wall_time_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
