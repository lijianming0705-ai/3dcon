"""End-to-end artifact, GTA 5-pillar audit, 3MF/GLB/DXF export, and paper integrity tests (CCR-06..CCR-10)."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import unittest
import zipfile
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from tests import CACHE_ROOT, REPO_ROOT, has_module

OUTPUT_OFFICE_SUB = REPO_ROOT / "outputs" / "office_sub"
PAPER_TEX = REPO_ROOT / "paper" / "main.tex"
BENCHMARKS_DIR = REPO_ROOT / "outputs" / "benchmarks"
VERIFY_PAPER_SCRIPT = REPO_ROOT / "scripts" / "verify_paper_numbers.py"

HAS_TRIMESH = has_module("trimesh")
HAS_EZDXF = has_module("ezdxf")
REQUIRE_E2E = os.environ.get("BAUHINIA_REQUIRE_E2E", "0") == "1"
REQUIRE_PAPER = os.environ.get("BAUHINIA_REQUIRE_PAPER", "0") == "1"


def _make_synthetic_bundle() -> dict:
    """Create a minimal metric watertight cube bundle for export_all_formats smoke tests."""
    verts = np.array(
        [
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
            [-0.5, -0.5, 1.0],
            [0.5, -0.5, 1.0],
            [0.5, 0.5, 1.0],
            [-0.5, 0.5, 1.0],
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
    normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(verts), 1))
    colors = np.full((len(verts), 3), 200, dtype=np.uint8)
    semantics = np.ones(len(verts), dtype=np.uint8)
    return {
        "vertices": verts,
        "faces": faces,
        "vertex_normals": normals,
        "vertex_colors": colors,
        "semantic_labels": semantics,
        "instances": [],
        "metrics_trace": [{"iter": 0, "chamfer_l2": 0.001, "teacher_ratio": 0.25}],
    }


class TestEndToEndSmoke(unittest.TestCase):
    """Verify export pipeline, E2E artifacts (PLY/GTA JSON/GLB/3MF), and paper verifier."""

    def test_synthetic_export_all_formats_smoke(self) -> None:
        from src.pipeline import export_all_formats

        smoke_out = CACHE_ROOT / "tmp" / "smoke_export_test"
        smoke_out.mkdir(parents=True, exist_ok=True)
        bundle = _make_synthetic_bundle()
        result = export_all_formats(bundle, str(smoke_out))

        self.assertIsNotNone(result)
        ply_files = list(smoke_out.glob("*.ply"))
        self.assertTrue(len(ply_files) >= 1, "export_all_formats must produce a .ply file")

        if HAS_EZDXF:
            dxf_files = list(smoke_out.glob("*.dxf"))
            if dxf_files:
                import ezdxf

                doc = ezdxf.readfile(str(dxf_files[0]))
                self.assertIsNotNone(doc.modelspace())

    def test_office_sub_e2e_artifacts_and_gta_audit(self) -> None:
        if not OUTPUT_OFFICE_SUB.exists():
            if REQUIRE_E2E:
                self.fail(f"Missing required E2E output dir: {OUTPUT_OFFICE_SUB}")
            self.skipTest(f"E2E output dir not yet generated: {OUTPUT_OFFICE_SUB}")

        ply_path = OUTPUT_OFFICE_SUB / "bauhinia_final.ply"
        self.assertTrue(ply_path.exists(), f"Missing {ply_path}")
        self.assertGreater(ply_path.stat().st_size, 100)

        gta_candidates = [
            OUTPUT_OFFICE_SUB / "gta" / "gta_audit.json",
            OUTPUT_OFFICE_SUB / "gta_audit.json",
        ]
        gta_json_path = next((p for p in gta_candidates if p.exists()), None)
        self.assertIsNotNone(
            gta_json_path,
            f"Missing gta_audit.json under {OUTPUT_OFFICE_SUB}",
        )
        audit = json.loads(gta_json_path.read_text(encoding="utf-8"))
        self.assertTrue(
            audit.get("passed") is True,
            f"GTA audit failed: {audit}",
        )
        self.assertEqual(audit.get("ngon_faces", 0), 0)
        self.assertEqual(audit.get("non_unit_scale", []), [])
        self.assertEqual(audit.get("bad_materials", []), [])
        self.assertEqual(audit.get("invalid_ucx", []), [])

        glb_candidates = list(OUTPUT_OFFICE_SUB.rglob("*.glb"))
        self.assertTrue(len(glb_candidates) >= 1, "No .glb export found in office_sub")
        for glb_path in glb_candidates:
            header = glb_path.read_bytes()[:4]
            self.assertEqual(header, b"glTF", f"Invalid GLB header in {glb_path}")

        threemf_candidates = list(OUTPUT_OFFICE_SUB.rglob("*.3mf"))
        for mf_path in threemf_candidates:
            with zipfile.ZipFile(mf_path, "r") as zf:
                names = zf.namelist()
                self.assertTrue(
                    any(n.lower().endswith(".model") for n in names),
                    f"3MF {mf_path} missing .model payload",
                )
            if HAS_TRIMESH:
                import trimesh

                loaded = trimesh.load(str(mf_path))
                if hasattr(loaded, "geometry") and loaded.geometry:
                    for part_name, geom in loaded.geometry.items():
                        self.assertTrue(
                            geom.is_watertight,
                            f"3MF part {part_name!r} in {mf_path} is not watertight",
                        )
                elif hasattr(loaded, "is_watertight"):
                    self.assertTrue(
                        loaded.is_watertight,
                        f"3MF mesh {mf_path} is not watertight",
                    )

    def test_verify_paper_numbers_script(self) -> None:
        self.assertTrue(
            VERIFY_PAPER_SCRIPT.exists(),
            f"Missing {VERIFY_PAPER_SCRIPT}",
        )
        ast.parse(
            VERIFY_PAPER_SCRIPT.read_text(encoding="utf-8"),
            filename=str(VERIFY_PAPER_SCRIPT),
        )

        benchmark_jsons = list(BENCHMARKS_DIR.glob("*.json")) if BENCHMARKS_DIR.exists() else []
        if (PAPER_TEX.exists() and benchmark_jsons) or REQUIRE_PAPER:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(VERIFY_PAPER_SCRIPT),
                    "--paper",
                    str(PAPER_TEX),
                    "--benchmarks",
                    str(BENCHMARKS_DIR),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"verify_paper_numbers.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
        elif REQUIRE_PAPER:
            self.fail(f"Missing paper ({PAPER_TEX}) or benchmarks ({BENCHMARKS_DIR})")


if __name__ == "__main__":
    unittest.main()
