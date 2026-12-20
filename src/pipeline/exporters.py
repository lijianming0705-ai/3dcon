"""
Multi-Format Mesh & CAD/BIM/3MF Exporters (`src/pipeline/exporters.py`).

Exports `BauhiniaBundle` / `EnhancedMeshResult` to:
- Binary little-endian `.ply` (vertices + normals + sRGB colors + faces)
- Lossless `float64` `.npz` (`verts`, `faces`, `vertex_normals`, `vertex_colors`, `semantic_labels`)
- Canonical `bauhinia_bundle.json` contract for Blender 5.3.1 GTA audit
- Layered millimeter 2D CAD `.dxf` (`A-WALL`, `A-COLS`, `A-SLAB`, `A-BOUNDARY`) via `base` (`ezdxf`)
- Optional `IFC4` BIM `.ifc` via `base` (`ifcopenshell`)
- Printable scaled `.npz` parts + `print_manifest.json` + multi-color `.3mf` via `pack_multicolor_3mf.py`
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import (
    IFC_DEPS_DIR,
    PACK_3MF_SCRIPT,
    PYTHON_BASE,
    ensure_d_cache_env,
)


@dataclass
class BauhiniaBundle:
    """Shared data contract between Team 2 reconstruction and Team 3 GTA/export pipelines."""
    vertices: np.ndarray
    faces: np.ndarray
    vertex_normals: np.ndarray | None = None
    vertex_colors: np.ndarray | None = None
    semantic_labels: np.ndarray | None = None
    instances: list[dict[str, Any]] = field(default_factory=list)
    metrics_trace: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def coerce(cls, obj: Any) -> "BauhiniaBundle":
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, dict):
            return cls(
                vertices=np.asarray(obj["vertices"], dtype=np.float64),
                faces=np.asarray(obj["faces"], dtype=np.int32),
                vertex_normals=np.asarray(obj["vertex_normals"], dtype=np.float32) if obj.get("vertex_normals") is not None else None,
                vertex_colors=np.asarray(obj["vertex_colors"], dtype=np.uint8) if obj.get("vertex_colors") is not None else None,
                semantic_labels=np.asarray(obj["semantic_labels"], dtype=np.uint8) if obj.get("semantic_labels") is not None else None,
                instances=list(obj.get("instances") or []),
                metrics_trace=list(obj.get("metrics_trace") or []),
                metadata=dict(obj.get("metadata") or {}),
            )
        # Duck-type Team 2's EnhancedMeshResult or similar dataclass/object
        return cls(
            vertices=np.asarray(getattr(obj, "vertices"), dtype=np.float64),
            faces=np.asarray(getattr(obj, "faces"), dtype=np.int32),
            vertex_normals=np.asarray(getattr(obj, "vertex_normals"), dtype=np.float32) if getattr(obj, "vertex_normals", None) is not None else None,
            vertex_colors=np.asarray(getattr(obj, "vertex_colors"), dtype=np.uint8) if getattr(obj, "vertex_colors", None) is not None else None,
            semantic_labels=np.asarray(getattr(obj, "semantic_labels"), dtype=np.uint8) if getattr(obj, "semantic_labels", None) is not None else None,
            instances=list(getattr(obj, "instances", []) or []),
            metrics_trace=list(getattr(obj, "metrics_trace", []) or []),
            metadata=dict(getattr(obj, "metadata", {}) or {}),
        )


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    vn = np.zeros((len(verts), 3), dtype=np.float64)
    if len(faces) == 0 or len(verts) == 0:
        if len(vn) > 0:
            vn[:, 2] = 1.0
        return vn.astype(np.float32)
    tris = faces[:, :3] if faces.shape[1] == 3 else np.vstack([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    vn = vn / norms
    zero_mask = np.linalg.norm(vn, axis=1) < 1e-6
    vn[zero_mask] = np.array([0.0, 0.0, 1.0])
    return vn.astype(np.float32)


def _triangulate_faces(faces: np.ndarray) -> np.ndarray:
    if faces.size == 0:
        return np.zeros((0, 3), dtype=np.int32)
    if faces.ndim == 2 and faces.shape[1] == 3:
        return faces.astype(np.int32, copy=False)
    if faces.ndim == 2 and faces.shape[1] == 4:
        return np.vstack([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]]).astype(np.int32)
    raise ValueError(f"Unsupported face array shape: {faces.shape}")


def write_mesh_ply(
    path: Path,
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    colors: np.ndarray,
) -> None:
    """Write binary little-endian PLY mesh with normals, sRGB colors, and triangle faces."""
    tris = _triangulate_faces(faces)
    n_v = len(verts)
    n_f = len(tris)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n_v}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        f"element face {n_f}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")

    v_dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("r", "u1"), ("g", "u1"), ("b", "u1"),
    ])
    v_rec = np.empty(n_v, dtype=v_dtype)
    v_rec["x"], v_rec["y"], v_rec["z"] = verts[:, 0], verts[:, 1], verts[:, 2]
    v_rec["nx"], v_rec["ny"], v_rec["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
    v_rec["r"], v_rec["g"], v_rec["b"] = colors[:, 0], colors[:, 1], colors[:, 2]

    f_dtype = np.dtype([("n", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
    f_rec = np.empty(n_f, dtype=f_dtype)
    f_rec["n"] = 3
    if n_f > 0:
        f_rec["i0"], f_rec["i1"], f_rec["i2"] = tris[:, 0], tris[:, 1], tris[:, 2]

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        v_rec.tofile(f)
        f_rec.tofile(f)


_BASE_CAD_PRINT_HELPER = r'''
import json
import sys
from pathlib import Path
import numpy as np
import trimesh
import ezdxf

def export_dxf(verts_m, faces, sem, out_dxf: Path):
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    doc.header["$INSUNITS"] = 4
    msp = doc.modelspace()
    for lname, col in [("A-WALL", 1), ("A-COLS", 3), ("A-SLAB", 4), ("A-BOUNDARY", 7)]:
        if lname not in doc.layers:
            doc.layers.add(lname, color=col)

    if len(verts_m) == 0:
        doc.saveas(str(out_dxf))
        return

    # Bounding rectangle in mm
    v_mm = verts_m * 1000.0
    x0, y0 = float(v_mm[:, 0].min()), float(v_mm[:, 1].min())
    x1, y1 = float(v_mm[:, 0].max()), float(v_mm[:, 1].max())
    msp.add_lwpolyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], close=True, dxfattribs={"layer": "A-BOUNDARY"})

    # Horizontal Z-slice contour extraction at mid-height and floor level
    z_min, z_max = float(verts_m[:, 2].min()), float(verts_m[:, 2].max())
    z_span = max(z_max - z_min, 0.5)
    mesh = trimesh.Trimesh(vertices=verts_m, faces=faces, process=False)

    for z_frac, layer in [(0.35, "A-WALL"), (0.55, "A-WALL"), (0.10, "A-SLAB")]:
        z_cut = z_min + z_frac * z_span
        try:
            sec = mesh.section(plane_origin=[0.0, 0.0, z_cut], plane_normal=[0.0, 0.0, 1.0])
            if sec is not None:
                for ent in sec.entities:
                    pts2d = sec.vertices[ent.points][:, :2] * 1000.0
                    if len(pts2d) >= 2:
                        msp.add_lwpolyline([(float(p[0]), float(p[1])) for p in pts2d], close=False, dxfattribs={"layer": layer})
        except Exception:
            pass

    # Column / stem semantic markers (semantic label == 4)
    if sem is not None and len(sem) == len(verts_m):
        col_pts = v_mm[sem == 4]
        if len(col_pts) > 0:
            # Quantize to 250mm grid cells for clean CAD column markers
            cells = np.unique(np.round(col_pts[:, :2] / 250.0).astype(np.int32), axis=0)
            for cx, cy in cells[:500]:
                msp.add_circle((float(cx) * 250.0, float(cy) * 250.0), radius=120.0, dxfattribs={"layer": "A-COLS"})

    out_dxf.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(out_dxf))


def export_ifc(verts_m, faces, out_ifc: Path):
    import uuid
    import ifcopenshell
    ifc = ifcopenshell.file(schema="IFC4")
    proj = ifc.create_entity("IfcProject", GlobalId=ifcopenshell.guid.compress(uuid.uuid5(uuid.NAMESPACE_DNS, "bauhinia.proj").hex), Name="Bauhinia4B")
    ctx = ifc.create_entity("IfcGeometricRepresentationContext", ContextIdentifier="Model", ContextType="Model", CoordinateSpaceDimension=3, Precision=1e-5)
    site = ifc.create_entity("IfcSite", GlobalId=ifcopenshell.guid.compress(uuid.uuid5(uuid.NAMESPACE_DNS, "bauhinia.site").hex), Name="Site")
    bldg = ifc.create_entity("IfcBuilding", GlobalId=ifcopenshell.guid.compress(uuid.uuid5(uuid.NAMESPACE_DNS, "bauhinia.bldg").hex), Name="Building")
    storey = ifc.create_entity("IfcBuildingStorey", GlobalId=ifcopenshell.guid.compress(uuid.uuid5(uuid.NAMESPACE_DNS, "bauhinia.storey").hex), Name="Level 0", Elevation=0.0)
    ifc.create_entity("IfcRelAggregates", GlobalId=ifcopenshell.guid.compress(uuid.uuid5(uuid.NAMESPACE_DNS, "bauhinia.agg1").hex), RelatingObject=proj, RelatedObjects=[site])
    ifc.create_entity("IfcRelAggregates", GlobalId=ifcopenshell.guid.compress(uuid.uuid5(uuid.NAMESPACE_DNS, "bauhinia.agg2").hex), RelatingObject=site, RelatedObjects=[bldg])
    ifc.create_entity("IfcRelAggregates", GlobalId=ifcopenshell.guid.compress(uuid.uuid5(uuid.NAMESPACE_DNS, "bauhinia.agg3").hex), RelatingObject=bldg, RelatedObjects=[storey])

    if len(verts_m) > 0 and len(faces) > 0:
        pts_list = [[float(x), float(y), float(z)] for x, y, z in verts_m]
        coord = ifc.create_entity("IfcCartesianPointList3D", CoordList=pts_list)
        f_list = [[int(a) + 1, int(b) + 1, int(c) + 1] for a, b, c in faces[:120000]]
        tfs = ifc.create_entity("IfcTriangulatedFaceSet", Coordinates=coord, CoordIndex=f_list, Closed=False)
        rep = ifc.create_entity("IfcShapeRepresentation", ContextOfItems=ctx, RepresentationIdentifier="Body", RepresentationType="Tessellation", Items=[tfs])
        prod_shape = ifc.create_entity("IfcProductDefinitionShape", Representations=[rep])
        proxy = ifc.create_entity("IfcBuildingElementProxy", GlobalId=ifcopenshell.guid.compress(uuid.uuid5(uuid.NAMESPACE_DNS, "bauhinia.mesh").hex), Name="BauhiniaReconstruction", Representation=prod_shape)
        ifc.create_entity("IfcRelContainedInSpatialStructure", GlobalId=ifcopenshell.guid.compress(uuid.uuid5(uuid.NAMESPACE_DNS, "bauhinia.rel").hex), RelatingStructure=storey, RelatedElements=[proxy])

    out_ifc.parent.mkdir(parents=True, exist_ok=True)
    ifc.write(str(out_ifc))


def build_printable_parts(verts_m, faces, sem, parts_dir: Path, target_bed_mm: float = 180.0):
    parts_dir.mkdir(parents=True, exist_ok=True)
    # Center XY, seat Z_min = 0, scale uniformly so max XY footprint fits target_bed_mm
    v = verts_m.astype(np.float64, copy=True)
    if len(v) == 0 or len(faces) == 0:
        box = trimesh.creation.box(extents=[100.0, 100.0, 4.0])
        box.apply_translation([0.0, 0.0, 2.0])
        p_base = parts_dir / "base_plate.npz"
        np.savez(str(p_base), verts=box.vertices.astype(np.float64), faces=box.faces.astype(np.int32))
        return [{"name": "BasePlate", "material_name": "PLA Matte Charcoal", "color": "#2C3038", "npz": str(p_base)}]

    xy_min, xy_max = v[:, :2].min(axis=0), v[:, :2].max(axis=0)
    span_xy = max(float(xy_max[0] - xy_min[0]), float(xy_max[1] - xy_min[1]), 1e-3)
    scale = target_bed_mm / span_xy
    v[:, 0] = (v[:, 0] - 0.5 * (xy_min[0] + xy_max[0])) * scale
    v[:, 1] = (v[:, 1] - 0.5 * (xy_min[1] + xy_max[1])) * scale
    v[:, 2] = (v[:, 2] - v[:, 2].min()) * scale + 3.8  # sit cleanly into 4.0mm base slab

    bw = max(30.0, float(v[:, 0].max() - v[:, 0].min()) + 6.0)
    bd = max(30.0, float(v[:, 1].max() - v[:, 1].min()) + 6.0)
    base_box = trimesh.creation.box(extents=[bw, bd, 4.0])
    base_box.apply_translation([0.0, 0.0, 2.0])  # Z in [0.0, 4.0] mm

    if len(faces) <= 80_000:
        body_mesh = trimesh.Trimesh(vertices=v, faces=faces, process=True)
        if not body_mesh.is_watertight:
            try:
                body_mesh.fill_holes()
                trimesh.repair.fix_normals(body_mesh)
            except Exception:
                pass
    else:
        body_mesh = None

    if body_mesh is None or not body_mesh.is_watertight:
        # Smooth continuous scalar field before Marching Cubes to prevent binary-voxel pinch edges
        try:
            from scipy import ndimage
            from skimage import measure
            pitch = max(2.2, target_bed_mm / 56.0)
            src_mesh = body_mesh if body_mesh is not None else trimesh.Trimesh(vertices=v, faces=faces, process=False)
            vox = src_mesh.voxelized(pitch=pitch).fill()
            pad_mat = np.pad(vox.matrix.astype(np.float32), pad_width=2, mode="constant", constant_values=0.0)
            smooth = ndimage.gaussian_filter(pad_mat, sigma=0.8)
            mc_v, mc_f, _, _ = measure.marching_cubes(smooth, level=0.45)
            b_span = np.maximum(mc_v.max(axis=0) - mc_v.min(axis=0), 1e-6)
            t_min, t_max = v.min(axis=0), v.max(axis=0)
            mc_v = ((mc_v - mc_v.min(axis=0)) / b_span) * np.maximum(t_max - t_min, 2.0) + t_min
            cand = trimesh.Trimesh(vertices=mc_v, faces=mc_f, process=True)
            trimesh.repair.fix_normals(cand)
            if cand.is_watertight:
                body_mesh = cand
        except Exception:
            pass
    if body_mesh is None or not body_mesh.is_watertight:
        body_mesh = trimesh.convex.convex_hull(v)

    p_base = parts_dir / "base_plate.npz"
    p_body = parts_dir / "main_structure.npz"
    np.savez(str(p_base), verts=base_box.vertices.astype(np.float64), faces=base_box.faces.astype(np.int32))
    np.savez(str(p_body), verts=body_mesh.vertices.astype(np.float64), faces=body_mesh.faces.astype(np.int32))

    return [
        {"name": "BasePlate", "material_name": "PLA Matte Charcoal", "color": "#2E3440", "npz": str(p_base)},
        {"name": "MainStructure", "material_name": "PLA Matte Ivory", "color": "#ECEFF4", "npz": str(p_body)},
    ]


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    data = np.load(cfg["mesh_npz"])
    verts = data["verts"].astype(np.float64)
    faces = data["faces"].astype(np.int32)
    sem = data["semantic_labels"] if "semantic_labels" in data else None

    if cfg.get("dxf_path"):
        export_dxf(verts, faces, sem, Path(cfg["dxf_path"]))
    if cfg.get("ifc_path"):
        export_ifc(verts, faces, Path(cfg["ifc_path"]))
    if cfg.get("parts_dir"):
        parts = build_printable_parts(verts, faces, sem, Path(cfg["parts_dir"]))
        manifest = {
            "jobs": [
                {
                    "assembly_name": cfg.get("assembly_name", "Bauhinia4B_Model"),
                    "out_3mf": cfg["out_3mf"],
                    "parts": parts,
                }
            ]
        }
        Path(cfg["manifest_path"]).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
'''


def export_all_formats(
    bundle: BauhiniaBundle | dict[str, Any] | Any,
    out_dir: str | Path,
    bundle_name: str = "bauhinia",
    export_ifc: bool = False,
    build_3mf: bool = True,
) -> dict[str, Any]:
    """
    Export reconstructed `BauhiniaBundle` to PLY, NPZ, Bundle JSON, DXF, optional IFC4, and 3MF.
    """
    b = BauhiniaBundle.coerce(bundle)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    verts = np.asarray(b.vertices, dtype=np.float64)
    tris = _triangulate_faces(np.asarray(b.faces, dtype=np.int32))
    normals = b.vertex_normals if b.vertex_normals is not None and len(b.vertex_normals) == len(verts) else _compute_vertex_normals(verts, tris)
    colors = b.vertex_colors if b.vertex_colors is not None and len(b.vertex_colors) == len(verts) else np.full((len(verts), 3), 205, dtype=np.uint8)
    sem = b.semantic_labels if b.semantic_labels is not None and len(b.semantic_labels) == len(verts) else np.zeros(len(verts), dtype=np.uint8)

    ply_path = out / f"{bundle_name}_final.ply"
    npz_path = out / f"{bundle_name}_mesh.npz"
    bundle_json_path = out / f"{bundle_name}_bundle.json"
    dxf_path = out / f"{bundle_name}_floorplan.dxf"
    ifc_path = out / f"{bundle_name}.ifc" if export_ifc else None
    parts_dir = out / "print_parts"
    manifest_path = out / "print_manifest.json"
    out_3mf_path = out / f"{bundle_name}_print.3mf"

    write_mesh_ply(ply_path, verts, tris, normals, colors)
    np.savez(
        str(npz_path),
        verts=verts,
        faces=tris,
        vertex_normals=normals,
        vertex_colors=colors,
        semantic_labels=sem,
    )

    env = ensure_d_cache_env(os.environ.copy())
    if export_ifc:
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{IFC_DEPS_DIR}{os.pathsep}{prev_pp}" if prev_pp else str(IFC_DEPS_DIR)

    # Dispatch DXF / optional IFC4 / printable .npz preparation to `base` Python
    with tempfile.TemporaryDirectory(dir=env["TMP"]) as tmpd:
        tmp_dir = Path(tmpd)
        helper_py = tmp_dir / "base_export_helper.py"
        job_cfg_json = tmp_dir / "job_cfg.json"
        helper_py.write_text(_BASE_CAD_PRINT_HELPER, encoding="utf-8")
        job_cfg_json.write_text(
            json.dumps({
                "mesh_npz": str(npz_path),
                "dxf_path": str(dxf_path),
                "ifc_path": str(ifc_path) if ifc_path else None,
                "parts_dir": str(parts_dir) if build_3mf else None,
                "manifest_path": str(manifest_path),
                "out_3mf": str(out_3mf_path),
                "assembly_name": bundle_name,
            }),
            encoding="utf-8",
        )
        subprocess.run([str(PYTHON_BASE), str(helper_py), str(job_cfg_json)], env=env, check=True)

    three_mf_report = None
    if build_3mf and manifest_path.exists():
        proc = subprocess.run(
            [str(PYTHON_BASE), str(PACK_3MF_SCRIPT), "--manifest", str(manifest_path)],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        try:
            three_mf_report = json.loads(proc.stdout)
        except Exception:
            three_mf_report = {"raw_stdout": proc.stdout.strip()}

    b_min = verts.min(axis=0).round(4).tolist() if len(verts) > 0 else [0.0, 0.0, 0.0]
    b_max = verts.max(axis=0).round(4).tolist() if len(verts) > 0 else [0.0, 0.0, 0.0]

    bundle_payload = {
        "bundle_name": bundle_name,
        "mesh_npz": str(npz_path),
        "ply_path": str(ply_path),
        "dxf_path": str(dxf_path),
        "ifc_path": str(ifc_path) if ifc_path else None,
        "print_manifest": str(manifest_path) if manifest_path.exists() else None,
        "print_3mf": str(out_3mf_path) if out_3mf_path.exists() else None,
        "vertex_count": int(len(verts)),
        "face_count": int(len(tris)),
        "bounds_min_m": b_min,
        "bounds_max_m": b_max,
        "instances": b.instances,
        "metrics_trace": b.metrics_trace,
        "metadata": b.metadata,
        "three_mf_report": three_mf_report,
    }
    bundle_json_path.write_text(json.dumps(bundle_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    bundle_payload["bundle_json"] = str(bundle_json_path)
    return bundle_payload
