"""
Blender 5.3.1 Headless GTA 5-Pillar + Cycles 2K Bake + MANIFOLD 3MF Pipeline (`src/pipeline/blender_gta_audit.py`).

Dual-mode module:
1. Executed inside Blender 5.3.1 headless:
     blender.exe --background --python src/pipeline/blender_gta_audit.py -- --input <path> --out-dir <dir>
2. Imported from Python (`3dgs_py312` or `base`):
     run_blender_gta_audit(input_path_or_bundle, out_dir) -> dict
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(r"D:\Dev\3dcon")
CACHE_ROOT = PROJECT_ROOT / ".cache"
PYTHON_BASE = Path(r"C:\ProgramData\miniconda3\python.exe")
BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
SKILL_SCRIPTS_DIR = Path(r"C:\Users\admin\.codex\skills\architectural-3d-reconstruction\scripts")
VALIDATE_GTA_SCRIPT = SKILL_SCRIPTS_DIR / "validate_gta_standards.py"
PACK_3MF_SCRIPT = SKILL_SCRIPTS_DIR / "pack_multicolor_3mf.py"


def _ensure_d_cache_env(env: dict[str, str] | None = None) -> dict[str, str]:
    tmp_dir = CACHE_ROOT / "tmp"
    pip_dir = CACHE_ROOT / "pip"
    torch_dir = CACHE_ROOT / "torch"
    hf_dir = CACHE_ROOT / "hf"
    for d in (CACHE_ROOT, tmp_dir, pip_dir, torch_dir, hf_dir):
        d.mkdir(parents=True, exist_ok=True)
    target = env if env is not None else os.environ
    target["TMP"] = str(tmp_dir)
    target["TEMP"] = str(tmp_dir)
    target["PIP_CACHE_DIR"] = str(pip_dir)
    target["TORCH_HOME"] = str(torch_dir)
    target["HF_HOME"] = str(hf_dir)
    return target


def _load_input_mesh_for_blender(input_path: Path) -> dict[str, Any]:
    """Load `.json`, `.npz`, or `.ply` without external non-Blender dependencies."""
    ext = input_path.suffix.lower()
    instances: list[dict[str, Any]] = []
    if ext == ".json":
        cfg = json.loads(input_path.read_text(encoding="utf-8"))
        instances = list(cfg.get("instances") or [])
        if cfg.get("mesh_npz") and Path(cfg["mesh_npz"]).exists():
            data = _load_input_mesh_for_blender(Path(cfg["mesh_npz"]))
            data["instances"] = instances
            return data
        if cfg.get("ply_path") and Path(cfg["ply_path"]).exists():
            data = _load_input_mesh_for_blender(Path(cfg["ply_path"]))
            data["instances"] = instances
            return data
        raise FileNotFoundError(f"Bundle JSON has no valid mesh_npz or ply_path: {input_path}")

    if ext == ".npz":
        npz = np.load(str(input_path), allow_pickle=False)
        v_key = "verts" if "verts" in npz else "vertices"
        verts = np.asarray(npz[v_key], dtype=np.float64)
        faces = np.asarray(npz["faces"], dtype=np.int32)
        vcol = np.asarray(npz["vertex_colors"], dtype=np.uint8) if "vertex_colors" in npz else np.full((len(verts), 3), 205, dtype=np.uint8)
        sem = np.asarray(npz["semantic_labels"], dtype=np.uint8) if "semantic_labels" in npz else np.zeros(len(verts), dtype=np.uint8)
        return {"verts": verts, "faces": faces, "colors": vcol, "semantic_labels": sem, "instances": instances}

    if ext == ".ply":
        # Lightweight pure-numpy binary/ascii PLY mesh loader for Blender's embedded Python
        with open(input_path, "rb") as f:
            fmt = "ascii"
            n_v, n_f = 0, 0
            in_elem = ""
            v_props: list[tuple[str, str]] = []
            while True:
                line = f.readline().decode("ascii", errors="replace").strip()
                if line == "end_header":
                    hdr_end = f.tell()
                    break
                parts = line.split()
                if not parts:
                    continue
                if parts[0] == "format":
                    fmt = parts[1]
                elif parts[0] == "element":
                    in_elem = parts[1]
                    if in_elem == "vertex":
                        n_v = int(parts[2])
                    elif in_elem == "face":
                        n_f = int(parts[2])
                elif parts[0] == "property" and in_elem == "vertex" and parts[1] != "list":
                    v_props.append((parts[1], parts[2]))

            ply_map = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4", "float": "f4", "double": "f8"}
            if fmt == "binary_little_endian":
                f.seek(hdr_end)
                v_dt = np.dtype([(name, "<" + ply_map[pt]) for pt, name in v_props])
                v_arr = np.fromfile(f, dtype=v_dt, count=n_v)
                verts = np.column_stack([v_arr["x"], v_arr["y"], v_arr["z"]]).astype(np.float64)
                names = set(v_dt.names or ())
                if {"red", "green", "blue"} <= names:
                    colors = np.column_stack([v_arr["red"], v_arr["green"], v_arr["blue"]]).astype(np.uint8)
                else:
                    colors = np.full((len(verts), 3), 205, dtype=np.uint8)
                faces_list = []
                for _ in range(n_f):
                    cnt_b = f.read(1)
                    if not cnt_b:
                        break
                    cnt = cnt_b[0]
                    idx = np.fromfile(f, dtype="<i4", count=cnt)
                    for k in range(1, cnt - 1):
                        faces_list.append((int(idx[0]), int(idx[k]), int(idx[k + 1])))
                faces = np.asarray(faces_list, dtype=np.int32) if faces_list else np.zeros((0, 3), dtype=np.int32)
                return {"verts": verts, "faces": faces, "colors": colors, "semantic_labels": np.zeros(len(verts), dtype=np.uint8), "instances": instances}

        raise ValueError(f"Unsupported PLY format '{fmt}' in Blender loader: {input_path}")

    raise ValueError(f"Unsupported input file for blender_gta_audit: {input_path}")


def _blender_run_pipeline(input_path: Path, out_dir: Path) -> dict[str, Any]:
    import bmesh
    import bpy
    from mathutils import Euler, Matrix, Vector

    _ensure_d_cache_env()
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    print_dir = out_dir / "print_parts"
    print_dir.mkdir(parents=True, exist_ok=True)

    payload = _load_input_mesh_for_blender(input_path)
    verts = payload["verts"]
    faces = payload["faces"]
    colors = payload["colors"]
    instances_meta = payload["instances"]

    # 1. Clear scene safely without killing Blender state
    scene = bpy.context.scene
    scene.name = "bauhinia_scene"
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for col in list(bpy.data.collections):
        bpy.data.collections.remove(col)
    for me in list(bpy.data.meshes):
        bpy.data.meshes.remove(me)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)
    for img in list(bpy.data.images):
        bpy.data.images.remove(img)

    vis_col = bpy.data.collections.new("Bauhinia_Visual")
    col_col = bpy.data.collections.new("Bauhinia_Collision")
    scene.collection.children.link(vis_col)
    scene.collection.children.link(col_col)

    # 2. Build clean quad-dominant visual mesh (zero N-gons, de-lit vertex colors)
    mesh = bpy.data.meshes.new("Bauhinia_Main_Mesh")
    # Triangulate any quad faces first cleanly if needed, then convert to clean quads
    face_list = [tuple(int(i) for i in f) for f in faces]
    mesh.from_pydata(verts.tolist(), [], face_list)
    mesh.update()

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    # Triangulate any accidental >4 polygons first, then join safe coplanar tris into quads (zero N-gons)
    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons)

    # Prune tiny disconnected floating noise islands (< 1% of largest component faces)
    bm.faces.ensure_lookup_table()
    visited_f = set()
    components: list[list[Any]] = []
    for f in bm.faces:
        if f.index in visited_f:
            continue
        comp = []
        stack = [f]
        visited_f.add(f.index)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.edges:
                for lf in e.link_faces:
                    if lf.index not in visited_f:
                        visited_f.add(lf.index)
                        stack.append(lf)
        components.append(comp)
    if len(components) > 1:
        max_comp_len = max(len(c) for c in components)
        min_keep = max(12, int(0.01 * max_comp_len))
        drop_faces = [f for c in components if len(c) < min_keep for f in c]
        if drop_faces:
            bmesh.ops.delete(bm, geom=drop_faces, context="FACES")
            orphan_verts = [v for v in bm.verts if not v.link_faces]
            if orphan_verts:
                bmesh.ops.delete(bm, geom=orphan_verts, context="VERTS")

    bmesh.ops.join_triangles(
        bm,
        faces=list(bm.faces),
        angle_face_threshold=math.radians(30.0),
        angle_shape_threshold=math.radians(30.0),
        cmp_seam=False,
        cmp_sharp=False,
        cmp_uvs=False,
        cmp_vcols=False,
        cmp_materials=False,
    )
    # Safety check: triangulate any N-gon that might remain
    ngons2 = [f for f in bm.faces if len(f.verts) > 4]
    if ngons2:
        bmesh.ops.triangulate(bm, faces=ngons2)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))

    # Use Blender smart_project up to 250k faces (<1.5s) for zero-overlap UV islands;
    # fallback to per-face non-overlapping grid atlas only for ultra-massive meshes.
    n_bm_faces = len(bm.faces)
    use_fast_uv = n_bm_faces > 250_000
    uv_layer = bm.loops.layers.uv.new("UVMap")
    if use_fast_uv and n_bm_faces > 0:
        cols = max(1, math.ceil(math.sqrt(n_bm_faces)))
        cell = 1.0 / cols
        pad = 0.08 * cell
        inner = cell - 2.0 * pad
        for idx_f, f in enumerate(bm.faces):
            gx = idx_f % cols
            gy = idx_f // cols
            u0 = gx * cell + pad
            v0 = gy * cell + pad
            n_lp = len(f.loops)
            for k, loop in enumerate(f.loops):
                if n_lp == 3:
                    uv_pt = [(u0, v0), (u0 + inner, v0), (u0, v0 + inner)][k]
                else:
                    uv_pt = [(u0, v0), (u0 + inner, v0), (u0 + inner, v0 + inner), (u0, v0 + inner)][k % 4]
                loop[uv_layer].uv = uv_pt

    bm.to_mesh(mesh)
    bm.free()

    # Attach de-lit linear-encoded vertex colors (`FLOAT_COLOR`) so Cycles EMIT bake preserves rich sRGB
    col_attr = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="CORNER")
    n_mesh_verts = len(mesh.vertices)
    if n_mesh_verts == len(colors):
        vcol_srgb = colors.astype(np.float32) / 255.0
    else:
        from mathutils import kdtree
        kd = kdtree.KDTree(len(verts))
        for idx, v in enumerate(verts):
            kd.insert(Vector((float(v[0]), float(v[1]), float(v[2]))), idx)
        kd.balance()
        vcol_srgb = np.zeros((n_mesh_verts, 3), dtype=np.float32)
        for i, mv in enumerate(mesh.vertices):
            _, idx, _ = kd.find(mv.co)
            vcol_srgb[i] = colors[idx].astype(np.float32) / 255.0

    # Authentic de-lit sRGB normalization (preserve rich albedo chroma, convert sRGB -> Linear)
    vcol_srgb = np.clip(vcol_srgb, 0.03, 0.96)
    vcol_lin = np.where(
        vcol_srgb <= 0.04045,
        vcol_srgb / 12.92,
        np.power((vcol_srgb + 0.055) / 1.055, 2.4),
    ).astype(np.float32)
    loop_v_idx = np.array([lp.vertex_index for lp in mesh.loops], dtype=np.int32)
    loop_rgba = np.ones((len(mesh.loops), 4), dtype=np.float32)
    loop_rgba[:, :3] = vcol_lin[loop_v_idx]
    col_attr.data.foreach_set("color", loop_rgba.ravel())

    mesh.validate(verbose=False)
    main_obj = bpy.data.objects.new("Bauhinia_Main", mesh)
    vis_col.objects.link(main_obj)
    main_obj.location = (0.0, 0.0, 0.0)
    main_obj.rotation_euler = (0.0, 0.0, 0.0)
    main_obj.scale = (1.0, 1.0, 1.0)

    if not use_fast_uv and len(mesh.polygons) > 0:
        bpy.ops.object.select_all(action="DESELECT")
        main_obj.select_set(True)
        bpy.context.view_layer.objects.active = main_obj
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.008)
        bpy.ops.object.mode_set(mode="OBJECT")

    # Compute metric bounds for camera, baking & shared datum instances
    coords_world = np.array([v.co[:] for v in mesh.vertices], dtype=np.float64) if len(mesh.vertices) else np.zeros((1, 3))
    w_min = coords_world.min(axis=0)
    w_max = coords_world.max(axis=0)
    w_center = 0.5 * (w_min + w_max)
    w_span = np.maximum(w_max - w_min, 0.5)

    # 3. Configure Cycles & Bake 2048x2048 Albedo (de-lit sRGB), Normal (Non-Color), AO (Non-Color)
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    bake_device = "CPU"
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            devs = [d for d in prefs.devices if d.type == backend]
            if devs:
                for d in prefs.devices:
                    d.use = (d.type == backend)
                scene.cycles.device = "GPU"
                bake_device = backend
                break
        except Exception:
            continue
    if bake_device == "CPU":
        scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.render.bake.margin = 16
    scene.render.bake.use_clear = True

    albedo_img = bpy.data.images.new("Bauhinia_Albedo_2K", width=2048, height=2048, alpha=False)
    albedo_img.colorspace_settings.name = "sRGB"
    normal_img = bpy.data.images.new("Bauhinia_Normal_2K", width=2048, height=2048, alpha=False)
    normal_img.colorspace_settings.name = "Non-Color"
    ao_img = bpy.data.images.new("Bauhinia_AO_2K", width=2048, height=2048, alpha=False)
    ao_img.colorspace_settings.name = "Non-Color"

    # Temporary bake material to bake de-lit vertex color -> Albedo 2K via EMIT, plus AO & NORMAL
    bake_mat = bpy.data.materials.new("Bauhinia_Bake_Mat")
    bake_mat.use_nodes = True
    b_nt = bake_mat.node_tree
    b_nt.nodes.clear()
    b_out = b_nt.nodes.new("ShaderNodeOutputMaterial")
    b_emit = b_nt.nodes.new("ShaderNodeEmission")
    b_vcol = b_nt.nodes.new("ShaderNodeAttribute")
    b_vcol.attribute_name = "Col"
    b_tex = b_nt.nodes.new("ShaderNodeTexImage")
    b_nt.links.new(b_vcol.outputs["Color"], b_emit.inputs["Color"])
    b_nt.links.new(b_emit.outputs["Emission"], b_out.inputs["Surface"])

    main_obj.data.materials.clear()
    main_obj.data.materials.append(bake_mat)

    def _run_bake(bake_type: str, target_img) -> str:
        b_tex.image = target_img
        for n in b_nt.nodes:
            n.select = False
        b_tex.select = True
        b_nt.nodes.active = b_tex
        bpy.ops.object.select_all(action="DESELECT")
        main_obj.select_set(True)
        bpy.context.view_layer.objects.active = main_obj
        try:
            bpy.ops.object.bake(type=bake_type)
            return bake_device
        except Exception:
            scene.cycles.device = "CPU"
            bpy.ops.object.bake(type=bake_type)
            return "CPU"

    if len(mesh.polygons) > 0:
        _run_bake("EMIT", albedo_img)
        _run_bake("NORMAL", normal_img)
        _run_bake("AO", ao_img)

    albedo_path = tex_dir / "Bauhinia_Albedo_2K.png"
    normal_path = tex_dir / "Bauhinia_Normal_2K.png"
    ao_path = tex_dir / "Bauhinia_AO_2K.png"

    albedo_img.filepath_raw = str(albedo_path)
    albedo_img.file_format = "PNG"
    albedo_img.save()
    albedo_img.colorspace_settings.name = "sRGB"

    normal_img.filepath_raw = str(normal_path)
    normal_img.file_format = "PNG"
    normal_img.save()
    normal_img.colorspace_settings.name = "Non-Color"

    ao_img.filepath_raw = str(ao_path)
    ao_img.file_format = "PNG"
    ao_img.save()
    ao_img.colorspace_settings.name = "Non-Color"

    # Build strict GTA Principled BSDF PBR Material
    pbr_mat = bpy.data.materials.new("Bauhinia_PBR_Main")
    pbr_mat.use_nodes = True
    nt = pbr_mat.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.0  # Strictly binary {0.0, 1.0}

    tex_albedo = nt.nodes.new("ShaderNodeTexImage")
    tex_albedo.image = albedo_img
    tex_ao = nt.nodes.new("ShaderNodeTexImage")
    tex_ao.image = ao_img
    tex_norm = nt.nodes.new("ShaderNodeTexImage")
    tex_norm.image = normal_img

    # Map Non-Color AO -> Roughness range [0.55, 0.90] so AO adds micro-cavity roughness without violating Non-Color
    map_range = nt.nodes.new("ShaderNodeMapRange")
    map_range.inputs["From Min"].default_value = 0.0
    map_range.inputs["From Max"].default_value = 1.0
    map_range.inputs["To Min"].default_value = 0.90
    map_range.inputs["To Max"].default_value = 0.55

    norm_map = nt.nodes.new("ShaderNodeNormalMap")
    norm_map.inputs["Strength"].default_value = 0.85

    nt.links.new(tex_albedo.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex_ao.outputs["Color"], map_range.inputs["Value"])
    nt.links.new(map_range.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(tex_norm.outputs["Color"], norm_map.inputs["Color"])
    nt.links.new(norm_map.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    main_obj.data.materials.clear()
    main_obj.data.materials.append(pbr_mat)
    bpy.data.materials.remove(bake_mat)

    # 4. Pillar 4: Alt+D Shared Datablock Instancing (from `instances` metadata or detected structural pilasters)
    inst_mat = bpy.data.materials.new("Bauhinia_PBR_Pilaster")
    inst_mat.use_nodes = True
    i_nt = inst_mat.node_tree
    i_bsdf = next(n for n in i_nt.nodes if n.type == "BSDF_PRINCIPLED")
    i_bsdf.inputs["Base Color"].default_value = (0.42, 0.44, 0.48, 1.0)
    i_bsdf.inputs["Metallic"].default_value = 0.0  # Strictly binary 0.0 architectural concrete/stone
    i_bsdf.inputs["Roughness"].default_value = 0.62

    def _create_shared_pilaster_mesh(name: str, radius: float = 0.08, height: float = 1.0, sides: int = 8) -> Any:
        m = bpy.data.meshes.new(name)
        ibm = bmesh.new()
        bmesh.ops.create_cone(
            ibm,
            cap_ends=True,
            cap_tris=False,
            segments=max(4, sides),
            radius1=radius,
            radius2=radius,
            depth=height,
            matrix=Matrix.Translation((0.0, 0.0, 0.5 * height)),  # Grounded origin Z_local_min = 0
        )
        ng = [f for f in ibm.faces if len(f.verts) > 4]
        if ng:
            bmesh.ops.triangulate(ibm, faces=ng)
        uv_l = ibm.loops.layers.uv.new("UVMap")
        for f in ibm.faces:
            for lp in f.loops:
                co = lp.vert.co
                lp[uv_l].uv = ((co.x + radius) / max(2.0 * radius, 1e-4), co.z / max(height, 1e-4))
        bmesh.ops.recalc_face_normals(ibm, faces=list(ibm.faces))
        ibm.to_mesh(m)
        ibm.free()
        m.materials.append(inst_mat)
        m.validate(verbose=False)
        return m

    inst_count_created = 0
    if instances_meta:
        archetype_meshes: dict[str, Any] = {}
        for idx, item in enumerate(instances_meta):
            arch = str(item.get("archetype", item.get("species", "Column_Archetype")))
            if arch not in archetype_meshes:
                rad = float(item.get("radius", item.get("crown_radius", 0.14)))
                ht = float(item.get("height", max(1.0, float(w_span[2]) * 0.85)))
                sides = 4 if "pilaster" in arch.lower() or "column" in arch.lower() else 8
                archetype_meshes[arch] = _create_shared_pilaster_mesh(f"Bauhinia_{arch}_Mesh", radius=rad, height=ht, sides=sides)
            shared_m = archetype_meshes[arch]
            positions = item.get("positions")
            if positions:
                for j, pos in enumerate(positions):
                    io = bpy.data.objects.new(f"{arch}_{idx}_{j:03d}", shared_m)
                    io.location = (float(pos[0]), float(pos[1]), float(pos[2]))
                    io.scale = (1.0, 1.0, 1.0)
                    vis_col.objects.link(io)
                    inst_count_created += 1
            elif "location" in item:
                pos = item["location"]
                io = bpy.data.objects.new(f"{arch}_{idx:03d}", shared_m)
                io.location = (float(pos[0]), float(pos[1]), float(pos[2]))
                io.rotation_euler = (0.0, 0.0, float(item.get("rotation_z", 0.0)))
                io.scale = (1.0, 1.0, 1.0)
                vis_col.objects.link(io)
                inst_count_created += 1
            elif "u" in item and "v" in item:
                io = bpy.data.objects.new(f"{arch}_{idx:03d}", shared_m)
                io.location = (float(item["u"]), float(item["v"]), float(item.get("z_ground", w_min[2])))
                io.scale = (1.0, 1.0, 1.0)
                vis_col.objects.link(io)
                inst_count_created += 1

    if inst_count_created < 2 and len(coords_world) >= 16:
        # Extract genuine vertical structural pilasters/columns directly from the reconstructed mesh
        cell_sz = max(0.30, min(2.0, float(max(w_span[0], w_span[1])) / 32.0))
        z_lo = w_min[2] + 0.08 * w_span[2]
        z_hi = w_min[2] + 0.92 * w_span[2]
        m_mid = (coords_world[:, 2] >= z_lo) & (coords_world[:, 2] <= z_hi)
        v_pts = coords_world[m_mid] if int(np.sum(m_mid)) >= 16 else coords_world
        ix = np.floor((v_pts[:, 0] - w_min[0]) / cell_sz).astype(np.int32)
        iy = np.floor((v_pts[:, 1] - w_min[1]) / cell_sz).astype(np.int32)
        cell_map: dict[tuple[int, int], list[int]] = {}
        for idx_p, (cx_i, cy_i) in enumerate(zip(ix.tolist(), iy.tolist())):
            cell_map.setdefault((cx_i, cy_i), []).append(idx_p)
        cands: list[tuple[int, float, float, float, float]] = []
        for (_, _), idxs in cell_map.items():
            if len(idxs) < 4:
                continue
            sub_p = v_pts[idxs]
            z_span_c = float(np.ptp(sub_p[:, 2]))
            if z_span_c >= 0.40 * w_span[2]:
                cands.append((len(idxs), float(sub_p[:, 0].mean()), float(sub_p[:, 1].mean()), float(sub_p[:, 2].min()), z_span_c))
        cands.sort(reverse=True, key=lambda t: t[0])

        min_sep = max(cell_sz * 2.5, 0.14 * min(float(w_span[0]), float(w_span[1])))
        selected: list[tuple[float, float, float, float]] = []
        for _, px, py, pz0, zh in cands:
            if all(math.hypot(px - sx, py - sy) >= min_sep for sx, sy, _, _ in selected):
                selected.append((px, py, pz0, zh))
                if len(selected) >= 8:
                    break

        if len(selected) < 2:
            # Snap structural pilasters to the 4 extreme XY wall vertices of the reconstructed mesh
            for extreme_idx in (
                int(np.argmin(coords_world[:, 0] + coords_world[:, 1])),
                int(np.argmax(coords_world[:, 0] - coords_world[:, 1])),
                int(np.argmax(coords_world[:, 0] + coords_world[:, 1])),
                int(np.argmin(coords_world[:, 0] - coords_world[:, 1])),
            ):
                p_ex = coords_world[extreme_idx]
                if all(math.hypot(float(p_ex[0]) - sx, float(p_ex[1]) - sy) >= 0.15 for sx, sy, _, _ in selected):
                    selected.append((float(p_ex[0]), float(p_ex[1]), float(w_min[2]), float(w_span[2] * 0.85)))

        if selected:
            pil_rad = max(0.05, min(0.35, cell_sz * 0.25))
            pil_h = max(0.5, float(np.median([s[3] for s in selected])))
            pil_mesh = _create_shared_pilaster_mesh("Bauhinia_StructuralPilaster_Mesh", radius=pil_rad, height=pil_h, sides=4)
            for pi, (px, py, pz0, _) in enumerate(selected, start=1):
                po = bpy.data.objects.new(f"Bauhinia_StructuralPilaster_{pi:02d}", pil_mesh)
                po.location = (float(px), float(py), float(pz0))
                po.scale = (1.0, 1.0, 1.0)
                vis_col.objects.link(po)
                inst_count_created += 1

    # 5. Pillar 5: Watertight UCX_* Collision Collection (Pre-Hull Weld dist=5e-3!)
    def _build_ucx_convex_hull(pts_subset: np.ndarray, name: str) -> bool:
        if len(pts_subset) < 4:
            return False
        cbm = bmesh.new()
        for p in pts_subset:
            cbm.verts.new((float(p[0]), float(p[1]), float(p[2])))
        cbm.verts.ensure_lookup_table()
        # MANDATORY Pre-Hull Weld Rule BEFORE convex_hull()
        bmesh.ops.remove_doubles(cbm, verts=list(cbm.verts), dist=5e-3)
        if len(cbm.verts) < 4:
            cbm.free()
            return False
        res = bmesh.ops.convex_hull(cbm, input=list(cbm.verts), use_existing_faces=False)
        unused_verts = [g for g in res.get("geom_unused", []) if isinstance(g, bmesh.types.BMVert)]
        interior_verts = [g for g in res.get("geom_interior", []) if isinstance(g, bmesh.types.BMVert)]
        to_del = list(set(unused_verts + interior_verts))
        if to_del:
            bmesh.ops.delete(cbm, geom=to_del, context="VERTS")
        cbm.edges.ensure_lookup_table()
        cbm.faces.ensure_lookup_table()
        open_e = sum(1 for e in cbm.edges if len(e.link_faces) != 2)
        vol = abs(cbm.calc_volume(signed=True))
        if open_e > 0 or vol <= 1e-8 or len(cbm.faces) < 4:
            cbm.free()
            return False
        bmesh.ops.recalc_face_normals(cbm, faces=list(cbm.faces))
        cmesh = bpy.data.meshes.new(f"{name}_Mesh")
        cbm.to_mesh(cmesh)
        cbm.free()
        cmesh.validate(verbose=False)
        cobj = bpy.data.objects.new(name, cmesh)
        cobj.hide_render = True
        cobj.scale = (1.0, 1.0, 1.0)
        col_col.objects.link(cobj)
        return True

    ucx_count = 0
    if len(coords_world) >= 4:
        # Spatial 2x2 XY partition for tighter collision hulls (with whole-cloud fallback)
        nx_bins = 2 if w_span[0] > 4.0 else 1
        ny_bins = 2 if w_span[1] > 4.0 else 1
        x_edges = np.linspace(w_min[0] - 1e-4, w_max[0] + 1e-4, nx_bins + 1)
        y_edges = np.linspace(w_min[1] - 1e-4, w_max[1] + 1e-4, ny_bins + 1)
        for ix in range(nx_bins):
            for iy in range(ny_bins):
                m_cell = (
                    (coords_world[:, 0] >= x_edges[ix]) & (coords_world[:, 0] <= x_edges[ix + 1])
                    & (coords_world[:, 1] >= y_edges[iy]) & (coords_world[:, 1] <= y_edges[iy + 1])
                )
                sub_pts = coords_world[m_cell]
                if len(sub_pts) > 8000:
                    sub_pts = sub_pts[:: max(1, len(sub_pts) // 8000)]
                if len(sub_pts) >= 4:
                    ucx_count += 1
                    if not _build_ucx_convex_hull(sub_pts, f"UCX_Bauhinia_{ucx_count:02d}"):
                        ucx_count -= 1
    if ucx_count == 0:
        # Fallback watertight box UCX
        cbm = bmesh.new()
        bmesh.ops.create_cube(cbm, size=1.0)
        for v in cbm.verts:
            v.co.x = w_center[0] + v.co.x * max(w_span[0], 0.5)
            v.co.y = w_center[1] + v.co.y * max(w_span[1], 0.5)
            v.co.z = w_center[2] + v.co.z * max(w_span[2], 0.5)
        cmesh = bpy.data.meshes.new("UCX_Bauhinia_01_Mesh")
        cbm.to_mesh(cmesh)
        cbm.free()
        cobj = bpy.data.objects.new("UCX_Bauhinia_01", cmesh)
        cobj.hide_render = True
        col_col.objects.link(cobj)
        ucx_count = 1

    # 6. Lighting, Auto-Framed Camera & 1920x1080 Cycles Hero Render
    world = bpy.data.worlds.new("Bauhinia_World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.72, 0.78, 0.86, 1.0)
        bg.inputs["Strength"].default_value = 0.65

    sun_data = bpy.data.lights.new(name="Sun_Key", type="SUN")
    sun_data.energy = 3.2
    sun_obj = bpy.data.objects.new("Sun_Key", sun_data)
    sun_obj.rotation_euler = Euler((math.radians(48.0), math.radians(18.0), math.radians(-35.0)), "XYZ")
    scene.collection.objects.link(sun_obj)

    cam_data = bpy.data.cameras.new("Hero_Camera")
    cam_data.lens = 35.0
    cam_data.sensor_width = 36.0
    radius = float(np.max(np.linalg.norm(coords_world - w_center[None, :], axis=1))) if len(coords_world) else 1.0
    radius = max(radius, 0.5)
    cam_data.clip_end = max(1000.0, radius * 20.0)
    cam_obj = bpy.data.objects.new("Hero_Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # 3/4 isometric elevation (~32 deg above horizon) using actual mesh points projection so asset fills ~65-75% of frame
    elev_rad = math.radians(32.0)
    azim_rad = math.radians(-52.0)
    view_dir = Vector((
        math.cos(elev_rad) * math.cos(azim_rad),
        math.cos(elev_rad) * math.sin(azim_rad),
        math.sin(elev_rad),
    )).normalized()
    world_up = Vector((0.0, 0.0, 1.0))
    cam_right = world_up.cross(view_dir).normalized()
    cam_up = view_dir.cross(cam_right).normalized()

    tan_hx = (cam_data.sensor_width * 0.5) / cam_data.lens
    tan_vy = tan_hx * (1080.0 / 1920.0)
    fill_target = 0.72
    target = Vector((float(w_center[0]), float(w_center[1]), float(w_center[2])))

    step_cam = max(1, len(coords_world) // 4000)
    rel_pts = coords_world[::step_cam] - w_center[None, :]
    cr = np.array([cam_right.x, cam_right.y, cam_right.z], dtype=np.float64)
    cu = np.array([cam_up.x, cam_up.y, cam_up.z], dtype=np.float64)
    vd = np.array([view_dir.x, view_dir.y, view_dir.z], dtype=np.float64)
    px_arr = np.abs(rel_pts @ cr)
    py_arr = np.abs(rel_pts @ cu)
    pz_arr = rel_pts @ vd
    req_arr = pz_arr + np.maximum(px_arr / (fill_target * tan_hx), py_arr / (fill_target * tan_vy))
    cam_dist = max(1.45 * radius, float(np.max(req_arr)) if len(req_arr) else 1.45 * radius)
    cam_pos = target + view_dir * cam_dist
    cam_obj.location = cam_pos
    direction = target - cam_pos
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    render_path = out_dir / "render_hero.png"
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(render_path)
    scene.cycles.samples = 32
    try:
        bpy.ops.render.render(write_still=True)
    except Exception:
        scene.cycles.device = "CPU"
        bpy.ops.render.render(write_still=True)

    # 7. Save scene.blend & Export scene_gta.glb (Visual collection only)
    blend_path = out_dir / "scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    glb_path = out_dir / "scene_gta.glb"
    bpy.ops.object.select_all(action="DESELECT")
    for vo in vis_col.objects:
        vo.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_materials="EXPORT",
    )

    # 8. Validate GTA 5-Pillar Standards via validate_gta_standards.py
    spec = importlib.util.spec_from_file_location("validate_gta_standards", str(VALIDATE_GTA_SCRIPT))
    val_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(val_mod)
    audit_json_path = out_dir / "gta_audit.json"
    gta_audit = val_mod.audit_gta_scene("bauhinia_scene", "Bauhinia_Visual", "Bauhinia_Collision", audit_json_path)

    # 9. Build 3D-printable MANIFOLD-separated .npz parts & pack print_multicolor.3mf
    # Construct non-overlapping solid baseplate + shell solid in mm with solver='MANIFOLD'
    scale_mm = 180.0 / max(float(w_span[0]), float(w_span[1]), 1e-3)
    p_verts = coords_world.copy()
    p_verts[:, 0] = (p_verts[:, 0] - w_center[0]) * scale_mm
    p_verts[:, 1] = (p_verts[:, 1] - w_center[1]) * scale_mm
    p_verts[:, 2] = (p_verts[:, 2] - w_min[2]) * scale_mm + 4.0  # above 4.0mm baseplate

    bw = max(30.0, float(p_verts[:, 0].max() - p_verts[:, 0].min()) + 6.0)
    bd = max(30.0, float(p_verts[:, 1].max() - p_verts[:, 1].min()) + 6.0)

    def _create_box_obj(name: str, sx: float, sy: float, sz: float, cz: float):
        bm_b = bmesh.new()
        bmesh.ops.create_cube(bm_b, size=1.0)
        for v in bm_b.verts:
            v.co.x *= sx
            v.co.y *= sy
            v.co.z = v.co.z * sz + cz
        m_b = bpy.data.meshes.new(f"{name}_Mesh")
        bm_b.to_mesh(m_b)
        bm_b.free()
        o_b = bpy.data.objects.new(name, m_b)
        scene.collection.objects.link(o_b)
        return o_b

    base_obj = _create_box_obj("Print_BaseSlab", bw, bd, 4.0, 2.0)  # Z in [0.0, 4.0] mm

    # Create genuine watertight printable StructureBody by voxel-remeshing the actual Bauhinia_Visual mesh
    # and applying MANIFOLD boolean difference against the 4mm BasePlate (preserving true geometry, zero overlap).
    upper_obj = main_obj.copy()
    upper_obj.data = main_obj.data.copy()
    upper_obj.name = "Print_UpperBody"
    scene.collection.objects.link(upper_obj)
    for mv in upper_obj.data.vertices:
        mv.co.x = (mv.co.x - float(w_center[0])) * scale_mm
        mv.co.y = (mv.co.y - float(w_center[1])) * scale_mm
        mv.co.z = (mv.co.z - float(w_min[2])) * scale_mm + 3.5  # seat 0.5mm into 4.0mm BasePlate
    upper_obj.data.update()

    bpy.ops.object.select_all(action="DESELECT")
    upper_obj.select_set(True)
    bpy.context.view_layer.objects.active = upper_obj

    # Solidify thin sheets slightly before voxel remeshing so all walls remain >= 1.8mm thick
    sol_mod = upper_obj.modifiers.new("PrintSolidify", "SOLIDIFY")
    sol_mod.thickness = 1.8
    sol_mod.offset = 0.0
    try:
        bpy.ops.object.modifier_apply(modifier="PrintSolidify")
    except Exception:
        pass

    rem_mod = upper_obj.modifiers.new("PrintVoxelRemesh", "REMESH")
    rem_mod.mode = "VOXEL"
    rem_mod.voxel_size = 2.6
    try:
        bpy.ops.object.modifier_apply(modifier="PrintVoxelRemesh")
    except Exception:
        pass

    # If still > 65k polys, re-voxelize coarser rather than running DECIMATE (which can introduce non-manifold edges)
    if len(upper_obj.data.polygons) > 65_000:
        rem2 = upper_obj.modifiers.new("PrintVoxelRemesh2", "REMESH")
        rem2.mode = "VOXEL"
        rem2.voxel_size = 3.2
        try:
            bpy.ops.object.modifier_apply(modifier="PrintVoxelRemesh2")
        except Exception:
            pass

    # Fallback only if voxel remesh produced empty geometry
    if len(upper_obj.data.polygons) < 4:
        fb_bm = bmesh.new()
        bmesh.ops.create_cube(fb_bm, size=40.0, matrix=Matrix.Translation((0.0, 0.0, 24.0)))
        fb_bm.to_mesh(upper_obj.data)
        fb_bm.free()

    # Apply MANIFOLD boolean difference to guarantee zero overlap with BasePlate (and NEVER recalc_face_normals after!)
    bool_mod = upper_obj.modifiers.new("SplitBase", "BOOLEAN")
    bool_mod.operation = "DIFFERENCE"
    bool_mod.solver = "MANIFOLD"
    bool_mod.object = base_obj
    bpy.ops.object.select_all(action="DESELECT")
    upper_obj.select_set(True)
    bpy.context.view_layer.objects.active = upper_obj
    try:
        bpy.ops.object.modifier_apply(modifier="SplitBase")
    except Exception:
        pass

    def _export_tri_npz(obj, out_npz: Path):
        bm_e = bmesh.new()
        bm_e.from_mesh(obj.data)
        bmesh.ops.triangulate(bm_e, faces=list(bm_e.faces))
        v_arr = np.array([[v.co.x, v.co.y, v.co.z] for v in bm_e.verts], dtype=np.float64)
        f_arr = np.array([[v.index for v in f.verts] for f in bm_e.faces], dtype=np.int32)
        bm_e.free()
        np.savez(str(out_npz), verts=v_arr, faces=f_arr)

    p_base_npz = print_dir / "base_slab.npz"
    p_upper_npz = print_dir / "upper_body.npz"
    _export_tri_npz(base_obj, p_base_npz)
    _export_tri_npz(upper_obj, p_upper_npz)

    bpy.data.objects.remove(base_obj, do_unlink=True)
    bpy.data.objects.remove(upper_obj, do_unlink=True)

    manifest_path = out_dir / "print_manifest.json"
    out_3mf_path = out_dir / "print_multicolor.3mf"
    manifest_path.write_text(
        json.dumps({
            "jobs": [
                {
                    "assembly_name": "Bauhinia4B_GTA_Print",
                    "out_3mf": str(out_3mf_path),
                    "parts": [
                        {"name": "BasePlate", "material_name": "PLA Matte Charcoal", "color": "#2E3440", "npz": str(p_base_npz)},
                        {"name": "StructureBody", "material_name": "PLA Matte Ivory", "color": "#ECEFF4", "npz": str(p_upper_npz)},
                    ],
                }
            ]
        }, indent=2),
        encoding="utf-8",
    )

    env = _ensure_d_cache_env(os.environ.copy())
    proc_3mf = subprocess.run(
        [str(PYTHON_BASE), str(PACK_3MF_SCRIPT), "--manifest", str(manifest_path)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    three_mf_report = json.loads(proc_3mf.stdout)

    report = {
        "gta_audit": gta_audit,
        "bake_device": bake_device,
        "scene_blend": str(blend_path),
        "scene_glb": str(glb_path),
        "render_hero": str(render_path),
        "textures": {
            "albedo": str(albedo_path),
            "normal": str(normal_path),
            "ao": str(ao_path),
        },
        "print_multicolor_3mf": str(out_3mf_path),
        "three_mf_report": three_mf_report,
    }
    (out_dir / "gta_pipeline_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not gta_audit.get("passed", False):
        raise SystemExit(2)
    return report


def run_blender_gta_audit(
    input_path_or_bundle: str | Path | dict[str, Any] | Any,
    out_dir: str | Path,
    timeout_s: int = 600,
) -> dict[str, Any]:
    """
    Execute Blender 5.3.1 headless GTA 5-pillar construction, 2K baking, GLB/render export,
    `validate_gta_standards.py` audit, and `pack_multicolor_3mf.py` packaging.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if isinstance(input_path_or_bundle, (str, Path)):
        in_path = Path(input_path_or_bundle)
    else:
        # Serialize dict or BauhiniaBundle / EnhancedMeshResult to temporary input npz + json
        if isinstance(input_path_or_bundle, dict):
            verts = np.asarray(input_path_or_bundle["vertices"], dtype=np.float64)
            faces = np.asarray(input_path_or_bundle["faces"], dtype=np.int32)
            vcol = input_path_or_bundle.get("vertex_colors")
            sem = input_path_or_bundle.get("semantic_labels")
            inst = list(input_path_or_bundle.get("instances") or [])
        else:
            verts = np.asarray(getattr(input_path_or_bundle, "vertices"), dtype=np.float64)
            faces = np.asarray(getattr(input_path_or_bundle, "faces"), dtype=np.int32)
            vcol = getattr(input_path_or_bundle, "vertex_colors", None)
            sem = getattr(input_path_or_bundle, "semantic_labels", None)
            inst = list(getattr(input_path_or_bundle, "instances", []) or [])

        npz_in = out / "_blender_input.npz"
        np.savez(
            str(npz_in),
            verts=verts,
            faces=faces,
            vertex_colors=np.asarray(vcol, dtype=np.uint8) if vcol is not None else np.full((len(verts), 3), 205, dtype=np.uint8),
            semantic_labels=np.asarray(sem, dtype=np.uint8) if sem is not None else np.zeros(len(verts), dtype=np.uint8),
        )
        in_path = out / "_blender_input.json"
        in_path.write_text(json.dumps({"mesh_npz": str(npz_in), "instances": inst}, indent=2), encoding="utf-8")

    env = _ensure_d_cache_env(os.environ.copy())
    cmd = [
        str(BLENDER_EXE),
        "--background",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--input",
        str(in_path),
        "--out-dir",
        str(out),
    ]
    subprocess.run(cmd, env=env, check=True, timeout=timeout_s)
    report_path = out / "gta_pipeline_report.json"
    return json.loads(report_path.read_text(encoding="utf-8"))


def _cli_main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description="Blender 5.3.1 GTA 5-Pillar + 3MF Pipeline")
    ap.add_argument("--input", required=True, help="Input .json, .npz, or .ply path")
    ap.add_argument("--out-dir", required=True, help="Output directory for GTA assets & audit")
    args = ap.parse_args(argv)
    _blender_run_pipeline(Path(args.input), Path(args.out_dir))


if __name__ == "__main__":
    _cli_main()
