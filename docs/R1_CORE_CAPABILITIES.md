# R1: Session Algorithm Capability Synthesis & Core Capability Requirements (CCR-01 – CCR-10)

> **Source Audit**: Synthesized from 796 historical engineering sessions in `conversation_summaries.db` (62 reconstruction/3D/CAD/LLM sessions), `architectural-3d-reconstruction` (`SKILL.md` + `analyze_references.py`, `validate_gta_standards.py`, `pack_multicolor_3mf.py`), `brain/` walkthroughs (`d8753881`, `69788baf`, `05532f00`), and local `D:\Dev` repositories (`manifold_scan2cad`, `treeseg`, `bim/MFS_Rebuild`, `neuroquest-3dgs`).

---

## 1. Cross-Session Algorithmic Capability Inventory

### 1.1 Unclipped Streaming Point Cloud & Multi-Modal Ingestion
- **Evidence**: `analyze_references.py` (`load_las_subsampled`, `extract_dense_roi`, `load_splat_valid`), `MFS_Rebuild/work/local.py`, `MindCloudGo2` (`IBOctree` LAS/LAZ streamer).
- **Algorithms**:
  - Chunked LAS/LAZ streaming (`1M–2M` points/chunk, `--max-range-m 0` unclipped mode for `>150 m` structures up to `443 m` piers and `352M`-pt scans).
  - Automatic 16-bit vs 8-bit RGB normalization (`r >> 8` when `max > 255`).
  - Memory-mapped 3DGS `.splat` structural filtering (`alpha > 140`, `scale_{x,y,z} < 1.5 m`, sky/floater culling) aligned into the shared metric Z-up coordinate frame.
  - Stride-1 dense ROI extraction (`extract_dense_roi`, e.g., `11.93M` pts around monument cores) preserving sub-centimeter surface detail without global downsampling loss.

### 1.2 Canonical Orientation, Manhattan Alignment & Orthographic Reference Extraction
- **Evidence**: `analyze_references.py` (`find_building_rotation`), `manifold_scan2cad/mt_pcd_2_cad.py` (`calculate_rotation_angle_from_walls`), `db7bd1f3` (Home `-36.825°` principal axis alignment + mirror reflection noise rejection).
- **Algorithms**:
  - **1D Projection Sharpness Maximization**: Coarse-to-fine angular sweep (`-45°..+45°` step `1°`, fine `±2°` step `0.05°`) maximizing $\sum h_u^2 + \sum h_v^2$ over 0.4 m bins to align principal walls orthogonally (`-V` front view, `U`-symmetric).
  - **Hough Line Wall Alignment**: High-density XY occupancy projection + `cv2.HoughLinesP` / standard Hough transform weighted by line continuity and length.
  - **2D Connected-Component Core Cropping**: Histogram2D (`2.0 m` cells) + `cv2.connectedComponentsWithStats` to isolate the primary structural core and reject stray far-field outliers.
  - **Automated Meter-Gridded Ortho & Thin-Slab Elevations**: Z-sorted top-down RGB/Turbo height orthophotos and front/rear/west/east thin-slab facade projections (`16 px/m`).

### 1.3 GTA 4-Archetype High-Fidelity Surface & Architectural Reconstruction
- **Evidence**: `architectural-3d-reconstruction/SKILL.md`, `d8753881/walkthrough.md` (Santa Monica Pier `455` objs / `35k` faces, Crypto Kobe `17.9k` faces, Shooting Range `67.1k` faces, TCL Chinese Theatre `12.5k` faces), `3162e0fa` (Griffith Observatory), `5d98e538` (HKU Main Building), `64381437` (Crypto.com Arena `build_v1..v4`).
- **Algorithms**:
  - **Archetype A (Long-Span Infrastructure & Mechanical Rides)**: HSV accent-space centerline extraction (`Z_deck` filtering + directional nearest-neighbor 3D spline chaining) and parametric multi-component mechanical modeling with `Alt+D` instancing (`406/455` shared instances on Santa Monica Pier).
  - **Archetype B (Dense Organic Monuments & Statues)**: `7–8.5 mm` 3D voxel occupancy + `scipy.ndimage.binary_fill_holes` + largest connected component + Marching Cubes + Taubin smoothing + `QuadriFlow` (~18k quad-dominant faces) + **Plinth-Seam Crop Rule** (morphological ankle footprint downward projection to eliminate collar air-gaps) + `2048×2048` Cycles `NORMAL`/`AO` bake from `400k+`-face sculpt.
  - **Archetype C (Vegetated Terrain & Botanical Landscapes)**: `1.0 m` hole-free DEM via minimum-Z binning, `distance_transform_edt` extrapolation, and morphological `grey_opening` + Gaussian smoothing; de-lit multi-octave bilinear `sRGB` ground albedo; CHM watershed tree detection; discrete `1:1` botanical archetypes (`Pine`, `LiveOak`, `ChaparralOak`, `Shrub`) with procedural `1024×1024` bark/leaf textures and direct `bm.loops.layers.uv` cylindrical/triplanar UV assignment (`<2 s` for `50k+` tris).
  - **Archetype D (Curved-Roof Landmarks & Urban Plazas)**: Multi-ring quad perimeter lofting for concave pagoda roofs, upturned dragon-horn eaves, surface-hugging standing-seam ribs, `cage_extrusion <= 0.22 m` relief baking, and `mesh.validate()` pre-export topology verification.

### 1.4 Scan-to-BIM, Scan-to-CAD & Indoor Vectorization
- **Evidence**: `bim/MFS_Rebuild/work/` (`95.24M`-pt garage -> `6,558` IFC4 objects + `MFS_Plan.dxf` + `MFS_Garage.blend` + `Signage.html`), `manifold_scan2cad/mt_pcd_2_cad.py`, `83989394` (`pointcloud-to-cad` mobile skill).
- **Algorithms**:
  - **Floor/Ceiling Separation**: Z-histogram peak detection + Gaussian-smoothed lower/upper height fields (`fl`, `cl`) with ramp-polygon exclusion (`inr()`).
  - **Verticality & Normal Band Filtering**: Filter points `0.6–2.4 m` above local floor `fl` with horizontal normal constraint (`|n_z|` small / `|f| > 0.94`) to extract columns (`775`) and walls (`1,825` segments), suppressing vehicle/ceiling-slab artifacts via Z-span continuity (`ptp(z) >= 0.95 m`).
  - **Constrained Delaunay Slab Meshing**: 2 m × 2 m tiled boundary intersection + `shapely.constrained_delaunay_triangles` extruded to metric slab thickness (`0.20 m` floor, `0.18 m` roof) with verified closed edge half-edge invariants (`validate.py`: `n == 1` and `d[b,a] == 1`).
  - **Watershed Room Segmentation & Greedy Rectangle Fitting**: Distance transform on 2D occupancy grid + `skimage.segmentation.watershed` + `skeletonize` + iterative greedy largest-rectangle decomposition -> `ezdxf` R2010 layered millimeter CAD (`A-WALL`, `A-COLS`, `A-RAMP`, `A-PAINT`, `A-SIGN`, `A-SPACE`) and `ifcopenshell` deterministic `uuid5` GUID `IFC4` BIM export.

### 1.5 Forestry Stem/Crown Segmentation (`treeseg`)
- **Evidence**: `D:\Dev\treeseg\TREESEG_ALGORITHM_SPEC.md`, `src/ground/ground_filter.py`, `src/stem/tree_segmentation.py`, `src/fitting/circle_fit.py`.
- **Algorithms**:
  - Min-Z grid / Cloth Simulation Filter (CSF) ground separation + height normalization (`z_norm = z - ground_z`).
  - Breast-height (`1.3 m ± 0.05 m`) stem slice extraction + planar DBSCAN (`eps = 0.05–0.10 m`, `min_samples = 15–30`) + algebraic/geometric 2D circle fitting (`(x-a)^2 + (y-b)^2 = r^2`, DBH `2r`, `fit_rmse`) + CHM local-maxima watershed crown delineation.

### 1.6 Multi-View Fisheye 3DGS Rig Alignment & Out-of-Core Octree LOD
- **Evidence**: `d14a263f` (Fisheye Rig COLMAP 4.2.0 + `calib_result5216.yaml`), `ec9ea08f`/`f35ab752`/`05532f00` (`MindCloudGo2` WASM/WebGPU).
- **Algorithms**:
  - Dual-fisheye epipolar rig calibration + COLMAP SfM pose alignment + 3DGS optimization.
  - Unbalanced `IBOctree` hierarchical spatial indexing with Screen-Space Error (SSE) frustum culling (`<320 ms` LOD0 first frame on `17.86M`-pt scans) + TSDF Marching Cubes surface extraction + EDL/X-Ray shading.

### 1.7 GTA 5-Pillar Validation, Watertight `MANIFOLD` 3D Printing & Detachable CAD
- **Evidence**: `validate_gta_standards.py`, `pack_multicolor_3mf.py`, `69788baf` (Fusion 360 36-part `0.05 mm` fit clearance).
- **Algorithms**:
  - Programmatic Blender 5.x audit (`audit_gta_scene`): `ngon_faces == 0`, `scale == (1,1,1)`, `ShaderNodeBsdfPrincipled` with `sRGB` de-lit albedo / `Non-Color` maps / binary `Metallic in {0, 1}`, `Alt+D` datablock sharing, and `UCX_*` watertight collision hulls (`open_edges == 0`, `volume > 0`, pre-hull `remove_doubles dist=5e-3`).
  - Multi-color print engineering: Blender `solver="MANIFOLD"` sequential boolean separation, zero post-boolean `recalc_face_normals`, `Z_min = 0.0 mm` on `>= 3.5 mm` baseplate, `float64` `.npz` -> `<basematerials>` + `<components>` `.3mf` validated with zero slicer defects (`edges_fixed=0, degenerate_facets=0, backwards_edges=0`).

### 1.8 Edge 4B Model Driven 3D Generation & Mobile Acceleration
- **Evidence**: `c2a90f8a`/`df51620a`/`a381a244` (`Qwen3.5-4B-GLB-3D-Coder`), `83989394` (Flutter + `flutter_llama` mobile pointcloud-to-CAD).
- **Capability Gap Identified**: Existing sessions used 4B LLMs only for *text-to-Three.js code generation* or *tool-calling wrappers*, NOT as a **geometric point-cloud-to-3D collaborative student model distilled from SOTA 3D reconstructors** with **iterative self-enhancing multi-path reconstruction**. Closing this gap is the central thesis of `3dcon`.

---

## 2. Core Capability Requirements (CCR-01 – CCR-10)

| ID | Capability Name | Mandatory Algorithmic Mechanism | Quantitative Acceptance Threshold |
|---|---|---|---|
| **CCR-01** | **Unclipped Streaming & Hybrid Ingestion** | Chunked LAS/LAZ (`1M` pts/chunk, `--max-range-m 0`) + memmap 3DGS `.splat`/`.ply` ingestion with 8/16-bit RGB normalization & outlier culling | Handles `1M–350M+` pts within `< 8 GB` host RAM; zero NaN/Inf coordinates; ingestion throughput `>= 5M pts/s` |
| **CCR-02** | **Canonical Alignment & Structural Primitives** | Coarse-to-fine 1D projection sharpness + Hough wall orientation + 2D connected-component core isolation | Rotational alignment error `<= 0.5°` on Manhattan buildings; deterministic canonical frame (`-V` front, `Z_min = 0`) |
| **CCR-03** | **Scarcity-Resilient Multi-Path Completion ("方恨少")** | Multi-path geometric complementarity (4 sign-consistent truncated SDF petals: cavity-aware shell/solid O-voxel, kernel/normal implicit, analytical CAD/DEM, ray/slab free-space carving TSDF + Petal 5 manifold repair) | Preserves hollow indoor cavities while keeping exterior solids watertight; completes sparse scans (`10%–25%`) with `CD-L2` beating Open3D Screened Poisson (`>= 25%` reduction) |
| **CCR-04** | **4B Collaborative Distillation & Draft-Verify Acceleration** | Distilled `3.6B–4.05B`-param (`~3.88B`) student network with scale-normalized SDF loss ($\|\hat{s}-s^{\mathcal{T}}\|_1/\tau$), `L=8/16/34` hierarchical block-token early-exit (`<= 2,048–4,096` blocks, `~910M` active at `L=8`), cached inference batching, & pure confidence gating $\bar{\gamma}_b \ge \tau_{\text{accept}}$ | Student parameter count verified `3.6e9 <= numel <= 4.05e9` (runs in `<= 24 GB` VRAM); `teacher_ratio <= 0.25`; single-pass `iter=0` `fidelity_retention_vs_teacher >= 95%`; warmed scene-scale (`>= 16k` pts) `field_speedup >= 2.5x` |
| **CCR-05** | **Self-Enhancing Iterative Refinement (多路紫金花)** | Normalized 5-petal SDF fusion + Vectorized Surface Nets (`2×2` saddle resolution) + bidirectional residual vs immutable raw input $P^{(0)}$ + monotonic rollback guard | Unconfounded gain of `max_iters=3` over `iter=0`: monotonic bidirectional CD-L2 reduction and Normal Consistency / F-Score improvement |
| **CCR-06** | **GTA 5-Pillar Topology & Mesh Cleanliness** | Quad-dominant remeshing / watertight kernel extraction, `remove_doubles`, `validate()`, unit transforms | `ngon_faces == 0`, `non_unit_scale == []`, `mesh.validate()` zero warnings, `open_boundary_edges == 0` on watertight parts |
| **CCR-07** | **Decoupled Principled BSDF & 2K Baking** | De-lit `sRGB` albedo, `Non-Color` `2048×2048` Normal/AO/Roughness, binary `Metallic in {0.0, 1.0}` | `validate_gta_standards.py` `bad_materials == []`; Cycles/GLB render without sky/shadow baking bleed |
| **CCR-08** | **Semantic Instancing & Watertight `UCX_*` Physics** | `Alt+D` shared datablock instancing + pre-hull welded (`5e-3`) convex-hull `UCX_*` collision proxies | `shared_mesh_instances > 0` on repetitive scenes; `invalid_ucx == []` (`open_edges == 0`, `volume > 0`) |
| **CCR-09** | **CAD / BIM & Multi-Color `MANIFOLD` Print Export** | Layered millimeter `DXF` + `IFC4` GUID BIM + `MANIFOLD` boolean multi-color `.3mf` / `.glb` | `edges_fixed == 0`, `degenerate_facets == 0`, `z_min_mm == 0.0` on printables; valid `.glb` & `.dxf` round-trip reload |
| **CCR-10** | **Reproducible Benchmarking & Automated Regression Gate** | Deterministic fixed-seed evaluation across real `D:\` LAS/PLY datasets + headless Blender 5.3 audit | Automated `unittest`/`pytest` + benchmark JSON/CSV reports; 100% real measured metrics (zero fabricated numbers) |
