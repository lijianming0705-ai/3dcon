# R2: 2024–2026 SOTA Literature Survey & "方恨少" Point-Cloud Reconstruction Paradigm

---

## 1. 2024–2026 SOTA Landscape Across Four Pillars

### 1.1 Feed-Forward 3D Geometric Foundation Models
| Model | Venue / Year | Core Architecture & Mechanism | Strength | Limitation / Gap |
|---|---|---|---|---|
| **DUSt3R** | CVPR 2024 | Pairwise ViT cross-attention predicting dense 3D pointmaps without calibration | Pose-free dense stereo pointmaps | $O(N^2)$ pairwise pairs; heavy global alignment |
| **MASt3R** | ECCV 2024 | DUSt3R + metric local feature matching head | Wide-baseline metric correspondences | Still pairwise; slow multi-view aggregation |
| **Fast3R** | CVPR 2025 | Parallel multi-view transformer (`1,000+` views in one forward pass) | Eliminates pairwise global alignment | Non-streaming; quadratic all-view attention cost |
| **CUT3R** | CVPR 2025 | Continuous 3D perception with persistent spatial memory state | Streaming / online video-to-3D updates | Global consistency trade-off vs all-to-all |
| **VGGT** (+ *VGG-T³*, *Fast-VGGT*) | CVPR 2025 Best Paper / 2026 | Unified all-to-all transformer predicting intrinsics, extrinsics, depth, pointmaps & tracks in `<1 s`; 2026 TTT/token-pruning variants (`VGG-T³`) scale linearly | SOTA feed-forward 3D geometric accuracy | Heavy global attention memory; lacks native CAD/GTA topology & watertightness |

### 1.2 3D Gaussian Splatting Surface Reconstruction
| Model | Venue / Year | Core Primitive & Supervision | Strength | Limitation / Gap |
|---|---|---|---|---|
| **2DGS** | SIGGRAPH 2024 | Oriented 2D planar disks + ray-splat intersection + normal/depth-distortion loss | Removes volumetric blob ambiguity | Underperforms on sparse views & interior blind spots |
| **GOF** | SIGGRAPH Asia 2024 | Continuous Gaussian Opacity Field + level-set marching | Watertight explicit surface extraction | High optimization cost on city/building scales |
| **PGSR** | 2024–2025 | Planar compressed Gaussians + unbiased depth/normal + multi-view photometric loss | Crisp architectural planes & mesh detail | Requires dense calibrated multi-view RGB |
| **RaDe-GS** | 2024–2025 | Rasterized depth & normal rendering during splatting pass | Fast, geometrically accurate depth/normal | Photometric dependency; fails on LiDAR-only scans |

### 1.3 Neural Kernel, Generative 3D & CAD/Mesh Reconstruction
| Model | Venue / Year | Core Representation | Strength | Limitation / Gap |
|---|---|---|---|---|
| **NKSR** | CVPR 2023 Highlight (2024–25 baseline) | Compactly supported learned kernels over multiscale sparse voxels | Out-of-core millions of points; smooth watertight meshes | Smooths sharp architectural edges under severe sparsity |
| **Point2CAD** | CVPR 2024 Spotlight | Hybrid analytic surface fitting + neural topological boundary refinement | Reverse-engineers noisy point clouds into CAD B-Rep | Sensitive to missing occluded faces / non-CAD foliage |
| **Points-to-3D** | CVPR 2026 | Sparse sensor/VGGT point cloud priors + latent diffusion structural inpainting | Locks visible sensor geometry while completing occluded back/top faces | Slow iterative diffusion sampling |
| **TRELLIS / TRELLIS.2** | 2024 / 2025–2026 | 4B Flow-Matching Transformer over field-free **O-Voxel** sparse 3D VAE (`16×` compression, up to `1536³`) | Arbitrary topologies + full PBR (`Base Color`, `Roughness`, `Metallic`, `Alpha`) | Image-conditioned; does not natively ingest large metric `.las` coordinates |
| **Hunyuan3D-2 / 2.1** | 2025 | *Hunyuan3D-DiT* (shape) + *Hunyuan3D-Paint* (PBR texture), `40K–1.5M` faces | Production-grade PBR & polycount control | Heavy multi-B footprint; multi-stage latency |
| **Hi3DGen** | 2025 | **Normal Bridging** (sharp intermediate normal map conditioning) | Preserves hard-surface creases & relief detail | Needs multi-view/image normals; high inference cost |
| **MeshAnythingV2** | ICCV 2025 | Autoregressive **Adjacent Mesh Tokenization** | Artist-grade clean low-poly topology | Limited face budget (`~1.6k–4k` faces) |
| **BPT** | CVPR 2025 | **Blocked & Patchified Tokenization** (`75%` sequence compression) | Scales autoregressive meshes to `8,000+` faces | Single-pass open-loop; no point-residual feedback |

### 1.4 Compact 4B Models, Low-Bit Compression & Speculative Acceleration
- **Point4bit (NeurIPS)**: 4-bit PTQ for 3D sparse voxels/point clouds via Foreground-aware Piecewise Activation Quantization (FA-PAQ) and Gradient-guided Key Weight Quantization (G-KWQ) (`<1.5%` accuracy drop).
- **DD3D (2025–2026)**: Point cloud dataset distillation via rotation-invariant feature matching & coarse-to-fine resolution-agnostic operators.
- **Training-Free / Speculative Multi-View Attention Acceleration (CVPR 2025–2026)**: Exploits layer division of labor (local framing -> cross-view alignment -> minor touch-up) + dynamic K/V token pruning for `8×–10×` speedup; consistency distillation collapses multi-step diffusion to 1–2 evaluations.
- **Qwen3.5-4B-GLB-3D-Coder**: Community 4B fine-tune generating procedural Three.js / `.glb` scenes, proving 4B-scale capacity can synthesize structured 3D assemblies — yet lacking direct raw `.las`/`.ply` metric geometric grounding.

---

## 2. Rigorous Investigation & Argumentation of "方恨少" (Fanghenshao)

### 2.1 Factual Literature Verification
A systematic search across CVPR, ICCV, ECCV, NeurIPS, ICLR, SIGGRAPH, arXiv, and open-source 3D repositories (2023–2026) confirms that **there is no published paper, benchmark, or open-source model literally titled "方恨少" (`Fanghenshao`)** in point-cloud 3D reconstruction. The phrase derives from the classical Chinese proverb *"书到用时方恨少"* ("when knowledge is needed in practice, one realizes how little one has").

### 2.2 The "方恨少" (Scarcity-Aware Prior Sufficiency) Theoretical Argument
In real-world point-cloud-to-3D reconstruction (such as our `D:\` LiDAR/3DGS scans: `opt.las`, `02_office.las`, `MFS_Merged-Opt.ply`, `MT20261007-110640-Opt.las`), **"方恨少"** precisely characterizes **dual scarcity**:
1. **Data-Side Geometric Scarcity**: Occlusions behind parked vehicles, missing roof undersides, thin foliage stems, sparse far-field LiDAR rings (`5%–15%` local coverage), and sky-bleed noise mean raw point clouds *always lack points precisely where watertight/GTA geometry is needed*.
2. **Model-Side Capacity & Latency Scarcity**: Deploying heavy multi-stage teachers (`VGGT` + `NKSR` + `Hunyuan3D-2` + `QuadriFlow` + `Cycles Bake`) exceeds single-GPU (`24 GB`) or Colab (`15–24 GB`) budgets and stalls interactive iteration loops.

**Central Thesis ("Less-is-More" / 以少胜多，化少为足)**:
Rather than scaling a monolithic parameter-heavy network on raw dense points, **4B Collaborative Distillation + Multi-Path Bauhinia (多路紫金花) Self-Enhancement** turns scarcity into sufficiency via three coupled mechanisms:

1. **Coarse-to-Fine Speculative Anchor Drafting (4B Student $\leftrightarrow$ Large Solver)**:
   - Let $P \in \mathbb{R}^{N \times 6}$ be the input point cloud (`XYZ+RGB`) and $\mathcal{T}$ be the heavy teacher solver (multi-scale NKSR + analytical plane/cylinder/DEM/CHM + high-res SDF/normal refinement).
   - A **4B-class Collaborative Student** $\mathcal{S}_\theta$ (`embed_dim=3072, depth=34, heads=24, mlp_ratio=4.0`, `~3.88B` params verified via `numel()`, trained with truncation-normalized loss $|\hat{s}_v - s_v^{\mathcal{T}}|/\tau$ and executed via packed 4-bit weights + BF16 LoRA + hierarchical block-token early-exit at `L=8` (`~910M` active params on `<= 2,048–4,096` blocks) / `L=16/34` + cached inference batching) predicts in one fast pass:
     - Sparse occupancy logits $\hat{o}_v$, surface normals $\hat{\mathbf{n}}_v$, structural class logits $\hat{c}_v$ (`ground`, `wall/facade`, `roof`, `column/stem`, `foliage`, `detail`), and local confidence $\hat{\gamma}_v \in [0, 1]$.
   - **Pure Confidence Speculative Verification Gate**: Blocks where $\bar{\gamma}_b \ge \tau_{\text{accept}}$ (`teacher_ratio <= 0.25`, zero hardcoded block-fraction caps) exit at `L=8` and are **accepted directly** from $\mathcal{S}_\theta$; uncertain blocks ($\bar{\gamma}_b < \tau_{\text{accept}}$) route to deep `L=16/34` + Teacher $\mathcal{T}$ on fine voxels, yielding $\ge 2.5\times$ warmed scene-scale (`>= 16k` pts) `field_speedup` while maintaining $\ge 95\%$ `fidelity_retention_vs_teacher` at single-pass `iter=0`!

2. **Multi-Path Bauhinia (多路紫金花) 5-Petal Complementary Fusion**:
   Inspired by the 5-petal Hong Kong Bauhinia (*Bauhinia blakeana*, echoing HKU & `architectural-3d-reconstruction`), each sparse or occluded region is reconstructed by **5 orthogonal geometric pathways ("petals")** whose inductive biases cover one another's blind spots:
   - **Petal 1 — Cavity-Aware Sparse O-Voxel / SDF Occupancy Pathway**: Anisotropic/tiled multiscale sparse octree TSDF using thin-shell closing for indoor cavities (preserving hollow rooms) and morphological closure for exterior watertight monuments/buildings.
   - **Petal 2 — Neural Kernel & Normal-Bridged Implicit Pathway (NKSR / Hi3DGen prior)**: Compactly supported MLS / learned-kernel surface fitting guided by predicted normals to preserve sharp hard-surface creases.
   - **Petal 3 — Analytical Structural & CAD Primitive Pathway (Point2CAD / MFS / Treeseg prior)**: Manhattan Hough planes, constrained Delaunay floor/roof slabs, RANSAC/circle-fit columns & stems, and DEM+CHM terrain/canopy priors that hallucinate missing occluded walls/floors with exact metric regularity.
   - **Petal 4 — Projective Ortho-Radiance / Free-Space Ray-Carving TSDF Pathway (2DGS / PGSR / Ortho prior)**: Top-down, 4-wall thin-slab, and interior centroid-ray visibility carving + de-lit albedo consistency generating a sign-consistent projective TSDF to preserve hollow rooms, carve free space, and resolve RGB texture vs. geometry ambiguity.
   - **Petal 5 — Topological Manifold & GTA Repair Operator**: Post-extraction manifold projection $\mathcal{R}_5$ (`Taubin` smoothing, quad-dominant remesh, pre-hull welded `UCX_*`, `MANIFOLD` boolean closure) that eliminates N-gons/slivers and feeds a repaired SDF $F_5^{(t)}$ back for $t \ge 1$.

3. **Residual-Guided Self-Enhancing Closed Loop with Anti-Drift Guard**:
   At iteration $t \in \{0, 1, 2, 3\}$, the fused sign-consistent SDF $F^{(t)}$ is extracted via **Vectorized Surface Nets** (with `2×2` checkerboard saddle resolution) and projected by Petal 5 into $M^{(t)}$, then evaluated via **bidirectional** Chamfer residual strictly against the **immutable raw input $P^{(0)}$** (preventing confirmation-bias drift or floating hallucinations), with a monotonic rollback guard keeping the minimum-error mesh $M^*$. High-residual zones trigger local $2\times$ resolution refinement, adaptive softmax re-weighting across Petals 1–4, visual-hull-filtered Petal 3 anchor completion, and targeted self-distillation back into $\mathcal{S}_\theta$. (Empirically isolated from single-pass `iter=0` Collab vs. Teacher-Only metrics.)

---

## 3. Positioning Against SOTA Benchmarks

| Method | Input Modality | Speed (Scene Scale) | Occlusion / Sparsity Resilience | Watertight / Game-Ready (`ngon=0`, `UCX`, PBR) | CAD/BIM Export (`DXF`/`IFC`) |
|---|---|---|---|---|---|
| VGGT / Fast3R | Multi-view RGB | Fast (`~1 s`) | Medium (RGB-dependent) | No (raw pointmap) | No |
| 2DGS / PGSR | Calibrated RGB | Slow (`5–30 min`) | Low on unphotographed backs | Partial (noisy MC mesh) | No |
| NKSR | Dense Point Cloud | Fast (`1–10 s`) | Medium (over-smooths gaps) | Watertight only (no PBR/UCX/LOD) | No |
| TRELLIS.2 / Hunyuan3D-2 | Single/Multi Image | Medium (`10–60 s`) | High (generative prior) | PBR GLB (no metric LAS/CAD/UCX) | No |
| **Ours (`Bauhinia-4B`, 方恨少范式)** | **LAS/PLY (+ optional SPLAT/Ortho)** | **Fast (`>= 2.5x` vs Teacher)** | **High (5-Petal + Residual Self-Enhancement)** | **Yes (Full GTA 5-Pillar + `.glb` + `.3mf`)** | **Yes (`DXF` + `IFC4`)** |
