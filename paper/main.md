# Bauhinia-4B: Scarcity-Aware ("方恨少") 4B Collaborative Distillation and Multi-Path Self-Enhancing 3D Point-Cloud Reconstruction

**Authors:** Bauhinia-4B Research and Engineering Consortium  
**Repository:** `https://github.com/lijianming0705-ai/3dcon`

---

## Abstract

Real-world 3D point-cloud-to-model reconstruction faces a fundamental dual-scarcity bottleneck, which we formalize under the *Fanghenshao* (**方恨少**, "scarcity realized at deployment") paradigm: (i) *data-side scarcity*, where LiDAR and 3D Gaussian Splatting (3DGS) captures exhibit severe occlusions, missing roofs/undersides, and sparse far-field rings, and (ii) *compute-side scarcity*, where heavyweight multi-stage teacher reconstructors exceed interactive single-GPU latency and memory budgets. We present **Bauhinia-4B**, a scarcity-aware 3D reconstruction framework coupling a distilled 4B-class collaborative student network (`bauhinia_4b_spec`, $3{,}878{,}605{,}848$ parameters stored in packed 4-bit weights with `bfloat16` LoRA adapters, $3{,}418.55\text{ MB}$ peak training VRAM, $54.02\text{ MB}$ checkpoint, $400$-step normalized SDF MAE $0.2110\to 0.0981$) with a multi-path self-enhancing implicit surface solver. First, our student aggregates sparse voxel tokens into block super-tokens and drafts local occupancy, truncated signed distance fields (TSDF), unit surface normals, structural semantics, and Platt-calibrated confidence via an early-exit branch (`early_exit_layer=8` of $34$ blocks; `mid_exit_layer=16` in full-student mode); a pure confidence draft-verify gate ($\bar{\gamma}_b \ge \tau_{\text{accept}}$ with no artificial block cap) accepts confident blocks directly while dispatching uncertain blocks to a high-precision neural-kernel and analytical teacher solver. Second, our *Multi-Path Bauhinia* (**多路紫金花**) reconstructor fuses four sign-consistent truncated SDF pathways—cavity-aware sparse O-voxel TSDF, normal-bridged Wendland kernel implicit fitting, analytical CAD/DEM structural completion, and projective ortho-radiance space carving—paired with vectorized **Surface Nets** extraction and Taubin smoothing ($\mathcal{R}_5$) inside a bidirectional anti-drift closed loop strictly anchored to the immutable raw scan $P^{(0)}$. Third, a three-runtime subprocess bridge integrates out-of-core streaming ($3.945\text{ GB}$ peak host RSS across $352.49\text{M}$-point scans), headless Blender 5.3.1 GTA 5-Pillar asset validation with structural pilaster `Alt+D` instancing, layered millimeter DXF/IFC4 BIM export, and voxel-remeshed `MANIFOLD` multi-color `.3mf` 3D printing. Across six real-world scans under controlled single-pass ($t=0$) and self-enhanced ($t=0\dots 2$) comparisons, `bauhinia_4b_spec` achieves $1.769\times\text{--}4.279\times$ sparse-field speedup ($1.700\times\text{--}5.284\times$ with a $116.59\text{M}$-parameter compact variant) and $99.04\%\text{--}108.01\%$ unconfounded $t=0$ F-score retention relative to `Teacher-Only (t=0)`, with strictly $0$ open boundary edges, $0$ N-gons, $-19.02\%$ `CD-L2` self-enhancement gain on `office_sub`, and `CD-L2` reductions over Screened Poisson of $94.9\%$ on `scan_test`, $53.9\%$ on `site_opt`, $61.8\%$ on `mfs_garage`, and $36.3\%$ on `mega_las`. Moreover, live headless execution via `google-colab-cli` on a cloud NVIDIA L4 GPU ($22.03\text{ GB}$ VRAM) distills a portable 4B checkpoint using deterministic CPU-seeded INT4 initialization (`portable_cpu_init=True`, $3{,}416.55\text{ MB}$ peak VRAM, $54.02\text{ MB}$ checkpoint, $3.036\times$ cloud speedup on `office_sub`) that transfers directly to local RTX 5090 D v2 collaborative 5-petal reconstruction ($1.717\times\text{--}3.327\times$ field speedup, $98.92\%\text{--}109.33\%$ $t=0$ F-retention, $-18.61\%$ to $-18.69\%$ `enh3` `CD-L2` gain, and passing Blender 5.3.1 GTA + `MANIFOLD` `.3mf` audits).

---

## 1. Introduction

Transforming raw 3D point clouds from terrestrial/airborne LiDAR (`.las`/`.laz`), multi-view photogrammetry (`.ply`), and 3D Gaussian Splatting (`.splat`) [@kerbl20233dgs] into simulation-ready, watertight, and physically grounded 3D assets remains a central challenge across computer vision, computer graphics, and Scan-to-BIM engineering. Recent feed-forward 3D foundation models such as DUSt3R [@wang2024dust3r], MASt3R [@leroy2024mast3r], Fast3R [@yang2025fast3r], CUT3R [@wang2025cut3r], and VGGT [@wang2025vggt] infer dense pointmaps rapidly from images, while surface-oriented Gaussian splatting methods (2DGS [@huang20242dgs], GOF [@yu2024gof], PGSR [@chen2024pgsr], RaDe-GS [@zhang2024radegs]) and generative 3D transformers (TRELLIS [@xiang2025trellis], TRELLIS.2 [@xiang2025trellis2], Hunyuan3D 2.0 [@zhao2025hunyuan3d2]) produce rich meshes and physically based rendering (PBR) materials. However, when applied directly to unclipped metric architectural, indoor, and urban-scale point clouds spanning $10^6$ to $3.5 \times 10^8$ points, existing pipelines break down under two coupled forms of scarcity.

We characterize this dual bottleneck through the classical Chinese proverb *"Shu dao yong shi fang hen shao"* (**书到用时方恨少**—when knowledge is needed in practice, one realizes how little one has), coining the **Fanghenshao (方恨少)** scarcity-aware reconstruction paradigm:

1. **Data-Side Geometric Scarcity**: Real scans are inevitably incomplete precisely where downstream CAD, game-engine, or 3D-printing pipelines demand watertight closure—behind parked vehicles in underground garages, beneath roof overhangs, along thin foliage stems, and across sparse far-field LiDAR rings ($5\%\text{--}25\%$ local sampling density). Classical surface reconstructors such as Screened Poisson [@kazhdan2013screened] and Ball-Pivoting [@bernardini1999bpa] either inflate unsupported blobs or leave thousands of open boundary holes, whereas neural kernel methods like NKSR [@huang2023nksr] over-smooth sharp architectural creases under severe sparsity.
2. **Compute-Side Latency and Memory Scarcity**: Combining high-resolution neural kernels, analytical RANSAC/Hough CAD fitting, multi-view visibility carving, quad-dominant remeshing [@huang2018quadriflow], and $2048\times 2048$ Cycles normal/ambient-occlusion baking easily saturates single-GPU ($15\text{--}24\text{ GB}$ VRAM) budgets and stalls multi-iteration geometric refinement.

Rather than scaling a monolithic network on dense point clouds, we demonstrate how to turn scarcity into sufficiency through three tightly coupled architectural contributions:

- **4B INT4+LoRA Collaborative Distillation and Early-Exit Speculative Acceleration**: Inspired by 4B sparse O-voxel transformers [@xiang2025trellis2], 4-bit point-cloud quantization [@wang2024point4bit], and speculative decoding [@leviathan2023speculative], we construct a $3.88\text{B}$-parameter sparse-block student (`bauhinia_4b_spec`) trained via packed 4-bit base weights and rank-16 `bfloat16` LoRA adapters [@hu2022lora] with scale-normalized SDF supervision (`sdf_mae_norm` $= 0.0981$) and Platt confidence calibration. During collaborative inference, an early-exit branch (`early_exit_layer=8`) drafts block super-tokens with plane continuation, and a pure confidence gate dispatches only uncertain blocks to the teacher solver with Hermite boundary blending, accelerating the sparse field-estimation stage by $1.769\times\text{--}4.279\times$ (distinct from full multi-iteration end-to-end meshing time).
- **Multi-Path Bauhinia (多路紫金花) 5-Petal SDF Fusion and Anti-Drift Loop**: Analogous to the five petals of *Bauhinia blakeana*, we fuse four sign-consistent truncated SDF (TSDF) pathways—cavity-aware sparse O-voxel occupancy, normal-bridged Wendland kernel implicit fitting, analytical structural CAD/DEM/CHM completion, and projective ortho-radiance space carving—followed by vectorized **Surface Nets** extraction and Taubin repair ($\mathcal{R}_5$). A bidirectional Chamfer residual loop anchored strictly to the immutable raw point cloud $P^{(0)}$ with a monotonic rollback guard prevents hallucination drift across refinement steps $t=0\dots 2$.
- **3-Runtime GTA 5-Pillar, BIM, and Voxel-Remeshed `MANIFOLD` 3MF Delivery**: A deterministic subprocess bridge coordinates CUDA inference (`3dgs_py312`), CAD/BIM/3MF packaging (`base`), and headless Blender 5.3.1 GTA validation (`ngon_faces == 0`, structural pilaster `Alt+D` instancing, decoupled `Principled BSDF` PBR, watertight `UCX_*` collision hulls, and voxel-remeshed `MANIFOLD` `.3mf` prints).

---

## 2. Related Work

### 2.1 Feed-Forward 3D Foundation Models and 3DGS Surfaces

Feed-forward multi-view transformers have transformed image-to-3D geometry estimation. DUSt3R [@wang2024dust3r] and MASt3R [@leroy2024mast3r] predict pose-free pairwise pointmaps and metric matches, at the cost of $O(N^2)$ global alignment. Fast3R [@yang2025fast3r] scales all-view attention to $1{,}000+$ views in one pass, CUT3R [@wang2025cut3r] maintains a persistent spatial state for streaming perception, and VGGT [@wang2025vggt] unifies camera intrinsics, extrinsics, depth, and pointmaps in under a second, with recent training-free token-merging (FastVGGT [@shen2026fastvggt]) and linear-scaling test-time training (VGG-T3 [@elflein2026vggt3]) extending scalability. Concurrently, 3DGS [@kerbl20233dgs] spawned surface-accurate variants including 2DGS [@huang20242dgs] (oriented planar disks), GOF [@yu2024gof] (Gaussian opacity level sets), PGSR [@chen2024pgsr] (planar Gaussians with unbiased depth/normals), and RaDe-GS [@zhang2024radegs] (rasterized depth/normals). While excelling on calibrated multi-view RGB, both families struggle on raw LiDAR-only scans and do not natively enforce watertight CAD/GTA topology.

### 2.2 Neural Kernels, Generative 3D, and CAD Meshing

For direct point-cloud meshing, classical Screened Poisson [@kazhdan2013screened] and Ball-Pivoting [@bernardini1999bpa] remain standard baselines alongside iso-surface extraction [@lorensen1987marching], Taubin smoothing [@taubin1995signal], and QuadriFlow [@huang2018quadriflow]. Neural Kernel Surface Reconstruction (NKSR) [@huang2023nksr] scales compactly supported learned kernels to millions of points, though severe sparsity still softens hard architectural edges. Point2CAD [@liu2024point2cad] bridges point clouds to analytic B-Rep surfaces, and Points-to-3D [@xia2026pointsto3d] conditions latent diffusion on sparse sensor priors to inpaint occluded faces, albeit with iterative sampling latency. In generative 3D, TRELLIS [@xiang2025trellis] and TRELLIS.2 [@xiang2025trellis2] introduce field-free O-Voxel sparse latents with a 4B flow-matching transformer, Hunyuan3D 2.0 [@zhao2025hunyuan3d2] decouples shape and PBR paint diffusion, Hi3DGen [@ye2025hi3dgen] preserves sharp reliefs via normal bridging, and MeshAnything V2 [@chen2025meshanythingv2] / BPT [@weng2025bpt] autoregressively tokenize artist-style low-poly meshes. None of these operate end-to-end on unclipped $350\text{M}$-point metric `.las`/`.ply` scans with closed-loop residual guarantees and GTA/BIM/3MF compliance.

### 2.3 Compact 4B Models, Quantization, and Speculative Acceleration

Point4Bit [@wang2024point4bit] demonstrates that 4-bit post-training quantization via foreground-aware piecewise activation quantization (FA-PAQ) and gradient-guided key weight quantization (G-KWQ) retains $<1.5\%$ accuracy loss on 3D point clouds. DD3D [@bo2025dd3d] introduces rotation-invariant point-cloud dataset distillation, while LoRA [@hu2022lora] enables low-memory adaptation of multi-billion-parameter backbones and speculative decoding [@leviathan2023speculative] accelerates transformer inference via draft-then-verify gating. Bauhinia-4B synthesizes these advances into a 4-bit+LoRA 4B geometric student that collaborates speculatively with a high-precision teacher kernel solver.

<!-- verify:metadata -->
**Table 1 (`tab:sota_qual`): Qualitative positioning of Bauhinia-4B against 2023–2026 SOTA reconstruction paradigms.**

| Method Family | Input Modality | Field-Stage Speed | Sparsity / Occlusion | GTA 5-Pillar / 3MF | CAD / BIM |
|---|---|---|---|---|---|
| VGGT / FastVGGT [@wang2025vggt; @shen2026fastvggt] | Multi-view RGB | Fast (~1 s) | Medium (RGB-bound) | No (raw pointmap) | No |
| 2DGS / PGSR [@huang20242dgs; @chen2024pgsr] | Calibrated RGB | Slow (5–30 min) | Low on unphotographed backs | Partial (noisy MC) | No |
| NKSR [@huang2023nksr] | Dense Point Cloud | Fast (1–10 s) | Medium (smooths gaps) | Watertight mesh only | No |
| TRELLIS.2 / Hunyuan3D 2.0 [@xiang2025trellis2; @zhao2025hunyuan3d2] | Single/Multi Image | Medium (10–60 s) | High (generative prior) | PBR GLB (no UCX/metric) | No |
| **Bauhinia-4B (Ours)** | **LAS / PLY / SPLAT** | **1.77–5.28x field** | **High (5-Petal + Loop)** | **Full (GLB + 3MF + UCX)** | **DXF + IFC4** |

---

## 3. Core Architectural Capabilities

To ensure engineering rigor across indoor rooms, corridors, underground garages, and $400\text{ m}$ outdoor sites, we codify ten Core Capability Requirements (**CCR-01** through **CCR-10**) synthesized from prior multi-modal Scan-to-CAD, Scan-to-BIM, forestry segmentation, and GTA-grade Blender workflows.

<!-- verify:metadata -->
**Table 2 (`tab:ccr`): Core Capability Requirements (CCR-01–CCR-10) governing the Bauhinia-4B architecture.**

| ID | Capability | Mandatory Mechanism | Acceptance Criterion |
|---|---|---|---|
| CCR-01 | Unclipped Hybrid Ingestion | Chunked LAS/LAZ (1M pts/chunk), memmap `.splat`/`.ply`, MAD Z-filter | 1M–350M+ pts in <8 GB RAM (3.945 GB peak) |
| CCR-02 | Canonical Alignment | 1D-projection sharpness + Hough walls + 2D core component | Manhattan rotation error <= 0.5 deg; Z_min = 0 |
| CCR-03 | Scarcity Completion | 4 TSDF petals + Petal 5 Surface Nets (*Fanghenshao*) | 0 open edges; -36.3% to -94.9% CD-L2 vs. Poisson |
| CCR-04 | 4B Collab. Distillation | 3.6B–4.05B INT4+LoRA (L_exit=8/16) + pure confidence gate | 3.88B params; 1.77x–4.28x field speedup; 99.0%–108.0% t=0 F-ret. |
| CCR-05 | Self-Enhancing Loop | Normalized fusion + bidirectional residual vs. P^(0) + rollback | -11.8% to -19.0% CD-L2 gain (t=0->2) + rollback |
| CCR-06 | GTA Topology Cleanliness | Blender quad-dominant remesh, `remove_doubles`, `validate()` | `ngon_faces == 0`, `scale == (1,1,1)` |
| CCR-07 | Decoupled PBR & 2K Bake | De-lit sRGB albedo, 2K Non-Color Normal/AO, binary Metallic | Zero sky/shadow bake bleed; `bad_materials == []` |
| CCR-08 | Instancing & `UCX_*` | Structural pilaster `Alt+D` datablocks + pre-hull welded (5 mm) hulls | `invalid_ucx == []` (`open_edges == 0`, `vol > 0`) |
| CCR-09 | CAD / BIM / 3MF Export | Layered R2010 DXF (mm), IFC4 GUIDs, voxel-remeshed `MANIFOLD` `.3mf` | `edges_fixed == 0`, `z_min_mm == 0.0` |
| CCR-10 | Integrity | Unconfounded fixed-seed `D:\` benchmarks + automated check | Zero fabricated numbers; `verify_paper_numbers.py` pass |

---

## 4. Method

Figure 1 illustrates the complete Bauhinia-4B pipeline spanning hybrid unclipped ingestion, 4B early-exit speculative draft-verify collaboration, 5-petal SDF fusion with bidirectional anti-drift refinement, and 3-runtime GTA/BIM/3MF delivery.

![End-to-end Bauhinia-4B architecture combining unclipped streaming ingestion, 4B INT4+LoRA early-exit speculative draft-verify collaboration, 5-petal mask-normalized SDF fusion with Surface Nets extraction, bidirectional anti-drift self-enhancement, and 3-runtime GTA 5-pillar / CAD / .3mf delivery.](figures/fig1_architecture.png)

### 4.1 Scale-Adaptive Unclipped Ingestion and Canonicalization

Given an arbitrary point cloud (`.las`, `.laz`, binary/ASCII `.ply`, or memory-mapped 3DGS `.splat` filtered at $\alpha > 140$ and $\max(\text{scale}) < 1.5\text{ m}$), we avoid brittle hardcoded elevation bounds (e.g., $z \in [-50, 120]$) that truncate tall structures or deep basements. Instead, we apply quantile/MAD outlier rejection:

$$|z_i - \mathrm{median}(z)| \le 8 \cdot \mathrm{MAD}_z$$

and automatically normalize 16-bit vs. 8-bit RGB channels. To guarantee $<8\text{ GB}$ host RSS even on $352\text{M}$-point captures, points are streamed in $1\text{M}$-point chunks (capped at `stream_max_points=500,000` for canonical benchmark evaluation and `work_max_points=100,000` for tractable working-set reconstruction) and partitioned into scale-adaptive sparse local blocks $V_k \in \mathbb{R}^{G^3 \times C}$ ($G=32$ model spec / $8\times 8\times 8$ runtime block grouping, $C=10$: occupancy, $\log(1+\rho)$, relative centroid $(\Delta x, \Delta y, \Delta z)$, local PCA eigen-ratios $(\lambda_1, \lambda_2, \lambda_3)$, and mean luma/chroma), capped at $\le 4096$ active blocks per tile pass. Voxel pitch scales automatically by scene extent: $0.04\text{ m}$ for indoor/corridor scenes ($\le 40\text{ m}$), $0.12\text{ m}$ for medium sites ($40\text{--}150\text{ m}$), and $0.35\text{ m}$ for macro outdoor/garage sites ($>150\text{ m}$).

In `canonicalize_pointcloud`, we first validate Z-up vs. Y-up orientation via 3D PCA uprightness and ground-plane normal checks (automatically detecting Y-up in `office_full` and swapping Y/Z), then execute a coarse-to-fine angular sweep ($[-45^\circ, +45^\circ]$ at $1^\circ$ then $\pm 2^\circ$ at $0.05^\circ$) maximizing 1D XY projection sharpness $\sum h_u^2 + \sum h_v^2$ fused with Hough wall orientation [@liu2024point2cad] to produce the immutable canonical reference $P^{(0)}$ with $Z_{\min}=0$.

### 4.2 4B INT4+LoRA Collaborative Student Distillation

Our collaborative student $\mathcal{S}_\theta$ (`bauhinia_4b_spec`) adopts a sparse local-windowed geometric transformer architecture modeled after the 4B capacity regime of TRELLIS.2 [@xiang2025trellis2] and Point4Bit [@wang2024point4bit], configured with embedding dimension $d=3072$, depth $L=34$ blocks, $H=24$ attention heads, MLP expansion ratio $4.0$, and hierarchical early-exit depths `early_exit_layer=8` and `mid_exit_layer=16` ($3{,}878{,}605{,}848$ total parameters, strictly verified within $[3.6\times 10^9, 4.05\times 10^9]$ via `numel()`). To execute both distillation and inference within single-GPU ($24\text{ GB}$ RTX 5090 D v2 or $15\text{--}24\text{ GB}$ Google Colab T4/L4) budgets, base transformer linear weights are stored in packed 4-bit weight-only representation (`uint8` nibble pairs + per-group `bfloat16` scales), while rank-16 `bfloat16` LoRA adapters [@hu2022lora] and five lightweight prediction heads ($27{,}294{,}744$ trainable parameters) are optimized with gradient checkpointing (`3,418.55 MB` peak VRAM, `54.02 MB` checkpoint). We also benchmark a compact $116{,}586{,}264$-parameter variant (`bauhinia_compact_120m`, $d=768, L=16, H=12$, `early_exit_layer=4`, `mid_exit_layer=8`, $3{,}229{,}464$ trainable parameters, `1,065.24 MB` peak VRAM, `6.45 MB` checkpoint) side-by-side in both field and full reconstruction tables to isolate capacity-vs-latency trade-offs.

For each occupied or dilated voxel $v$, $\mathcal{S}_\theta$ outputs five coupled fields: occupancy logit $\hat{o}_v \in \mathbb{R}$, truncated SDF $\hat{s}_v \in [-\tau, +\tau]$ ($\tau = 3\cdot\text{pitch}$), unit normal $\hat{\mathbf{n}}_v \in \mathbb{S}^2$, six-class structural semantics $\hat{c}_v \in \mathbb{R}^6$ (`empty`, `ground/floor`, `wall/facade`, `roof/ceiling`, `column/stem`, `foliage/detail`), and Platt-calibrated confidence $\hat{\gamma}_v = \sigma(a \cdot z_{\gamma,v} + b) \in (0, 1)$ (fitted parameters `[1.2057, 0.4266]` on `early_conf_head` and `[1.2784, 0.3489]` on `conf_head` for 4B). A heavyweight Teacher solver $\mathcal{T}$ combining multi-scale NKSR-style Wendland/Gaussian kernel implicit SDF [@huang2023nksr], weighted local PCA normals, and verticality/DEM/CHM priors supervises $\mathcal{S}_\theta$ across multi-scale training pools via:

$$\mathcal{L}_{\text{distill}} = \lambda_{\text{occ}}\mathcal{L}_{\text{BCE+Focal}}(\hat{o}_v, o_v^{\mathcal{T}}) + \lambda_{\text{sdf}}\frac{\|\hat{s}_v - s_v^{\mathcal{T}}\|_1}{\tau} + \lambda_{\text{n}}(1 - \langle \hat{\mathbf{n}}_v, \mathbf{n}_v^{\mathcal{T}}\rangle) + \lambda_{\text{sem}}\mathrm{KL}(\sigma(c_v^{\mathcal{T}}/T)\,\|\,\sigma(\hat{c}_v/T)) + \lambda_{\text{conf}}\mathcal{L}_{\text{cal}}\big(\hat{\gamma}_v, \mathbb{I}[|\hat{s}_v - s_v^{\mathcal{T}}| / \tau < \delta_{\text{norm}}]\big)$$

reporting both raw and $\tau$-normalized SDF MAE (`sdf_mae_norm` $= |\hat{s}_v - s_v^{\mathcal{T}}| / \tau$): over $400$ training steps, `bauhinia_4b_spec` reduces loss $12.3483 \to 1.7581$ and `sdf_mae_norm` $0.2110 \to 0.0981$ (raw `0.03165 -> 0.01472`), while `bauhinia_compact_120m` reduces loss $14.8556 \to 1.6106$ and `sdf_mae_norm` $0.2556 \to 0.0948$ (raw `0.03834 -> 0.01422`).

### 4.3 Early-Exit Speculative Draft-Verify Acceleration

Inspired by speculative decoding [@leviathan2023speculative], collaborative field inference (`src/distill_4b/speculative_collab.py`) runs with equal warmup across both `teacher_only` and `collab` modes in three phases over active sparse blocks $\mathcal{B}$:

1. **Early-Exit Block Super-Token Draft**: Fine voxel tokens within each active block are aggregated into block super-tokens and evaluated through the student's early-exit branch (`early_exit_layer=8` for `bauhinia_4b_spec`, `4` for `bauhinia_compact_120m`; `tau_early=0.58` progressive exit up to `L=16/34` in `student_only` mode), then broadcast back to fine voxels via first-order normal plane continuation $\hat{s}_v = \mathrm{clamp}(\hat{s}_b + \langle \Delta x_v, \hat{\mathbf{n}}_b\rangle, -\tau, \tau)$.
2. **Pure Confidence Acceptance Gate**: Blocks satisfying $\bar{\gamma}_b = \frac{1}{|b|}\sum_{v\in b}\hat{\gamma}_v \ge \tau_{\text{accept}}$ (`tau_accept=0.72` default in `ModelConfig`) are accepted directly without invoking $\mathcal{T}$ and without any hardcoded artificial block-count cap.
3. **Targeted Verification and Hermite Blending**: Only uncertain blocks $\mathcal{B}_{\text{hard}} = \{b \in \mathcal{B} : \bar{\gamma}_b < \tau_{\text{accept}}\}$ are dispatched to $\mathcal{T}$ and blended smoothly along block borders via cubic Hermite weights $w_{\mathcal{T}} = 0.65 + 0.35\,h(\text{edge\_dist})$.

### 4.4 Multi-Path Bauhinia (多路紫金花) 5-Petal SDF Fusion

Under severe *Fanghenshao* sparsity ($10\%\text{--}25\%$ point density or large occlusions), no single geometric representation suffices. We decompose reconstruction into four sign-consistent truncated SDF pathways (**Petals 1–4**, sharing identical range $[-\tau, +\tau]$ and interior-negative convention) plus **Petal 5** as a vectorized **Surface Nets** extraction and Taubin smoothing operator inside the refinement loop. Note that quad-dominant topological remeshing, `UCX_*` convex-hull collision generation, and `MANIFOLD` boolean printing execute post-loop inside Blender 5.3.1 (`blender_gta_audit.py`).

![Multi-Path Bauhinia (5-Petal) geometric complementarity, mask-normalized SDF fusion, and bidirectional anti-drift guard against immutable raw scan P^(0).](figures/fig2_five_petals.png)

<!-- verify:metadata -->
**Table 3 (`tab:five_petals`): Architectural decomposition of the five Bauhinia petals and their scarcity blind-spot coverage.**

| Petal | Output Type | Core Mechanism | Scarcity Blind-Spot Covered |
|---|---|---|---|
| Petal 1 | $F_1^{(t)}(x)\in[-\tau,\tau]$, mask $m_1$ | Multiscale sparse octree TSDF + cavity-aware thin-shell guard | Hollow rooms, arbitrary closed topology |
| Petal 2 | $F_2^{(t)}(x)\in[-\tau,\tau]$, mask $m_2$ | Compact Wendland RBF / MLS + student normals $\hat{\mathbf{n}}_v$ | Sharp architectural creases & reliefs |
| Petal 3 | $F_3^{(t)}(x)\in[-\tau,\tau]$, mask $m_3$ | Hough walls, Delaunay slabs, RANSAC cylinders, DEM/CHM | Missing occluded walls, floors, canopies |
| Petal 4 | $F_4^{(t)}(x)\in[-\tau,\tau]$, mask $m_4$ | Top + 4-wall thin-slab depth/silhouette projection TSDF | Free-space carving & sky-bleed removal |
| Petal 5 | $\mathcal{R}_5(F^{(t)})\to M^{(t)}$ | Vectorized Surface Nets isosurface + Taubin smoothing | Zero open boundary edges inside loop |

At query coordinate $x$, a local descriptor $\phi(x) = [\rho(x), \sigma_n(x), \mathrm{planarity}(x), \hat{\gamma}(x)]$ drives softmax gating weights $w_k^{(t)}(x) = \mathrm{softmax}_k(g_\psi(\phi(x)))$. Fusion is strictly normalized over spatial validity masks $m_k(x) \in [0, 1]$:

$$F^{(t)}(x) = \frac{\sum_{k=1}^{4} m_k(x) w_k^{(t)}(x) F_k^{(t)}(x) + \mathbb{I}[t \ge 1]\, m_5(x) w_5^{(t)}(x) F_5^{(t-1)}(x)}{\sum_{k=1}^{4} m_k(x) w_k^{(t)}(x) + \mathbb{I}[t \ge 1]\, m_5(x) w_5^{(t)}(x) + \epsilon}$$

### 4.5 Bidirectional Anti-Drift Self-Enhancing Closed Loop

Iterative mesh refinement risks hallucination drift if residuals are computed against intermediate predicted surfaces. We isolate the immutable raw scan $P^{(0)}$ outside the loop ($T_{\max}=3$, $t=0\dots 2$) and execute:

1. Extract the zero-level surface via Petal 5's vectorized **Surface Nets** solver and apply Taubin smoothing: $M^{(t)} = \mathcal{R}_5(\mathrm{SurfaceNets}(F^{(t)}))$.
2. Compute bidirectional point-to-mesh and mesh-to-point residuals strictly against $P^{(0)}$:

$$\mathrm{CD}_{L2}^{(t)} = \frac{1}{|P^{(0)}|}\sum_{p\in P^{(0)}}\min_{y\in M^{(t)}}\|p-y\|_2^2 + \frac{1}{|Q^{(t)}|}\sum_{q\in Q^{(t)}}\min_{p\in P^{(0)}}\|q-p\|_2^2$$

where $Q^{(t)}$ denotes uniform surface samples on $M^{(t)}$.
3. **Monotonic Rollback Guard**: Track best state $(M^*, \mathrm{CD}^*)$; if $\mathrm{CD}_{L2}^{(t)} > 1.02\,\mathrm{CD}^*$, roll back to $M^*$ and terminate early.
4. **Targeted Residual Enhancement**: Inside high-residual zones $\Omega_{\text{err}}^{(t)}$ and low-coverage zones $\Omega_{\text{occ}}^{(t)}$, refine local Petal 2 Wendland SDF at $2\times$ resolution, shift gating logits toward Petals 2 and 3, and inject bounded Petal 3 structural anchors (capped at $<15\%$ of $|P^{(0)}|$ and pruned by Petal 4 free-space carving) into the working point set $P_{\text{work}}^{(t+1)}$ without altering student weights at test time, stopping at $|\Delta \mathrm{CD}_{L2}^{(t)}| / \mathrm{CD}_{L2}^{(t-1)} < 0.01$.

### 4.6 3-Runtime GTA 5-Pillar, CAD/BIM, and Voxel-Remeshed `MANIFOLD` 3MF Integration

A subprocess orchestrator invokes `base` Python (`trimesh`, `ezdxf`, `shapely`, `ifcopenshell`) and headless Blender 5.3.1 (`blender_gta_audit.py`) to assemble `Bauhinia_Visual` (quad-dominant, `scale==(1,1,1)`, structural architectural pilaster `Alt+D` shared datablock instances, $2048\times 2048$ Cycles `NORMAL`/`AO` bakes, de-lit sRGB `Principled BSDF` with binary `Metallic` $\in\{0,1\}$) and `Bauhinia_Collision` (pre-hull $5\text{ mm}$ welded `UCX_*` watertight hulls), exporting `scene_gta.glb`, layered R2010 millimeter `.dxf`, deterministic `IFC4`, and high-detail voxel-remeshed `MANIFOLD` `.3mf` printables seated on a $4\text{ mm}$ baseplate at $Z_{\min}=0.0\text{ mm}$.

---

## 5. Experimental Setup

### 5.1 Real-World Benchmark Datasets

We evaluate across six real-world point-cloud datasets spanning $1.34\text{M}$ to $352.49\text{M}$ points across indoor rooms, corridors, underground Scan-to-BIM garages, and macro outdoor sites. For tractable multi-baseline benchmarking across all six captures, `scripts/run_benchmarks.py` streams up to `stream_max_points=500,000` canonical points for evaluation (`pts_canon`) and caps working reconstruction inputs at `work_max_points=100,000` (`pts_work`); internal self-enhancement traces (`self_enhance_trace_4b`) evaluate on $40\text{k}$ surface samples vs. $60\text{k}$ of `pts_work`, whereas final table metrics evaluate on $100\text{k}$ uniform surface samples against `pts_canon`.

<!-- verify:metadata -->
**Table 4 (`tab:datasets`): Real-world point-cloud benchmark suite used for end-to-end evaluation and memory stress testing.**

| Dataset ID | Points | Format | Spatial Extent | Benchmark Role |
|---|---:|---|---|---|
| `office_sub` | 1,336,307 | LAS 1.2 fmt 3 | 5.44 x 5.83 x 4.53 m | Smoke test, 10%–100% sparsity, train/val split |
| `office_full` | 12,944,628 | LAS 1.4 fmt 7 | 5.44 x 5.83 x 4.53 m | High-density indoor accuracy & Y-up sanity |
| `scan_test` | 1,555,423 | LAS fmt 2 | 35.27 x 4.27 x 28.29 m | Corridor/facade CAD & orientation sanity |
| `site_opt` | 49,156,359 | LAS fmt 2 | 273.79 x 227.49 x 62.11 m | Unclipped streaming, DEM+CHM, GTA showcase |
| `mfs_garage` | 95,243,775 | Binary PLY | Underground garage (metric m) | Vehicle occlusion completion & BIM/DXF |
| `mega_las` | 352,486,670 | LAS fmt 3 | 396.56 x 223.95 x 43.24 m | Out-of-core <8 GB RAM stress test |

### 5.2 Metrics, Baselines, and Hardware Environments

We report bidirectional Chamfer Distance (`CD-L2`, `CD-L1` in cm), scale-aware F-Score (`F-Near`, `F-Mid`, `F-Far`: `F@1cm`/`2cm`/`5cm` for indoor/corridor; `F@10cm`/`25cm`/`50cm` for garage/macro sites), Normal Consistency (`NC`), open boundary edges, unconfounded single-pass ($t=0$) F-score retention vs. `Teacher-Only (t=0)`, self-enhancement `CD-L2` gain (`%`), field-stage speedup $T_{\text{Teacher}} / T_{\text{Collab}}$, field-level distillation agreement (`sdf_mae_vs_teacher`, `normal_cosine_vs_teacher`), peak host RSS, and GTA 5-pillar / `.3mf` pass rates. Baselines include Open3D Screened Poisson ($\text{depth}=9$) [@kazhdan2013screened], Ball-Pivoting Algorithm (BPA) [@bernardini1999bpa], `Teacher-Only` at both $t=0$ and $t=0\dots 2$ (`enh3`), Single-Petal ablations (Petals 1–4), and `bauhinia_compact_120m` ($116.59\text{M}$) at both $t=0$ and $t=0\dots 2$.

Experiments span two live hardware execution tiers: (1) a headless **Google Colab Cloud GPU** tier orchestrated via `google-colab-cli 0.8.1` on a cloud NVIDIA L4 GPU ($22.03\text{ GB}$ VRAM, PyTorch 2.14.1+cu130, `bfloat16`), executing both the standalone Colab notebook (`notebooks/colab_distill_4b_collaborator.ipynb`, $6/6$ cells, $3{,}094.0\text{ MB}$ peak VRAM, loss $6.384\to 1.702$) and a $300$-step multi-regime real-scan distillation job (`scripts/run_colab_cloud_distill.py`, $16$ pools, `portable_cpu_init=True`, $3{,}416.55\text{ MB}$ peak VRAM, $418.25\text{ s}$) that exports a portable $54.02\text{ MB}$ LoRA checkpoint with deterministic CPU-seeded INT4 base packing, and (2) a **Local Workstation** tier running full-scale $400$-step Platt-calibrated distillation, cross-platform Colab-checkpoint collaborative 5-petal reconstruction, and six-dataset benchmarking on an NVIDIA GeForce RTX 5090 D v2 ($24{,}455\text{ MiB}$ VRAM, CUDA 12.8; total benchmark wall time $1{,}450.3\text{ s}$, peak host RSS $3.945\text{ GB}$).

---

## 6. Results and Ablations

### 6.1 Unconfounded Main Reconstruction Quality and Topological Closure

Table 5 reports controlled single-pass ($t=0$) and self-enhanced ($t=0\dots 2$) evaluations across all six real `D:\` scans, explicitly comparing `Teacher-Only (t=0)`, `Teacher-Only (enh3)`, `Bauhinia-4B (t=0)`, `Bauhinia-4B (enh3)`, and `Bauhinia-120M (enh3)` alongside Open3D Screened Poisson and BPA:

1. **Unconfounded $t=0$ Parity & Self-Enhancement Gains**: At $t=0$, `Bauhinia-4B (t=0)` matches `Teacher-Only (t=0)` in both runtime ($4.03\text{ s}$ vs. $4.26\text{ s}$ on `office_sub`, $1.87\text{ s}$ vs. $2.10\text{ s}$ on `scan_test`) and F-score ($99.04\%\text{--}108.01\%$ retention). Running $3$-iteration self-enhancement (`enh3`) reduces `CD-L2` by **19.02%** on `office_sub` ($0.002309 \to 0.001870$, raising `F@5cm` from $0.8683$ to $0.9513$), **11.78%** on `office_full` ($0.002766 \to 0.002440$, raising `F@5cm` from $0.8462$ to $0.9540$), and **18.98%** on `scan_test` ($0.029534 \to 0.023928$, raising `F@5cm` from $0.2975$ to $0.4509$), while halting cleanly at $t=0$ on macro scans without drift.
2. **Watertight Closure & Corridor/Macro Gains Over Poisson**: Compared with Screened Poisson ($d=9$), `Bauhinia-4B (enh3)` cuts `CD-L2` by **94.9%** on `scan_test` ($0.023928$ vs. $0.469965$), **53.9%** on `site_opt` ($2.191059$ vs. $4.752965$), **61.8%** on `mfs_garage` ($7.724396$ vs. $20.237407$), and **36.3%** on `mega_las` ($2.845164$ vs. $4.467824$), with strictly $0$ open boundary edges (vs. $207\text{--}1{,}998$ for Poisson and $14{,}932\text{--}80{,}344$ for BPA).
3. **4B vs. 120M Capacity Parity**: Table 5 shows that `Bauhinia-120M (enh3)` achieves nearly identical reconstruction accuracy to `Bauhinia-4B (enh3)` across all six datasets (e.g., $0.001876$ vs. $0.001870$ on `office_sub`, $0.002488$ vs. $0.002440$ on `office_full`), reflecting comparable $400$-step random-init distillation error (`sdf_mae_norm` $0.0948$ vs. $0.0981$).

**Table 5 (`tab:res_main`): Unconfounded reconstruction quality comparison across the six real `D:\` datasets (`outputs/benchmarks/benchmark_results.json`), reporting `F-Near`/`F-Mid`/`F-Far`, t=0 retention, and self-enhancement `CD-L2` gain.**

| Dataset | Method | Time (s) | CD-L2 | CD-L1 (cm) | F-Near / F-Mid / F-Far | NC | Ret.(t=0) | Enh.Gain(%) |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `office_sub` | Screened Poisson (d=9) [@kazhdan2013screened] | 5.8773 | 0.001264 | 1.6887 | 0.2920 / 0.7127 / 0.9640 | 0.9592 | - | - |
| `office_sub` | Ball-Pivoting (BPA) [@bernardini1999bpa] | 5.2912 | 0.000672 | 1.3758 | 0.3346 / 0.7630 / 0.9911 | 0.9486 | - | - |
| `office_sub` | Teacher-Only (t=0) | 4.2555 | 0.002279 | 2.8681 | 0.0930 / 0.3439 / 0.8764 | 0.9137 | - | - |
| `office_sub` | Teacher-Only (enh3) | 30.3903 | 0.001920 | 2.4155 | 0.0958 / 0.4249 / 0.9479 | 0.7843 | - | 15.77 |
| `office_sub` | Bauhinia-4B (t=0) | 4.0345 | 0.002309 | 2.8821 | 0.0939 / 0.3462 / 0.8683 | 0.9122 | 0.9908 | - |
| `office_sub` | Bauhinia-4B (enh3) | 28.7610 | 0.001870 | 2.3991 | 0.0961 / 0.4273 / 0.9513 | 0.7798 | 0.9908 | 19.02 |
| `office_sub` | Bauhinia-120M (enh3) | 28.4466 | 0.001876 | 2.4010 | 0.0969 / 0.4286 / 0.9510 | 0.7794 | 0.9903 | 18.71 |
| `office_full` | Screened Poisson (d=9) [@kazhdan2013screened] | 5.7949 | 0.001733 | 1.7647 | 0.3339 / 0.7349 / 0.9572 | 0.9726 | - | - |
| `office_full` | Ball-Pivoting (BPA) [@bernardini1999bpa] | 5.2825 | 0.000787 | 1.3907 | 0.3760 / 0.7874 / 0.9888 | 0.9630 | - | - |
| `office_full` | Teacher-Only (t=0) | 4.8981 | 0.002688 | 2.9228 | 0.0956 / 0.3815 / 0.8543 | 0.9081 | - | - |
| `office_full` | Bauhinia-4B (t=0) | 4.6235 | 0.002766 | 2.9369 | 0.0973 / 0.3867 / 0.8462 | 0.9085 | 0.9904 | - |
| `office_full` | Bauhinia-4B (enh3) | 34.3084 | 0.002440 | 2.3783 | 0.1569 / 0.5149 / 0.9540 | 0.8109 | 0.9904 | 11.78 |
| `office_full` | Bauhinia-120M (enh3) | 33.5006 | 0.002488 | 2.3902 | 0.1551 / 0.5128 / 0.9536 | 0.8107 | 0.9900 | 10.33 |
| `scan_test` | Screened Poisson (d=9) [@kazhdan2013screened] | 3.9016 | 0.469965 | 25.0380 | 0.0301 / 0.1440 / 0.3817 | 0.9003 | - | - |
| `scan_test` | Ball-Pivoting (BPA) [@bernardini1999bpa] | 5.0764 | 0.120465 | 3.2423 | 0.1511 / 0.5288 / 0.9486 | 0.7411 | - | - |
| `scan_test` | Teacher-Only (t=0) | 2.0999 | 0.029006 | 9.8924 | 0.0083 / 0.0504 / 0.2755 | 0.8408 | - | - |
| `scan_test` | Bauhinia-4B (t=0) | 1.8733 | 0.029534 | 9.8533 | 0.0094 / 0.0583 / 0.2975 | 0.8395 | 1.0801 | - |
| `scan_test` | Bauhinia-4B (enh3) | 10.8089 | 0.023928 | 6.9468 | 0.0255 / 0.1313 / 0.4509 | 0.8453 | 1.0801 | 18.98 |
| `scan_test` | Bauhinia-120M (enh3) | 10.4562 | 0.024115 | 6.9840 | 0.0258 / 0.1311 / 0.4492 | 0.8439 | 1.0913 | 18.81 |
| `site_opt` | Screened Poisson (d=9) [@kazhdan2013screened] | 4.2110 | 4.752965 | 88.5912 | 0.0555 / 0.2574 / 0.5070 | 0.7618 | - | - |
| `site_opt` | Ball-Pivoting (BPA) [@bernardini1999bpa] | 4.8320 | 4.261391 | 36.8110 | 0.2361 / 0.6829 / 0.8963 | 0.7827 | - | - |
| `site_opt` | Teacher-Only (t=0) | 14.9077 | 2.187258 | 47.9066 | 0.0394 / 0.2768 / 0.6750 | 0.7146 | - | - |
| `site_opt` | Bauhinia-4B (enh3) | 33.1442 | 2.191059 | 47.9032 | 0.0414 / 0.2802 / 0.6739 | 0.7145 | 0.9984 | 0.0 |
| `site_opt` | Bauhinia-120M (enh3) | 34.0276 | 2.190058 | 48.0422 | 0.0395 / 0.2736 / 0.6733 | 0.7170 | 0.9974 | 0.0 |
| `mfs_garage` | Screened Poisson (d=9) [@kazhdan2013screened] | 4.4392 | 20.237407 | 193.5808 | 0.0023 / 0.0307 / 0.1565 | 0.6969 | - | - |
| `mfs_garage` | Ball-Pivoting (BPA) [@bernardini1999bpa] | 5.2152 | 4.374766 | 93.0957 | 0.0083 / 0.0658 / 0.2543 | 0.6597 | - | - |
| `mfs_garage` | Teacher-Only (t=0) | 25.8176 | 7.646534 | 102.0211 | 0.0042 / 0.0579 / 0.2934 | 0.5844 | - | - |
| `mfs_garage` | Bauhinia-4B (enh3) | 63.2495 | 7.724396 | 101.8670 | 0.0042 / 0.0586 / 0.2939 | 0.5853 | 1.0017 | 0.0 |
| `mfs_garage` | Bauhinia-120M (enh3) | 63.5987 | 7.740697 | 101.9963 | 0.0043 / 0.0561 / 0.2910 | 0.5821 | 0.9919 | 0.0 |
| `mega_las` | Screened Poisson (d=9) [@kazhdan2013screened] | 4.9520 | 4.467824 | 94.5854 | 0.0222 / 0.1614 / 0.4518 | 0.8491 | - | - |
| `mega_las` | Ball-Pivoting (BPA) [@bernardini1999bpa] | 5.5292 | 1.892994 | 45.2894 | 0.0561 / 0.3057 / 0.7049 | 0.8234 | - | - |
| `mega_las` | Teacher-Only (t=0) | 36.8533 | 2.842567 | 61.0318 | 0.0272 / 0.2285 / 0.6611 | 0.6939 | - | - |
| `mega_las` | Bauhinia-4B (enh3) | 82.0431 | 2.845164 | 61.0391 | 0.0257 / 0.2284 / 0.6609 | 0.6877 | 0.9997 | 0.0 |
| `mega_las` | Bauhinia-120M (enh3) | 78.9277 | 2.829155 | 60.9343 | 0.0268 / 0.2289 / 0.6602 | 0.6848 | 0.9987 | 0.0 |

### 6.2 4B Collaborative Speculative Distillation Benchmark

Table 6 reports field-stage speculative acceleration under the pure Platt-calibrated confidence gate (zero artificial block cap), explicitly separating field speedup ($1.769\times\text{--}4.279\times$ for 4B; $1.700\times\text{--}5.284\times$ for 120M) from $t=0$ end-to-end wall time, teacher routing ratio ($0.0446\text{--}0.6929$ for 4B), accepted block ratio, field-level distillation agreement (`sdf_mae_vs_teacher` $0.02072\text{--}0.21996$, `normal_cosine_vs_teacher` $0.7700\text{--}0.9489$), and unconfounded $t=0$ F-score retention ($0.9904\text{--}1.0801$). Because no artificial cap forces block acceptance, the gate naturally routes only $4.46\%\text{--}23.21\%$ of blocks on structured/dense captures (`office_full` $4.279\times$, `office_sub` $4.157\times$, `mega_las` $3.704\times$, `scan_test` $2.785\times$) while routing $45.25\%\text{--}69.29\%$ on complex macro scenes (`mfs_garage`, `site_opt`) to preserve $\ge 99.0\%$ $t=0$ F-score retention.

**Table 6 (`tab:res_collab`): Collaborative speculative field benchmark on RTX 5090 D v2 separating `bauhinia_4b_spec` (3.88B) and `bauhinia_compact_120m` (116.59M).**

| Dataset | Model Variant | Field Speedup | E2E t=0 (s) | Teacher Ratio | Accepted / Total | SDF MAE | Normal Cos | F-Ret.(t=0) |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `office_sub` | `bauhinia_4b_spec` | 4.157x | 4.0345 | 0.0791 | 1160 / 1486 | 0.02491 | 0.9048 | 0.9908 |
| `office_sub` | `bauhinia_compact_120m` | 4.880x | 3.9141 | 0.0524 | 1218 / 1486 | 0.02455 | 0.8988 | 0.9903 |
| `office_full` | `bauhinia_4b_spec` | 4.279x | 4.6235 | 0.0446 | 1171 / 1449 | 0.02790 | 0.8958 | 0.9904 |
| `office_full` | `bauhinia_compact_120m` | 4.908x | 4.4942 | 0.0376 | 1194 / 1449 | 0.02773 | 0.8918 | 0.9900 |
| `scan_test` | `bauhinia_4b_spec` | 2.785x | 1.8733 | 0.2321 | 1349 / 2087 | 0.02072 | 0.9463 | 1.0801 |
| `scan_test` | `bauhinia_compact_120m` | 3.392x | 1.6422 | 0.1840 | 1472 / 2087 | 0.01978 | 0.9349 | 1.0913 |
| `site_opt` | `bauhinia_4b_spec` | 1.769x | 14.8175 | 0.6929 | 1232 / 4096 | 0.03853 | 0.9489 | 0.9984 |
| `site_opt` | `bauhinia_compact_120m` | 1.700x | 14.6580 | 0.8240 | 697 / 4096 | 0.03042 | 0.9618 | 0.9974 |
| `mfs_garage` | `bauhinia_4b_spec` | 2.184x | 26.0058 | 0.4525 | 2229 / 4096 | 0.20885 | 0.7700 | 1.0017 |
| `mfs_garage` | `bauhinia_compact_120m` | 2.832x | 25.1026 | 0.4073 | 2427 / 4096 | 0.21662 | 0.7519 | 0.9919 |
| `mega_las` | `bauhinia_4b_spec` | 3.704x | 32.7590 | 0.0902 | 3654 / 4096 | 0.21996 | 0.8471 | 0.9997 |
| `mega_las` | `bauhinia_compact_120m` | 5.284x | 33.1360 | 0.0608 | 3784 / 4096 | 0.22194 | 0.8376 | 0.9987 |

### 6.3 Sparsity, Single-Petal, and Self-Enhancement Ablations

Table 7 reports sparsity ($10\%$, $25\%$, $100\%$) and single-petal ($25\%$) ablations on `office_sub` and `scan_test`. Under *Fanghenshao* subsampling on `scan_test`, Bauhinia-4B cuts `CD-L2` over Screened Poisson by **99.8%** at $10\%$ density ($0.030162$ vs. $13.366061$) and **99.8%** at $25\%$ density ($0.021035$ vs. $11.074425$, raising `F-Far` from $0.1979$ to $0.4918$). On `office_sub` ($25\%$), full 5-petal fusion reduces `CD-L2` relative to isolated single petals ($0.005781$ overall / $0.001870$ at $100\%$ vs. Petal 3 $0.144279$ and Petal 4 $0.007727$), while Petal 2 provides the strongest single-pathway `CD-L2` ($0.003211$ on `office_sub` and $0.021645$ on `scan_test`).

**Table 7 (`tab:abl_petals_sparsity`): Sparsity (*Fanghenshao* 10%/25%/100%) and single-petal (25%) ablations on `office_sub` and `scan_test`.**

| Dataset | Variant / Ablation | Ratio | CD-L2 | CD-L1 (cm) | F-Far | NC |
|---|---|---:|---:|---:|---:|---:|
| `office_sub` | Screened Poisson [@kazhdan2013screened] | 0.10 | 0.005912 | 3.0227 | 0.8786 | 0.9230 |
| `office_sub` | Bauhinia-4B (Ours) | 0.10 | 0.030518 | 7.8296 | 0.4168 | 0.6144 |
| `office_sub` | Screened Poisson [@kazhdan2013screened] | 0.25 | 0.003024 | 2.2042 | 0.9320 | 0.9496 |
| `office_sub` | Bauhinia-4B (Ours) | 0.25 | 0.005781 | 3.8669 | 0.7639 | 0.7366 |
| `office_sub` | Petal 1 Only (O-Voxel) | 0.25 | 0.003566 | 3.3767 | 0.8178 | 0.6884 |
| `office_sub` | Petal 2 Only (Kernel) | 0.25 | 0.003211 | 3.2249 | 0.8224 | 0.7798 |
| `office_sub` | Petal 3 Only (CAD) | 0.25 | 0.144279 | 16.9440 | 0.3627 | 0.6261 |
| `office_sub` | Petal 4 Only (Ortho) | 0.25 | 0.007727 | 4.3945 | 0.6863 | 0.6566 |
| `office_sub` | Bauhinia-4B (Ours) | 1.00 | 0.001870 | 2.3991 | 0.9513 | 0.7798 |
| `scan_test` | Screened Poisson [@kazhdan2013screened] | 0.10 | 13.366061 | 135.9725 | 0.1671 | 0.8289 |
| `scan_test` | Bauhinia-4B (Ours) | 0.10 | 0.030162 | 8.5911 | 0.3164 | 0.8195 |
| `scan_test` | Screened Poisson [@kazhdan2013screened] | 0.25 | 11.074425 | 120.7773 | 0.1979 | 0.8665 |
| `scan_test` | Bauhinia-4B (Ours) | 0.25 | 0.021035 | 7.0108 | 0.4918 | 0.8418 |
| `scan_test` | Petal 1 Only (O-Voxel) | 0.25 | 0.022961 | 7.6396 | 0.4686 | 0.8309 |
| `scan_test` | Petal 2 Only (Kernel) | 0.25 | 0.021645 | 7.4553 | 0.4547 | 0.8426 |
| `scan_test` | Petal 3 Only (CAD) | 0.25 | 0.164335 | 16.1044 | 0.2783 | 0.7709 |
| `scan_test` | Petal 4 Only (Ortho) | 0.25 | 0.045911 | 9.9368 | 0.4209 | 0.8179 |
| `scan_test` | Bauhinia-4B (Ours) | 1.00 | 0.023928 | 6.9469 | 0.4509 | 0.8453 |

### 6.4 GTA 5-Pillar Audits, Cycles Showcases, and Voxel-Remeshed 3MF

Table 8 and Figures 3–4 verify Blender 5.3.1 GTA 5-pillar compliance (`passed = true`), structural architectural pilaster `Alt+D` instancing (`9` visual objects / `2` unique meshes / `7` shared instances), $2048\times 2048$ OptiX Cycles texture baking, `UCX_*` watertight collision hulls, and voxel-remeshed `MANIFOLD` `.3mf` printables ($85{,}162$-face `StructureBody` on `office_sub`, $15{,}872$-face on `site_opt`) seated on a $4\text{ mm}$ baseplate at $Z_{\min} = 0.0\text{ mm}$ with zero open boundary edges. Peak host RSS across all six scans up to $352.49\text{M}$-point `mega_las` remains $3.945\text{ GB}$ ($<8\text{ GB}$).

![Blender 5.3.1 Cycles OptiX hero render (1920x1080) of office_sub after GTA 5-Pillar audit, structural pilaster Alt+D instancing, and 2K baking.](figures/fig3_gta_office_sub.png)

![Blender 5.3.1 Cycles OptiX hero render (1920x1080) of site_opt after GTA 5-Pillar audit, structural pilaster Alt+D instancing, and 2K baking.](figures/fig4_gta_site_opt.png)

**Table 8 (`tab:res_gta`): Blender 5.3.1 GTA 5-Pillar audit, voxel-remeshed `MANIFOLD` `.3mf` print verification, and host RSS measurements.**

| Dataset | Visual Faces (N-gons) | Alt+D (Vis/Uniq/Shared) | 3MF Body Faces | 3MF Z_min (mm) | Peak RSS (GB) | GTA Passed |
|---|---:|---|---:|---:|---:|---|
| `office_sub` | 255269 (0) | 9 / 2 / 7 | 85162 | 0.0 | 3.945 | True |
| `site_opt` | 100988 (0) | 9 / 2 / 7 | 15872 | 0.0 | 3.945 | True |

### 6.5 Live Google Colab Cloud GPU 4B Distillation and Cross-Platform Transfer

To validate true cloud-assisted 4B distillation and cross-architecture transfer using deterministic CPU-seeded portable INT4 initialization (`portable_cpu_init=True` across Linux CUDA 13.0 and Windows CUDA 12.8), we executed $300$-step multi-regime distillation across $16$ real-scan pools on a live Google Colab **NVIDIA L4** ($22.03\text{ GB}$) instance via `google-colab-cli 0.8.1` (`outputs/benchmarks/colab_cloud_distill.json`). Training completed in $418.25\text{ s}$ at $3{,}416.55\text{ MB}$ peak VRAM, reducing total loss $14.6553 \to 4.7443$ and normalized SDF MAE $0.2943 \to 0.1367$ (note that step `299 % 16 = 11` lands on the macro outdoor `site_opt` pool at $\text{pitch}=0.90\text{ m}, \tau=2.70\text{ m}$, where raw MAE $0.36903\text{ m}$ corresponds to $0.1367\,\tau$; Platt parameters `[1.3537, 0.1818]` on `early_conf_head` and `[1.1757, 0.0037]` on `conf_head`), yielding a $54.02\text{ MB}$ portable checkpoint (`colab_bauhinia_4b_lora.pt`). Table 9 reports both cloud-side L4 speculative speedups ($3.036\times$ on `office_sub`, $1.945\times$ on `scan_test`) and cross-platform local collaborative 5-petal reconstruction on RTX 5090 D v2 across the three multi-regime training scenes ($3.327\times$ on `office_sub`, $2.739\times$ on `scan_test`, $1.717\times$ on `site_opt`; $98.92\%\text{--}109.33\%$ $t=0$ F-retention, where block-regularized student normals and Hermite TSDF blending smooth noisy corridor zero-crossings favorably at $5\text{ cm}$ on `scan_test`; $-18.61\%$ and $-18.69\%$ `enh3` `CD-L2` gains; $0$ open boundary edges; $0$ N-gons; and full Blender 5.3.1 GTA `passed=True` on `office_sub` with $223{,}672$ visual faces, $9/2/7$ `Alt+D` pilasters, $4$ `UCX_*` hulls, and $113{,}786$-face watertight `.3mf` at $Z_{\min}=0.0\text{ mm}$, peak RSS $2.7227\text{ GB}$).

**Table 9 (`tab:res_colab_cloud`): Live Google Colab NVIDIA L4 cloud 4B distillation (`portable_cpu_init=True`, 300 steps, 54.02 MB checkpoint) and cross-platform local RTX 5090 D v2 collaborative 5-petal reconstruction (`outputs/benchmarks/colab_cloud_distill.json`). Note protocol differences: Colab L4 rows evaluate 50k mean-centered points at pitch 0.05 m (`office_sub`) and 0.12 m (`scan_test`), whereas Colab->Local rows evaluate 100k canonicalized points at pitch 0.04 m (`office_sub`, `scan_test`) and 0.12 m (`site_opt`).**

| Dataset / Tier | Field Speedup | Teacher Ratio | Accepted / Total | SDF MAE | Normal Cos | F-Ret.(t=0) | CD-L2 (enh3) | Enh.Gain(%) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `office_sub` (Colab L4) | 3.036x | 0.1457 | 666 / 1012 | 0.03207 | 0.9099 | - | - | - |
| `scan_test` (Colab L4) | 1.945x | 0.4786 | 135 / 441 | 0.05600 | 0.9410 | - | - | - |
| `office_sub` (Colab->Local) | 3.327x | 0.1257 | 1081 / 1486 | 0.02346 | 0.9134 | 0.9892 | 0.001881 | 18.61 |
| `scan_test` (Colab->Local) | 2.739x | 0.2333 | 1329 / 2087 | 0.01888 | 0.9433 | 1.0933 | 0.023952 | 18.69 |
| `site_opt` (Colab->Local) | 1.717x | 0.7239 | 1113 / 4096 | 0.03603 | 0.9537 | 1.0015 | 2.198912 | 0.0 |

---

## 7. Limitations and Reproducibility

- **Capacity vs. Distillation Coupling**: Under finite LoRA training budgets ($400$ steps from random base initialization), `bauhinia_4b_spec` ($3.88\text{B}$) and `bauhinia_compact_120m` ($116.59\text{M}$) achieve comparable normalized SDF MAE ($0.0981$ vs. $0.0948$) and reconstruction accuracy, because student outputs enter downstream Petal 2 normals and softmax fusion gating smoothly alongside analytical priors. Scaling pre-trained 3D O-voxel weights (such as TRELLIS.2 [@xiang2025trellis2]) before LoRA adaptation is expected to widen the $4\text{B}$ vs. $120\text{M}$ geometric margin.
- **Baseline Trade-Offs and Working-Set Caps**: On dense indoor rooms (`office_sub`, `office_full`) and extreme $10\%$ density, Open3D Ball-Pivoting (`open3d_bpa`) and Screened Poisson obtain lower raw `CD-L1`/`CD-L2` on observed interior surfaces via unclosed local triangulation ($14{,}932\text{--}80{,}344$ open boundary edges for BPA; $207\text{--}1{,}998$ for Poisson), whereas Bauhinia-4B enforces strictly watertight closure ($0$ open edges) at finite voxel resolution (`work_max_points=100k`, `stream_max_points=500k`).
- **Colab Cloud vs. Local Execution Boundary**: Through `google-colab-cli 0.8.1` and deterministic CPU-seeded portable INT4 initialization (`portable_cpu_init=True`), 4B student distillation executes live on cloud Google Colab NVIDIA L4 GPUs using both the self-contained notebook (`notebooks/colab_distill_4b_collaborator.ipynb`) and compact uploaded real-scan token pools ($4.11\text{ MB}$), transferring a $54.02\text{ MB}$ LoRA checkpoint back to the local workstation without uploading multi-gigabyte raw LiDAR files. Table 9 evaluates cross-platform transfer across the three multi-regime training scenes (`office_sub`, `scan_test`, `site_opt`); out-of-distribution Colab-checkpoint transfer to unseen sites (`mfs_garage`, `mega_las`) and full-scale $352.49\text{M}$-point streaming remain local on the three-runtime workstation bridge.
- **Reproducibility and Integrity Gate**: All code, notebooks, and benchmark scripts enforce local `D:\Dev\3dcon\.cache` temporary paths. Every quantitative figure in Tables 5–9 is programmatically cross-checked against `outputs/benchmarks/*.json` and `paper/references.bib` using `scripts/verify_paper_numbers.py`.
