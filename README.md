# Bauhinia-4B: Scarcity-Aware ("方恨少") 4B Collaborative Distillation & Multi-Path Self-Enhancing 3D Point-Cloud Reconstruction

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Blender 5.3.1](https://img.shields.io/badge/Blender-5.3.1-orange.svg)](https://www.blender.org/)

**Bauhinia-4B** (`3dcon`) is a scarcity-aware 3D point-cloud-to-model reconstruction framework combining:
1. **4B Collaborative Student Distillation (`src/distill_4b/`)**: A `3,878,605,848`-parameter (`~3.88B`) sparse O-voxel geometric transformer (`bauhinia_4b_spec`, INT4 packed base weights + `bfloat16` rank-16 LoRA adapters + gradient checkpointing) distilled (`400` steps with Platt confidence calibration) from a multi-scale NKSR/analytical Teacher solver, paired with a pure confidence-gated **Speculative Draft-Verify** bridge (no artificial block cap; **`1.769x – 4.279x`** field-stage speedup, **`99.04% – 108.01%`** unconfounded `t=0` F-score retention).
2. **Multi-Path Bauhinia ("多路紫金花") Self-Enhancing Reconstruction (`src/bauhinia_recon/`)**: Four sign-consistent truncated SDF pathways (**Petal 1** Sparse O-Voxel TSDF, **Petal 2** Kernel/Normal Implicit MLS, **Petal 3** Analytical Structural CAD/DEM/CHM, **Petal 4** Projective Ortho-Radiance/Visual-Hull TSDF) fused with spatial validity masks plus **Petal 5** (Topological Manifold & GTA Repair Operator) in a bidirectional residual self-enhancing closed loop anchored to the immutable raw scan $P^{(0)}$ with a monotonic rollback guard.
3. **3-Runtime Production Delivery (`src/pipeline/`)**: Unclipped out-of-core `.las`/`.laz`/`.ply`/`.splat` streaming (`< 8 GB` host RAM on `352M+` points), Blender 5.3.1 headless **GTA 5-Pillar** scene assembly (`Alt+D` instancing, `2048x2048` Cycles `NORMAL`/`AO` baking, `Principled BSDF`, `UCX_*` collision hulls), layered millimeter `DXF` / `IFC4` BIM export, and `MANIFOLD` multi-color `.3mf` 3D print packaging.

---

## Repository Architecture

```text
D:\Dev\3dcon\
├── docs/
│   ├── R1_CORE_CAPABILITIES.md        # Synthesized CCR-01 .. CCR-10 requirements
│   └── R2_SOTA_SURVEY.md              # 2024-2026 SOTA survey & "方恨少" thesis
├── src/
│   ├── distill_4b/                    # 4B Student (INT4+LoRA), Teacher solver, distillation & speculative draft-verify
│   ├── bauhinia_recon/                # 5-Petal SDF reconstruction, normalized fusion & anti-drift self-enhancement
│   └── pipeline/                      # Chunked ingestion, canonicalization, metrics, DXF/IFC4/GLB/3MF & Blender GTA audit
├── notebooks/
│   └── colab_distill_4b_collaborator.ipynb   # Standalone Google Colab T4/L4/A100 4B distillation notebook
├── scripts/
│   ├── run_benchmarks.py              # Full multi-dataset, multi-baseline & ablation runner
│   ├── run_colab_cloud_distill.py     # Headless google-colab-cli 4B cloud GPU distillation orchestrator
│   ├── eval_colab_collaborator.py     # Cross-platform Colab-checkpoint collaborative + 5-petal GTA evaluator
│   ├── compile_paper_pdf.py           # Reproducible ReportLab academic PDF compiler
│   ├── run_end_to_end.py              # Single-scan end-to-end reconstruction & export
│   └── verify_paper_numbers.py        # Strict automated checker linking paper/main.tex & main.md to outputs/benchmarks/*.json
├── tests/                             # Unit & contract tests (CCR-01 .. CCR-10, 4B param assertions)
├── paper/
│   ├── main.tex                       # Conference-style LaTeX manuscript
│   ├── main.md                        # Synchronized Markdown manuscript
│   ├── main.pdf                       # Compiled PDF (via reportlab)
│   ├── references.bib                 # Grounded BibTeX citations
│   └── figures/                       # Architecture & 5-petal conceptual diagrams
├── reviews/                           # Automated & independent paper audit reports
├── outputs/                           # Benchmark JSON/CSV reports & showcase renders (<5 MB tracked)
├── pyproject.toml
├── .gitignore
└── README.md
```

---

## 3-Runtime Subprocess Bridge

Because CUDA 3D point-cloud inference, CAD/BIM/3MF packaging, and headless Cycles/GTA validation depend on distinct binary stacks, `scripts/run_end_to_end.py` and `scripts/run_benchmarks.py` orchestrate three verified runtimes cleanly via subprocesses:

| Runtime | Executable | Key Packages & Role |
|---|---|---|
| **Runtime A (`3dgs_py312`)** | `C:\Users\admin\.conda\envs\3dgs_py312\python.exe` | Python 3.12, `torch 2.9.1+cu128`, `open3d 0.19.0`, `laspy 2.7.0`, `plyfile`, `scipy`, `cv2`, `nbformat` — CUDA 4B INT4+LoRA distillation, chunked streaming, 5-Petal SDF extraction, metrics. |
| **Runtime B (`base`)** | `C:\ProgramData\miniconda3\python.exe` | Python 3.13, `trimesh 4.11.5`, `ezdxf 1.4.4`, `shapely 2.1.2`, `skimage 0.26.0`, `reportlab`, `pytest 9.0.2` (+ `ifcopenshell`) — `.3mf` packing, DXF/IFC4 export, `verify_paper_numbers.py`, PDF compilation, `pytest`. |
| **Runtime C (`Blender 5.3.1`)** | `C:\Program Files\Blender Foundation\Blender 5.3\blender.exe` | Headless `Bauhinia_Visual` / `Bauhinia_Collision` assembly, `Alt+D` instancing, `2048x2048` Cycles `NORMAL`/`AO` baking, `Principled BSDF`, `UCX_*` watertight hulls, `MANIFOLD` booleans, `.glb` export, `1920x1080` Cycles render, and `validate_gta_standards.py`. |

### Storage Boundary (`D:` Cache Enforcement)

All temporary files, HuggingFace/Torch caches, checkpoints, and outputs must reside on `D:\Dev\3dcon\.cache` rather than `C:`. Before running any Python command on Windows:

```powershell
$env:TMP="D:\Dev\3dcon\.cache\tmp"
$env:TEMP="D:\Dev\3dcon\.cache\tmp"
$env:PIP_CACHE_DIR="D:\Dev\3dcon\.cache\pip"
$env:TORCH_HOME="D:\Dev\3dcon\.cache\torch"
$env:HF_HOME="D:\Dev\3dcon\.cache\hf"
```

---

## Google Colab CLI & Cloud GPU Distillation (`google-colab-cli 0.8.1`)

`notebooks/colab_distill_4b_collaborator.ipynb` has been executed live end-to-end (6/6 cells, 0 errors, embedded loss/MAE curves) on a cloud **Google Colab NVIDIA L4 (`22.03 GB` VRAM, PyTorch `2.14.1+cu130`, `bfloat16`)** runtime via `google-colab-cli 0.8.1`, alongside a `300`-step multi-regime real-scan distillation run (`scripts/run_colab_cloud_distill.py`, `portable_cpu_init=True`, `3,416.55 MB` peak VRAM, `54.02 MB` portable LoRA checkpoint).

```powershell
# 1. Install google-colab-cli onto D:\ cache & provision an L4/A100/T4 GPU runtime
uv tool install google-colab-cli
colab new -s bauhinia4b --gpu L4

# 2. Execute standalone notebook live on Colab GPU
colab exec -s bauhinia4b -f D:\Dev\3dcon\notebooks\colab_distill_4b_collaborator.ipynb --timeout 0

# 3. Run 300-step real-scan portable 4B distillation on Colab GPU & download LoRA checkpoint
C:\Users\admin\.conda\envs\3dgs_py312\python.exe D:\Dev\3dcon\scripts\run_colab_cloud_distill.py --session bauhinia4b --steps 300
colab stop -s bauhinia4b

# 4. Run cross-platform local collaborative 5-petal reconstruction + Blender 5.3.1 GTA audit
C:\Users\admin\.conda\envs\3dgs_py312\python.exe D:\Dev\3dcon\scripts\eval_colab_collaborator.py
```

- **Live Colab NVIDIA L4 Results (`outputs/benchmarks/colab_cloud_distill.json`)**: `300`-step multi-regime distillation (`16` pools, `418.25 s`, `3,416.55 MB` peak VRAM, loss `14.6553 -> 4.7443`, `sdf_mae_norm` `0.2943 -> 0.1367` with step `299 % 16 = 11` landing on macro `site_opt` `tau = 2.70 m`) yields cloud speculative speedups of **`3.036x`** on `office_sub` (`50k` pts, `pitch=0.05 m`, `teacher_ratio = 0.1457`, `666/1012` accepted blocks, `normal_cos = 0.9099`) and **`1.945x`** on `scan_test` (`50k` pts, `pitch=0.12 m`).
- **Cross-Platform Local Transfer (`colab_bauhinia_4b_lora.pt`, deterministic CPU-seeded portable INT4 -> RTX 5090 D v2 + Blender 5.3.1, `100k` canonicalized pts)**: **`3.327x`** speedup on `office_sub` (`pitch=0.04 m`, `98.92%` `t=0` F-retention, `-18.61%` `enh3` `CD-L2` gain), **`2.739x`** on `scan_test` (`pitch=0.04 m`, `109.33%` `t=0` F-retention, `-18.69%` `enh3` gain), **`1.717x`** on `site_opt` (`pitch=0.12 m`, `100.15%` F-retention), strictly `0` open edges / `0` N-gons, and Blender 5.3.1 GTA `passed = True` (`223,672` visual faces, `9/2/7` `Alt+D`, `4` `UCX_*`, `113,786`-face watertight `.3mf` at `z_min_mm = 0.0`, peak RSS `2.7227 GB`).

---

## Real Benchmark Datasets (`D:\`, Read-Only)

| Dataset ID | Path | Points | Format | Extent / Role |
|---|---|---:|---|---|
| `office_sub` | `D:\Dev\python\manifold_scan2cad\02_office_sub.las` | 1,336,307 | LAS 1.2 fmt 3 | `5.44 x 5.83 x 4.53 m` — smoke test & `10%–100%` sparsity ablation |
| `office_full` | `D:\Dev\python\manifold_scan2cad\02_office.las` | 12,944,628 | LAS 1.4 fmt 7 | `5.44 x 5.83 x 4.53 m` — dense indoor accuracy & speedup |
| `scan_test` | `D:\Dev\python\manifold_scan2cad\test.las` | 1,555,423 | LAS fmt 2 | `35.27 x 4.27 x 28.29 m` — corridor/facade CAD & orientation sanity |
| `site_opt` | `D:\Dev\pointcloud\opt.las` | 49,156,359 | LAS fmt 2 | `273.79 x 227.49 x 62.11 m` — unclipped streaming & GTA 5-pillar showcase |
| `mfs_garage` | `D:\Dev\bim\MFS_Merged-Opt.ply` | 95,243,775 | Binary PLY | Underground garage Scan-to-BIM occlusion & DXF/IFC comparison |
| `mega_las` | `D:\MT20261007-110640-Opt.las` | 352,486,670 | LAS fmt 3 | `396.56 x 223.95 x 43.24 m` — out-of-core `< 8 GB` RAM stress test |

---

## Final Unconfounded Benchmark Highlights (`outputs/benchmarks/benchmark_results.json`)

- **4B Collaborative Speculative Acceleration (`bauhinia_4b_spec`, `3,878,605,848` params, `3,418.55 MB` peak VRAM, `54.02 MB` checkpoint)**: Under the pure Platt-calibrated confidence gate (`tau_accept = 0.72`, `tau_early = 0.58`, no artificial block cap), delivers **`1.769x – 4.279x`** field-stage speedup (`4.157x` on `office_sub`, `4.279x` on `office_full`, `3.704x` on `mega_las`, `2.785x` on `scan_test`) with **`4.46% – 69.29%`** adaptive teacher routing and **`99.04% – 108.01%`** unconfounded `t=0` F-score retention vs. `Teacher-Only (t=0)`.
- **Compact Variant (`bauhinia_compact_120m`, `116,586,264` params, `6.45 MB` checkpoint)**: **`1.700x – 5.284x`** field-stage speedup with **`99.00% – 109.13%`** unconfounded `t=0` F-score retention and `0.0948` normalized SDF MAE (vs. `0.0981` for 4B).
- **Unconfounded Reconstruction & Watertight Accuracy**: Self-enhancement (`enh3`) cuts `CD-L2` by **`-19.02%`** on `office_sub` (`0.002309 -> 0.001870`), **`-11.78%`** on `office_full`, and **`-18.98%`** on `scan_test`; relative to Open3D Screened Poisson (`depth=9`), `Bauhinia-4B (enh3)` cuts `CD-L2` by **`-94.9%`** on `scan_test` (**`-99.8%`** at `10%` and `25%` sparsity), **`-53.9%`** on `site_opt`, **`-61.8%`** on `mfs_garage`, and **`-36.3%`** on `mega_las`, with strictly **`0` open boundary edges** and **`0` N-gons** on all 6 datasets.
- **Out-of-Core Streaming & GTA 5-Pillar Audits**: **`3.945 GB`** peak host RSS across the full suite up to `352,486,670`-pt `mega_las` (`< 8 GB`), plus `passed = True` Blender 5.3.1 GTA + structural pilaster `Alt+D` (`9/2/7`) + voxel-remeshed `MANIFOLD` `.3mf` (`85,162` / `15,872` `StructureBody` faces, `z_min_mm = 0.0`) on `office_sub` and `site_opt`.

---

## Reproducibility & Verification Commands

```powershell
# 1. Unit & Contract Tests (CCR-01 .. CCR-10 & 4B parameter count verification)
C:\ProgramData\miniconda3\python.exe -m pytest D:\Dev\3dcon\tests -v
C:\Users\admin\.conda\envs\3dgs_py312\python.exe -m unittest discover -s D:\Dev\3dcon\tests -v

# 2. Local RTX 5090 D v2 4B-Collab Distillation & Full Benchmark Suite
C:\Users\admin\.conda\envs\3dgs_py312\python.exe D:\Dev\3dcon\scripts\run_benchmarks.py --out-dir D:\Dev\3dcon\outputs\benchmarks

# 3. End-to-End Reconstruction + GLB / 3MF / DXF / IFC4 Export
C:\Users\admin\.conda\envs\3dgs_py312\python.exe D:\Dev\3dcon\scripts\run_end_to_end.py --input D:\Dev\python\manifold_scan2cad\02_office_sub.las --out-dir D:\Dev\3dcon\outputs\office_sub

# 4. Headless Blender 5.3.1 GTA 5-Pillar Audit + Cycles Render + 3MF Pack
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python D:\Dev\3dcon\src\pipeline\blender_gta_audit.py -- --input D:\Dev\3dcon\outputs\office_sub\bauhinia_bundle.json --out-dir D:\Dev\3dcon\outputs\office_sub\gta

# 5. Reference Skill GTA Validator Cross-Check
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background D:\Dev\3dcon\outputs\office_sub\gta\scene.blend --python C:\Users\admin\.codex\skills\architectural-3d-reconstruction\scripts\validate_gta_standards.py -- --scene bauhinia_scene --visual Bauhinia_Visual --collision Bauhinia_Collision --out D:\Dev\3dcon\outputs\office_sub\gta\gta_audit.json

# 6. Paper Number Integrity Verification (Strict Gate)
C:\ProgramData\miniconda3\python.exe D:\Dev\3dcon\scripts\verify_paper_numbers.py --paper D:\Dev\3dcon\paper\main.tex --benchmarks D:\Dev\3dcon\outputs\benchmarks
```
