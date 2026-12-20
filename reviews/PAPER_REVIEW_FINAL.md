# Independent Automated Academic Peer Review — Bauhinia-4B (Final Gate 2 Re-Check)

- **Manuscript**: *Bauhinia-4B: Scarcity-Aware (方恨少) 4B Collaborative Distillation and Multi-Path Self-Enhancing 3D Point-Cloud Reconstruction* (`paper/main.tex`, `paper/main.md`, `paper/main.pdf`)
- **Review Venue Standard**: CVPR / SIGGRAPH / 3DV Double-Blind-Style Technical, Visual & Numerical Audit
- **Final Benchmark Snapshot Audited**: `2026-12-20T02:18:54Z` (`outputs/benchmarks/benchmark_results.json`, `BENCHMARK_SUMMARY.md`, `total_wall_time_s = 1450.3 s`, `peak_rss_gb = 3.945 GB`)
- **Verification Tool**: `scripts/verify_paper_numbers.py` (`PASSED`, exit code `0`, `1,729` JSON numeric values)

---

## 1. Reviewer Scores (Round 1 $\to$ Final Gate 2)

| Criterion | Round 1 | Final Gate 2 | Assessment |
|---|---:|---:|---|
| **Technical Novelty & Framing** | 3.5 / 5 | **4.0 / 5** | Cohesive *Fanghenshao* scarcity-aware synthesis coupling 4B INT4+LoRA early-exit (`L=8/16`) speculative collaboration, 5-petal sign-consistent SDF fusion, and bidirectional anti-drift refinement anchored to $P^{(0)}$. |
| **Empirical Rigor & Completeness** | 2.5 / 5 | **4.0 / 5** | Controlled, unconfounded $t=0$ vs $t=0$ (`99.04%–108.01%` F-retention) and `enh3` ($t=0\dots 2$) benchmarks across all 6 real `D:\` scans; pure confidence gating without artificial caps (`4.157x` `office_sub`, `4.279x` `office_full`, `2.785x` `scan_test`, `3.704x` `mega_las`); `120M` side-by-side in Table 5; `F-Near/F-Mid/F-Far`, `SDF MAE`, and `Normal Cos` reported. |
| **Honesty & Transparency** | 3.5 / 5 | **4.5 / 5** | Exemplary scientific honesty: explicitly distinguishes field speedup from E2E wall time, reports `4B` vs `120M` parity, discloses `500k`/`100k` working caps, notes where Petal 2 / BPA / Poisson outperform on specific metrics, and documents the Colab boundary. |
| **Mathematical & Code Alignment** | 2.5 / 5 | **4.5 / 5** | `verify_paper_numbers.py` passes cleanly (`0` errors, `0` warnings); `config.py` (`early_exit_layer=8`, `mid_exit_layer=16`, `tau_accept=0.72`, `tau_early=0.58`), `speculative_collab.py` (equal warmup, no cap), Surface Nets, and Blender GTA/3MF descriptions align with code. |
| **Visual Clarity & Presentation** | 3.0 / 5 | **3.5 / 5** | `fig1` and `fig2` diagrams are accurate and legible; `fig3` and `fig4` show structural pilaster `Alt+D` instancing (`9 / 2 / 7`) and voxel-remeshed `.3mf` validation (`85,162` / `15,872` faces), though thin-shell perforation in `fig3` and coarse macro porosity in `fig4` remain visible. |
| **Overall Recommendation** | `MAJOR_REVISION` | **`ACCEPT`** | All critical and major Round 1 issues (`W1`–`W5`) are substantively resolved, and the final `2026-12-20T02:18:54Z` benchmark run is 100% synced across `main.tex`, `main.md`, `main.pdf`, and `figures/*`. |

---

## 2. Final `2026-12-20T02:18:54Z` Parity & Resolution Summary

| Audit Dimension | Status | Verified Values (`2026-12-20T02:18:54Z`) |
|---|---|---|
| **`verify_paper_numbers.py`** | **PASSED (`0`)** | `30` TeX & MD citations = `30` BibTeX keys (`0` duplicates, `0` unused); `4/4` figures; `0` placeholders; `4/4` result tables mutually consistent across `main.tex`, `main.md`, and `benchmark_results.json` (`1,729` numeric values). |
| **400-Step Distillation** | **Verified** | `bauhinia_4b_spec`: `3,878,605,848` params (`27,294,744` trainable), `3,418.55 MB` peak VRAM, `54.02 MB` ckpt, loss `12.3483 -> 1.7581`, `sdf_mae_norm` `0.2110 -> 0.0981` (raw `0.03165 -> 0.01472`), Platt `[1.2057, 0.4266]` / `[1.2784, 0.3489]`. `bauhinia_compact_120m`: `116,586,264` params, `1,065.24 MB`, `6.45 MB`, loss `14.8556 -> 1.6106`, `sdf_mae_norm` `0.2556 -> 0.0948`. |
| **Unconfounded Main Table (Table 5)** | **Verified** | Controlled `t=0` retention `0.9904–1.0801` (4B) and `0.9900–1.0913` (120M); `enh3` `CD-L2` gains `+19.02%` (`office_sub`), `+11.78%` (`office_full`), `+18.98%` (`scan_test`), `0.0%` safe rollback halt on macro sites. `CD-L2` reductions vs Screened Poisson: `94.9%` (`scan_test`), `53.9%` (`site_opt`), `61.8%` (`mfs_garage`), `36.3%` (`mega_las`). Open boundary edges: `207–1,998` (Poisson), `14,932–80,344` (BPA), `0` (Bauhinia). |
| **Collaborative Field Speedup (Table 6)** | **Verified** | Pure confidence gate (no block cap): `bauhinia_4b_spec` achieves `4.157x` (`office_sub`, `teacher_ratio=0.0791`, `1160/1486`), `4.279x` (`office_full`, `0.0446`, `1171/1449`), `2.785x` (`scan_test`, `0.2321`, `1349/2087`), `1.769x` (`site_opt`, `0.6929`, `1232/4096`), `2.184x` (`mfs_garage`, `0.4525`, `2229/4096`), `3.704x` (`mega_las`, `0.0902`, `3654/4096`); `120M` achieves `1.700x–5.284x`. `SDF MAE` (`0.01978–0.22194`) and `Normal Cos` (`0.7519–0.9618`) match exactly. |
| **Sparsity & Single-Petal Ablations (Table 7)** | **Verified** | All `18` rows match `benchmark_results.json`: `scan_test` `CD-L2` drops `99.8%` at `10%` (`0.030162` vs `13.366061`) and `99.8%` at `25%` (`0.021035` vs `11.074425`, raising `F-Far` `0.1979 -> 0.4918`). |
| **GTA 5-Pillar, 3MF & Memory (Table 8)** | **Verified** | `office_sub`: `255,269 (0)` visual faces, `9 / 2 / 7` `Alt+D`, `85,162` `.3mf` body faces, `z_min_mm=0.0`, `passed=True`. `site_opt`: `100,988 (0)` visual faces, `9 / 2 / 7` `Alt+D`, `15,872` `.3mf` body faces, `z_min_mm=0.0`, `passed=True`. Peak host RSS `3.945 GB` (`< 8 GB`). |

---

## 3. Remaining Minor Camera-Ready Polish Notes

1. **Visual Render Observation (`fig3`, `fig4`)**: In the `02:18:54Z` `fig3_gta_office_sub.png` render (`255,269` faces), while `open_boundary_edges == 0` mathematically and `CD-L2` reaches `0.001870`, the fine-pitch thin-shell exterior exhibits perforated/lacy surface tunneling exposing interior furniture; `fig4_gta_site_opt.png` (`100,988` faces) remains coarse/porous at macro pitch. Including an indoor cutaway or slightly thicker shell closing for exterior showcase renders is recommended for camera-ready polish.
2. **Table 5 `Teacher-Only (enh3)` Note**: `BENCHMARK_SUMMARY.md` records `teacher_only_enh3` across all 6 datasets (`0.002529` on `office_full`, `0.028610` on `scan_test`, `0.0%` gain on macro sites), whereas Table 5 shows `Teacher-Only (enh3)` on `office_sub` for space; a one-sentence caption note suffices.
3. **2026 Venue Confirmation**: Confirm final published proceedings details for 2026 references (`shen2026fastvggt`, `elflein2026vggt3`, `xia2026pointsto3d`) before camera-ready upload.

---

## 4. Final Verdict

**Recommendation: `ACCEPT`**

All Round 1 findings (`W1`–`W5`) remain fully resolved, and the final `2026-12-20T02:18:54Z` manuscript (`main.tex`, `main.md`, `main.pdf`), figures (`fig1`–`fig4`), and `outputs/benchmarks/benchmark_results.json` pass every automated and independent peer-review integrity gate with zero discrepancies.
