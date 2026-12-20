# Bauhinia-4B Empirical Benchmark Summary

- **Generated At**: `2026-12-20T02:18:54Z`
- **Total Wall Time**: `1450.3 s`
- **Peak Host RSS**: `3.945 GB` (`< 8.0 GB` bound)

## 1. Distillation Summary

| Variant | Params | Trainable | Peak VRAM (MB) | Checkpoint (MB) | Steps | Loss (Init -> Final) | SDF MAE (Norm) |
|---|---:|---:|---:|---:|---:|---|---|
| `bauhinia_4b_spec` | 3878605848 | 27294744 | 3418.55 | 54.02 | 400 | 12.3483 -> 1.7581 | 0.01472 (0.0981) |
| `bauhinia_compact_120m` | 116586264 | 3229464 | 1065.24 | 6.45 | 400 | 14.8556 -> 1.6106 | 0.01422 (0.0948) |

## 2. Main Reconstruction Comparison (Unconfounded Single-Pass t=0 & Self-Enhanced t=0..2)

| Dataset | Method | Tier | Time (s) | CD-L2 | CD-L1 (cm) | F-Near | F-Mid | F-Far | NC | Retention(t=0) | Enh Gain CD-L2% |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `office_sub` | `open3d_poisson` | indoor | 5.8773 | 0.00126428 | 1.6887 | 0.291996 | 0.712693 | 0.963979 | 0.959175 | - | - |
| `office_sub` | `open3d_bpa` | indoor | 5.2912 | 0.00067192 | 1.3758 | 0.334645 | 0.762972 | 0.991125 | 0.948552 | - | - |
| `office_sub` | `teacher_only_t0` | indoor | 4.2555 | 0.00227932 | 2.8681 | 0.093012 | 0.343863 | 0.876356 | 0.913672 | - | - |
| `office_sub` | `teacher_only_enh3` | indoor | 30.3903 | 0.00191992 | 2.4155 | 0.095833 | 0.424912 | 0.947876 | 0.784253 | - | 15.77 |
| `office_sub` | `bauhinia_4b_collab_t0` | indoor | 4.0345 | 0.00230896 | 2.8821 | 0.093876 | 0.346219 | 0.868307 | 0.912172 | 0.9908 | - |
| `office_sub` | `bauhinia_4b_collab` | indoor | 28.761 | 0.00186987 | 2.3991 | 0.096115 | 0.427308 | 0.951285 | 0.779848 | 0.9908 | 19.02 |
| `office_sub` | `bauhinia_compact_120m_t0` | indoor | 3.9141 | 0.00230824 | 2.8843 | 0.093223 | 0.344604 | 0.867838 | 0.911858 | 0.9903 | - |
| `office_sub` | `bauhinia_compact_120m` | indoor | 28.4466 | 0.00187628 | 2.401 | 0.096864 | 0.42863 | 0.951022 | 0.77935 | 0.9903 | 18.71 |
| `office_full` | `open3d_poisson` | indoor | 5.7949 | 0.00173318 | 1.7647 | 0.333856 | 0.734876 | 0.957242 | 0.972566 | - | - |
| `office_full` | `open3d_bpa` | indoor | 5.2825 | 0.00078725 | 1.3907 | 0.375994 | 0.787413 | 0.988763 | 0.962999 | - | - |
| `office_full` | `teacher_only_t0` | indoor | 4.8981 | 0.00268802 | 2.9228 | 0.095625 | 0.381503 | 0.854329 | 0.908086 | - | - |
| `office_full` | `teacher_only_enh3` | indoor | 35.8288 | 0.00252921 | 2.3918 | 0.153265 | 0.51461 | 0.95215 | 0.808963 | - | 5.91 |
| `office_full` | `bauhinia_4b_collab_t0` | indoor | 4.6235 | 0.00276578 | 2.9369 | 0.097266 | 0.386705 | 0.846169 | 0.908522 | 0.9904 | - |
| `office_full` | `bauhinia_4b_collab` | indoor | 34.3084 | 0.00244006 | 2.3783 | 0.156869 | 0.514884 | 0.954011 | 0.810938 | 0.9904 | 11.78 |
| `office_full` | `bauhinia_compact_120m_t0` | indoor | 4.4942 | 0.00277419 | 2.9371 | 0.099235 | 0.38507 | 0.845793 | 0.906987 | 0.99 | - |
| `office_full` | `bauhinia_compact_120m` | indoor | 33.5006 | 0.00248772 | 2.3902 | 0.155057 | 0.512842 | 0.953559 | 0.810721 | 0.99 | 10.33 |
| `scan_test` | `open3d_poisson` | indoor | 3.9016 | 0.46996536 | 25.038 | 0.030055 | 0.143956 | 0.38172 | 0.900271 | - | - |
| `scan_test` | `open3d_bpa` | indoor | 5.0764 | 0.12046456 | 3.2423 | 0.151137 | 0.528826 | 0.94861 | 0.741109 | - | - |
| `scan_test` | `teacher_only_t0` | indoor | 2.0999 | 0.02900555 | 9.8924 | 0.008347 | 0.0504 | 0.275483 | 0.840821 | - | - |
| `scan_test` | `teacher_only_enh3` | indoor | 10.5497 | 0.02860982 | 7.5747 | 0.028967 | 0.143576 | 0.445567 | 0.850544 | - | 1.36 |
| `scan_test` | `bauhinia_4b_collab_t0` | indoor | 1.8733 | 0.0295344 | 9.8533 | 0.009441 | 0.058291 | 0.297545 | 0.839468 | 1.0801 | - |
| `scan_test` | `bauhinia_4b_collab` | indoor | 10.8089 | 0.02392759 | 6.9468 | 0.02553 | 0.131274 | 0.450937 | 0.845298 | 1.0801 | 18.98 |
| `scan_test` | `bauhinia_compact_120m_t0` | indoor | 1.6422 | 0.02970095 | 9.8712 | 0.009907 | 0.060753 | 0.300639 | 0.835376 | 1.0913 | - |
| `scan_test` | `bauhinia_compact_120m` | indoor | 10.4562 | 0.02411487 | 6.984 | 0.025847 | 0.131051 | 0.449205 | 0.843885 | 1.0913 | 18.81 |
| `site_opt` | `open3d_poisson` | garage | 4.211 | 4.75296482 | 88.5912 | 0.055513 | 0.257372 | 0.506979 | 0.761765 | - | - |
| `site_opt` | `open3d_bpa` | garage | 4.832 | 4.26139084 | 36.811 | 0.236067 | 0.682883 | 0.896344 | 0.782652 | - | - |
| `site_opt` | `teacher_only_t0` | garage | 14.9077 | 2.18725802 | 47.9066 | 0.039386 | 0.276797 | 0.675015 | 0.714585 | - | - |
| `site_opt` | `teacher_only_enh3` | garage | 33.1621 | 2.18725802 | 47.9066 | 0.039386 | 0.276797 | 0.675015 | 0.714585 | - | 0.0 |
| `site_opt` | `bauhinia_4b_collab_t0` | garage | 14.8175 | 2.19105857 | 47.9032 | 0.041351 | 0.280152 | 0.673913 | 0.714532 | 0.9984 | - |
| `site_opt` | `bauhinia_4b_collab` | garage | 33.1442 | 2.19105857 | 47.9032 | 0.041351 | 0.280152 | 0.673913 | 0.714532 | 0.9984 | 0.0 |
| `site_opt` | `bauhinia_compact_120m_t0` | garage | 14.658 | 2.19005834 | 48.0422 | 0.039511 | 0.273629 | 0.673289 | 0.717011 | 0.9974 | - |
| `site_opt` | `bauhinia_compact_120m` | garage | 34.0276 | 2.19005834 | 48.0422 | 0.039511 | 0.273629 | 0.673289 | 0.717011 | 0.9974 | 0.0 |
| `mfs_garage` | `open3d_poisson` | macro | 4.4392 | 20.23740686 | 193.5808 | 0.002288 | 0.030746 | 0.156506 | 0.696924 | - | - |
| `mfs_garage` | `open3d_bpa` | macro | 5.2152 | 4.37476612 | 93.0957 | 0.008285 | 0.065829 | 0.254301 | 0.659697 | - | - |
| `mfs_garage` | `teacher_only_t0` | macro | 25.8176 | 7.6465344 | 102.0211 | 0.004196 | 0.057859 | 0.293404 | 0.584361 | - | - |
| `mfs_garage` | `teacher_only_enh3` | macro | 63.1696 | 7.6465344 | 102.0211 | 0.004196 | 0.057859 | 0.293404 | 0.584361 | - | 0.0 |
| `mfs_garage` | `bauhinia_4b_collab_t0` | macro | 26.0058 | 7.72439572 | 101.867 | 0.004225 | 0.058596 | 0.293894 | 0.585269 | 1.0017 | - |
| `mfs_garage` | `bauhinia_4b_collab` | macro | 63.2495 | 7.72439572 | 101.867 | 0.004225 | 0.058596 | 0.293894 | 0.585269 | 1.0017 | 0.0 |
| `mfs_garage` | `bauhinia_compact_120m_t0` | macro | 25.1026 | 7.74069718 | 101.9963 | 0.004331 | 0.056123 | 0.29103 | 0.582095 | 0.9919 | - |
| `mfs_garage` | `bauhinia_compact_120m` | macro | 63.5987 | 7.74069718 | 101.9963 | 0.004331 | 0.056123 | 0.29103 | 0.582095 | 0.9919 | 0.0 |
| `mega_las` | `open3d_poisson` | macro | 4.952 | 4.46782403 | 94.5854 | 0.022154 | 0.16142 | 0.451762 | 0.84909 | - | - |
| `mega_las` | `open3d_bpa` | macro | 5.5292 | 1.89299434 | 45.2894 | 0.056142 | 0.305713 | 0.704876 | 0.823421 | - | - |
| `mega_las` | `teacher_only_t0` | macro | 36.8533 | 2.84256713 | 61.0318 | 0.027202 | 0.228509 | 0.661057 | 0.693926 | - | - |
| `mega_las` | `teacher_only_enh3` | macro | 77.208 | 2.84256713 | 61.0318 | 0.027202 | 0.228509 | 0.661057 | 0.693926 | - | 0.0 |
| `mega_las` | `bauhinia_4b_collab_t0` | macro | 32.759 | 2.84516442 | 61.0391 | 0.025738 | 0.228437 | 0.66085 | 0.687737 | 0.9997 | - |
| `mega_las` | `bauhinia_4b_collab` | macro | 82.0431 | 2.84516442 | 61.0391 | 0.025738 | 0.228437 | 0.66085 | 0.687737 | 0.9997 | 0.0 |
| `mega_las` | `bauhinia_compact_120m_t0` | macro | 33.136 | 2.82915468 | 60.9343 | 0.026821 | 0.228886 | 0.660173 | 0.684758 | 0.9987 | - |
| `mega_las` | `bauhinia_compact_120m` | macro | 78.9277 | 2.82915468 | 60.9343 | 0.026821 | 0.228886 | 0.660173 | 0.684758 | 0.9987 | 0.0 |

## 3. Collaborative Speedup vs Teacher

| Dataset | Variant | Teacher (s) | Collab (s) | Speedup | Teacher Ratio | Accepted / Total Blocks |
|---|---|---:|---:|---:|---:|---:|
| `office_sub` | `bauhinia_4b_spec` | 0.7174 | 0.1726 | 4.157x | 0.0791 | 1160 / 1486 |
| `office_sub` | `bauhinia_compact_120m` | 0.7073 | 0.1449 | 4.88x | 0.0524 | 1218 / 1486 |
| `office_full` | `bauhinia_4b_spec` | 0.6311 | 0.1475 | 4.279x | 0.0446 | 1171 / 1449 |
| `office_full` | `bauhinia_compact_120m` | 0.635 | 0.1294 | 4.908x | 0.0376 | 1194 / 1449 |
| `scan_test` | `bauhinia_4b_spec` | 0.6373 | 0.2289 | 2.785x | 0.2321 | 1349 / 2087 |
| `scan_test` | `bauhinia_compact_120m` | 0.6307 | 0.186 | 3.392x | 0.184 | 1472 / 2087 |
| `site_opt` | `bauhinia_4b_spec` | 0.551 | 0.3114 | 1.769x | 0.6929 | 1232 / 4096 |
| `site_opt` | `bauhinia_compact_120m` | 0.5078 | 0.2987 | 1.7x | 0.824 | 697 / 4096 |
| `mfs_garage` | `bauhinia_4b_spec` | 0.5488 | 0.2512 | 2.184x | 0.4525 | 2229 / 4096 |
| `mfs_garage` | `bauhinia_compact_120m` | 0.522 | 0.1843 | 2.832x | 0.4073 | 2427 / 4096 |
| `mega_las` | `bauhinia_4b_spec` | 0.6179 | 0.1668 | 3.704x | 0.0902 | 3654 / 4096 |
| `mega_las` | `bauhinia_compact_120m` | 0.6217 | 0.1177 | 5.284x | 0.0608 | 3784 / 4096 |

## 4. Scarcity & Single-Petal Ablations

| Dataset | Type | Ratio | Variant | CD-L2 | CD-L1 (cm) | F-Far | NC |
|---|---|---:|---|---:|---:|---:|---:|
| `office_sub` | sparsity | 0.1 | `open3d_poisson` | 0.00591162 | 3.0227 | 0.878588 | 0.923033 |
| `office_sub` | sparsity | 0.1 | `bauhinia_4b_collab` | 0.03051848 | 7.8296 | 0.416782 | 0.614392 |
| `office_sub` | sparsity | 0.25 | `open3d_poisson` | 0.00302446 | 2.2042 | 0.932027 | 0.94955 |
| `office_sub` | sparsity | 0.25 | `bauhinia_4b_collab` | 0.0057814 | 3.8669 | 0.76385 | 0.736624 |
| `office_sub` | sparsity | 1.0 | `open3d_poisson` | 0.00128992 | 1.6917 | 0.963262 | 0.959013 |
| `office_sub` | sparsity | 1.0 | `bauhinia_4b_collab` | 0.00186985 | 2.3991 | 0.951285 | 0.779846 |
| `office_sub` | single_petal_25pct | 0.25 | `petal_1_only` | 0.00356635 | 3.3767 | 0.81777 | 0.688373 |
| `office_sub` | single_petal_25pct | 0.25 | `petal_2_only` | 0.00321104 | 3.2249 | 0.822421 | 0.779774 |
| `office_sub` | single_petal_25pct | 0.25 | `petal_3_only` | 0.1442793 | 16.944 | 0.362719 | 0.62609 |
| `office_sub` | single_petal_25pct | 0.25 | `petal_4_only` | 0.00772674 | 4.3945 | 0.686291 | 0.65663 |
| `scan_test` | sparsity | 0.1 | `open3d_poisson` | 13.36606086 | 135.9725 | 0.167122 | 0.828932 |
| `scan_test` | sparsity | 0.1 | `bauhinia_4b_collab` | 0.0301619 | 8.5911 | 0.316352 | 0.819544 |
| `scan_test` | sparsity | 0.25 | `open3d_poisson` | 11.07442533 | 120.7773 | 0.19792 | 0.866527 |
| `scan_test` | sparsity | 0.25 | `bauhinia_4b_collab` | 0.02103528 | 7.0108 | 0.491782 | 0.841799 |
| `scan_test` | sparsity | 1.0 | `open3d_poisson` | 0.46632979 | 24.9123 | 0.383048 | 0.900869 |
| `scan_test` | sparsity | 1.0 | `bauhinia_4b_collab` | 0.0239279 | 6.9469 | 0.450937 | 0.845317 |
| `scan_test` | single_petal_25pct | 0.25 | `petal_1_only` | 0.02296067 | 7.6396 | 0.46863 | 0.830945 |
| `scan_test` | single_petal_25pct | 0.25 | `petal_2_only` | 0.02164513 | 7.4553 | 0.454723 | 0.842629 |
| `scan_test` | single_petal_25pct | 0.25 | `petal_3_only` | 0.16433474 | 16.1044 | 0.278296 | 0.770897 |
| `scan_test` | single_petal_25pct | 0.25 | `petal_4_only` | 0.04591121 | 9.9368 | 0.420912 | 0.817888 |

## 5. Blender 5.3.1 GTA 5-Pillar Showcases

| Dataset | Passed | Visual / Unique / Shared | Faces (N-gons) | Bad Materials | Invalid UCX | 3MF Z_min (mm) |
|---|---|---|---|---|---|---|
| `office_sub` | True | 9 / 2 / 7 | 255269 (0) | 0 | 0 | 0.0 |
| `site_opt` | True | 9 / 2 / 7 | 100988 (0) | 0 | 0 | 0.0 |
