> **Evaluation Note:** Aligned n=25 official KITTI Flow 2015 pairs (000000..000024) on Windows 11 8-core CPU (torch 2.13.0+cpu, cv2 5.0.0, seed 42, n_warmup=5). Merged from identical-ID runs kitti_2015_n25_aligned_cpu (8589e20) and kitti_2015_hybrid_pilot_2048_n25_cpu (pilot_2048/best.pt sha256=70f403029f133747e329b4d38ad2971a08d1c747f587180bb996e511fde87577). Hybrid pilot_2048 and RAFT C_T_V2 are zero-shot on KITTI.

| Method            | Family    | Device   | Eval Domain     | Params   | AEPE (px)       | AAE (deg)    | Fl-all (%)    | Acc<1px (%)   | Acc<3px (%)   | Acc<5px (%)   |   Core FPS (med) |   E2E FPS (med) | VRAM (MiB)   |   RSS Δ (MiB) |
|:------------------|:----------|:---------|:----------------|:---------|:----------------|:-------------|:--------------|:--------------|:--------------|:--------------|-----------------:|----------------:|:-------------|--------------:|
| farneback_default | classical | cpu      | N/A (classical) | 0        | 15.903 ± 15.118 | 20.26 ± 9.85 | 40.16 ± 21.75 | 50.1 ± 23.0   | 59.8 ± 21.8   | 63.0 ± 21.4   |             4.77 |            4.75 | —            |          23.3 |
| farneback_tuned   | classical | cpu      | N/A (classical) | 0        | 14.613 ± 13.808 | 19.80 ± 8.82 | 40.04 ± 20.63 | 47.2 ± 22.1   | 59.9 ± 20.6   | 63.9 ± 20.0   |             3.23 |            3.23 | —            |           9.6 |
| dis_ultrafast     | classical | cpu      | N/A (classical) | 0        | 8.695 ± 10.850  | 10.75 ± 7.78 | 28.51 ± 17.88 | 49.6 ± 22.0   | 71.2 ± 18.1   | 77.2 ± 16.7   |            92.63 |           85.72 | —            |           0   |
| dis_fast          | classical | cpu      | N/A (classical) | 0        | 8.277 ± 10.799  | 9.68 ± 8.39  | 26.24 ± 16.96 | 55.4 ± 20.9   | 73.5 ± 17.1   | 78.6 ± 16.0   |            54.64 |           51.47 | —            |          18.3 |
| dis_medium        | classical | cpu      | N/A (classical) | 0        | 7.124 ± 10.111  | 7.24 ± 6.51  | 20.20 ± 15.41 | 69.4 ± 18.1   | 79.5 ± 15.6   | 82.8 ± 14.8   |            14.95 |           14.83 | —            |          41.4 |
| hybrid_pilot_2048 | hybrid    | cpu      | zero-shot       | 2.25M    | 8.546 ± 11.240  | 8.50 ± 8.00  | 21.75 ± 16.01 | 68.1 ± 18.2   | 78.0 ± 16.2   | 81.2 ± 15.5   |             0.26 |            0.26 | —            |           0   |
| raft_small_zs     | deep      | cpu      | zero-shot       | 0.99M    | 3.265 ± 3.687   | 4.19 ± 1.89  | 14.24 ± 12.55 | 66.5 ± 19.4   | 84.9 ± 13.6   | 89.1 ± 11.4   |             0.25 |            0.24 | —            |         101.8 |
| raft_large_zs     | deep      | cpu      | zero-shot       | 5.26M    | 2.421 ± 2.352   | 3.28 ± 1.58  | 8.98 ± 8.33   | 78.0 ± 16.3   | 90.1 ± 9.7    | 92.7 ± 7.6    |             0.05 |            0.05 | —            |         152.6 |

| Comparison (A − B)                    |   N Pairs |   Mean Δaepe | 95% Bootstrap CI    |   Wilcoxon p-value |
|:--------------------------------------|----------:|-------------:|:--------------------|-------------------:|
| hybrid_pilot_2048 − dis_medium        |        25 |       1.422  | [+0.8244, +2.1127]  |          1.192e-07 |
| hybrid_pilot_2048 − dis_fast          |        25 |       0.2694 | [-0.2388, +0.8461]  |          0.9158    |
| hybrid_pilot_2048 − farneback_default |        25 |      -7.3566 | [-10.8264, -4.5258] |          5.96e-08  |
| hybrid_pilot_2048 − farneback_tuned   |        25 |      -6.0664 | [-8.6905, -3.9215]  |          5.96e-08  |
| raft_large_zs − hybrid_pilot_2048     |        25 |      -6.1258 | [-10.0835, -3.0552] |          5.96e-08  |
| raft_small_zs − hybrid_pilot_2048     |        25 |      -5.2812 | [-8.7921, -2.5719]  |          5.96e-08  |
| raft_large_zs − raft_small_zs         |        25 |      -0.8446 | [-1.6573, -0.3079]  |          3.195e-05 |
| raft_large_zs − dis_medium            |        25 |      -4.7038 | [-8.2739, -2.0676]  |          5.96e-08  |
| raft_large_zs − farneback_tuned       |        25 |     -12.1922 | [-17.1035, -7.9713] |          5.96e-08  |
| raft_small_zs − dis_medium            |        25 |      -3.8592 | [-7.0057, -1.5556]  |          1.192e-07 |
| raft_small_zs − farneback_tuned       |        25 |     -11.3476 | [-15.8356, -7.4135] |          5.96e-08  |
| dis_medium − farneback_default        |        25 |      -8.7787 | [-12.5187, -5.6280] |          5.96e-08  |
| dis_medium − farneback_tuned          |        25 |      -7.4884 | [-10.3337, -4.9701] |          5.96e-08  |
| dis_fast − farneback_default          |        25 |      -7.626  | [-11.2709, -4.6031] |          5.96e-08  |
