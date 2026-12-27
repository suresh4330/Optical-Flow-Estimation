> **Run Status:** `completed_with_skips` — some requested methods or datasets did not execute.

> **Evaluation Note:** Sequence-stratified MPI-Sintel Final evaluation: 23 pairs (1 deterministic mid-sequence frame from every one of the 23 official Sintel sequences) on Windows 11 8-core CPU (seed=42, n_warmup=3, native 436x1024 resolution). Both hybrid_pilot_2048 and RAFT C_T_V2 are zero-shot on Sintel. PWC-Net skipped (external weights unavailable; allow_download=false).

| Method            | Family    | Device   | Eval Domain     | Params   | AEPE (px)       | AAE (deg)     | Fl-all (%)    | Acc<1px (%)   | Acc<3px (%)   | Acc<5px (%)   |   Core FPS (med) |   E2E FPS (med) | VRAM (MiB)   |   RSS Δ (MiB) |
|:------------------|:----------|:---------|:----------------|:---------|:----------------|:--------------|:--------------|:--------------|:--------------|:--------------|-----------------:|----------------:|:-------------|--------------:|
| farneback_default | classical | cpu      | N/A (classical) | 0        | 14.023 ± 20.958 | 35.22 ± 24.59 | 41.87 ± 35.60 | 46.3 ± 32.9   | 58.1 ± 35.6   | 63.9 ± 37.0   |             4.77 |            4.75 | —            |          10.3 |
| farneback_tuned   | classical | cpu      | N/A (classical) | 0        | 14.161 ± 20.895 | 36.55 ± 24.10 | 43.59 ± 35.82 | 43.9 ± 32.4   | 56.4 ± 35.8   | 62.5 ± 37.3   |             3.35 |            3.34 | —            |           9.9 |
| dis_ultrafast     | classical | cpu      | N/A (classical) | 0        | 8.863 ± 13.939  | 16.73 ± 11.90 | 25.75 ± 28.06 | 60.5 ± 29.1   | 74.1 ± 28.3   | 78.8 ± 26.7   |           133.45 |          123.81 | —            |           8.8 |
| dis_fast          | classical | cpu      | N/A (classical) | 0        | 8.319 ± 13.584  | 14.75 ± 10.77 | 23.45 ± 26.76 | 63.8 ± 29.4   | 76.3 ± 27.1   | 80.4 ± 25.0   |            64.83 |           62.74 | —            |          14.5 |
| dis_medium        | classical | cpu      | N/A (classical) | 0        | 8.157 ± 13.413  | 13.60 ± 11.45 | 21.54 ± 25.60 | 68.7 ± 28.9   | 78.3 ± 25.8   | 81.5 ± 23.9   |            17.33 |           17.16 | —            |          25.2 |
| raft_small_zs     | deep      | cpu      | zero-shot       | 0.99M    | 5.823 ± 11.638  | 8.79 ± 8.51   | 14.48 ± 18.02 | 75.3 ± 24.0   | 85.3 ± 18.2   | 88.4 ± 16.2   |             0.25 |            0.25 | —            |         288.2 |
| raft_large_zs     | deep      | cpu      | zero-shot       | 5.26M    | 5.368 ± 10.396  | 7.07 ± 9.21   | 11.49 ± 16.58 | 80.7 ± 21.3   | 88.4 ± 16.7   | 90.4 ± 15.6   |             0.05 |            0.05 | —            |         411.8 |
| hybrid_pilot_2048 | hybrid    | cpu      | zero-shot       | 2.25M    | 7.679 ± 12.939  | 13.00 ± 10.57 | 21.07 ± 25.37 | 68.7 ± 28.9   | 78.8 ± 25.5   | 82.2 ± 23.4   |             0.28 |            0.28 | —            |         406.5 |

### Missing / Skipped Methods & Datasets (Not Executed)

| Skipped Method   | Dataset      | Status       | Reason                                                                  |
|:-----------------|:-------------|:-------------|:------------------------------------------------------------------------|
| pwc_net          | sintel_final | NOT EXECUTED | External weights not present (allow_download=false, never random init). |

| Comparison (A − B)                    |   N Pairs |   Mean Δaepe | 95% Bootstrap CI    |   Wilcoxon p-value |
|:--------------------------------------|----------:|-------------:|:--------------------|-------------------:|
| hybrid_pilot_2048 − dis_medium        |        23 |      -0.478  | [-1.0215, -0.0107]  |          0.06504   |
| hybrid_pilot_2048 − dis_fast          |        23 |      -0.6404 | [-1.1285, -0.1928]  |          0.001118  |
| hybrid_pilot_2048 − farneback_default |        23 |      -6.3444 | [-10.0141, -3.1749] |          4.768e-07 |
| hybrid_pilot_2048 − farneback_tuned   |        23 |      -6.4826 | [-10.1640, -3.3446] |          2.384e-07 |
| raft_large_zs − hybrid_pilot_2048     |        23 |      -2.3109 | [-4.5343, -0.4686]  |          0.001279  |
| raft_small_zs − hybrid_pilot_2048     |        23 |      -1.8556 | [-3.4183, -0.6205]  |          0.0004752 |
| raft_large_zs − raft_small_zs         |        23 |      -0.4552 | [-1.6914, +0.5266]  |          0.03267   |
| raft_large_zs − dis_medium            |        23 |      -2.7889 | [-5.1837, -0.7727]  |          7.319e-05 |
| raft_large_zs − farneback_tuned       |        23 |      -8.7935 | [-14.4654, -4.1021] |          2.384e-07 |
| raft_small_zs − dis_medium            |        23 |      -2.3337 | [-4.1849, -0.8164]  |          0.000298  |
| raft_small_zs − farneback_tuned       |        23 |      -8.3383 | [-13.4676, -4.1538] |          2.384e-07 |
| dis_medium − farneback_default        |        23 |      -5.8663 | [-9.3889, -2.8663]  |          4.768e-07 |
| dis_medium − farneback_tuned          |        23 |      -6.0046 | [-9.5327, -3.0020]  |          2.384e-07 |
| dis_fast − farneback_default          |        23 |      -5.7039 | [-9.1786, -2.7372]  |          2.384e-06 |
