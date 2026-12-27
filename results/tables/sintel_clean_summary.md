> **Run Status:** `completed_with_skips` — some requested methods or datasets did not execute.

> **Evaluation Note:** Sequence-stratified MPI-Sintel Clean evaluation: 23 pairs (1 deterministic mid-sequence frame from every one of the 23 official Sintel sequences) on Windows 11 8-core CPU (seed=42, n_warmup=3, native 436x1024 resolution). Both hybrid_pilot_2048 and RAFT C_T_V2 are zero-shot on Sintel. PWC-Net skipped (external weights unavailable; allow_download=false).

| Method            | Family    | Device   | Eval Domain     | Params   | AEPE (px)       | AAE (deg)     | Fl-all (%)    | Acc<1px (%)   | Acc<3px (%)   | Acc<5px (%)   |   Core FPS (med) |   E2E FPS (med) | VRAM (MiB)   |   RSS Δ (MiB) |
|:------------------|:----------|:---------|:----------------|:---------|:----------------|:--------------|:--------------|:--------------|:--------------|:--------------|-----------------:|----------------:|:-------------|--------------:|
| farneback_default | classical | cpu      | N/A (classical) | 0        | 13.029 ± 20.512 | 27.73 ± 22.57 | 36.28 ± 34.60 | 54.5 ± 32.1   | 63.7 ± 34.6   | 67.9 ± 35.1   |             4.84 |            4.83 | —            |          17.8 |
| farneback_tuned   | classical | cpu      | N/A (classical) | 0        | 13.093 ± 20.458 | 28.94 ± 21.58 | 38.04 ± 34.21 | 51.1 ± 31.2   | 62.0 ± 34.2   | 66.6 ± 34.7   |             3.3  |            3.3  | —            |           9.3 |
| dis_ultrafast     | classical | cpu      | N/A (classical) | 0        | 7.624 ± 14.857  | 13.92 ± 10.49 | 19.76 ± 20.33 | 66.6 ± 23.9   | 80.1 ± 20.6   | 84.1 ± 19.1   |           129.83 |          121.6  | —            |          10.9 |
| dis_fast          | classical | cpu      | N/A (classical) | 0        | 6.848 ± 12.607  | 11.74 ± 8.26  | 17.29 ± 17.72 | 70.9 ± 22.0   | 82.6 ± 18.0   | 86.0 ± 16.3   |            66.43 |           64.01 | —            |          13.3 |
| dis_medium        | classical | cpu      | N/A (classical) | 0        | 6.226 ± 12.738  | 9.73 ± 8.50   | 15.18 ± 17.39 | 77.8 ± 19.7   | 84.7 ± 17.5   | 87.1 ± 16.4   |            17.27 |           17.08 | —            |          27.8 |
| raft_small_zs     | deep      | cpu      | zero-shot       | 0.99M    | 3.255 ± 7.260   | 5.60 ± 2.81   | 8.63 ± 9.91   | 81.5 ± 16.0   | 91.2 ± 10.2   | 93.7 ± 8.6    |             0.25 |            0.25 | —            |          50.1 |
| raft_large_zs     | deep      | cpu      | zero-shot       | 5.26M    | 2.595 ± 7.184   | 3.72 ± 3.05   | 5.17 ± 7.03   | 87.9 ± 11.4   | 94.6 ± 7.3    | 96.3 ± 6.2    |             0.05 |            0.05 | —            |         107.3 |
| hybrid_pilot_2048 | hybrid    | cpu      | zero-shot       | 2.25M    | 5.972 ± 12.712  | 9.29 ± 8.68   | 14.84 ± 17.01 | 77.7 ± 19.6   | 85.1 ± 17.2   | 87.6 ± 16.0   |             0.28 |            0.28 | —            |         382.3 |

### Missing / Skipped Methods & Datasets (Not Executed)

| Skipped Method   | Dataset      | Status       | Reason                                                                  |
|:-----------------|:-------------|:-------------|:------------------------------------------------------------------------|
| pwc_net          | sintel_clean | NOT EXECUTED | External weights not present (allow_download=false, never random init). |

| Comparison (A − B)                    |   N Pairs |   Mean Δaepe | 95% Bootstrap CI    |   Wilcoxon p-value |
|:--------------------------------------|----------:|-------------:|:--------------------|-------------------:|
| hybrid_pilot_2048 − dis_medium        |        23 |      -0.2533 | [-0.6081, +0.0725]  |          0.3765    |
| hybrid_pilot_2048 − dis_fast          |        23 |      -0.8759 | [-1.6234, -0.2335]  |          0.0006387 |
| hybrid_pilot_2048 − farneback_default |        23 |      -7.057  | [-11.3268, -3.3703] |          2.384e-07 |
| hybrid_pilot_2048 − farneback_tuned   |        23 |      -7.1208 | [-11.3901, -3.4439] |          2.384e-07 |
| raft_large_zs − hybrid_pilot_2048     |        23 |      -3.3776 | [-5.9875, -1.3445]  |          2.384e-07 |
| raft_small_zs − hybrid_pilot_2048     |        23 |      -2.7175 | [-5.3111, -0.8018]  |          0.0004752 |
| raft_large_zs − raft_small_zs         |        23 |      -0.66   | [-1.0799, -0.3111]  |          3.266e-05 |
| raft_large_zs − dis_medium            |        23 |      -3.6308 | [-6.3287, -1.4481]  |          2.384e-07 |
| raft_large_zs − farneback_tuned       |        23 |     -10.4984 | [-16.8382, -4.9979] |          2.384e-07 |
| raft_small_zs − dis_medium            |        23 |      -2.9708 | [-5.6235, -0.8784]  |          0.002136  |
| raft_small_zs − farneback_tuned       |        23 |      -9.8383 | [-16.0292, -4.5106] |          2.384e-07 |
| dis_medium − farneback_default        |        23 |      -6.8037 | [-10.9277, -3.2612] |          2.384e-07 |
| dis_medium − farneback_tuned          |        23 |      -6.8675 | [-10.9645, -3.3462] |          2.384e-07 |
| dis_fast − farneback_default          |        23 |      -6.1812 | [-10.1177, -2.8166] |          3.338e-06 |
