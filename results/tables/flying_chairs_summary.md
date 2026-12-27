> **Run Status:** `completed_with_skips` — some requested methods or datasets did not execute.

> **Evaluation Note:** Full official held-out 512 FlyingChairs validation pairs (indices 128..639, IDs 02591..22867), excluding indices 0..127 used by pilot_2048 model selection. Surgically fetched from official FlyingChairs.zip via ZIP64 HTTP Range with per-file CRC-32 verification. Windows 11 8-core CPU (torch 2.13.0+cpu, cv2 5.0.0, seed=42, n_warmup=5). Note: raft_small_ct encountered 2 laptop sleep interruptions (pairs 28-29); median FPS is unaffected. Hybrid pilot_2048 and RAFT C_T_V2 are in-domain on FlyingChairs. PWC-Net skipped (external weights unavailable; allow_download=false).

| Method            | Family    | Device   | Eval Domain     | Params   | AEPE (px)     | AAE (deg)     | Fl-all (%)    | Acc<1px (%)   | Acc<3px (%)   | Acc<5px (%)   |   Core FPS (med) |   E2E FPS (med) | VRAM (MiB)   |   RSS Δ (MiB) |
|:------------------|:----------|:---------|:----------------|:---------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|-----------------:|----------------:|:-------------|--------------:|
| farneback_default | classical | cpu      | N/A (classical) | 0        | 8.317 ± 7.814 | 31.25 ± 15.95 | 38.37 ± 21.45 | 50.2 ± 22.0   | 61.6 ± 21.5   | 66.9 ± 21.4   |            10.97 |           10.92 | —            |           0   |
| farneback_tuned   | classical | cpu      | N/A (classical) | 0        | 8.247 ± 7.305 | 31.28 ± 15.70 | 38.92 ± 21.43 | 48.4 ± 22.0   | 61.1 ± 21.4   | 66.6 ± 21.2   |             7.49 |            7.47 | —            |           0   |
| dis_fast          | classical | cpu      | N/A (classical) | 0        | 5.186 ± 4.870 | 18.05 ± 10.45 | 23.05 ± 13.46 | 62.0 ± 16.5   | 76.9 ± 13.5   | 81.9 ± 12.2   |           122.58 |          116.07 | —            |           0   |
| dis_medium        | classical | cpu      | N/A (classical) | 0        | 4.691 ± 4.475 | 14.81 ± 8.66  | 19.54 ± 11.58 | 70.1 ± 13.7   | 80.4 ± 11.6   | 83.9 ± 10.9   |            35.85 |           35.35 | —            |           3.9 |
| hybrid_pilot_2048 | hybrid    | cpu      | in-domain       | 2.25M    | 3.998 ± 4.034 | 13.23 ± 8.05  | 17.36 ± 11.91 | 70.7 ± 14.2   | 82.6 ± 12.0   | 86.8 ± 10.6   |             0.79 |            0.78 | —            |         289.4 |
| raft_small_ct     | deep      | cpu      | in-domain       | 0.99M    | 2.125 ± 1.837 | 8.13 ± 4.52   | 9.50 ± 5.80   | 79.7 ± 10.3   | 90.4 ± 5.9    | 92.9 ± 4.9    |             0.59 |            0.58 | —            |           0   |

### Missing / Skipped Methods & Datasets (Not Executed)

| Skipped Method   | Dataset       | Status       | Reason                                                                  |
|:-----------------|:--------------|:-------------|:------------------------------------------------------------------------|
| pwc_net          | flying_chairs | NOT EXECUTED | External weights not present (allow_download=false, never random init). |

| Comparison (A − B)                    |   N Pairs |   Mean Δaepe | 95% Bootstrap CI   |   Wilcoxon p-value |
|:--------------------------------------|----------:|-------------:|:-------------------|-------------------:|
| hybrid_pilot_2048 − dis_medium        |       512 |      -0.6928 | [-0.7807, -0.6098] |          1.302e-64 |
| hybrid_pilot_2048 − dis_fast          |       512 |      -1.1882 | [-1.3214, -1.0680] |          5.394e-79 |
| hybrid_pilot_2048 − farneback_default |       512 |      -4.3192 | [-4.7952, -3.8735] |          1.421e-85 |
| hybrid_pilot_2048 − farneback_tuned   |       512 |      -4.2488 | [-4.6544, -3.8561] |          1.413e-85 |
| raft_small_ct − hybrid_pilot_2048     |       512 |      -1.873  | [-2.1234, -1.6487] |          3.751e-83 |
| dis_medium − farneback_default        |       512 |      -3.6264 | [-4.1126, -3.1775] |          2.079e-81 |
| dis_medium − farneback_tuned          |       512 |      -3.556  | [-3.9668, -3.1709] |          1.423e-82 |
| dis_fast − farneback_default          |       512 |      -3.131  | [-3.5754, -2.7170] |          8.16e-78  |
