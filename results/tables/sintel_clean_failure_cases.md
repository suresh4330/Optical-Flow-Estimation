# Failure-Case Analysis — `sintel_clean` (`hybrid_pilot_2048` vs. `dis_medium`)

## Top 5 Highest-AEPE Cases (`hybrid_pilot_2048`)

| sample_id            | sequence   |     aepe |   aae_deg |   fl_all |   acc_1px_pct |
|:---------------------|:-----------|---------:|----------:|---------:|--------------:|
| cave_2__frame_0025   | cave_2     | 60.0282  |   43.7389 |  61.6533 |       34.472  |
| temple_3__frame_0025 | temple_3   | 15.6361  |   18.1087 |  48.9786 |       40.8027 |
| temple_2__frame_0025 | temple_2   | 14.3916  |   11.8947 |  29.4465 |       63.3655 |
| market_5__frame_0025 | market_5   | 12.0933  |   15.4364 |  33.2024 |       54.5728 |
| ambush_4__frame_0017 | ambush_4   |  9.34679 |   11.6093 |  30.7492 |       54.2927 |

## Top 5 Worst Regressions (`hybrid_pilot_2048 − dis_medium`, ΔAEPE > 0 = worse)

| sample_id              | sequence   |     aepe |   baseline_aepe |   delta_aepe |   aae_deg |   fl_all |   acc_1px_pct |
|:-----------------------|:-----------|---------:|----------------:|-------------:|----------:|---------:|--------------:|
| temple_2__frame_0025   | temple_2   | 14.3916  |        13.1519  |    1.23968   |  11.8947  |  29.4465 |       63.3655 |
| mountain_1__frame_0025 | mountain_1 |  1.86428 |         1.05479 |    0.809495  |   4.22727 |   6.3758 |       91.0438 |
| cave_2__frame_0025     | cave_2     | 60.0282  |        59.6323  |    0.39596   |  43.7389  |  61.6533 |       34.472  |
| market_6__frame_0020   | market_6   |  2.53035 |         2.24296 |    0.28739   |   5.39148 |  20.8128 |       59.2425 |
| cave_4__frame_0025     | cave_4     |  2.14773 |         2.05953 |    0.0882034 |   5.83886 |  11.451  |       78.6306 |

## Top 5 Best Improvements (`hybrid_pilot_2048 − dis_medium`, ΔAEPE < 0 = better)

| sample_id            | sequence   |     aepe |   baseline_aepe |   delta_aepe |   aae_deg |   fl_all |   acc_1px_pct |
|:---------------------|:-----------|---------:|----------------:|-------------:|----------:|---------:|--------------:|
| ambush_4__frame_0017 | ambush_4   |  9.34679 |        11.9209  |     -2.57414 |  11.6093  |  30.7492 |       54.2927 |
| ambush_2__frame_0011 | ambush_2   |  5.18587 |         7.19074 |     -2.00488 |  10.808   |  25.6881 |       65.198  |
| temple_3__frame_0025 | temple_3   | 15.6361  |        17.0617  |     -1.42554 |  18.1087  |  48.9786 |       40.8027 |
| market_5__frame_0025 | market_5   | 12.0933  |        13.2923  |     -1.19905 |  15.4364  |  33.2024 |       54.5728 |
| ambush_6__frame_0010 | ambush_6   |  5.79429 |         6.832   |     -1.03771 |   7.05036 |  27.1227 |       57.7742 |
