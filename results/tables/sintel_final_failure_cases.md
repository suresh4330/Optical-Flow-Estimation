# Failure-Case Analysis — `sintel_final` (`hybrid_pilot_2048` vs. `dis_medium`)

## Top 5 Highest-AEPE Cases (`hybrid_pilot_2048`)

| sample_id            | sequence   |    aepe |   aae_deg |   fl_all |   acc_1px_pct |
|:---------------------|:-----------|--------:|----------:|---------:|--------------:|
| cave_2__frame_0025   | cave_2     | 55.598  |   40.2002 |  55.5746 |      35.03    |
| ambush_2__frame_0011 | ambush_2   | 26.3936 |   42.977  |  80.0803 |       8.16031 |
| temple_3__frame_0025 | temple_3   | 20.0164 |   21.4908 |  59.6746 |      19.5368  |
| temple_2__frame_0025 | temple_2   | 17.3288 |   12.6744 |  31.3463 |      59.121   |
| ambush_6__frame_0010 | ambush_6   | 16.0739 |   18.7653 |  76.4519 |      10.464   |

## Top 5 Worst Regressions (`hybrid_pilot_2048 − dis_medium`, ΔAEPE > 0 = worse)

| sample_id              | sequence   |     aepe |   baseline_aepe |   delta_aepe |   aae_deg |   fl_all |   acc_1px_pct |
|:-----------------------|:-----------|---------:|----------------:|-------------:|----------:|---------:|--------------:|
| mountain_1__frame_0025 | mountain_1 |  3.49775 |        2.16748  |    1.33027   |  20.2161  |  8.91567 |       79.8922 |
| temple_2__frame_0025   | temple_2   | 17.3288  |       16.176    |    1.15277   |  12.6744  | 31.3463  |       59.121  |
| cave_2__frame_0025     | cave_2     | 55.598   |       55.5396   |    0.0583762 |  40.2002  | 55.5746  |       35.03   |
| alley_1__frame_0025    | alley_1    |  1.01738 |        0.972779 |    0.0446012 |   6.27525 |  6.4255  |       85.1609 |
| market_6__frame_0020   | market_6   |  2.74973 |        2.71041  |    0.0393271 |   5.70958 | 22.9651  |       57.3851 |

## Top 5 Best Improvements (`hybrid_pilot_2048 − dis_medium`, ΔAEPE < 0 = better)

| sample_id            | sequence   |    aepe |   baseline_aepe |   delta_aepe |   aae_deg |   fl_all |   acc_1px_pct |
|:---------------------|:-----------|--------:|----------------:|-------------:|----------:|---------:|--------------:|
| ambush_2__frame_0011 | ambush_2   | 26.3936 |         30.3047 |     -3.91104 |   42.977  |  80.0803 |       8.16031 |
| ambush_6__frame_0010 | ambush_6   | 16.0739 |         19.1425 |     -3.06852 |   18.7653 |  76.4519 |      10.464   |
| ambush_4__frame_0017 | ambush_4   | 10.7402 |         13.6844 |     -2.94424 |   12.239  |  42.6636 |      40.2152  |
| temple_3__frame_0025 | temple_3   | 20.0164 |         21.6232 |     -1.60684 |   21.4908 |  59.6746 |      19.5368  |
| market_5__frame_0025 | market_5   | 11.6165 |         12.7838 |     -1.16736 |   14.5025 |  37.0483 |      44.5643  |
