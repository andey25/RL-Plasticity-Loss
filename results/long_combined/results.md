# PPO plasticity pilot results

Run type: **full pilot**. Completed seed 0: 4/4 methods, seed 1: 4/4 methods, seed 2: 4/4 methods, seed 3: 4/4 methods, seed 4: 4/4 methods, seed 5: 4/4 methods, seed 6: 4/4 methods, seed 7: 4/4 methods, seed 8: 4/4 methods, seed 9: 4/4 methods. Total wall time: 309.4 seconds.

Runtime: Python 3.12.3, PyTorch 2.15.0, Gymnasium 1.4.0, Stable-Baselines3 2.9.2 (CPU, one Torch thread).

|   seed | method         |   pre_A_return |   pre_B_return |   post_A_return |   post_B_return |     mean_KL |   reset_progress |   early_B_return |   B_auc |   final_B_return |   final_A_return |
|-------:|:---------------|---------------:|---------------:|----------------:|----------------:|------------:|-----------------:|-----------------:|--------:|-----------------:|-----------------:|
|      0 | no_reset       |          203.6 |            9.5 |           203.6 |             9.5 | 0           |         0        |              9.2 | 261.633 |            190.1 |              9.5 |
|      0 | hard_reset     |          203.6 |            9.5 |           210.3 |             9.5 | 0.000150837 |         1        |              9.2 | 243.083 |            289.3 |              9.5 |
|      0 | gradual_no_kl  |          203.6 |            9.5 |           206   |             9.5 | 2.84444e-05 |         0.352137 |              9.2 | 220.675 |            311.1 |              9.2 |
|      0 | joint_kl_reset |          203.6 |            9.5 |           202.3 |             9.5 | 1.25623e-06 |         0.34616  |              9.2 | 252.988 |            497   |              9.2 |
|      1 | no_reset       |          181.6 |            9.3 |           181.6 |             9.3 | 0           |         0        |              9   | 238.35  |            270.3 |              9.1 |
|      1 | hard_reset     |          181.6 |            9.3 |           210.1 |             9.3 | 0.00226311  |         1        |              9.2 | 252.871 |            500   |              8.8 |
|      1 | gradual_no_kl  |          181.6 |            9.3 |           203.1 |             9.3 | 0.000887183 |         0.360966 |              9   | 275.258 |            474.1 |              8.8 |
|      1 | joint_kl_reset |          181.6 |            9.3 |           181   |             9.3 | 4.5732e-06  |         0.343854 |              9   | 227.246 |            187.8 |              9.1 |
|      2 | no_reset       |          264.2 |            9.4 |           264.2 |             9.4 | 0           |         0        |              9.6 | 172.729 |            469.7 |              9.2 |
|      2 | hard_reset     |          264.2 |            9.4 |           285.7 |             9.4 | 0.00153841  |         1        |              9.6 | 231.933 |            159.8 |              9.4 |
|      2 | gradual_no_kl  |          264.2 |            9.4 |           267.1 |             9.4 | 0.000470071 |         0.352425 |              9.6 | 165.537 |            219.5 |              9.4 |
|      2 | joint_kl_reset |          264.2 |            9.4 |           260.1 |             9.4 | 8.10639e-06 |         0.340805 |              9.6 | 166.879 |            430.5 |              9.2 |
|      3 | no_reset       |          285.4 |            9.3 |           285.4 |             9.3 | 0           |         0        |              9.2 | 216.917 |            491.1 |              9.1 |
|      3 | hard_reset     |          285.4 |            9.3 |           266.4 |             9.3 | 0.000456992 |         1        |              9.6 | 292.212 |            489.4 |              9.2 |
|      3 | gradual_no_kl  |          285.4 |            9.3 |           298.9 |             9.3 | 0.000271496 |         0.351719 |              9.6 | 286.221 |            500   |              9.3 |
|      3 | joint_kl_reset |          285.4 |            9.3 |           287.2 |             9.3 | 1.13213e-06 |         0.351241 |              9.2 | 229.529 |            444.2 |              9.2 |
|      4 | no_reset       |          489.6 |            9   |           489.6 |             9   | 0           |         0        |              8.8 | 170.608 |            464   |              9.3 |
|      4 | hard_reset     |          489.6 |            9   |           489.4 |             9   | 2.55159e-06 |         1        |              8.8 | 169.725 |            500   |              9.2 |
|      4 | gradual_no_kl  |          489.6 |            9   |           490.4 |             9   | 5.82761e-06 |         0.370631 |              8.8 | 151.842 |            500   |              9.2 |
|      4 | joint_kl_reset |          489.6 |            9   |           489.9 |             9   | 2.39621e-07 |         0.370583 |              8.8 | 127.521 |            494.7 |              9   |
|      5 | no_reset       |          500   |            9   |           500   |             9   | 0           |         0        |              9.2 | 210.325 |            500   |              9   |
|      5 | hard_reset     |          500   |            9   |           500   |             9   | 1.44991e-07 |         1        |              9.2 | 182.537 |            465.5 |              9.2 |
|      5 | gradual_no_kl  |          500   |            9   |           500   |             9   | 9.50502e-08 |         0.347063 |              9.2 | 210.412 |            491.7 |              9   |
|      5 | joint_kl_reset |          500   |            9   |           500   |             9   | 6.61601e-09 |         0.347054 |              9.2 | 234.192 |            500   |              8.9 |
|      6 | no_reset       |          289.6 |            9.5 |           289.6 |             9.5 | 0           |         0        |              8.8 | 217.7   |            175.3 |              9.5 |
|      6 | hard_reset     |          289.6 |            9.5 |           255.7 |             9.5 | 0.000119064 |         1        |              8.8 | 221.196 |            472.4 |              9.1 |
|      6 | gradual_no_kl  |          289.6 |            9.5 |           253.7 |             9.5 | 4.64039e-05 |         0.34986  |              8.8 | 196.287 |            484.2 |              9.1 |
|      6 | joint_kl_reset |          289.6 |            9.5 |           289.1 |             9.5 | 6.01024e-07 |         0.349704 |              8.8 | 149.717 |            474.1 |              9.1 |
|      7 | no_reset       |          223.5 |            9.4 |           223.5 |             9.4 | 0           |         0        |              9.6 | 139.017 |            342.2 |              9.1 |
|      7 | hard_reset     |          223.5 |            9.4 |           199.6 |             9.4 | 0.00121098  |         1        |              9.6 | 227.433 |            484.6 |              9.2 |
|      7 | gradual_no_kl  |          223.5 |            9.4 |           207.6 |             9.4 | 0.000554898 |         0.366043 |              9.6 | 172.454 |            343.1 |              9.1 |
|      7 | joint_kl_reset |          223.5 |            9.4 |           223.6 |             9.4 | 6.58791e-07 |         0.350048 |              9.6 | 172.521 |            492.7 |              9.2 |
|      8 | no_reset       |          462.6 |            8.9 |           462.6 |             8.9 | 0           |         0        |              8.8 | 227.621 |            500   |              9.2 |
|      8 | hard_reset     |          462.6 |            8.9 |           469.3 |             8.9 | 0.000259463 |         1        |              8.8 | 249.858 |            499.3 |              9.2 |
|      8 | gradual_no_kl  |          462.6 |            8.9 |           467.4 |             8.9 | 0.000109333 |         0.366323 |              8.8 | 199.283 |            493.9 |              8.9 |
|      8 | joint_kl_reset |          462.6 |            8.9 |           462.2 |             8.9 | 2.03445e-07 |         0.365674 |              8.8 | 225.438 |            389.6 |              9.4 |
|      9 | no_reset       |          435.8 |            9.1 |           435.8 |             9.1 | 0           |         0        |              9   | 261.646 |            500   |              8.7 |
|      9 | hard_reset     |          435.8 |            9.1 |           475.4 |             9.1 | 0.000959305 |         1        |              9   | 252.062 |            426.8 |              9.1 |
|      9 | gradual_no_kl  |          435.8 |            9.1 |           457   |             9.1 | 0.000210996 |         0.354299 |              9   | 271.004 |            495.4 |              8.7 |
|      9 | joint_kl_reset |          435.8 |            9.1 |           434.1 |             9.1 | 1.33547e-06 |         0.348788 |              9   | 210.488 |            489   |              8.8 |

## Across-seed means

| method         |     mean_KL |   A_retention_delta |   reset_progress |   B_auc |   final_B_return |
|:---------------|------------:|--------------------:|-----------------:|--------:|-----------------:|
| no_reset       | 0           |                0    |         0        | 211.655 |           390.27 |
| hard_reset     | 0.000696086 |                2.6  |         1        | 232.291 |           428.71 |
| gradual_no_kl  | 0.000258475 |                1.53 |         0.357147 | 214.897 |           431.3  |
| joint_kl_reset | 1.81129e-06 |               -0.64 |         0.351391 | 199.652 |           439.96 |

Across the completed seeds, joint KL+reset had mean KL 1.81e-06 and mean A-retention change -0.6, versus 0.000258/+1.5 for gradual reset-only and 0.000696/+2.6 for hard reset. It therefore preserved the source policy more closely by the intended KL measure. Its mean reset progress was 0.351, essentially the same partial movement as gradual reset (0.357) and well below the hard reset's 1.0.

The highest mean Task-B AUC was hard_reset (232.3); the highest mean final return was joint_kl_reset (440.0). Joint KL+reset achieved 199.7/440.0, compared with no-reset (211.7/390.3), hard reset (232.3/428.7), and gradual reset-only (214.9/431.3). Per-seed rankings crossed, so means should be interpreted with paired uncertainty rather than as a definitive ordering.

The intervention is a soft KL penalty, not a KL constraint. This pilot tests immediate behavior preservation and post-switch learning only; it does not establish plasticity loss or restoration.

No experimental settings were changed after observing outcomes. All 10 requested seeds and all four conditions completed; the lowest source-policy return was 181.6, above the specified 150 extension threshold.

## Next experiment

Use repeated action/observation remappings or a more stable nonstationary benchmark, with adaptation AUC predeclared as the primary endpoint.
