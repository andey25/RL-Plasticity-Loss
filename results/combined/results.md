# PPO plasticity pilot results

Run type: **full pilot**. Completed seed 0: 4/4 methods, seed 1: 4/4 methods. Total wall time: 23.8 seconds.

Runtime: Python 3.12.3, PyTorch 2.15.0, Gymnasium 1.4.0, Stable-Baselines3 2.9.2 (CPU, one Torch thread).

|   seed | method         |   pre_A_return |   pre_B_return |   post_A_return |   post_B_return |     mean_KL |   reset_progress |   early_B_return |   B_auc |   final_B_return |   final_A_return |
|-------:|:---------------|---------------:|---------------:|----------------:|----------------:|------------:|-----------------:|-----------------:|--------:|-----------------:|-----------------:|
|      0 | no_reset       |            500 |            9.1 |           500   |             9.1 | 0           |         0        |              9.2 | 25.5813 |             57.8 |              9.2 |
|      0 | hard_reset     |            500 |            9.1 |           500   |             9.1 | 4.67925e-05 |         1        |              8.8 | 53.7563 |            131.8 |              9.2 |
|      0 | gradual_no_kl  |            500 |            9.1 |           500   |             9.1 | 2.31561e-05 |         0.353095 |              9.2 | 26.7312 |             61   |              9.2 |
|      0 | joint_kl_reset |            500 |            9.1 |           500   |             9.1 | 3.41124e-07 |         0.352803 |              8.8 | 35.025  |            149.7 |              9.2 |
|      1 | no_reset       |            235 |            9.1 |           235   |             9.1 | 0           |         0        |              9   | 31.6375 |             95.9 |              9.3 |
|      1 | hard_reset     |            235 |            9.1 |           281.1 |             9.1 | 0.000674825 |         1        |              9   | 34.5187 |             84.4 |              8.8 |
|      1 | gradual_no_kl  |            235 |            9.1 |           244.4 |             9.1 | 0.000171142 |         0.366407 |              9   | 52.7313 |            165.8 |              8.7 |
|      1 | joint_kl_reset |            235 |            9.1 |           237.6 |             9.1 | 2.16634e-06 |         0.363961 |              9.6 | 69.5438 |            134   |              8.9 |

## Across-seed means

| method         |     mean_KL |   A_retention_delta |   reset_progress |   B_auc |   final_B_return |
|:---------------|------------:|--------------------:|-----------------:|--------:|-----------------:|
| no_reset       | 0           |                0    |         0        | 28.6094 |            76.85 |
| hard_reset     | 0.000360809 |               23.05 |         1        | 44.1375 |           108.1  |
| gradual_no_kl  | 9.71492e-05 |                4.7  |         0.359751 | 39.7313 |           113.4  |
| joint_kl_reset | 1.25373e-06 |                1.3  |         0.358382 | 52.2844 |           141.85 |

Across the completed seeds, joint KL+reset had mean KL 1.25e-06 and mean A-retention change +1.3, versus 9.71e-05/+4.7 for gradual reset-only and 0.000361/+23.1 for hard reset. It therefore preserved the source policy more closely by the intended KL measure. Its mean reset progress was 0.358, essentially the same partial movement as gradual reset (0.360) and well below the hard reset's 1.0.

Joint KL+reset had the highest mean Task-B AUC (52.3) and final return (141.8), compared with no-reset (28.6/76.8), hard reset (44.1/108.1), and gradual reset-only (39.7/113.4). The per-seed rankings crossed, however, so this is a promising engineering signal rather than a reliable empirical conclusion.

The intervention is a soft KL penalty, not a KL constraint. This pilot tests immediate behavior preservation and post-switch learning only; it does not establish plasticity loss or restoration.

No experimental settings were changed after observing outcomes. Both planned seeds and all four conditions completed; seed 1's source policy reached 235 rather than CartPole's maximum but exceeded the specified 150 extension threshold.

## Next experiment

If the pattern looks promising, run at least 10 seeds without changing hyperparameters. If it is inconclusive, use repeated action/observation remappings after longer pretraining so that a genuine adaptation deficit can be measured before comparing reset methods.
