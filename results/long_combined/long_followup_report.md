# Longer PPO reset follow-up (10 seeds)

## Protocol and completion

The follow-up completed seeds 0–9 for all four conditions. Each seed used 102,400 Task-A transitions, 4,096 fixed preservation states, 200 offline intervention steps, and 61,440 Task-B transitions per method, evaluated every 5,120 transitions. That is approximately 3.48 million training transitions. Measured experiment wall time was 309.4 seconds (5 minutes 9 seconds), excluding the earlier dependency setup.

Task A was meaningfully better than reversed-action Task B in every seed. Pre-switch Task-A return averaged 333.6 (SD 124.9, range 181.6–500.0), while Task-B return was about 9. None of the source checkpoints fell below the plan's extension threshold of 150.

## Across-seed results

| Method | Mean KL | A retention change, mean ± SD | Reset progress | B AUC, mean ± SD | Final B, mean ± SD |
|---|---:|---:|---:|---:|---:|
| No reset | 0 | 0.0 ± 0.0 | 0.000 | 211.7 ± 40.1 | 390.3 ± 133.8 |
| Hard reset | 6.96e-4 | +2.6 ± 23.4 | 1.000 | **232.3 ± 35.5** | 428.7 ± 114.0 |
| Gradual reset-only | 2.58e-4 | +1.5 ± 17.2 | 0.357 | 214.9 ± 48.0 | 431.3 ± 101.6 |
| Joint KL+reset | **1.81e-6** | **−0.6 ± 1.5** | 0.351 | 199.7 ± 42.1 | **440.0 ± 95.7** |

The joint objective preserved behavior substantially better: its mean KL was about 143 times lower than gradual reset-only and 384 times lower than hard reset, while still moving the selected neurons 35% toward the fresh target. Its immediate Task-A change was also much less variable.

That preservation did **not** translate into faster adaptation. Paired diagnostic bootstrap comparisons against no reset gave:

| AUC comparison | Mean paired difference | 95% bootstrap interval | Seeds won |
|---|---:|---:|---:|
| Hard reset − no reset | +20.6 | [−1.9, +45.2] | 6/10 |
| Gradual reset-only − no reset | +3.2 | [−15.9, +24.2] | 5/10 |
| Joint KL+reset − no reset | −12.0 | [−31.8, +6.8] | 3/10 |
| Joint KL+reset − hard reset | −32.6 | [−52.8, −8.4] | 2/10 |

The joint method's mean final-B return was highest, but final snapshots were unstable: its paired final-return advantage over no reset was +49.7 with a wide interval [−32.1, +143.7]. Several policies reached near-500 returns and later regressed, which makes adaptation AUC the more defensible primary outcome.

## Midterm conclusion

The longer experiment strengthens one claim and weakens another. The KL term clearly does what it is designed to do at intervention time: it permits partial neuron movement while preserving the old policy much more closely than reset-only controls. However, the proposed joint method showed no adaptation-speed advantage; under this longer protocol, hard reset had the best mean AUC and joint KL+reset had the lowest mean AUC. The optimistic two-seed pilot therefore did not replicate as an adaptation result.

This still does not prove or disprove restoration of plasticity. CartPole PPO performance was highly non-monotonic, the source policies varied substantially after long training, and a single action reversal may reward immediate parameter disruption rather than general feature-learning capacity. The next informative experiment should use repeated task changes or a more stable nonstationary benchmark, with AUC predeclared as the primary endpoint and checkpoint selection based on source performance rather than a fixed late timestep.
