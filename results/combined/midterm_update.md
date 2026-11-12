# Midterm update: KL-preserving neuron reset in PPO

**Status (October 31, 2026):** The planned CartPole pilot is implemented and complete for seeds 0 and 1. All four branches—no reset, hard reset, gradual reset-only, and joint KL+reset—started from the same per-seed Task-A checkpoint and completed 20,480 Task-B transitions. The reversed-action switch was strong: deterministic return fell from 500.0 to 9.1 for seed 0 and from 235.0 to 9.1 for seed 1.

## Headline results

| Method | Mean KL after intervention | Mean reset progress | Mean B AUC | Mean final B return |
|---|---:|---:|---:|---:|
| No reset | 0 | 0.000 | 28.6 | 76.9 |
| Hard reset | 3.61e-4 | 1.000 | 44.1 | 108.1 |
| Gradual reset-only | 9.71e-5 | 0.360 | 39.7 | 113.4 |
| Joint KL+reset | **1.25e-6** | 0.358 | **52.3** | **141.9** |

The joint objective preserved the pre-switch policy most closely by the intended KL measure while moving selected neurons about 36% of the way to their fresh target. Its mean Task-B AUC and final return were highest across these two seeds. The signal is not consistent enough for a strong claim: hard reset had the best AUC in seed 0, joint KL+reset had the best AUC in seed 1, and gradual reset-only had the best final return in seed 1.

This is promising diagnostic evidence, not a demonstration of restored plasticity. Two seeds cannot establish statistical significance, and the experiment measures immediate policy preservation plus learning after one task switch—not plasticity loss directly. A clean next step is to run at least 10 seeds with the present protocol and predeclare Task-B AUC as the primary endpoint. If that result remains unstable, move to longer pretraining with repeated observation/action remappings so an adaptation deficit can be established before comparing interventions.
