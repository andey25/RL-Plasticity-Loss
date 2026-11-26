Steps to reach 80% of the pre-switch return (mean over seeds and switches; NaN = never within one phase), fraction of branches that recovered, and mean -log p(correct action) at the switch.

| env                      | cond                 |   recovery_mean |   recovered |   neg_log_p |
|:-------------------------|:---------------------|----------------:|------------:|------------:|
| Acrobot-v1               | Continue (vanilla)   |        3.3e+04  |       1     |       4.98  |
| Acrobot-v1               | Fresh action head    |        1.2e+04  |       1     |       1.1   |
| Acrobot-v1               | Head / 2 (exact T=2) |        2.1e+04  |       1     |       2.79  |
| Acrobot-v1               | Fresh network        |        6.23e+04 |       1     |     nan     |
| Acrobot-v1               | Soften T=1.5         |        2.6e+04  |       1     |       3.55  |
| Acrobot-v1               | Soften T=2           |        2.03e+04 |       1     |       2.82  |
| Acrobot-v1               | Soften T=4           |        1.47e+04 |       1     |       1.75  |
| Acrobot-v1               | Soften T=8           |        1.33e+04 |       1     |       1.32  |
| CartPole-v1              | Continue (vanilla)   |        7.23e+04 |       0.867 |       1.93  |
| CartPole-v1              | Fresh action head    |        1.77e+04 |       1     |       0.693 |
| CartPole-v1              | Head / 2 (exact T=2) |        4.2e+04  |       1     |       1.23  |
| CartPole-v1              | Fresh network        |        5.67e+04 |       1     |     nan     |
| CartPole-v1              | Soften T=1.5         |        4.83e+04 |       1     |       1.46  |
| CartPole-v1              | Soften T=2           |        4.27e+04 |       1     |       1.24  |
| CartPole-v1              | Soften T=4           |        3.5e+04  |       1     |       0.943 |
| CartPole-v1              | Soften T=8           |        3.07e+04 |       1     |       0.821 |
| LunarLander-v3           | Continue (vanilla)   |        1.28e+05 |       0.4   |       7.76  |
| LunarLander-v3           | Fresh action head    |        4e+04    |       0.8   |       1.38  |
| LunarLander-v3           | Head / 2 (exact T=2) |        1.19e+05 |       0.733 |       4.93  |
| LunarLander-v3           | Fresh network        |        8e+04    |       0.8   |     nan     |
| LunarLander-v3           | Soften T=1.5         |        1.05e+05 |       0.467 |       6.21  |
| LunarLander-v3           | Soften T=2           |        1.33e+05 |       0.6   |       5.37  |
| LunarLander-v3           | Soften T=4           |        1.2e+05  |       0.8   |       3.77  |
| LunarLander-v3           | Soften T=8           |        9e+04    |       0.733 |       2.62  |
| MinAtar/SpaceInvaders-v1 | Continue (vanilla)   |        1.63e+05 |       0.867 |       5.06  |
| MinAtar/SpaceInvaders-v1 | Fresh action head    |        1.11e+05 |       0.933 |       1.38  |
| MinAtar/SpaceInvaders-v1 | Head / 2 (exact T=2) |        1.55e+05 |       1     |       2.85  |
| MinAtar/SpaceInvaders-v1 | Fresh network        |        1.65e+05 |       0.933 |     nan     |
| MinAtar/SpaceInvaders-v1 | Soften T=1.5         |        1.79e+05 |       1     |       3.73  |
| MinAtar/SpaceInvaders-v1 | Soften T=2           |        1.73e+05 |       1     |       2.96  |
| MinAtar/SpaceInvaders-v1 | Soften T=4           |        1.58e+05 |       1     |       1.94  |
| MinAtar/SpaceInvaders-v1 | Soften T=8           |        1.53e+05 |       1     |       1.57  |
