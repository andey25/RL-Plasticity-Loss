Time-averaged return (area under the training curve, 10 bins per phase) over the whole run and in the last phase (mean ± s.e. over seeds).

| env                      | method                     |   seeds | whole_run    | last_phase   |
|:-------------------------|:---------------------------|--------:|:-------------|:-------------|
| CartPole-v1              | Vanilla PPO                |      10 | 479.6 ± 0.5  | 497.1 ± 1.0  |
| CartPole-v1              | L2-init                    |      10 | 471.8 ± 1.0  | 498.3 ± 0.9  |
| CartPole-v1              | ReDo                       |      10 | 478.0 ± 1.2  | 498.0 ± 0.6  |
| CartPole-v1              | Reset+KL recovery (Eq. 3)  |      10 | 477.0 ± 1.1  | 492.9 ± 2.5  |
| CartPole-v1              | Soften T=2 (ours)          |      10 | 466.3 ± 1.7  | 471.3 ± 13.5 |
| CartPole-v1              | Entropy bonus 0.05         |      10 | 470.3 ± 1.4  | 485.5 ± 5.2  |
| CartPole-v1              | P3O                        |      10 | 474.2 ± 0.5  | 489.2 ± 2.8  |
| CartPole-v1              | Head / 2 (ours, exact T=2) |      10 | 469.8 ± 1.0  | 485.6 ± 4.5  |
| Acrobot-v1               | Vanilla PPO                |      10 | -104.5 ± 1.6 | -77.7 ± 0.3  |
| Acrobot-v1               | L2-init                    |      10 | -105.9 ± 1.0 | -83.7 ± 0.4  |
| Acrobot-v1               | ReDo                       |      10 | -104.9 ± 1.7 | -78.2 ± 0.5  |
| Acrobot-v1               | Reset+KL recovery (Eq. 3)  |      10 | -104.1 ± 1.6 | -76.6 ± 0.5  |
| Acrobot-v1               | Soften T=2 (ours)          |      10 | -111.5 ± 1.2 | -90.3 ± 0.5  |
| Acrobot-v1               | Entropy bonus 0.05         |      10 | -112.1 ± 0.9 | -90.4 ± 0.5  |
| Acrobot-v1               | P3O                        |      10 | -107.1 ± 1.5 | -82.4 ± 0.4  |
| Acrobot-v1               | Head / 2 (ours, exact T=2) |      10 | -109.7 ± 1.3 | -86.2 ± 0.6  |
| LunarLander-v3           | Vanilla PPO                |      10 | 145.4 ± 12.4 | 237.3 ± 12.6 |
| LunarLander-v3           | L2-init                    |      10 | 175.9 ± 8.5  | 255.2 ± 1.8  |
| LunarLander-v3           | ReDo                       |      10 | 146.3 ± 7.5  | 225.8 ± 7.9  |
| LunarLander-v3           | Reset+KL recovery (Eq. 3)  |      10 | 142.3 ± 12.4 | 215.5 ± 13.8 |
| LunarLander-v3           | Soften T=2 (ours)          |      10 | 183.5 ± 7.8  | 253.7 ± 4.0  |
| LunarLander-v3           | Entropy bonus 0.05         |      10 | 94.9 ± 2.5   | 120.4 ± 4.4  |
| LunarLander-v3           | P3O                        |      10 | 185.8 ± 7.1  | 263.0 ± 1.5  |
| LunarLander-v3           | Head / 2 (ours, exact T=2) |      10 | 172.4 ± 10.7 | 248.8 ± 3.8  |
| MinAtar/SpaceInvaders-v1 | Vanilla PPO                |      10 | 34.1 ± 1.0   | 47.3 ± 2.0   |
| MinAtar/SpaceInvaders-v1 | L2-init                    |      10 | 18.3 ± 0.4   | 21.0 ± 0.7   |
| MinAtar/SpaceInvaders-v1 | ReDo                       |      10 | 31.2 ± 0.6   | 43.3 ± 1.0   |
| MinAtar/SpaceInvaders-v1 | Reset+KL recovery (Eq. 3)  |      10 | 32.3 ± 0.8   | 45.3 ± 1.7   |
| MinAtar/SpaceInvaders-v1 | Soften T=2 (ours)          |      10 | 26.6 ± 0.3   | 35.5 ± 0.9   |
| MinAtar/SpaceInvaders-v1 | Entropy bonus 0.05         |      10 | 21.7 ± 0.2   | 30.1 ± 0.4   |
| MinAtar/SpaceInvaders-v1 | P3O                        |      10 | 27.2 ± 0.8   | 33.1 ± 1.2   |
| MinAtar/SpaceInvaders-v1 | Head / 2 (ours, exact T=2) |      10 | 28.9 ± 0.4   | 40.7 ± 0.9   |
