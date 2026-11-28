Time-averaged training return (area under the training curve, 10 bins per phase) over the whole run and in the last phase. eval_mean / eval_last: greedy evaluation return (10 episodes) at the end of each task, averaged over tasks / in the last task. Mean ± s.e. over seeds.

| env                      | method                     |   seeds | whole_run    | last_phase   |   eval_seeds | eval_mean    | eval_last    |
|:-------------------------|:---------------------------|--------:|:-------------|:-------------|-------------:|:-------------|:-------------|
| CartPole-v1              | Vanilla PPO                |      10 | 479.6 ± 0.5  | 497.1 ± 1.0  |           10 | 500.0 ± 0.0  | 500.0 ± 0.0  |
| CartPole-v1              | L2-init                    |      10 | 471.8 ± 1.0  | 498.3 ± 0.9  |           10 | 498.0 ± 1.2  | 500.0 ± 0.0  |
| CartPole-v1              | ReDo                       |      10 | 478.0 ± 1.2  | 498.0 ± 0.6  |           10 | 499.5 ± 0.5  | 500.0 ± 0.0  |
| CartPole-v1              | Reset+KL recovery (Eq. 3)  |      10 | 477.0 ± 1.1  | 492.9 ± 2.5  |           10 | 500.0 ± 0.0  | 500.0 ± 0.0  |
| CartPole-v1              | Soften T=2 (ours)          |      10 | 466.3 ± 1.7  | 471.3 ± 13.5 |           10 | 500.0 ± 0.0  | 500.0 ± 0.0  |
| CartPole-v1              | Entropy bonus 0.05         |      10 | 470.3 ± 1.4  | 485.5 ± 5.2  |           10 | 500.0 ± 0.0  | 500.0 ± 0.0  |
| CartPole-v1              | P3O                        |      10 | 474.2 ± 0.5  | 489.2 ± 2.8  |           10 | 499.8 ± 0.2  | 498.1 ± 1.9  |
| CartPole-v1              | Head / 2 (ours, exact T=2) |      10 | 469.8 ± 1.0  | 485.6 ± 4.5  |           10 | 500.0 ± 0.0  | 500.0 ± 0.0  |
| Acrobot-v1               | Vanilla PPO                |      10 | -104.5 ± 1.6 | -77.7 ± 0.3  |           10 | -78.6 ± 0.8  | -72.3 ± 1.3  |
| Acrobot-v1               | L2-init                    |      10 | -105.9 ± 1.0 | -83.7 ± 0.4  |           10 | -81.2 ± 1.1  | -78.7 ± 3.0  |
| Acrobot-v1               | ReDo                       |      10 | -104.9 ± 1.7 | -78.2 ± 0.5  |           10 | -79.3 ± 1.1  | -71.6 ± 0.9  |
| Acrobot-v1               | Reset+KL recovery (Eq. 3)  |      10 | -104.1 ± 1.6 | -76.6 ± 0.5  |           10 | -77.8 ± 0.8  | -71.5 ± 1.0  |
| Acrobot-v1               | Soften T=2 (ours)          |      10 | -111.5 ± 1.2 | -90.3 ± 0.5  |           10 | -82.8 ± 0.6  | -83.0 ± 1.2  |
| Acrobot-v1               | Entropy bonus 0.05         |      10 | -112.1 ± 0.9 | -90.4 ± 0.5  |           10 | -81.7 ± 0.4  | -82.0 ± 0.7  |
| Acrobot-v1               | P3O                        |      10 | -107.1 ± 1.5 | -82.4 ± 0.4  |           10 | -80.4 ± 0.9  | -76.0 ± 1.0  |
| Acrobot-v1               | Head / 2 (ours, exact T=2) |      10 | -109.7 ± 1.3 | -86.2 ± 0.6  |           10 | -84.7 ± 0.8  | -79.9 ± 2.5  |
| LunarLander-v3           | Vanilla PPO                |      10 | 145.4 ± 12.4 | 237.3 ± 12.6 |           10 | 171.4 ± 12.7 | 255.3 ± 10.6 |
| LunarLander-v3           | L2-init                    |      10 | 175.9 ± 8.5  | 255.2 ± 1.8  |           10 | 164.2 ± 15.5 | 264.6 ± 3.1  |
| LunarLander-v3           | ReDo                       |      10 | 146.3 ± 7.5  | 225.8 ± 7.9  |           10 | 180.5 ± 8.8  | 247.5 ± 10.8 |
| LunarLander-v3           | Reset+KL recovery (Eq. 3)  |      10 | 142.3 ± 12.4 | 215.5 ± 13.8 |           10 | 165.9 ± 16.0 | 255.4 ± 10.1 |
| LunarLander-v3           | Soften T=2 (ours)          |      10 | 183.5 ± 7.8  | 253.7 ± 4.0  |           10 | 215.4 ± 12.1 | 276.2 ± 2.9  |
| LunarLander-v3           | Entropy bonus 0.05         |      10 | 94.9 ± 2.5   | 120.4 ± 4.4  |           10 | 167.5 ± 7.5  | 199.0 ± 11.6 |
| LunarLander-v3           | P3O                        |      10 | 185.8 ± 7.1  | 263.0 ± 1.5  |           10 | 205.0 ± 9.1  | 273.9 ± 2.6  |
| LunarLander-v3           | Head / 2 (ours, exact T=2) |      10 | 172.4 ± 10.7 | 248.8 ± 3.8  |           10 | 193.5 ± 14.5 | 276.9 ± 3.4  |
| MinAtar/SpaceInvaders-v1 | Vanilla PPO                |      10 | 34.1 ± 1.0   | 47.3 ± 2.0   |           10 | 43.8 ± 1.7   | 54.0 ± 3.8   |
| MinAtar/SpaceInvaders-v1 | L2-init                    |      10 | 18.3 ± 0.4   | 21.0 ± 0.7   |           10 | 29.0 ± 1.2   | 34.1 ± 3.4   |
| MinAtar/SpaceInvaders-v1 | ReDo                       |      10 | 31.2 ± 0.6   | 43.3 ± 1.0   |           10 | 42.3 ± 0.9   | 56.7 ± 2.9   |
| MinAtar/SpaceInvaders-v1 | Reset+KL recovery (Eq. 3)  |      10 | 32.3 ± 0.8   | 45.3 ± 1.7   |           10 | 43.5 ± 3.1   | 60.1 ± 5.5   |
| MinAtar/SpaceInvaders-v1 | Soften T=2 (ours)          |      10 | 26.6 ± 0.3   | 35.5 ± 0.9   |           10 | 39.0 ± 1.0   | 49.1 ± 2.6   |
| MinAtar/SpaceInvaders-v1 | Entropy bonus 0.05         |      10 | 21.7 ± 0.2   | 30.1 ± 0.4   |           10 | 43.4 ± 1.1   | 59.2 ± 3.7   |
| MinAtar/SpaceInvaders-v1 | P3O                        |      10 | 27.2 ± 0.8   | 33.1 ± 1.2   |           10 | 37.8 ± 1.4   | 41.9 ± 3.8   |
| MinAtar/SpaceInvaders-v1 | Head / 2 (ours, exact T=2) |      10 | 28.9 ± 0.4   | 40.7 ± 0.9   |           10 | 47.8 ± 2.3   | 68.5 ± 4.4   |
