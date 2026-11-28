Time-averaged training return (area under the training curve, 10 bins per phase) over the whole run and in the last phase. eval_mean / eval_last: greedy evaluation return (10 episodes) at the end of each task, averaged over tasks / in the last task. Mean ± s.e. over seeds.

| env                      | method                      |   seeds | whole_run     | last_phase    |   eval_seeds | eval_mean     | eval_last     |
|:-------------------------|:----------------------------|--------:|:--------------|:--------------|-------------:|:--------------|:--------------|
| CartPole-v1              | Vanilla PPO                 |      10 | 266.5 ± 8.3   | 245.3 ± 53.0  |           10 | 486.1 ± 5.7   | 499.1 ± 0.9   |
| CartPole-v1              | L2-init                     |      10 | 293.7 ± 5.2   | 262.3 ± 40.5  |           10 | 499.4 ± 0.3   | 500.0 ± 0.0   |
| CartPole-v1              | ReDo                        |      10 | 293.3 ± 8.5   | 217.4 ± 54.8  |           10 | 489.7 ± 5.2   | 423.6 ± 53.4  |
| CartPole-v1              | Reset+KL recovery (Eq. 3)   |      10 | 302.7 ± 9.1   | 248.7 ± 55.1  |           10 | 489.5 ± 3.5   | 468.9 ± 27.4  |
| CartPole-v1              | Reset+KL recovery, softened |      10 | 342.1 ± 5.7   | 321.4 ± 21.8  |           10 | 499.2 ± 0.5   | 500.0 ± 0.0   |
| CartPole-v1              | Soften T=2 (ours)           |      10 | 335.2 ± 6.3   | 318.3 ± 23.7  |           10 | 500.0 ± 0.0   | 500.0 ± 0.0   |
| CartPole-v1              | Entropy bonus 0.05          |      10 | 290.2 ± 5.9   | 282.5 ± 45.7  |           10 | 493.1 ± 3.4   | 500.0 ± 0.0   |
| CartPole-v1              | Entropy bonus 0.1           |      10 | 300.4 ± 7.4   | 279.7 ± 28.5  |           10 | 499.4 ± 0.3   | 500.0 ± 0.0   |
| CartPole-v1              | P3O                         |      10 | 343.4 ± 6.6   | 329.2 ± 27.6  |           10 | 499.8 ± 0.2   | 500.0 ± 0.0   |
| CartPole-v1              | Head / 2 (ours, exact T=2)  |      10 | 323.5 ± 6.2   | 291.5 ± 25.5  |           10 | 498.2 ± 1.8   | 500.0 ± 0.0   |
| Acrobot-v1               | Vanilla PPO                 |      10 | -232.4 ± 8.3  | -240.1 ± 41.9 |           10 | -152.3 ± 8.2  | -156.8 ± 43.7 |
| Acrobot-v1               | L2-init                     |      10 | -187.7 ± 7.4  | -199.1 ± 34.3 |           10 | -91.2 ± 2.2   | -106.0 ± 19.7 |
| Acrobot-v1               | ReDo                        |      10 | -218.2 ± 10.9 | -249.3 ± 48.8 |           10 | -119.8 ± 9.6  | -160.2 ± 41.2 |
| Acrobot-v1               | Reset+KL recovery (Eq. 3)   |      10 | -229.3 ± 12.7 | -291.5 ± 44.5 |           10 | -124.5 ± 9.4  | -176.9 ± 42.2 |
| Acrobot-v1               | Reset+KL recovery, softened |      10 | -176.2 ± 7.3  | -174.6 ± 19.5 |           10 | -84.6 ± 0.6   | -84.3 ± 2.0   |
| Acrobot-v1               | Soften T=2 (ours)           |      10 | -169.1 ± 7.6  | -143.0 ± 14.5 |           10 | -83.8 ± 0.7   | -83.5 ± 0.9   |
| Acrobot-v1               | Entropy bonus 0.05          |      10 | -187.2 ± 6.8  | -201.2 ± 25.5 |           10 | -86.5 ± 1.2   | -88.4 ± 4.6   |
| Acrobot-v1               | Entropy bonus 0.1           |      10 | -203.9 ± 16.5 | -174.6 ± 14.6 |           10 | -103.0 ± 17.1 | -80.8 ± 1.4   |
| Acrobot-v1               | P3O                         |      10 | -202.2 ± 13.6 | -169.4 ± 26.1 |           10 | -97.1 ± 5.0   | -87.4 ± 3.5   |
| Acrobot-v1               | Head / 2 (ours, exact T=2)  |      10 | -174.6 ± 7.2  | -164.4 ± 19.5 |           10 | -84.2 ± 0.6   | -84.0 ± 1.9   |
| LunarLander-v3           | Vanilla PPO                 |      10 | -92.2 ± 22.6  | -129.9 ± 67.1 |           10 | -11.0 ± 33.9  | -45.1 ± 65.2  |
| LunarLander-v3           | L2-init                     |      10 | 5.0 ± 15.0    | -27.6 ± 35.1  |           10 | 35.2 ± 9.9    | 30.6 ± 42.1   |
| LunarLander-v3           | ReDo                        |      10 | -63.0 ± 14.9  | -28.5 ± 34.6  |           10 | 1.5 ± 24.3    | 74.6 ± 40.1   |
| LunarLander-v3           | Reset+KL recovery (Eq. 3)   |      10 | -78.1 ± 21.4  | -53.3 ± 26.4  |           10 | -17.4 ± 29.5  | 0.2 ± 42.3    |
| LunarLander-v3           | Reset+KL recovery, softened |      10 | 39.1 ± 11.3   | 47.4 ± 14.5   |           10 | 86.8 ± 13.6   | 98.2 ± 29.8   |
| LunarLander-v3           | Soften T=2 (ours)           |      10 | 47.3 ± 6.7    | 36.5 ± 24.6   |           10 | 92.2 ± 7.9    | 107.8 ± 30.0  |
| LunarLander-v3           | Entropy bonus 0.05          |      10 | -25.8 ± 8.8   | -41.5 ± 30.9  |           10 | 92.7 ± 7.8    | 64.9 ± 31.9   |
| LunarLander-v3           | Entropy bonus 0.1           |      10 | -7.3 ± 7.2    | -35.6 ± 12.4  |           10 | 164.7 ± 10.2  | 155.4 ± 25.6  |
| LunarLander-v3           | P3O                         |      10 | 6.5 ± 12.1    | 3.7 ± 29.0    |           10 | 87.3 ± 13.3   | 116.2 ± 47.3  |
| LunarLander-v3           | Head / 2 (ours, exact T=2)  |      10 | 20.5 ± 7.5    | 6.2 ± 18.9    |           10 | 65.8 ± 16.3   | 31.8 ± 33.0   |
| MinAtar/SpaceInvaders-v1 | Vanilla PPO                 |      10 | 10.6 ± 0.4    | 7.3 ± 1.0     |           10 | 19.4 ± 0.6    | 13.2 ± 1.8    |
| MinAtar/SpaceInvaders-v1 | L2-init                     |      10 | 12.6 ± 0.1    | 12.4 ± 0.3    |           10 | 24.0 ± 0.8    | 24.9 ± 2.4    |
| MinAtar/SpaceInvaders-v1 | ReDo                        |      10 | 11.7 ± 0.3    | 8.8 ± 0.9     |           10 | 21.5 ± 0.7    | 16.7 ± 1.7    |
| MinAtar/SpaceInvaders-v1 | Reset+KL recovery (Eq. 3)   |      10 | 11.3 ± 0.2    | 8.9 ± 0.9     |           10 | 20.7 ± 0.5    | 18.6 ± 1.1    |
| MinAtar/SpaceInvaders-v1 | Reset+KL recovery, softened |      10 | 12.5 ± 0.1    | 11.7 ± 0.4    |           10 | 23.5 ± 0.5    | 24.5 ± 1.8    |
| MinAtar/SpaceInvaders-v1 | Soften T=2 (ours)           |      10 | 12.2 ± 0.1    | 11.8 ± 0.5    |           10 | 22.7 ± 0.8    | 19.8 ± 1.3    |
| MinAtar/SpaceInvaders-v1 | Entropy bonus 0.05          |      10 | 10.7 ± 0.1    | 10.1 ± 0.3    |           10 | 20.7 ± 0.5    | 17.7 ± 0.8    |
| MinAtar/SpaceInvaders-v1 | Entropy bonus 0.1           |      10 | 9.4 ± 0.1     | 9.2 ± 0.1     |           10 | 18.9 ± 0.5    | 17.4 ± 0.7    |
| MinAtar/SpaceInvaders-v1 | P3O                         |      10 | 12.2 ± 0.2    | 12.1 ± 0.6    |           10 | 22.1 ± 0.5    | 21.0 ± 0.7    |
| MinAtar/SpaceInvaders-v1 | Head / 2 (ours, exact T=2)  |      10 | 12.4 ± 0.2    | 12.2 ± 0.7    |           10 | 22.9 ± 0.6    | 22.1 ± 1.2    |
