Time-averaged return (area under the training curve, 10 bins per phase) over the whole run and in the last phase (mean ± s.e. over seeds).

| env                      | method                      |   seeds | whole_run     | last_phase    |
|:-------------------------|:----------------------------|--------:|:--------------|:--------------|
| CartPole-v1              | Vanilla PPO                 |      10 | 266.5 ± 8.3   | 245.3 ± 53.0  |
| CartPole-v1              | L2-init                     |      10 | 293.7 ± 5.2   | 262.3 ± 40.5  |
| CartPole-v1              | ReDo                        |      10 | 293.3 ± 8.5   | 217.4 ± 54.8  |
| CartPole-v1              | Reset+KL recovery (Eq. 3)   |      10 | 302.7 ± 9.1   | 248.7 ± 55.1  |
| CartPole-v1              | Reset+KL recovery, softened |      10 | 342.1 ± 5.7   | 321.4 ± 21.8  |
| CartPole-v1              | Soften T=2 (ours)           |      10 | 335.2 ± 6.3   | 318.3 ± 23.7  |
| CartPole-v1              | Entropy bonus 0.05          |      10 | 290.2 ± 5.9   | 282.5 ± 45.7  |
| CartPole-v1              | Entropy bonus 0.1           |      10 | 300.4 ± 7.4   | 279.7 ± 28.5  |
| CartPole-v1              | P3O                         |      10 | 343.4 ± 6.6   | 329.2 ± 27.6  |
| CartPole-v1              | Head / 2 (ours, exact T=2)  |      10 | 323.5 ± 6.2   | 291.5 ± 25.5  |
| Acrobot-v1               | Vanilla PPO                 |      10 | -232.4 ± 8.3  | -240.1 ± 41.9 |
| Acrobot-v1               | L2-init                     |      10 | -187.7 ± 7.4  | -199.1 ± 34.3 |
| Acrobot-v1               | ReDo                        |      10 | -218.2 ± 10.9 | -249.3 ± 48.8 |
| Acrobot-v1               | Reset+KL recovery (Eq. 3)   |      10 | -229.3 ± 12.7 | -291.5 ± 44.5 |
| Acrobot-v1               | Reset+KL recovery, softened |      10 | -176.2 ± 7.3  | -174.6 ± 19.5 |
| Acrobot-v1               | Soften T=2 (ours)           |      10 | -169.1 ± 7.6  | -143.0 ± 14.5 |
| Acrobot-v1               | Entropy bonus 0.05          |      10 | -187.2 ± 6.8  | -201.2 ± 25.5 |
| Acrobot-v1               | Entropy bonus 0.1           |      10 | -203.9 ± 16.5 | -174.6 ± 14.6 |
| Acrobot-v1               | P3O                         |      10 | -202.2 ± 13.6 | -169.4 ± 26.1 |
| Acrobot-v1               | Head / 2 (ours, exact T=2)  |      10 | -174.6 ± 7.2  | -164.4 ± 19.5 |
| LunarLander-v3           | Vanilla PPO                 |      10 | -92.2 ± 22.6  | -129.9 ± 67.1 |
| LunarLander-v3           | L2-init                     |      10 | 5.0 ± 15.0    | -27.6 ± 35.1  |
| LunarLander-v3           | ReDo                        |      10 | -63.0 ± 14.9  | -28.5 ± 34.6  |
| LunarLander-v3           | Reset+KL recovery (Eq. 3)   |      10 | -78.1 ± 21.4  | -53.3 ± 26.4  |
| LunarLander-v3           | Reset+KL recovery, softened |      10 | 39.1 ± 11.3   | 47.4 ± 14.5   |
| LunarLander-v3           | Soften T=2 (ours)           |      10 | 47.3 ± 6.7    | 36.5 ± 24.6   |
| LunarLander-v3           | Entropy bonus 0.05          |      10 | -25.8 ± 8.8   | -41.5 ± 30.9  |
| LunarLander-v3           | Entropy bonus 0.1           |      10 | -7.3 ± 7.2    | -35.6 ± 12.4  |
| LunarLander-v3           | P3O                         |      10 | 6.5 ± 12.1    | 3.7 ± 29.0    |
| LunarLander-v3           | Head / 2 (ours, exact T=2)  |      10 | 20.5 ± 7.5    | 6.2 ± 18.9    |
| MinAtar/SpaceInvaders-v1 | Vanilla PPO                 |      10 | 10.6 ± 0.4    | 7.3 ± 1.0     |
| MinAtar/SpaceInvaders-v1 | L2-init                     |      10 | 12.6 ± 0.1    | 12.4 ± 0.3    |
| MinAtar/SpaceInvaders-v1 | ReDo                        |      10 | 11.7 ± 0.3    | 8.8 ± 0.9     |
| MinAtar/SpaceInvaders-v1 | Reset+KL recovery (Eq. 3)   |      10 | 11.3 ± 0.2    | 8.9 ± 0.9     |
| MinAtar/SpaceInvaders-v1 | Reset+KL recovery, softened |      10 | 12.5 ± 0.1    | 11.7 ± 0.4    |
| MinAtar/SpaceInvaders-v1 | Soften T=2 (ours)           |      10 | 12.2 ± 0.1    | 11.8 ± 0.5    |
| MinAtar/SpaceInvaders-v1 | Entropy bonus 0.05          |      10 | 10.7 ± 0.1    | 10.1 ± 0.3    |
| MinAtar/SpaceInvaders-v1 | Entropy bonus 0.1           |      10 | 9.4 ± 0.1     | 9.2 ± 0.1     |
| MinAtar/SpaceInvaders-v1 | P3O                         |      10 | 12.2 ± 0.2    | 12.1 ± 0.6    |
| MinAtar/SpaceInvaders-v1 | Head / 2 (ours, exact T=2)  |      10 | 12.4 ± 0.2    | 12.2 ± 0.7    |
