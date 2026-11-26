Time-averaged return (area under the training curve, 10 bins per phase) over the whole run and in the last phase (mean ± s.e. over seeds).

| env                      | method                               |   seeds | whole_run     | last_phase    |
|:-------------------------|:-------------------------------------|--------:|:--------------|:--------------|
| CartPole-v1              | Vanilla PPO                          |      10 | 212.5 ± 6.7   | 234.3 ± 29.4  |
| CartPole-v1              | L2-init                              |      10 | 244.1 ± 3.3   | 241.4 ± 12.2  |
| CartPole-v1              | ReDo                                 |      10 | 290.0 ± 6.7   | 296.8 ± 23.5  |
| CartPole-v1              | Joint KL+reset (Eq. 2)               |      10 | 293.5 ± 5.9   | 322.6 ± 15.3  |
| CartPole-v1              | Reset+KL recovery (Eq. 3)            |      10 | 290.8 ± 4.6   | 318.4 ± 8.6   |
| CartPole-v1              | Reset+KL+shrink, actor & critic      |      10 | 244.4 ± 7.7   | 228.9 ± 18.0  |
| CartPole-v1              | Reset+KL recovery + L2-init          |      10 | 308.7 ± 2.8   | 320.2 ± 4.7   |
| CartPole-v1              | Reset+KL recovery, softened          |      10 | 350.7 ± 1.5   | 378.6 ± 4.9   |
| CartPole-v1              | Soften T=2 (ours)                    |      10 | 342.3 ± 3.2   | 378.8 ± 4.6   |
| CartPole-v1              | Soften T=1.5                         |      10 | 312.3 ± 4.2   | 351.5 ± 6.4   |
| CartPole-v1              | Soften T=4                           |      10 | 362.8 ± 3.0   | 405.4 ± 8.6   |
| CartPole-v1              | Entropy bonus 0.05                   |      10 | 256.6 ± 5.4   | 276.4 ± 11.1  |
| CartPole-v1              | Entropy bonus 0.1                    |      10 | 269.3 ± 3.8   | 304.7 ± 9.7   |
| CartPole-v1              | P3O                                  |      10 | 316.6 ± 1.0   | 343.4 ± 6.0   |
| CartPole-v1              | Head / 2 (ours, exact T=2)           |      10 | 378.8 ± 1.7   | 406.7 ± 1.4   |
| CartPole-v1              | Head / 2, schedule offset by K/2     |      10 | 302.3 ± 3.2   | 325.2 ± 4.6   |
| CartPole-v1              | Head / 2, Adam kept                  |      10 | 329.8 ± 3.3   | 363.1 ± 3.9   |
| CartPole-v1              | Vanilla + periodic Adam reset        |      10 | 282.2 ± 6.4   | 323.1 ± 7.0   |
| CartPole-v1              | Head / 2, every quarter task, offset |      10 | 345.9 ± 1.3   | 367.4 ± 2.2   |
| Acrobot-v1               | Vanilla PPO                          |      10 | -244.4 ± 12.4 | -239.2 ± 39.0 |
| Acrobot-v1               | L2-init                              |      10 | -205.3 ± 9.2  | -159.0 ± 16.3 |
| Acrobot-v1               | ReDo                                 |      10 | -228.1 ± 10.6 | -187.5 ± 25.0 |
| Acrobot-v1               | Joint KL+reset (Eq. 2)               |      10 | -249.1 ± 14.0 | -244.0 ± 34.8 |
| Acrobot-v1               | Reset+KL recovery (Eq. 3)            |      10 | -233.9 ± 10.1 | -190.6 ± 36.8 |
| Acrobot-v1               | Reset+KL+shrink, actor & critic      |      10 | -234.4 ± 9.3  | -209.4 ± 40.6 |
| Acrobot-v1               | Reset+KL recovery + L2-init          |      10 | -206.4 ± 9.8  | -179.7 ± 24.1 |
| Acrobot-v1               | Reset+KL recovery, softened          |      10 | -163.3 ± 4.9  | -145.6 ± 15.8 |
| Acrobot-v1               | Soften T=2 (ours)                    |      10 | -162.2 ± 4.1  | -130.1 ± 9.4  |
| Acrobot-v1               | Soften T=1.5                         |      10 | -186.5 ± 7.5  | -158.4 ± 22.0 |
| Acrobot-v1               | Soften T=4                           |      10 | -143.4 ± 1.5  | -123.6 ± 7.5  |
| Acrobot-v1               | Entropy bonus 0.05                   |      10 | -165.6 ± 5.5  | -138.4 ± 13.5 |
| Acrobot-v1               | Entropy bonus 0.1                    |      10 | -161.7 ± 3.9  | -136.4 ± 8.4  |
| Acrobot-v1               | P3O                                  |      10 | -208.8 ± 9.3  | -171.2 ± 28.6 |
| Acrobot-v1               | Head / 2 (ours, exact T=2)           |      10 | -167.1 ± 6.1  | -138.4 ± 13.6 |
| LunarLander-v3           | Vanilla PPO                          |      10 | -178.3 ± 30.5 | -244.9 ± 86.1 |
| LunarLander-v3           | L2-init                              |      10 | -54.7 ± 12.0  | -65.4 ± 43.6  |
| LunarLander-v3           | ReDo                                 |      10 | -187.8 ± 30.8 | -321.6 ± 88.2 |
| LunarLander-v3           | Joint KL+reset (Eq. 2)               |      10 | -168.0 ± 31.6 | -199.6 ± 77.4 |
| LunarLander-v3           | Reset+KL recovery (Eq. 3)            |      10 | -138.2 ± 15.6 | -145.2 ± 36.6 |
| LunarLander-v3           | Reset+KL+shrink, actor & critic      |      10 | -192.7 ± 29.4 | -176.3 ± 69.5 |
| LunarLander-v3           | Reset+KL recovery + L2-init          |      10 | -25.3 ± 11.9  | -45.8 ± 35.9  |
| LunarLander-v3           | Reset+KL recovery, softened          |      10 | 27.4 ± 2.4    | 55.0 ± 25.5   |
| LunarLander-v3           | Soften T=2 (ours)                    |      10 | 27.2 ± 7.0    | 69.8 ± 22.8   |
| LunarLander-v3           | Soften T=1.5                         |      10 | -15.0 ± 13.0  | 11.0 ± 37.5   |
| LunarLander-v3           | Soften T=4                           |      10 | 68.4 ± 5.7    | 128.4 ± 6.7   |
| LunarLander-v3           | Entropy bonus 0.05                   |      10 | -60.4 ± 7.5   | -42.7 ± 29.9  |
| LunarLander-v3           | Entropy bonus 0.1                    |      10 | -17.5 ± 5.3   | -24.7 ± 23.5  |
| LunarLander-v3           | P3O                                  |      10 | -46.8 ± 10.9  | -38.7 ± 32.8  |
| LunarLander-v3           | Head / 2 (ours, exact T=2)           |      10 | 70.6 ± 4.8    | 107.5 ± 24.6  |
| LunarLander-v3           | Head / 2, schedule offset by K/2     |      10 | 1.5 ± 6.5     | 20.5 ± 27.2   |
| LunarLander-v3           | Head / 2, Adam kept                  |      10 | 51.8 ± 7.1    | 67.4 ± 26.2   |
| LunarLander-v3           | Vanilla + periodic Adam reset        |      10 | -143.8 ± 21.9 | -144.9 ± 34.4 |
| LunarLander-v3           | Head / 2, every quarter task, offset |      10 | 51.3 ± 6.2    | 69.7 ± 19.0   |
| MinAtar/SpaceInvaders-v1 | Vanilla PPO                          |      10 | 15.8 ± 0.6    | 16.6 ± 1.5    |
| MinAtar/SpaceInvaders-v1 | L2-init                              |      10 | 13.3 ± 0.2    | 14.1 ± 0.6    |
| MinAtar/SpaceInvaders-v1 | ReDo                                 |      10 | 15.2 ± 0.4    | 15.6 ± 0.7    |
| MinAtar/SpaceInvaders-v1 | Joint KL+reset (Eq. 2)               |      10 | 15.7 ± 0.3    | 16.2 ± 0.8    |
| MinAtar/SpaceInvaders-v1 | Reset+KL recovery (Eq. 3)            |      10 | 15.2 ± 0.5    | 15.5 ± 1.2    |
| MinAtar/SpaceInvaders-v1 | Reset+KL+shrink, actor & critic      |      10 | 15.4 ± 0.2    | 15.3 ± 0.7    |
| MinAtar/SpaceInvaders-v1 | Reset+KL recovery + L2-init          |      10 | 13.1 ± 0.2    | 13.6 ± 0.4    |
| MinAtar/SpaceInvaders-v1 | Reset+KL recovery, softened          |      10 | 15.7 ± 0.4    | 17.1 ± 1.0    |
| MinAtar/SpaceInvaders-v1 | Soften T=2 (ours)                    |      10 | 15.5 ± 0.3    | 16.1 ± 1.0    |
| MinAtar/SpaceInvaders-v1 | Soften T=1.5                         |      10 | 15.1 ± 0.3    | 16.2 ± 0.7    |
| MinAtar/SpaceInvaders-v1 | Soften T=4                           |      10 | 14.7 ± 0.3    | 15.1 ± 0.8    |
| MinAtar/SpaceInvaders-v1 | Entropy bonus 0.05                   |      10 | 13.4 ± 0.3    | 14.6 ± 0.6    |
| MinAtar/SpaceInvaders-v1 | Entropy bonus 0.1                    |      10 | 11.8 ± 0.2    | 13.1 ± 0.6    |
| MinAtar/SpaceInvaders-v1 | P3O                                  |      10 | 16.2 ± 0.3    | 17.0 ± 0.9    |
| MinAtar/SpaceInvaders-v1 | Head / 2 (ours, exact T=2)           |      10 | 16.9 ± 0.5    | 21.0 ± 1.7    |
