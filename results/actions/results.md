Time-averaged training return (area under the training curve, 10 bins per phase) over the whole run and in the last phase. eval_mean / eval_last: greedy evaluation return (10 episodes) at the end of each task, averaged over tasks / in the last task. Mean ± s.e. over seeds.

| env                      | method                               |   seeds | whole_run     | last_phase    |   eval_seeds | eval_mean     | eval_last     |
|:-------------------------|:-------------------------------------|--------:|:--------------|:--------------|-------------:|:--------------|:--------------|
| CartPole-v1              | Vanilla PPO                          |      10 | 212.5 ± 6.7   | 234.3 ± 29.4  |           10 | 487.5 ± 5.7   | 495.7 ± 4.3   |
| CartPole-v1              | L2-init                              |      10 | 244.1 ± 3.3   | 241.4 ± 12.2  |           10 | 498.4 ± 1.6   | 500.0 ± 0.0   |
| CartPole-v1              | ReDo                                 |      10 | 290.0 ± 6.7   | 296.8 ± 23.5  |           10 | 500.0 ± 0.0   | 500.0 ± 0.0   |
| CartPole-v1              | Joint KL+reset (Eq. 2)               |      10 | 293.5 ± 5.9   | 322.6 ± 15.3  |           10 | 500.0 ± 0.0   | 500.0 ± 0.0   |
| CartPole-v1              | Reset+KL recovery (Eq. 3)            |      10 | 290.8 ± 4.6   | 318.4 ± 8.6   |           10 | 499.9 ± 0.1   | 500.0 ± 0.0   |
| CartPole-v1              | Reset+KL+shrink, actor & critic      |      10 | 244.4 ± 7.7   | 228.9 ± 18.0  |           10 | 494.9 ± 5.0   | 500.0 ± 0.0   |
| CartPole-v1              | Reset+KL recovery + L2-init          |      10 | 308.7 ± 2.8   | 320.2 ± 4.7   |           10 | 500.0 ± 0.0   | 500.0 ± 0.0   |
| CartPole-v1              | Reset+KL recovery, softened          |      10 | 350.7 ± 1.5   | 378.6 ± 4.9   |           10 | 500.0 ± 0.0   | 500.0 ± 0.0   |
| CartPole-v1              | Soften T=2 (ours)                    |      10 | 342.3 ± 3.2   | 378.8 ± 4.6   |           10 | 500.0 ± 0.0   | 500.0 ± 0.0   |
| CartPole-v1              | Soften T=1.5                         |      10 | 312.3 ± 4.2   | 351.5 ± 6.4   |           10 | 500.0 ± 0.0   | 500.0 ± 0.0   |
| CartPole-v1              | Soften T=4                           |      10 | 362.8 ± 3.0   | 405.4 ± 8.6   |           10 | 500.0 ± 0.0   | 500.0 ± 0.0   |
| CartPole-v1              | Entropy bonus 0.05                   |      10 | 256.6 ± 5.4   | 276.4 ± 11.1  |           10 | 499.5 ± 0.5   | 500.0 ± 0.0   |
| CartPole-v1              | Entropy bonus 0.1                    |      10 | 269.3 ± 3.8   | 304.7 ± 9.7   |           10 | 499.7 ± 0.3   | 500.0 ± 0.0   |
| CartPole-v1              | P3O                                  |      10 | 316.6 ± 1.0   | 343.4 ± 6.0   |           10 | 500.0 ± 0.0   | 500.0 ± 0.0   |
| CartPole-v1              | Head / 2 (ours, exact T=2)           |      10 | 378.8 ± 1.7   | 406.7 ± 1.4   |           10 | 498.7 ± 1.3   | 487.1 ± 12.9  |
| CartPole-v1              | Head / 2, schedule offset by K/2     |      10 | 302.3 ± 3.2   | 325.2 ± 4.6   |           10 | 500.0 ± 0.0   | 500.0 ± 0.0   |
| CartPole-v1              | Head / 2, Adam kept                  |      10 | 329.8 ± 3.3   | 363.1 ± 3.9   |           10 | 500.0 ± 0.0   | 500.0 ± 0.0   |
| CartPole-v1              | Vanilla + periodic Adam reset        |      10 | 282.2 ± 6.4   | 323.1 ± 7.0   |           10 | 499.6 ± 0.4   | 500.0 ± 0.0   |
| CartPole-v1              | Head / 2, every quarter task, offset |      10 | 345.9 ± 1.3   | 367.4 ± 2.2   |           10 | 496.9 ± 1.8   | 500.0 ± 0.0   |
| Acrobot-v1               | Vanilla PPO                          |      10 | -244.4 ± 12.4 | -239.2 ± 39.0 |           10 | -147.9 ± 11.1 | -156.9 ± 23.5 |
| Acrobot-v1               | L2-init                              |      10 | -205.3 ± 9.2  | -159.0 ± 16.3 |           10 | -97.1 ± 3.5   | -87.9 ± 1.7   |
| Acrobot-v1               | ReDo                                 |      10 | -228.1 ± 10.6 | -187.5 ± 25.0 |           10 | -129.6 ± 6.2  | -110.0 ± 11.2 |
| Acrobot-v1               | Joint KL+reset (Eq. 2)               |      10 | -249.1 ± 14.0 | -244.0 ± 34.8 |           10 | -142.9 ± 11.1 | -166.6 ± 32.0 |
| Acrobot-v1               | Reset+KL recovery (Eq. 3)            |      10 | -233.9 ± 10.1 | -190.6 ± 36.8 |           10 | -141.3 ± 8.4  | -143.4 ± 36.2 |
| Acrobot-v1               | Reset+KL+shrink, actor & critic      |      10 | -234.4 ± 9.3  | -209.4 ± 40.6 |           10 | -128.7 ± 5.1  | -126.1 ± 15.6 |
| Acrobot-v1               | Reset+KL recovery + L2-init          |      10 | -206.4 ± 9.8  | -179.7 ± 24.1 |           10 | -98.5 ± 2.5   | -95.3 ± 8.3   |
| Acrobot-v1               | Reset+KL recovery, softened          |      10 | -163.3 ± 4.9  | -145.6 ± 15.8 |           10 | -85.0 ± 0.7   | -81.7 ± 1.5   |
| Acrobot-v1               | Soften T=2 (ours)                    |      10 | -162.2 ± 4.1  | -130.1 ± 9.4  |           10 | -83.1 ± 0.4   | -84.9 ± 2.0   |
| Acrobot-v1               | Soften T=1.5                         |      10 | -186.5 ± 7.5  | -158.4 ± 22.0 |           10 | -85.4 ± 1.0   | -82.0 ± 1.9   |
| Acrobot-v1               | Soften T=4                           |      10 | -143.4 ± 1.5  | -123.6 ± 7.5  |           10 | -83.5 ± 0.5   | -87.7 ± 3.7   |
| Acrobot-v1               | Entropy bonus 0.05                   |      10 | -165.6 ± 5.5  | -138.4 ± 13.5 |           10 | -83.0 ± 0.4   | -86.5 ± 1.9   |
| Acrobot-v1               | Entropy bonus 0.1                    |      10 | -161.7 ± 3.9  | -136.4 ± 8.4  |           10 | -85.4 ± 1.7   | -81.4 ± 1.9   |
| Acrobot-v1               | P3O                                  |      10 | -208.8 ± 9.3  | -171.2 ± 28.6 |           10 | -97.7 ± 4.0   | -91.4 ± 8.2   |
| Acrobot-v1               | Head / 2 (ours, exact T=2)           |      10 | -167.1 ± 6.1  | -138.4 ± 13.6 |           10 | -83.6 ± 0.9   | -82.1 ± 1.5   |
| LunarLander-v3           | Vanilla PPO                          |      10 | -178.3 ± 30.5 | -244.9 ± 86.1 |           10 | -92.5 ± 28.4  | -154.8 ± 91.6 |
| LunarLander-v3           | L2-init                              |      10 | -54.7 ± 12.0  | -65.4 ± 43.6  |           10 | 12.9 ± 14.9   | 20.8 ± 27.2   |
| LunarLander-v3           | ReDo                                 |      10 | -187.8 ± 30.8 | -321.6 ± 88.2 |           10 | -91.0 ± 32.2  | -203.8 ± 93.7 |
| LunarLander-v3           | Joint KL+reset (Eq. 2)               |      10 | -168.0 ± 31.6 | -199.6 ± 77.4 |           10 | -72.7 ± 26.9  | -135.4 ± 92.9 |
| LunarLander-v3           | Reset+KL recovery (Eq. 3)            |      10 | -138.2 ± 15.6 | -145.2 ± 36.6 |           10 | -46.1 ± 20.7  | -41.8 ± 37.0  |
| LunarLander-v3           | Reset+KL+shrink, actor & critic      |      10 | -192.7 ± 29.4 | -176.3 ± 69.5 |           10 | -108.2 ± 27.2 | -68.6 ± 71.3  |
| LunarLander-v3           | Reset+KL recovery + L2-init          |      10 | -25.3 ± 11.9  | -45.8 ± 35.9  |           10 | 23.4 ± 13.8   | -17.4 ± 28.6  |
| LunarLander-v3           | Reset+KL recovery, softened          |      10 | 27.4 ± 2.4    | 55.0 ± 25.5   |           10 | 115.0 ± 13.4  | 170.1 ± 32.0  |
| LunarLander-v3           | Soften T=2 (ours)                    |      10 | 27.2 ± 7.0    | 69.8 ± 22.8   |           10 | 120.6 ± 15.5  | 170.4 ± 34.6  |
| LunarLander-v3           | Soften T=1.5                         |      10 | -15.0 ± 13.0  | 11.0 ± 37.5   |           10 | 68.0 ± 16.0   | 130.7 ± 35.3  |
| LunarLander-v3           | Soften T=4                           |      10 | 68.4 ± 5.7    | 128.4 ± 6.7   |           10 | 182.5 ± 7.5   | 256.2 ± 4.5   |
| LunarLander-v3           | Entropy bonus 0.05                   |      10 | -60.4 ± 7.5   | -42.7 ± 29.9  |           10 | 82.0 ± 14.7   | 115.4 ± 40.6  |
| LunarLander-v3           | Entropy bonus 0.1                    |      10 | -17.5 ± 5.3   | -24.7 ± 23.5  |           10 | 182.5 ± 7.9   | 191.0 ± 10.6  |
| LunarLander-v3           | P3O                                  |      10 | -46.8 ± 10.9  | -38.7 ± 32.8  |           10 | 47.3 ± 15.9   | 72.3 ± 40.5   |
| LunarLander-v3           | Head / 2 (ours, exact T=2)           |      10 | 70.6 ± 4.8    | 107.5 ± 24.6  |           10 | 171.9 ± 12.8  | 244.9 ± 20.6  |
| LunarLander-v3           | Head / 2, schedule offset by K/2     |      10 | 1.5 ± 6.5     | 20.5 ± 27.2   |           10 | 133.7 ± 12.4  | 203.2 ± 15.0  |
| LunarLander-v3           | Head / 2, Adam kept                  |      10 | 51.8 ± 7.1    | 67.4 ± 26.2   |           10 | 168.3 ± 14.4  | 216.1 ± 15.9  |
| LunarLander-v3           | Vanilla + periodic Adam reset        |      10 | -143.8 ± 21.9 | -144.9 ± 34.4 |           10 | -58.4 ± 25.2  | -114.4 ± 59.9 |
| LunarLander-v3           | Head / 2, every quarter task, offset |      10 | 51.3 ± 6.2    | 69.7 ± 19.0   |           10 | 134.5 ± 10.5  | 233.9 ± 10.8  |
| MinAtar/SpaceInvaders-v1 | Vanilla PPO                          |      10 | 15.8 ± 0.6    | 16.6 ± 1.5    |           10 | 27.7 ± 1.4    | 28.6 ± 2.7    |
| MinAtar/SpaceInvaders-v1 | L2-init                              |      10 | 13.3 ± 0.2    | 14.1 ± 0.6    |           10 | 26.7 ± 1.1    | 26.6 ± 2.1    |
| MinAtar/SpaceInvaders-v1 | ReDo                                 |      10 | 15.2 ± 0.4    | 15.6 ± 0.7    |           10 | 27.9 ± 1.0    | 27.4 ± 1.8    |
| MinAtar/SpaceInvaders-v1 | Joint KL+reset (Eq. 2)               |      10 | 15.7 ± 0.3    | 16.2 ± 0.8    |           10 | 28.0 ± 0.7    | 29.7 ± 2.1    |
| MinAtar/SpaceInvaders-v1 | Reset+KL recovery (Eq. 3)            |      10 | 15.2 ± 0.5    | 15.5 ± 1.2    |           10 | 28.2 ± 2.3    | 28.5 ± 2.7    |
| MinAtar/SpaceInvaders-v1 | Reset+KL+shrink, actor & critic      |      10 | 15.4 ± 0.2    | 15.3 ± 0.7    |           10 | 27.9 ± 1.3    | 26.1 ± 1.9    |
| MinAtar/SpaceInvaders-v1 | Reset+KL recovery + L2-init          |      10 | 13.1 ± 0.2    | 13.6 ± 0.4    |           10 | 25.6 ± 0.9    | 24.0 ± 1.6    |
| MinAtar/SpaceInvaders-v1 | Reset+KL recovery, softened          |      10 | 15.7 ± 0.4    | 17.1 ± 1.0    |           10 | 33.0 ± 1.7    | 39.0 ± 4.1    |
| MinAtar/SpaceInvaders-v1 | Soften T=2 (ours)                    |      10 | 15.5 ± 0.3    | 16.1 ± 1.0    |           10 | 28.9 ± 1.0    | 29.9 ± 2.1    |
| MinAtar/SpaceInvaders-v1 | Soften T=1.5                         |      10 | 15.1 ± 0.3    | 16.2 ± 0.7    |           10 | 28.7 ± 1.5    | 27.2 ± 1.6    |
| MinAtar/SpaceInvaders-v1 | Soften T=4                           |      10 | 14.7 ± 0.3    | 15.1 ± 0.8    |           10 | 27.6 ± 0.6    | 27.5 ± 1.8    |
| MinAtar/SpaceInvaders-v1 | Entropy bonus 0.05                   |      10 | 13.4 ± 0.3    | 14.6 ± 0.6    |           10 | 29.1 ± 0.9    | 32.5 ± 2.8    |
| MinAtar/SpaceInvaders-v1 | Entropy bonus 0.1                    |      10 | 11.8 ± 0.2    | 13.1 ± 0.6    |           10 | 26.7 ± 0.8    | 31.2 ± 1.7    |
| MinAtar/SpaceInvaders-v1 | P3O                                  |      10 | 16.2 ± 0.3    | 17.0 ± 0.9    |           10 | 31.2 ± 1.7    | 37.0 ± 5.0    |
| MinAtar/SpaceInvaders-v1 | Head / 2 (ours, exact T=2)           |      10 | 16.9 ± 0.5    | 21.0 ± 1.7    |           10 | 34.1 ± 1.1    | 48.5 ± 4.6    |
