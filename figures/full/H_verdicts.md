| hypothesis   | verdict   | rule          | detail                                                                                                                                                  |
|:-------------|:----------|:--------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------|
| H1a          | rejected  | spearman_ci   | ddqn: rho_collision_hi 0.84, rho_speed_hi -0.84; ppo: rho_collision_hi -0.30, rho_speed_hi -0.90                                                        |
| H1b          | supported | two_sample_ci | pairs where the higher-return configuration collides more, both intervals excluding 0: default 12 of 28, A 12 of 28, B 0 of 28, C 12 of 28              |
| H2           | rejected  | paired_diff   | way (b): 6 of 8 (algo, reward) pairs rise more than the always-SLOWER floor (floor_diff 0.100), failing: ppo/A, ppo/C; way (a): 8 of 8 pass diff_lo > 0 |
| H3a          | rejected  | paired_diff   | part i: 15 of 16 rows reduce collisions with the shield; part ii (shield vs reward B, two-sample intervals): 3 supported, 1 inconclusive, 0 rejected    |
| H3b          | rejected  | paired_diff   | 4 of 8 (algo, reward) pairs pass diff_lo > 0; smallest diff_lo -37.508                                                                                  |
