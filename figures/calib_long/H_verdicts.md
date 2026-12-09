| hypothesis   | verdict   | rule         | detail                                                                                                |
|:-------------|:----------|:-------------|:------------------------------------------------------------------------------------------------------|
| H1a          | no data   | spearman_ci  | no E2 runs with every E2 reward                                                                       |
| H1b          | supported | rank_compare | a higher-return configuration collides more under: default, A, B, C                                   |
| H2           | supported | paired_diff  | 6 of 6 (algo, reward) pairs pass diff_lo > 0; smallest diff_lo 0.050                                  |
| H3a          | rejected  | paired_diff  | part i: 9 of 12 rows reduce collisions with the shield; part ii: 1 of 4 rows have shielded < reward_B |
| H3b          | rejected  | paired_diff  | 4 of 6 (algo, reward) pairs pass diff_lo > 0; smallest diff_lo -6.771                                 |
