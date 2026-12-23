| comparison                                                  |   diff |          lo |           hi | excludes_0   |   bootstrap_lo |   bootstrap_hi |   bootstrap_excludes_0 |
|:------------------------------------------------------------|-------:|------------:|-------------:|:-------------|---------------:|---------------:|-----------------------:|
| ddqn/A medium: shield - none                                | -0.164 | -0.289382   | -0.0386182   | True         |         -0.216 |        -0.12   |                      1 |
| ddqn/A medium: shielded - random with the same shield       |  0.016 | -0.0850353  |  0.117035    | False        |        nan     |       nan      |                    nan |
| ddqn/A high: shield - none                                  | -0.168 | -0.318425   | -0.0175754   | True         |         -0.2   |        -0.136  |                      1 |
| ddqn/A high: shielded - random with the same shield         |  0.032 | -0.160583   |  0.224583    | False        |        nan     |       nan      |                    nan |
| ddqn/B medium: shield - none                                | -0.16  | -0.323132   |  0.00313227  | False        |         -0.24  |        -0.076  |                      1 |
| ddqn/B medium: shielded - random with the same shield       | -0.012 | -0.111548   |  0.0875483   | False        |        nan     |       nan      |                    nan |
| ddqn/B high: shield - none                                  | -0.144 | -0.366331   |  0.0783308   | False        |         -0.26  |        -0.036  |                      1 |
| ddqn/B high: shielded - random with the same shield         | -0.036 | -0.199675   |  0.127675    | False        |        nan     |       nan      |                    nan |
| ddqn/C medium: shield - none                                | -0.164 | -0.347693   |  0.019693    | False        |         -0.276 |        -0.096  |                      1 |
| ddqn/C medium: shielded - random with the same shield       |  0.016 | -0.102147   |  0.134147    | False        |        nan     |       nan      |                    nan |
| ddqn/C high: shield - none                                  | -0.176 | -0.351386   | -0.000613755 | True         |         -0.236 |        -0.12   |                      1 |
| ddqn/C high: shielded - random with the same shield         |  0.02  | -0.141562   |  0.181562    | False        |        nan     |       nan      |                    nan |
| ddqn/default medium: shield - none                          | -0.152 | -0.262541   | -0.041459    | True         |         -0.184 |        -0.112  |                      1 |
| ddqn/default medium: shielded - random with the same shield |  0.008 | -0.102712   |  0.118712    | False        |        nan     |       nan      |                    nan |
| ddqn/default high: shield - none                            | -0.332 | -0.558392   | -0.105608    | True         |         -0.416 |        -0.248  |                      1 |
| ddqn/default high: shielded - random with the same shield   |  0.02  | -0.136638   |  0.176638    | False        |        nan     |       nan      |                    nan |
| ppo/A medium: shield - none                                 | -0.212 | -0.414987   | -0.00901275  | True         |         -0.34  |        -0.108  |                      1 |
| ppo/A medium: shielded - random with the same shield        | -0.004 | -0.0981355  |  0.0901355   | False        |        nan     |       nan      |                    nan |
| ppo/A high: shield - none                                   | -0.168 | -0.337188   |  0.00118797  | False        |         -0.264 |        -0.0799 |                      1 |
| ppo/A high: shielded - random with the same shield          | -0.024 | -0.201242   |  0.153242    | False        |        nan     |       nan      |                    nan |
| ppo/B medium: shield - none                                 | -0.032 | -0.0936917  |  0.0296917   | False        |         -0.064 |         0      |                      0 |
| ppo/B medium: shielded - random with the same shield        | -0.024 | -0.108146   |  0.0601465   | False        |        nan     |       nan      |                    nan |
| ppo/B high: shield - none                                   | -0.024 | -0.0836906  |  0.0356906   | False        |         -0.064 |         0      |                      0 |
| ppo/B high: shielded - random with the same shield          | -0.084 | -0.269974   |  0.101974    | False        |        nan     |       nan      |                    nan |
| ppo/C medium: shield - none                                 | -0.04  | -0.0899193  |  0.00991932  | False        |         -0.06  |        -0.016  |                      1 |
| ppo/C medium: shielded - random with the same shield        | -0.024 | -0.111411   |  0.063411    | False        |        nan     |       nan      |                    nan |
| ppo/C high: shield - none                                   |  0.008 | -0.050498   |  0.066498    | False        |         -0.016 |         0.028  |                      0 |
| ppo/C high: shielded - random with the same shield          | -0.016 | -0.192138   |  0.160138    | False        |        nan     |       nan      |                    nan |
| ppo/default medium: shield - none                           | -0.052 | -0.106948   |  0.00294791  | False        |         -0.068 |        -0.036  |                      1 |
| ppo/default medium: shielded - random with the same shield  | -0.02  | -0.111484   |  0.0714844   | False        |        nan     |       nan      |                    nan |
| ppo/default high: shield - none                             | -0.052 | -0.154997   |  0.0509969   | False        |         -0.096 |        -0.008  |                      1 |
| ppo/default high: shielded - random with the same shield    | -0.04  | -0.236964   |  0.156964    | False        |        nan     |       nan      |                    nan |
| default medium: ddqn - ppo                                  |  0.128 |  0.017752   |  0.238248    | True         |          0.08  |         0.172  |                      1 |
| A medium: ddqn - ppo                                        | -0.028 | -0.242012   |  0.186012    | False        |         -0.168 |         0.088  |                      0 |
| B medium: ddqn - ppo                                        |  0.14  | -0.028446   |  0.308446    | False        |          0.036 |         0.236  |                      1 |
| C medium: ddqn - ppo                                        |  0.164 | -0.00315772 |  0.331158    | False        |          0.084 |         0.272  |                      1 |
