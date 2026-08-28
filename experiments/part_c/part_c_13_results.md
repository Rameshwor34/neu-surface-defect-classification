| Learning Rate | Batch Size | Best Val. Accuracy | Final Val. Accuracy |
| ------------: | ---------: | -----------------: | ------------------: |
|         0.001 |         16 |             64.17% |              47.50% |
|         0.001 |         32 |             63.89% |              53.61% |
|          0.01 |         16 |             64.17% |              64.17% |
|      **0.01** |     **32** |         **71.39%** |          **65.00%** |


Best: lr = 0.01, batch_size = 32.

C.13 conclusion: In this experiment, learning rate had the stronger effect. Increasing LR from 0.001 → 0.01 substantially improved the results, while batch-size changes had a smaller/inconsistent effect.
