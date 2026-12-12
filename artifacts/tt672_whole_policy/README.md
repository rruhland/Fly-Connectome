# Improve a shared movement policy from whole-stroke outcomes

**Practice improved, but the policy stopped below the 136 legal return threshold.** The controller still trails the earlier TT553 preparation with a TT655 finish at 133/148. No transfer games or native trials were used.

| Isolated rehearsal on 148 practice arrivals | Legal | Predicted good setups | Mean reward |
|---|---:|---:|---:|
| Earlier skill | 126 | 80 | 1.048 |
| First update with randomized preference signs | 124 | 79 | 1.029 |
| First update | 127 | 91 | 1.069 |
| Second update | 129 | 93 | 1.094 |
| Third update | 130 | 98 | 1.110 |

At each iteration the nominal body executes the full policy and four opposite pairs of changes in the 100-dimensional drive. Their covariance comes from predicting the earlier 960 demonstration strokes with their own release removed. Paired trials go through the entire preparation and finish using each arm's own encoder history. Their reward difference teaches a common policy change by ridge regression against the unperturbed controller's current optical estimate and initial feedback command at each of three readout clocks. We normalize the reward differences within each arrival. Reward prioritizes legality, then deeper central shots and lower TT38 cost. Failed approaches receive a bounded negative score.

This took 184.2 CPU seconds of rehearsal including unchanged evaluations. The sign control scrambles the better direction with equal probability in each first-update pair. It checks the sign of that one update only. Repeated training scores on these same observations do not establish generalization.

Related work includes Mania, Guy and Recht, [Simple random search provides a competitive approach to reinforcement learning](https://arxiv.org/abs/1803.07055) and their [ARS implementation](https://github.com/modestyachts/ARS/blob/master/code/ars.py#L262-L279). ARS perturbs policy weights, filters directions using the better rollout and scales by reward spread. Here each arrival has its own perturbations of the executed movement and the updates generalize through a shared sensor readout.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt672_whole_policy.py)

```bash
python -m scripts.experimental.tt672_whole_policy practice
```
