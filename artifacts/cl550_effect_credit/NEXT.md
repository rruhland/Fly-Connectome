# Move the next table practice distribution toward lived rallies

[Abeyruwan et al., i-Sim2Real](https://proceedings.mlr.press/v205/abeyruwan23a.html) alternate between human trajectories and updated simulation practice. Their [supplement, Appendix B and Table 5](https://raw.githubusercontent.com/mlresearch/v205/gh-pages/abeyruwan23a/abeyruwan23a-supp.pdf) describes ranking orthogonal antithetic directions by differences in mean reward, along with a detailed reward for net clearance, landing and motion. The paper cautions that long streaks can arise from narrow human replies. Their independently sampled ball model also loses correlations between shots. The hardware, spin observations and reward are different from ours.

[CL547](../cl547_paired_policy/README.md) changed the direction after each input and found only 13 nonzero award differences in 140 pairs. It never estimated how a single direction affects **different** arrivals. CL550 also exposed a selection problem. We have measured departures for almost all wins and few hard misses.

## Proposed discrimination test

Freeze a block of perturbations of a direct joint feedback controller and repeat the same block across many disjoint opponent replies. Keep the native paired contexts, including rapidly alternating shots and the preceding encoder history. Keep the opponent, physics and evaluation distribution fixed. Compare training on opening serves with training on earned replies, matching the number of branches and contrasting the first and second halves by launch. Include actual failures. Retain native outcome differences and measure the signed change in net clearance and approach separately as training-only diagnostics. Do not let a new geometry proxy override a loss in legal returns.

First test whether the order and signs of the directions carry across launch halves. Reject pooled reward gradients if signed agreement is indistinguishable from reversing or shuffling the second block. With no shared direction, investigate which public variables discriminate the sign of the effect on disjoint arrivals. Do not optimize separate perturbations for individual test offers. With a shared direction, test a single update on different native decisions against the warm policy, unranked update and reverse. Only a gain that survives removing the best launch should enter complete games.

The projections here are a proposal. CL550 did not run this optimizer.
