# CL547 · Reward differences changed too few table outcomes

[Protocol](PROTOCOL.md) · [Feedback learner](../../scripts/continual/paired_policy.py) · [Verification](../../scripts/continual/paired_policy_score.py) · [Results](results.json) · [Tests](../../tests/test_feedback_forks.py)

At each of 70 CL346 training opportunities compare two pairs of interventions on the five-joint CL413 motor. Change the controller parameters in opposite directions at the same state. Each controller observes its own ongoing encoder and reference stream. The fifteen coefficients change how each joint uses a bias, the current inverse rate and the reference tracking error. No ball state after the public cue. Keep the original assisted goal supplier.

Of 140 signed pairs, **13 gave different binary awards**. Regress their differences, including ties at zero, on the signed direction vectors with a regularized least-squares update. Bound the weight norm and apply one common learned change. Compare on different launch IDs from CL510, using the practiced motor unchanged, with reversed credit or with shuffled reward differences. Only binary legal outcomes train the new weights.

| On 93 other development offers | Legal | Also at ±1 mm |
|---|---:|---:|
| Unchanged inverse | 53 | 44 |
| Paired update | 54 | 46 |
| Reversed | 54 | 41 |
| Shuffled | 53 | 44 |
| CL486 comparator | 69 | 64 |

**Close the update.** The learner saved one, displaced none vs the starting inverse, tied reversal on nominal, and had no gain after removing the strongest launch. It lost 16 previous wins vs CL486 and saved one. This is a single training pass and a test of transfer to other offers. No test of continual acquisition in deployment.

The [Augmented Random Search implementation](https://github.com/modestyachts/ARS/blob/master/code/ars.py#L104-L124) samples positive and negative perturbations, then [combines reward differences](https://github.com/modestyachts/ARS/blob/master/code/ars.py#L265-L284). Here each pair shares an exact initial physical prefix. The update uses all directions with ridge regularization. Screening by the higher reward of each pair would keep many ties. A better source of feedback would expose how an action changed the observable outcome on lost attempts.

For deterministic reissue the referee uses the initial actuator reference archived in CL510 and CL346. The reference accumulated by the public player differs at floating point rounding precision. Using the latter in verification initially changed a command by less than 1e−15. Reconstructing the original reference matched every emitted command exactly. No tolerance change. The initial cue comes from the public history.

Use CL544 settings. Run `python -m scripts.continual.native_batch paired_policy 0 1 2 3`, then repeat with 4 5 6 7 and run `python -m scripts.continual.paired_policy_score`. Verified 35,841 nominal commands, native outcomes and all unchanged inverse labels against CL544. Primary, 183.26 worker CPU seconds and 36.19 + 82.53 seconds elapsed.
