# TT1003 · Four additional controls recovered one of seven misses

On seven historical TT957 training faults that none of the ten [TT1000](../tt1000_velocity_practice/README.md) changes could fix, extending the same perturbations to begin at +6 recovered one. Both conditions recovered the same approach on game 0. Neither reached the three required to advance.

| Movement estimate at +6 | Unchanged legal | Any legal change |
|---|---:|---:|
| Later recorded drive and +10 prediction supplied by teacher | 0/7 | 1/7 |
| Current public +6 estimate and committed fourteen-control drive | 0/7 | 1/7 |

The [test](../../scripts/experimental/tt1003_early_authority.py) expands the learned joint response by four controls, retaining the five physical directions, effect size, cap and both signs. The first condition uses hindsight. The second estimates the future encoder trajectory and camera projection with the current observation. Both report whether any probe worked, so the result does not establish a selection policy.

The next useful experiment would vary where and when the arm intercepts the ball. For example, use the distinct forward and rear low postures in TT972 as training demonstrations, learn a complete movement toward each contact plane, and compare their reach and robustness on separate fast and low arrivals. This would test whether moving to a different part of the arm's range can solve cases that small corrections around the usual movement leave untouched.

[Protocol](protocol.json) · [Results](summary.json)
