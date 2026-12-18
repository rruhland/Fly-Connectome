# CL552 · Learning a lateral bias helped against the unchanged controller

[Protocol](PROTOCOL.md) · [Direct controller](../../scripts/continual/drift_bias.py) · [Verification](../../scripts/continual/drift_bias_score.py) · [Pilot](pilot.json) · [All results](results.json) · [Tests](../../tests/test_impulse_pairs.py)

Start each simulation from the same table-only CL542 model and no experience of a drop. Keep updating the body inverse throughout. The two new rigs change registered camera geometry, wrist mounting, body gains, paddle mass, delay and drag together. The same two releases are crossed with both rigs. These are new combinations within extensively studied simulation conditions.

After the previous predicted encounter time, a new estimate over five ticks beyond that prediction gives the learner another observation of sideways velocity. In the initial tool frame add back the prior signed compensation to estimate a persistent disturbance. Average with two zero pseudo-observations, cap the norm at .08 m/s and feed the estimate into the next velocity cue. The reverse control applies the opposite correction and accounts for that sign on later observations. No desired height, lateral destination, landing target, native contact flag or flight counter enters control. There is still a supplied starting pose, estimated crossing time, registered vision and designed speed maintenance.

| Consecutive flights in six seconds | High A | High B | Shifted A | Shifted B | Sum |
|---|---:|---:|---:|---:|---:|
| Learn bias | 15 | 14 | 16 | 15 | 60 |
| No bias, same body learning | 4 | 16 | 12 | 12 | 44 |
| Reverse bias | 4 | 17 | 17 | 15 | 53 |
| Stationary | 3 | 4 | 3 | 4 | 14 |

The high A and shifted B pilot passed. On all four drops the learned change beat unchanged by nine flights on the first rig and seven on the second, retaining five without its best gain. It reached the time limit on all four. No bias reached it once, reversal three times. **Do not promote.** Against reversal it won once, lost twice and tied once, losing one flight on the shifted rig and four overall after removing its best release. Counts can favor shorter, more frequent flights. Survival to six seconds does not imply that every rebound qualified. In particular the high B arm wrote 19 estimates but had only 14 consecutive qualified flights.

The first different issued update from unchanged came at ticks 26, 26, 24 and 22, after first contact. The first ball-driven commands were identical, at tick 10. On the high rig the early encoder signal separated from stationary 33 and 23 ms before contact. On the shifted rig neither release met the two-count criterion before impact. This test cannot establish that the initial command influenced the first impact. All four primary arms missed real time in the full simulation loop. The worst primary motor p99 was 3.24 ms under competing load. No powered trial.

Use CL524 environment and the local simulation profile. Run `python -m scripts.continual.native_batch drift_bias 0 3` and `python -m scripts.continual.drift_bias_score`. Then repeat with slots 1 and 2 and score with `--full`. The verifier masks the contemporaneous encoder, checks action prefixes and reissues the controller. Native action replay also checked events. Primary, 329.32 worker CPU seconds.
