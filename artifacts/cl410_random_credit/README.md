# CL410 · A legal bit gave weak directional feedback

[Protocol](PROTOCOL.md) · [Policy](../../scripts/continual/random_credit.py) · [Native trials](../../scripts/continual/random_credit_trials.py) · [Score](../../scripts/continual/random_credit_score.py) · [Results](results.json) · [Tests](../../tests/test_random_credit.py)

Use only the original CL404 70-example readout with nominal public forecasts. At each of 81 approaches randomly vary all five commands independently in two successive eight-tick windows. Smooth the window endpoints and reduce perturbations symmetrically at actuator limits. Accumulate a ridge regression from the public forecast and requested side to the random signs, weighted by available command headroom and multiplied by +1 on a legal return or −1 on failure. Use the bounded prediction on the next attempt. Practice on the CL387 robust inputs in game order. No unchosen reward enters learning. The evaluator separately checks ±1 mm for nominal wins. Practice used historical cuts. The learner's actions did not generate the next incoming ball.

Practice yielded 52/81 legal. The earliest detected contact was at tick 20.75, after the full perturbation. Average available exploration ranged from .781 to 1.00 by joint and time window. Reissued every action and verified that only the first 16 commands changed. Test on all 55 offers earned by the CL407 reset player on disjoint launches. Remove the earlier synthetic velocity changes at evaluation. Use no reward updates in these tests.

| Frozen policy | Contact | Legal / stable | Legal openings | Later A / B | Saved / displaced |
|---|---:|---:|---:|---:|---:|
| No correction | 52 | 41/34 | 14 | 15/12 | 0/0 |
| Signed credit | 52 | 39/34 | 14 | 14/11 | 1/3 |
| Reverse | 53 | 41/34 | 14 | 14/13 | 1/1 |
| Unrelated random signs | 52 | 42/34 | 15 | 15/12 | 1/0 |
| Constant | 52 | 41/34 | 15 | 15/11 | 1/1 |
| After one start | 52 | 41/32 | 15 | 14/12 | 1/1 |
| After twelve | 52 | 40/36 | 15 | 14/11 | 1/2 |

Stop this update. No evidence for useful directional reward learning across launches. Independent reviewer next_primitive proposed randomizing timed motor variations to estimate effects on observed movement and departure. The primary tested the unconditional legal bit first. [BoLeRo contextual relative entropy policy search](https://github.com/rock-learning/bolero/blob/master/bolero/optimizer/creps.py#L86-L110) fits contextual policies using weighted samples. Here the learner uses signed random directions, no policy divergence optimization or gradients. The failure does not rule out learning a richer effect model.

Under CL161 settings run `python -m scripts.continual.native_batch random_credit_cuts 0 1 2 3`, followed by `python -m scripts.continual.native_batch random_credit_trials 0`, repeat the latter with slot 1 and run `python -m scripts.continual.random_credit_score`. Final capture, practice and test used 142.59 worker CPU seconds and 45.58, 20.91 and 32.79 s elapsed. Loading stored features initially failed on a list operation before any test result. The fixed run matched all earlier practice rows. Costs exclude this development rerun.
