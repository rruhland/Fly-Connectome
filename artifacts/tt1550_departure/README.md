# Two-stage joint practice recovered five of six TT1508 gaps

On six historical [TT1508 arrivals](../tt1508_all_replies/README.md), the incumbent failed and each of 140 alternatives also failed. The [new teacher](../../scripts/experimental/tt1550_departure.py) found legal movements on five. Together with the prior action set this gives at least one legal option on 24/25 original arrivals **in hindsight**. Practice holds the incoming shot fixed. No new games were played.

| Launch | Reply | Original touch | First successful batch of 40 | Selected legal | Legal under jitter / 16 |
|---|---:|---|---:|---|---:|
| 12733 | 2 | Yes | 3 | Yes | 16 |
| 10825 | 2 | Yes | 1 | Yes | 16 |
| 12399 | 2 | Yes | 3 | Yes | 6 |
| 5097 | 5 | No | 1 | Yes | 16 |
| 10022 | 2 | Yes | — | No | 0 |
| 11125 | 1 | No | 6 | Yes | 9 |

The camera packet at onset sets stroke duration, wing and approximate pan. Ten continuous parameters set five joint references at two points in the movement. The arm moves toward the first target for about half the estimated approach and interpolates toward the second for the rest, with ordinary reference rails and ±0.8 rate limits. The gripper stays fixed. Only the onset camera packet, reference, fixed optical calibration, chosen parameters and elapsed control count are needed to reproduce a drive.

The teacher scores actual native trials. It ranks legal returns first in these runs, uses measured departure and estimated landing to rank touches, and uses approach distance for misses. Each batch retains six candidates and refits a Gaussian distribution without backpropagation. Repeated elites count against the budget. Practice stops after eight legal trials in a batch or nine batches. It selects a legal elite using eight shared perturbations, then tests 16 independently drawn perturbations with standard deviation 0.04 in each parameter. These measure motor sensitivity on the same incoming ball. Three of the five selected strokes survived all 16. The procedure was developed after inspecting the failures.

Launch 10022 touched but sent the ball upward. The teacher also failed from camera packets 5, [10 and 12 controls earlier](../tt1552_early/summary.json). [TT1553](../tt1553_velocity/summary.json) changed the initial distribution and ranked separation velocities against a 0.6 second return at all four starts. It found no legal movement. These trials do not establish impossibility.

## Transfer to other launches

[TT1551](../tt1551_transfer/summary.json) excluded matching launches and measured releases. It compared 16 cold parameter vectors (nominal plus 15 independent Gaussian draws) with 16 seeded vectors (all eligible new demonstrations, followed by perturbations around them in order of TT1453 camera and joint similarity). Both arms used the same random draws where applicable.

| Historical arrivals | Prior | Nearest single stroke | Any other eligible demonstration | Any cold / 16 | Any seeded / 16 |
|---|---:|---:|---:|---:|---:|
| TT1508, all 25 | 13 | 2 | 11 | 5 | 15 |
| TT1508, six gaps | 0 | 0 | 0 | 0 | 1 |
| TT1473, 48 prior faults | 0 | 1 | 6 | 13 | 14 |

Seeding gained 11 and lost one against cold practice on TT1508. Four of twelve prior losses had a seeded option, including 11125 among the gaps. On TT1473 seeding gained eight and lost seven. Nearest-stroke selection alone performed poorly. No deployment change is supported.

## Reusable demonstrations

[Lessons](lessons.npz) follow [summary](summary.json) order, including unsuccessful retries. Each row includes the best original and selected parameter vectors and both output sequences. Filter by legal status and offset before reuse. [TT1554](../../scripts/experimental/tt1554_demonstrations.py) reissued the five selected successes, matched all 160 five-axis rate vectors exactly and checked separation velocities. [Public training pairs](demonstrations.npz) contain onset stereo x, initial q0 and ref0, elapsed tick, measured q, integrated ref and normalized command u. The [reissue record](reissue.json) maps consecutive rows to approach prefixes. The 32-tick sequences include follow-through. The physical referee and outcome metadata remain separate.

Run from the repository root. Rebuilding the results changes timing fields and dependent hashes.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
for trial in tt1550_departure tt1551_transfer tt1552_early tt1553_velocity tt1554_demonstrations
do
    taskset -c 1 .venv/bin/python -m scripts.experimental.$trial
done
taskset -c 1 .venv/bin/python -m pytest -q tests/test_tt1550_departure.py
```
