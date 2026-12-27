# CL1857 · A quieter response with the same number of pairs

**Keep the standard player.** In 72 simulated drops with responsive cameras, remembering a weak rebound and changing the rate readout earned one more powered lift. All of that advantage depended on a single attempt. The arm made fewer rapid turns across five joints and traveled less after expiry on records with enough follow-up. No improvement in sustained bouncing.

![Measured and physical clearance changes on the same releases, with both gains and losses at reduced clearance](clearance.png)

## What the learner did

Use [CL1856](../cl1856_pair_survival/README.md)'s survival fit and the [CL1820](../cl1820_context_reuse/README.md) optical ratio memory. At Ready, find the latest comparable body response and pose. A previous relative speed ratio under .69 changes the velocity feedback on this drop. Training used earlier bounce experience and an initial body model from table practice. Each of 14 histories starts with an empty optical memory. The joint observer starts from its own automatic preparation on each release and learns as it moves. The direct [actor](../../scripts/continual/travel_rebound.cjs) reads public optical forecasts and joint signals. No future contact, material label or simulated geometry enters a decision.

Ordinary choices reuse the exact archived trajectory. All 23 special choices regenerate the offer including preparation, motion and cameras. All 72 choices and nominal scores matched the earlier fixed-film predictions. Every recorded optical lesson also stayed the same under the altered movements. The first apparent low teaches a condition before the movement changes the later flight. This memory cannot tell whether the new action worked. Four separate holds produced no activation.

## Where the points came from

| Panel and choice | Powers | 50 mm | Minimum 45 / 50 | Weak | Reach 1 / 2 / 3 |
|---|---|---|---|---|---|
| Earlier 48 ordinary | 77 | 74 | 71 / 68 | 27 | 46 / 23 / 8 |
| Earlier 48 memory | 77 | 73 | 70 / 65 | 27 | 46 / 23 / 8 |
| Varied 24 ordinary | 34 | 33 | 32 / 32 | 12 | 21 / 10 / 3 |
| Varied 24 memory | 35 | 34 | 33 / 33 | 12 | 22 / 10 / 3 |

Count consecutive pre-expiry rises of ≥45 mm with upward blade speed >50 mm/s from physical encounter two. No fourth or eighth award. No displaced opening. Minima sum the weakest count on each release over 13 correlated timing shifts through ±10 ms. The 45 mm total held at 103, the stricter total fell 100 → 98. The eight A,A,A,B,B,A histories scored 14 / 14 / 14 / 13 / 10 / 12 by slot against 14 / 14 / 15 / 13 / 9 / 12 with memory. The six A,A,B,A histories went from 9 / 8 / 10 / 7 to 9 / 8 / 9 / 9.

| Release | Result | Decisive difference |
|---|---|---|
| 181309 | 1 → 2 | Second rise 40.24 → 46.18 mm |
| 181323 | 2 → 1 | Second rise 47.17 → 41.18 mm despite slightly faster paddle |
| 182003 | 2 → 1 | Second upward speed +77.65 → −36.41 mm/s |
| 182008 | 0 → 2 | Opening speed 35.55 → 79.95 mm/s. Both paths already had two rises over 65 mm |

182008 returned to a lively ball and used the intervening weak drop as its closest lesson. Removing this history leaves −1 power. Ignore speed and count all consecutive 45 mm rises and the result is 113 → 112. At speed cutoffs of 40, 60 and 75 mm/s memory leads by one. At 100 mm/s both reach 99. These alternative grades are diagnostic only.

## Smoothness and observation

On five axes, ordinary vs memory measured speed was 19.46 → 19.62 °/s and jerk divided by speed 479.72 → 473.06. Issued speed was 24.19 → 24.24 and normalized jerk 542.32 → 535.41. These average by active duration. At the shorter common active window measured jerk per speed was 480.08 → 473.06. Rapid measured / issued pitch turns fell 44 / 39 → 30 / 24. The [additional audit](audit.json.gz) counts all five axes, 60 / 75 → 44 / 58. On 59 comparable complete tails, mean measured path over 500 ms after each player's own expiry was .572° → .473°, maximum 2.691° for both. Thirteen offers ended earlier with memory, by eight reads on 182008. Comparing the same time after the earlier expiry would include ordinary active movement.

On all 22 changed movements [CL1853](../cl1853_visible_clearance/README.md)'s side camera estimate tracked the direction of the physical change in maximum separation between the second and third encounters. Simply predicting a decrease gets 21/22 and all six above 5 mm. Magnitude is more informative. Mean absolute error was .59 mm against 3.30 predicting no difference, 1.91 using the best constant fitted to the physical changes themselves and 2.93 averaging all assignments of camera changes to releases. Both gains and both losses reduced separation. This measurement reflects the effect of a changed action on a matched release in simulation. A learner cannot observe both alternatives in a single real drop.

[Decisions](decisions.json.gz) · [Mechanical and timing checks](../../scripts/continual/travel_rebound_score.py) · [Optical comparison](OBSERVATION.md) · [Descriptive audit](../../scripts/continual/travel_rebound_audit.py) · [Chart script](../../scripts/continual/travel_rebound_plot.py)

CPU 182.10 s including reconstruction, audit and final plot. Earlier simulations reused as ordinary controls are excluded. The results characterize 14 familiar simulation histories and do not verify performance on the real arm.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/travel_rebound.py) · [Tests](../../tests/test_travel_rebound.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.travel_rebound
.venv/bin/python -m scripts.continual.travel_rebound_score
.venv/bin/python -m scripts.continual.travel_rebound_audit
.venv/bin/python -m scripts.continual.travel_rebound_plot
.venv/bin/python -m pytest -q tests/test_travel_rebound.py
```
