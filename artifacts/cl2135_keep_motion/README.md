# CL2135 · Learn when a camera gap should slow the arm

**The simulated arm usually settled sooner after losing sight of the ball. It retained every powered lift on the replayed clock. A different gap during flight cost 43 runs of three.** This is evidence about expected stops under one timing distribution. Early interruptions and travel outside requested positions remain serious issues. No physical profile, device, deployment or launcher change.

[Full results including interruptions](report.json) · [Recorded timing protocol](HOST.md) · [Acquired weights](fit.npz) · [Measured interval checks](receipt-stops.json.gz)

## Change to public feedback

The [previous motor](../cl2131_soft_stop/README.md) lost most triples even with its exposure-age features switched off. Here the new layer cannot change a request while the view is fresh. Each different usable cue resets a clock on **arrival**. Learn 16 coefficients on the issued and measured motion, the unadjusted proposal and tracking errors. The correction becomes nonzero only beyond 38 ms since the last useful arrival. Absolute age of exposure still controls expiry. Nothing extends motion after a stop. Inherited prediction of blade response from recent rates keeps updating on new measurements. No outcome, impact label, camera pose, known stopping time or simulator state reaches the public motor.

Practice by evolution at 12 / 6 in simulation. These numbers are the limits on the increment and its change in counts per read. The earlier 34-count position interval applies to the request. **Position readback can exceed it**. No physical recording in the earlier assessment sustained these faster requests. Changes to the movement and the mechanism to update it are separate. Carry keeps eligible response lessons across offers. Reset keeps the same updates within each offer. Frozen disables them. Transfer keeps only the age-sensitive terms of CL2131 without refitting. Old means [CL2130](../cl2130_power_practice/README.md) at the same increment, with exactly the same response learning.

## Projection

On 2,304 offers across a wide range of installations, 1,123 openings, 366 pairs and 145 triples vs 1,123, 379 and 152 earlier. Reset earned 136 triples, frozen 143 and transfer 147. The median **vertical path** after expiry was 18.6 mm instead of 40.7. On the paired control with four missing frames mid-flight it was 16.8 instead of 39.7. But pairs fell to 239 vs 328 and triples to 69 vs 112. Sixteen new triples and 59 displaced. Random interruptions could mimic normal expiry, and the arm began to slow during a live rally.

The ordinary projected desk yielded 44 / 15 / 5 / 0 and the +160 mm version 47 / 35 / 19 / 6, unchanged through four lifts at 45 mm. On 122 of 127 active drops, the first differing command was in the last three reads. No other command histories changed. Vertical path fell from 29.3 to 18.8 mm ordinary and 42.0 to 17.5 higher. Independent command and physics checks include 38,400 reads and 6,796 simulated surprise stops.

## Rolling camera and host clocks

Reintegrate with the [CL2132 adapter](../cl2132_clock_power/README.md). Each cell gives consecutive powered lifts from contact two, with local face speed above 50 mm/s and simultaneous rise and separation at least 45 mm. All offers count. Each 64 reuses eight known releases under eight inferred conditions. The change test contains 128 offers across 16 other simulated installations. Delay adds 9 ms to writing. Distances here are **3D path** in the first 500 ms under hold, median across active offers.

| Condition | Carry and earlier | Reset | Earlier path, mm | Carry path, mm |
|---|---:|---:|---:|---:|
| Ordinary | 47 / 15 / 6 / 0 | 47 / 15 / 6 / 1 | 29.66 | 21.49 |
| Higher | 47 / 37 / 12 / 5 | 47 / 38 / 11 / 4 | 37.63 | 18.26 |
| Ordinary delayed | 46 / 14 / 5 / 1 | 44 / 14 / 5 / 1 | 30.73 | 23.48 |
| Higher delayed | 47 / 33 / 13 / 5 | 47 / 35 / 12 / 6 | 43.12 | 22.01 |
| Higher with reversed tilt | 29 / 15 / 2 / 0 | 31 / 14 / 3 / 0 | 41.48 | 19.23 |
| Changing conditions | 75 / 21 / 2 / 1 | 75 / 19 / 2 / 1 | 44.76 | 18.86 |

Thirty-four counts of target excursion can still lead to over 57 counts of measured excursion. The 14,806 independent branches interrupt after **every eligible receipt in the recorded motion**, including attempts that terminate on timing faults, across ordinary, higher, delayed and changing conditions. The median of the worst post-interruption path per attempt was still 49.5, 55.8, 51.7 and 56.8 mm, respectively, with a maximum of 76.8 mm. Abrupt shoulder reversals on changing conditions rose from 93 to 96. Measured jerk per speed rose from 561 to 568 there and fell from 574 to 569 on higher drops.

Public scalar replay covered 94,499 decisions. Issued histories differed from earlier on 367 drops, measured histories on 339. All 448 powered runs stayed the same length. The 482 powered lifts vs 481 reset do not demonstrate superior continual learning. The main gain is in what happens after expected loss of view. The visual upturn still cannot prove release, identity or clearance.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/keep_motion135.py) · [Tests](../../tests/test_keep_motion135.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.keep_motion135
taskset -c 0 .venv/bin/python -m scripts.continual.keep_motion135_screen
taskset -c 0 .venv/bin/python -m scripts.continual.keep_motion135_panel
taskset -c 0 .venv/bin/python -m scripts.continual.keep_motion135_score
taskset -c 0 .venv/bin/python -m scripts.continual.keep_motion135_clock
taskset -c 0 .venv/bin/python -m scripts.continual.keep_motion135_audit delayed ordinary higher latehigh tilt change join
taskset -c 0 .venv/bin/python -m scripts.continual.keep_motion135_risk
.venv/bin/python -m pytest -q tests/test_keep_motion135.py
```
