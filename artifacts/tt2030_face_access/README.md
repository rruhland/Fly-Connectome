# TT2030–38 · Rising strokes for low and deep returns

The actuator limits make it difficult to aim a low contact at the far half with a conventional drive. A higher arc gives the paddle more room to tilt. The new movement winds up the pan and wrist, then lifts the shoulder and elbow from near their lower limits. Practice found options that transferred to 11 additional arrivals on the [87 TT2015 approaches](../tt2010_earlier_window/README.md). Hindsight coverage went from 71 to **82 of 87**. The online rule selected 58 legal movements, one more than before. No policy promotion or new complete streak.

## Geometric diagnosis

[TT2030](summary.json) sampled 65,536 static postures on the current arm branch. It used the TT1065 rotary fit, table separation measurements and a weak-drag gravity arc. The desired impulse is the velocity change needed for a central return. For each posture, project that direction onto the available wrist plane, choose the nearer roll polarity, find the face crossing and measure offset and direction error. The screen requires a crossing within 65 mm of center, normal within eight degrees, and enough nominal reference travel at the allowed command rate. Reference travel ignores actual lag and does not establish feasibility. A negative screen cannot rule out another geometry.

Of the 15 previously uncovered arrivals, all 15 had a sampled crossing within 65 mm when orientation error was ignored. Only three also met the conventional direction test, and two survived the reference travel check. Of 51 ordinary wins, 45 passed all three. [TT2031](../tt2031_lob_geometry/summary.json) varied nominal flight time. Flight time is an aim parameter. It does not constrain the actual time of flight.

| Approaches passing the screen | 0.53 s | 0.85 s | 1.15 s | 1.40 s |
|---|---:|---:|---:|---:|
| Previously uncovered, 15 | 2 | 6 | 10 | 13 |
| Projected low, 16 | 3 | 6 | 12 | 15 |
| Deep bounce, 7 | 1 | 4 | 6 | 7 |
| All 87 | 59 | 71 | 82 | 83 |

## Does the movement work under native physics?

[TT2032](../tt2032_rising_stroke/summary.json) gave each teacher four batches of 24 attempts on each uncovered shot. It used the same random innovations and native scoring function. The two rising variants started from the best estimated pose in the reference travel screen. The 1.15 s target was chosen as an intermediate high arc after reviewing geometric coverage. Perturbations are independent Gaussian noise on each teacher's own parameters. They are a local stability check only.

| Starting movement | Legal / 15 | Legal under ≥12/16 perturbations | Estimated contact within 76 mm |
|---|---:|---:|---:|
| TT1550 two targets, cold | 1 | 0 | 0 |
| Rising, 0.53 s target | 5 | 3 | 2 |
| Rising, 1.15 s target | 11 | 5 | 4 |

[TT2033](../tt2033_native_lift/summary.json) reissued all 17 winning sequences through the actual legal award in the full arena. They covered 12 distinct arrivals. Maximum departure error was below 8e−11 m/s. The 11 winning higher-target strokes had median flight time 0.796 s and four had vertical departure speed above 4 m/s. Seven projected outside the blade's 76 mm radius, consistent with edge contact. The main result is the change in the available movement, without a claim that all resulting shots were high lobs.

## Removing the geometric teacher

[TT2034](../tt2034_learn_lift/summary.json) used only the earlier 133 approaches for a mirrored kernel ridge fit from onset optics to joint targets and time. The geometric teacher supplied practice targets. The student needs an optical packet and joint references, with fixed calibration and limits. On 87 later approaches, median absolute clock error fell from 0.92 to 0.37 controls and wrist bend error from 0.176 to 0.060 radians. Shoulder and elbow errors grew. Substituting the camera estimate while retaining the higher-target teacher's selected parameters earned 5/15, including any changes to earlier failures.

[TT2035](../tt2035_camera_lift/summary.json) repeated practice with the camera estimate. The earlier 37 gaps gave 20 solutions using the learned map vs 15 using an analytic optical estimate, including 13 vs seven stable solutions. On the separate 15 it found 13 solutions vs 11. These were still per-arrival searches, and the analytic map gave nine stable solutions there vs four learned. No later solution was put into the player.

## One decision with carried memory

[TT2036](../tt2036_lift_transfer/summary.json) added the 35 successful earlier programs to the 26 old movements and ordinary control. Each uses its own camera map. Practice on 133 earlier approaches gave paired action outcomes. The TT1951 selector received only the chosen outcome on the 87 subsequent arrivals. No retries. These are the original paths under ordinary play, so later shots remain in the analysis even when a changed stroke would have ended a rally. On 6240 the new rule lost an earlier win and saved a later miss. Those effects cannot cancel in a real game.

| Archived approaches | Ordinary | Old online | Expanded online | Best available in hindsight |
|---|---:|---:|---:|---:|
| All 87 | 51 | 57 | 58 | 82 |
| Previously uncovered 15 | 0 | 0 | 2 | 10 |
| Repeated changes 11 | 3 | 6 | 7 | 11 |
| Low 16 | 4 | 4 | 3 | 12 |
| Deep 7 | 1 | 2 | 3 | 5 |

Online saved 11 and lost four vs ordinary. It tied the frozen selector at 58. Cold scored 40, shuffled 49, success feedback alone 58 and failure feedback alone 57. The learned-map additions alone scored 59, analytic additions alone 56. Those two libraries differ in size and training successes, so the difference cannot be attributed solely to the map. This exploratory comparison does not promote a controller.

[TT2037](../tt2037_public_awards/summary.json) reissued 26 camera-based movements through award on 16 different arrivals. These include all 13 later learned-map teacher wins, four selected new programs improving a previous miss and nine other newly available alternatives. The fifth online improvement reverted to ordinary play. The five remaining gaps for this bank were 14991, 11332, 14716, 15404 and 10591.

[TT2038](../tt2038_lift_ranks/summary.json) audited the 36 ordinary faults. A winning alternative ranked first on 13, in the first three on 20, the first five on 24, and anywhere on 31. Two first-ranked wins were skipped by the switch rule. Eighteen solvable misses had a different movement ranked first. These rankings describe decisions the player could make. It may issue only one movement. Scores on these historical approaches are development results.

## Reproduce

From the repository root use the retained checks with one BLAS thread.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_tt2030_face_access.py
```

For fresh generation in a clean output directory with earlier checkpoints available, run the experimental modules in number order. TT2030, TT2034 and TT2038 take no arguments. For TT2031, TT2032, TT2035 and TT2036 use design, run once per index 0 through 3 and report. For TT2033 and TT2037 supply the four indices directly and then report.

[Static access](../../scripts/experimental/tt2030_face_access.py) · [Flight time](../../scripts/experimental/tt2031_lob_geometry.py) · [Rising movement](../../scripts/experimental/tt2032_rising_stroke.py) · [Pose teacher verification](../../scripts/experimental/tt2033_native_lift.py) · [Optical learning](../../scripts/experimental/tt2034_learn_lift.py) · [Optical practice](../../scripts/experimental/tt2035_camera_lift.py) · [Direct transfer](../../scripts/experimental/tt2036_lift_transfer.py) · [Native awards](../../scripts/experimental/tt2037_public_awards.py) · [Action ranking](../../scripts/experimental/tt2038_lift_ranks.py)
