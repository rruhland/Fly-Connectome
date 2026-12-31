# CL2123 · Reuse different learned movements from recent experience

**A real effect of carrying observations in synthetic practice. A loss on the two desk interpretations.** On 3,072 new drops, the policy with memory reached 214 runs of at least three active bounces, vs 164 on the same policy with the history cleared. Only 39 reached four. None reached eight. The effect depended on the physics. On both desk comparisons clearing the history gained one pair and retained every opening and triple. Keep these weights for development.

## What it learns

1. Starting from [CL2107](../cl2107_rebound_practice/README.md), learn five new continuous functions from current public vision and pitch motion to the next joint command. One learns from all four types of practice. The other four concentrate on one condition each. Evolution, no backpropagation. The first policy is also retained. Neither earlier face nor curve memory updates here. The [pilot](pilot.json) found 54 triples with the old motor, at most 58 with any one new movement, but 97 across the union of their successes. That last number uses hindsight.
2. Train a separate association on 12,288 attempts in 2,048 installations. Pair each first available optical reversal with each motor's simulated utility relative to the others. The predictor gets a decaying summary of what the arm actually did on previously assigned movements. It includes observed height, change in the optical vertical velocity, response at the fifth later active sample, and later rise. Physical properties, future observations, game outcomes, hidden motor state and oracle labels are absent from the running actor. In training only, the previous movement was assigned uniformly. Empty-memory examples supplement this, for a total of 14,870 training rows. Export 64 trees with portable inference. All in-sample readouts agreed with scikit-learn 1.10.0 within 2×10⁻¹².
3. Choose the feedback function as the first active exposure arrives. Keep responding to the changing ball and arm. Write the summary of the chosen movement after the attempt. A miss can teach even if no successful powered bounce occurred. No reward, powered-impact marker, target, physical parameter, query to the simulator or reoptimization during the task. No change to rate or travel limits, activation or expiry. The reversal does not establish clearance.

[Predeclared reuse test](LESSONS.md) · [All test results](test.json). Each of 512 unfamiliar stable setups presented six attempts. Tools and materials are associated in this distribution. The arm type is crossed with each material during selection training and test, even though these two factors were correlated in the general movement's initial practice. The fixed-response attempts have neutral starts without consecutive mechanical state. Each alternative was run independently in the same approximate closed loop including new observations after the actions. Only the chosen alternative contributes the next public lesson. The incorrect-history control exchanges evidence with a member of the same batch that has a different material column and actuator class, always before learning from the current offer. Include all 3,072, even the 25 without an activation.

## Results

Each value counts runs reaching the given number of consecutive powered lifts at 45 mm simultaneous rise and separation, upward local face speed over .05 m/s, first physical impact excluded. The first column of triples counts just the first drop of each setup.

| History | First triples | Openings | Pairs | Triples | Four | Triples at 50 mm |
|---|---:|---:|---:|---:|---:|---:|
| Own history | 31 | 1987 | 821 | 214 | 39 | 188 |
| Clear history | 31 | 1972 | 797 | 164 | 21 | 146 |
| Incorrect history | 31 | 1868 | 711 | 133 | 18 | 116 |
| Earlier movement | 24 | 1907 | 776 | 130 | 12 | 110 |
| General practice | 25 | 1915 | 777 | 147 | 13 | 132 |
| Lower restitution | 22 | 1920 | 776 | 115 | 10 | 94 |
| Speed-dependent restitution | 32 | 1918 | 774 | 162 | 19 | 142 |
| Higher restitution | 15 | 1958 | 676 | 93 | 3 | 80 |
| Flexible grip practice | 33 | 1638 | 613 | 197 | 58 | 187 |

Own history changed 1,184 selections vs reset after identical starts. Gained 31 openings and displaced 16, gained 55 pairs and displaced 31, gained 58 triples and displaced eight. Omitting the best installation leaves +21 pairs and +46 triples. The gripper practice column contributed 31 of the 50 extra triples, with 10 in the variable-response, eight in the higher-restitution and one in the lower-restitution group. On the latter, one **fewer** pair. Measured jerk per speed pooled over the 50-read window was 606 vs 607 reset and 621 earlier. The most four-lift runs came from the grip specialist at a cost of 349 openings compared with own history.

## Reconstructed responses

Fresh trajectories on the same eight desk interpretations of eight nominal higher drops each, with the [CL2111](../cl2111_reversal/README.md) registered optical stream. These are development cases at a hypothetical extra 160 mm, not a physical recommendation. Stronger gripper participation comes from [CL2115](../cl2115_grip_cycle/README.md) and has weaker support from measured data. Reissued all 61,440 decisions, checked memory and grading and reproduced the earlier frozen trajectories exactly. All 128 attempts were active. Each row reports openings / pairs / triples / fours.

| Movement | Higher desk | More rotational participation |
|---|---:|---:|
| Own history | 48 / 15 / 0 / 0 | 47 / 18 / 6 / 1 |
| Clear history | 48 / 16 / 0 / 0 | 47 / 19 / 6 / 1 |
| Earlier movement frozen | 48 / 13 / 0 / 0 | 46 / 19 / 6 / 0 |
| New general movement | 48 / 17 / 0 / 0 | 47 / 20 / 8 / 0 |

Own history chose the speed-dependent movement 56 and 60 times and changed 12 and ten issued histories vs clearing. Measured jerk per speed 621 vs 617 reset on the higher desk and 608 vs 607 on the alternative. Post-stop travel 13.8 vs 13.3 and 17.7 vs 17.1 counts. The general movement reduced post-stop travel to 11.3 and 14.7 counts but increased measured jerk per speed to 637 and 620. No advancement of the selector to compressed camera trials. No proof of generalization to this desk or to a real arm. Test independent changes of physics, arm response and camera, and compare the general motor with experience from earlier active attempts.

Reproduction also requires scikit-learn 1.10.0 for fitting only.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/lift_bank123.py) · [Tests](../../tests/test_lift_bank123.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.lift_bank123 blend base curve lively swing
taskset -c 0 .venv/bin/python -m scripts.continual.lift_bank123_screen
taskset -c 0 .venv/bin/python -m scripts.continual.lift_bank123_lessons
taskset -c 0 .venv/bin/python -m scripts.continual.lift_bank123_test
taskset -c 0 .venv/bin/python -m scripts.continual.lift_bank123_panel desk loaded
taskset -c 0 .venv/bin/python -m scripts.continual.lift_bank123_score
.venv/bin/python -m pytest -q tests/test_lift_bank123.py
```
