# CL014 · Different finishes could help if the arm could distinguish the rebounds

[Protocol](PROTOCOL.md) · [Results with threshold witnesses](results.json) · [Code](../../scripts/continual/reactive_coverage.py) · [Tests](../../tests/test_reactive_coverage.py)

[TT2390](../tt2390_late_choice/README.md) asked whether one movement could return three different trajectories. A live learner can change its commands when observations change. We completed the missing physical measurements to bound that opportunity, allowing a different finish for each rebound after identical preparation.

| How the finish is chosen | First recorded upward estimate / 20 | Two commands later / 20 |
|---|---:|---:|
| Nominal shot only, no height test | 14 | 13 |
| One identical finish for all three heights | 6 | 5 |
| Two finishes with a 10 mm height gap | 6 | 5 |
| Two finishes with a 5 mm height gap | 6 | 6 |
| Two finishes with a 2 mm height gap | 7 | 7 |
| Unlimited discrimination among three conditions | 12 | 10 |

Each row permits hindsight on each separate arrival. The two-way rules require a threshold on the physical ball height at the decision tick and a minimum separation between the two groups. The 5 mm gap is a proposed diagnostic margin, without evidence the camera could supply it. The nominal and ±1 mm cases at commitment use their own native dynamics. Every alternative shares the same initial commands until the listed decision. These are independent snapshots. No policy sees height labels, and the original recorded trigger is held fixed across perturbations. A true change in trigger time could change the findings.

**Why so little gain with two finishes?** Among six extra arrivals covered by unrestricted discrimination at the first cue, four required three different finishes. At 7194 leg 2 the three heights spanned only 0.22 mm. The two others allowed a split with gaps of 1.84 and 3.21 mm. Two commands later, just 3818 leg 3 gained coverage with the 5 mm rule, at a gap of 6.30 mm. That shot already had a single robust movement at the earlier cue. Taking the union of both times, the 5 mm rule and identical finishes covered the same seven arrivals. Stop this selector. This result leaves other forms of feedback and new movement generation open.

## Verification

The runner reissued the original TT2051 and 329 stored alternatives under three trajectories for all 27 timing and arrival combinations with a nominal winner, a total of 26,730 native simulations. The other 13 combinations cannot cover all three because even nominal failed for every finish. All previously measured awards agreed. At each decision the trace verifies the same pre-command position and velocity of the ball and the same five joint readings across options within each trajectory. Runtime was 336 CPU seconds including setup. No streak credits or new games.

From the repository root, use the existing receipts or optionally recapture all four parts before reporting.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional native capture
# for core in 0 1 2 3; do .venv/bin/python -m scripts.continual.reactive_coverage "$core" & done
# wait
.venv/bin/python -m scripts.continual.reactive_coverage report
.venv/bin/python -m pytest -q tests/test_reactive_coverage.py
```
