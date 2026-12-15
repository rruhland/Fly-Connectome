# CL141 · Learning the amount of correction for an unfamiliar racket

[Watch four first drops](first-drops.mp4) · [Protocol](PROTOCOL.md) · [Learner and native trials](../../scripts/continual/visual_calibration.py) · [Independent scoring](../../scripts/continual/visual_calibration_score.py) · [Results](results.json) · [New dynamics](../cl142_calibration_repeat/PROTOCOL.md)

**The calibration learned from table tennis kept all four first drops going for four seconds.** The simple direction-only action lost every release after two flights. A continuous estimate was useful on these attachments, unlike the earlier [CL086](../cl086_table_drop/README.md) set where a fixed amount worked every time. The controller already had a designed bounce behavior. It began each trial without prior bounce samples and saw only gripper-mounted wrist RGB and public body observations on the drop.

| Source of correction | +.035 rad | −.035 rad | +.195 rad | −.195 rad | Active at 4 s |
|---|---:|---:|---:|---:|---:|
| All measured table contacts | 11 | 12 | 11 | 12 | 4/4 |
| No table correction | 11 | 12 | 1 | 1 | 2/4 |
| Sign of the fit times .12 rad | 2 | 2 | 2 | 2 | 0/4 |
| Last table reading | 1 | 2 | 1 | 12 | 1/4 |
| Legal table contacts alone | 11 | 12 | 11 | 12 | 4/4 |
| Failed table contacts alone | 11 | 12 | 11 | 12 | 4/4 |
| All, bounce updates locked | 11 | 12 | 11 | 12 | 4/4 |
| Supplied angle for diagnosis | 11 | 4 | 11 | 12 | 3/4 |

Cells are consecutive verified flights, capped in time. The loss with the supplied angle shows that more accurate angle estimates need not give better control on an individual release. Small changes can alter the subsequent impacts. No evidence here that combining legal and failed contacts is necessary, or that within-drop updates caused the gain.

## What changed in memory

The learner reads the red blade's long axis in a calibrated wrist image. During [16 CL087 table games](../cl087_live_impulse/README.md) it gets 26 usable estimates of the effect of the tool from external optical tracks of the incoming and departing ball and joint readings. The data include 23 legal shots and three faults. It updates the count, two running means, variance sum and covariance sum. These five numbers define a line from the apparent blade angle to the estimated physical correction. Only observed strikes enter the fit. A single distinct axis gives a constant estimate. On a new tool, the first wrist image sets the correction before any bounce.

The original groups of four table games used +.10, −.10, +.14 and −.14 rad in sequence. The original table player began each group separately. The new estimator processes their records continuously, without a group or tool identifier. The fit is reconstructed from public records, with no closed-loop change to those table games. The early improvement coincided with seeing the second direction. Mean error across the four first images after 4, 8 and 16 games was .1488, .0064 and .0069 rad. Earlier table predictions stayed identical under isolated memory during replay. No backward transfer or new table performance is implied.

## Limits and verification

Both dynamics profiles changed gravity, ball and paddle mass, gain, drag, friction, damping and delay. The positive and negative twists had different profiles. The compact wrist pose was fixed with a 124° field of view. Camera rotation remains a confound for the raw blade axis. The first rises with the full fit measured 126, 100, 133 and 144 mm. Minimum simulated blade-to-gripper clearance across 32 trials was 2.49 mm. Physical mounting and clearance remain unverified.

Reconstructed the original table decisions and sensor estimates, checked the fit against batch least squares, reissued every chosen command from public records and verified every trial in a second native world with CAD clearance checks. The video also rechecks the selected camera streams and commands. The spectator highlight is for the viewer. Each case holds its last frame for one second after four seconds of play, with earlier losses held at their terminal frame. Worker CPU time 253.05 seconds excluding film and final scoring.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional native regeneration, slots 0 through 3, changes timing receipts
# .venv/bin/python -m scripts.continual.visual_calibration 0
.venv/bin/python -m scripts.continual.visual_calibration_score
.venv/bin/python -m pytest -q tests/test_visual_calibration.py
# .venv/bin/python -m scripts.continual.visual_calibration_film
```
