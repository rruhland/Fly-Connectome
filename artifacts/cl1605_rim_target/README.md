# CL1605 · A closer target saved two returns and displaced twelve

[Protocol](PROTOCOL.md) · [Movement](../../scripts/continual/rim_target.py) · [Native test](../../scripts/continual/rim_target_native.py) · [Scoring](../../scripts/continual/rim_target_score.py) · [Trials](trials.json.gz) · [Results](results.json) · [Tests](../../tests/test_rim_target.py)

**Keep CL908.** Over all 351 ordinary follow-ups, the original made contact on 315 and returned 289 legally. Among the 36 complete misses the alternatives together added five touches and zero legal returns. The two nominal rescues were already contacts and also recoverable in [CL1593](../cl1593_drive_swap/README.md). Changing pose alone saved both. Changing time alone lowered the measured projected gap the most but saved neither.

## Which movements changed

[CL1597](../cl1597_terminal_lag/README.md) identified a large forecast error in the plane of the blade even at the intended pose. Following the CL919 warning, change every shot whose predicted gap exceeds 55 mm. This changed 100 approaches including 42 prior wins, 25 of them legal at all heights. On the other 251 all roles follow the identical original commands. Four of the 62 original nominal faults were outside this warning group.

At the cue take one differential step in five joint angles and the arrival clock using the learned optical body. Joint corrections cost more within .022 rad of travel limits. Move toward a 40 mm projected gap while preserving depth to first order and penalizing face tilt. Limit the changes to .32 rad per axis and three 60 Hz cycles. Use the new normal to adjust striking rates toward preserving the modeled sum of outgoing vertical and forward velocities. Keep the CL908 bounded motor decoder. This uses an assumed impact relationship, with no action search, future flight input or new teacher.

## Paired native outcomes

Legal and stable totals include unchanged strokes. Stable requires the same motion to win at all three initial heights, nominal and ±1 mm. Gains and losses use the matching original start. Gap columns give projected ball offset in mm at each role's own proposed meeting clock. The first uses intended angles over all 100 warnings. The second uses linearly interpolated measured angles on the 94 where all roles lasted long enough. Six early terminations remain in every outcome total. The gap ignores depth, actual ball position and time of contact. Contacts may affect the joint readings.

| Movement | Contact | Legal | Saved / lost | Stable | Stable gained / lost | Intended / measured gap | Peak separation | Command / velocity variation | Turns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original |315|289|—|264|—|77 / 85|0|2.79 / 22.58|3.83|
| Coupled |313|279|2 / 12|259|2 / 7|66 / 74|.208|3.32 / 24.15|4.67|
| Half step |313|287|2 / 4|259|1 / 6|71 / 80|.128|3.24 / 24.74|4.77|
| Strong tilt penalty |312|280|1 / 10|258|1 / 7|70 / 82|.213|3.32 / 23.76|4.39|
| Weak tilt penalty |315|279|0 / 10|258|1 / 7|62 / 72|.252|3.32 / 24.35|4.71|
| Prefer earlier |312|280|2 / 11|257|1 / 8|64 / 79|.269|3.37 / 24.20|4.47|
| Prefer later |313|287|2 / 4|263|3 / 4|68 / 75|.163|3.20 / 24.02|4.63|
| Fixed clock |313|284|1 / 6|258|1 / 7|72 / 81|.147|3.19 / 24.29|4.49|
| Unchanged drive |314|274|2 / 17|259|2 / 7|66 / 74|.196|2.94 / 22.61|4.46|
| Pose alone |312|279|2 / 12|260|2 / 6|74 / 86|.194|2.92 / 22.58|4.13|
| Clock alone |316|286|0 / 3|263|0 / 1|68 / 68|.025|2.79 / 22.78|4.60|
| Drive alone |313|283|0 / 6|261|0 / 3|77 / 88|.066|3.25 / 25.14|4.71|
| Opposite step |297|272|0 / 17|257|0 / 7|98 / 101|.259|3.12 / 22.54|3.35|

Motion columns compare common nominal prefixes on the 100 warnings. Peak separation is median maximum Euclidean joint difference from original in radians. Variation sums absolute changes over the five joints, averaged over cases. Turns count measured reversals with both increments above .001 rad in magnitude.

- CL909 had no legal alternative on any of 20 nominal faults.
- CL914 had one of 21, the third stroke on 13998. Every alternative still failed +1 mm. With those two panels combined, practice failed the required two rescues including one stable. No advantage selector was fitted.
- CL1102 had one of 21, the third stroke on 9579. This one became stable but already won both perturbations under the original.

The coupled public decision on warnings took median 1.70 ms, p99 5.80 and maximum 7.40. Timing excludes camera and actuation. Native grade and independent tape replay agreed for all roles at all heights. Non-warning cases were run twice per height with identical results. Individual historical opportunities cannot establish active rally scores. [CL1609](../cl1609_split_pace/README.md) intervenes at the earlier inward packet.

## Reproduce

Use a disposable checkout with generated outputs absent. Recorded CPU through native evaluation was 194.67 seconds and scoring after imports was 2.59. The first scoring attempt assumed complete joint measurements. The final script handles missing measurements as described above without reissuing interventions.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 2 .venv/bin/python -m scripts.continual.rim_target_native
taskset -c 2 .venv/bin/python -m scripts.continual.rim_target_score
taskset -c 2 .venv/bin/python -m pytest -q tests/test_rim_target.py
```
