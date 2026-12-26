# CL1552 · A center correction rescued one second shot at three heights

**12507 changed from a contacted fault to a legal return at nominal and ±1 mm.** The reversed change missed. Every earlier win was preserved because the [CL1548](../cl1548_blade_error/README.md) detector changed only three previous losses. The remaining two misses persisted. These are matched development decisions after inspecting the original failures. [CL1556](../cl1556_crossing_transfer/README.md) tests the same action on later opportunities and a different roster.

[Protocol](PROTOCOL.md) · [Model-based correction](../../scripts/continual/crossing_edit.py) · [Native reissue](../../scripts/continual/crossing_edit_native.py) · [Trials](trials.json.gz) · [Scoring](../../scripts/continual/crossing_edit_score.py) · [Results](results.json) · [Tests](../../tests/test_crossing_edit.py)

## What changed

Twelve reads before rounded arrival, predict the face crossing with the current motor plan. Use the last two encoder readings, current reference, original cue forecast and frozen CL1539 response. When the predicted miss exceeds 76 mm, request 70% of the transverse error up to 100 mm. Linearize one smooth nine-read correction per joint, then solve once for the five amplitudes. Scale residuals by 12 mm for position, .04 for normal components and .12 m/s for signed drive. Clamp the amplitudes at ±.32 and rates at ±.8. Preserve the earlier optical revision, limits and all subsequent original rates. The learned response projects 16 reads under the current plan and ten signed perturbations. Three further trajectories report the result. This is an assisted simulation diagnostic. Keep it outside the intended direct policy. Only public input enters the solve.

| Movement | Nominal | −1 mm | +1 mm | All three | Nominal contacts |
|---|---:|---:|---:|---:|---:|
| Unchanged | 21 | 17 | 20 | 16 | 22 |
| Toward | 22 | 18 | 21 | 17 | 22 |
| Opposite | 21 | 17 | 20 | 16 | 21 |

Independent tape reissue verified all 216 native trials. Original nominal and both height scores agreed with CL1543 for all 24 opportunities. One forecast had no detected crossing and retained the original motion.

## Where the blade moved

The first three columns use the observed encoder path of each branch at its own estimated crossing with the original forecast. The final columns compare with the original at the same public time, the initially predicted crossing. Positions are in millimeters.

| Shot | Original miss | Toward | Opposite | Center change toward (x, y, z) | Normal change | Drive change |
|---|---:|---:|---:|---|---:|---:|
| 12507 | 104.6 | 72.7 | 116.5 | −22, −15, −35 | 3.78° | +.005 m/s |
| 13492 | 171.1 | 150.5 | 177.2 | −33, −10, −25 | 2.38° | −.172 m/s |
| 7278 | 152.6 | 140.2 | 164.6 | +11, −6, −23 | 3.94° | −.009 m/s |

For 12507 the main edit reduced the second joint command. Both center and orientation changed. This intervention establishes that the stroke could be repaired from the existing preparation. It does not isolate the effect of centering alone. On 13492 moving left also moved the blade down, away from the ball vertically. On 7278 the correction lowered the blade but moved it farther right. Both remained far outside the nominal radius.

Motion cost increased. Sum absolute changes over all five joints on each edited nominal trial through its shortest shared measured interval. Command variation went from 11.93 to 13.07, measured velocity variation from 67.21 to 75.40 rad/s while total travel fell from 12.92 to 12.80 rad. Final shared reference offsets were .073 to .127 rad. No evidence of smoother movement, subsequent recovery, online learning or full rally gains.

## Reproduce

Use the pinned archive for scoring. Regenerate native files only in a disposable checkout with the original upstream evidence and protocol. The writer uses exclusive creation. Native CPU 32.74 seconds including compiler children. Scoring under one CPU second.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 3 .venv/bin/python -m scripts.continual.crossing_edit_native
taskset -c 3 .venv/bin/python -m scripts.continual.crossing_edit_score
taskset -c 3 .venv/bin/python -m pytest -q tests/test_crossing_edit.py
```
