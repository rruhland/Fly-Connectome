# CL1543 · Changing signed drive in the last four commands

**The short edit delivered the requested direction in every nominal pair. It saved no returns.** Thirteen of 24 pairs met the minimum change in both directions while holding loft and center within tolerance. Positive edits preserved the same 21 nominal and 16 stable returns. Reversing the adjustment lost two nominal returns. Keep this motion test. Reject automatic extra drive as a playing improvement.

[Protocol](PROTOCOL.md) · [Edit](../../scripts/continual/local_drive_play.py) · [Native trials](../../scripts/continual/local_drive_native.py) · [Tapes and observations](trials.json.gz) · [Scoring](../../scripts/continual/local_drive_play_score.py) · [Results](results.json) · [Tests](../../tests/test_local_drive_play.py)

## What changed

Freeze the [CL1539](../cl1539_local_drive/README.md) acceleration table from CL632 games 12–23. On [CL488](../cl488_fresh_revision/README.md) take one second opportunity per launch. All 24 opening strokes succeeded. Launch fingerprints, IDs, launch seeds and reply seeds were disjoint from all of CL486. These development starts retain the assisted rolling motor and early optical revision.

Four reads before rounded forecast arrival, use the last two encoder readings, current reference, incoming forecast and original upcoming commands. Pass bounded rate differences through the acquired response and learned rotary geometry. One regularized solve aims for +.10 m/s at the forecast ball on both final reads with little change of loft or center. Apply the edit or its negative within the original limits. No simulator feedback or search enters the calculation. The branch then resumes the same rates. The changed reference persists, with median residual norm .0065 rad and maximum .0161 rad at the last common issued step. Recovery and the following stroke remain untested.

## Predicted and delivered motion

Measure signed point speed from adjacent learned poses including rotation. Require at least .05 m/s mean in the requested direction, absolute loft change at most .5° and 3D center shift at most 3 mm on both reads. These are public forecast times. They may include contact and do not measure the speed at the physical collision.

| Nominal, 24 pairs | Predicted + | Measured + | Predicted − | Measured − |
|---|---:|---:|---:|---:|
| Median change (m/s) | .0755 | .0629 | −.0825 | −.0834 |
| Median larger loft change (°) | .108 | .233 | .099 | .140 |
| Median larger center shift (mm) | 1.44 | 2.20 | 1.70 | 1.78 |
| Correct sign | 24 | 24 | 24 | 24 |
| Enough speed | 20 | 18 | 24 | 21 |
| All three conditions | 20 | 15 | 24 | 19 |

Twenty pairs were predicted to meet both signs, thirteen delivered. Of the 20 predicted positive successes, 14 delivered. Three approaches had at least one stride of positive shoulder lag at the decision. Two met both signs. Evidence on severe lag remains sparse.

## What happened to returns

Repeat every choice at the original height and ±1 mm from the same cue. The independent tape evaluator verified all 216 native trials. Stable means legal at all three heights.

| Choice | Nominal | −1 mm | +1 mm | Stable | New / displaced stable |
|---|---:|---:|---:|---:|---:|
| Unchanged | 21 | 17 | 20 | 16 | 0 / 0 |
| Positive | 21 | 17 | 20 | 16 | 0 / 0 |
| Positive only on predicted success | 21 | 17 | 20 | 16 | 0 / 0 |
| Negative | 19 | 19 | 19 | 16 | 1 / 1 |

The protocol miscounted four original second-shot faults. The original game lengths and native reissue confirm **three**, with the same fixed set of 24 second opportunities. Neither sign rescued any of the three at any height. Two, 7278 and 13492, still missed the paddle. The third, 12507, still failed after contact. An exploratory check of the unchanged public camera packets and learned blade poses estimates transverse offsets of 168, 203 and 95 mm respectively at the interpolated face crossing. For 12507 the packet six reads after rounded arrival still showed −2.24 m/s along the table. Offsets are estimates. Millimeter-scale center changes gave little opportunity to repair placement on these shots. Check placement and timing alongside drive before another active test. This is isolated motor delivery, without online adaptation or a complete rally claim.

## Reproduce

Run in the project environment with native dependencies from the repository root. The native writer creates the trial file exclusively, so use a clean output directory containing the protocol for a new native run. The scorer and tests work directly on the saved archive. Native trials used 33.93 CPU seconds including compiler children. Scoring used 1.19, total 35.13 on core 3.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 3 .venv/bin/python -m scripts.continual.local_drive_native
taskset -c 3 .venv/bin/python -m scripts.continual.local_drive_play_score
taskset -c 3 .venv/bin/python -m pytest -q tests/test_local_drive_play.py
```
