# CL1659 · The new opening displaced three prior wins

**Keep the existing player.** The [CL1655](../cl1655_return_curve/README.md) movement through the opening strike and back to the starting reference earned 37 of 42 second returns on other starts, down from 40. It kept all opening awards. The previous two contact faults became complete misses. Three formerly successful shots failed. Fewer rapid measured turns survived this test.

[Protocol](PROTOCOL.md) · [Frozen readout](../../scripts/continual/return_curve.py) · [Active simulation](../../scripts/continual/curve_retention.py) · [Scoring](../../scripts/continual/curve_retention_score.py) · [Landing map](../../scripts/continual/curve_retention_plot.py) · [Tapes](trials.json.gz) · [Results](results.json) · [Tests](../../tests/test_curve_retention.py) · [Hashes](files.sha256)

## Retention

Use all 42 historical openings from [CL1650](../cl1650_pan_transfer/README.md), excluding all six CL1655 openings. Restore each player's optical memory from the original preceding games. Start from launch with TT2260 and active camera feedback. Only the first stroke and its recovery are changed. The next cue still triggers the ordinary CL909 motor. Score the serve at zero and stop after the second arm award or point termination. The original draw was fixed in each matched comparison. All 42 opponent replies remained legal on the first choice, with the same shot family. The landing moved every time, by a median 102 mm. The largest difference in the measured five-axis pose at the next cue was 0.0000061 rad in norm.

| Second returns | Starts | Original contacts | Coupled contacts | Original legal | Coupled legal | Lost wins |
|---|---:|---:|---:|---:|---:|---|
| CL914 carry prior | 21 | 21 | 19 | 20 | 18 | 10309, 8139 |
| CL1102 original prior | 21 | 21 | 20 | 20 | 19 | 11577 |

The 10309 reply landed only 24 mm from the original and was missed completely. The 8139 and 11577 replies moved 122 and 120 mm and both failed after contact. Each loss had more than four inward readings at both second cues. That excluded the short-history optical revision from those actions. The original contact faults on 12364 and 6285 had four and three readings. Their changed replies landed 389 and 405 mm away, now with five and six readings.

## Why the original selection matters

![Opponent landings for all 48 original draws](landings.svg)

For this exploratory comparison keep the original opponent draw once per opening, dropping all six alternative draws from CL1655. Opening selection had concentrated **all six** complete misses in that pilot. The apparent gain on the original draws there was five of six. The remainder had just two faults available to recover and 40 prior wins to protect.

| Original draws | Original legal | Coupled legal | Kept | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| CL914 | 20 | 21 | 18 | 3 | 2 |
| CL1102 | 20 | 21 | 19 | 2 | 1 |
| Total | 40 | 42 | 37 | 5 | 3 |

As a descriptive check, placing 21 successes uniformly across each panel's 24 starts would cover 3.5 of its four original losses on average. That is seven across both panels, against the observed five. The raw number of repairs in a failure-selected panel gives little evidence of targeting the harder cases. This calculation makes no independence claim and gives no policy. The two extra returns on 48 draws leave open the effect on whole rallies or unfamiliar starts.

## Motion and verification

Like CL1655, average matched windows from one read before the first cue to just before the earlier second cue. Across five joints a turn requires opposite adjacent increments both above .001 in magnitude. A rapid turn follows another on that axis within three reads. The simulated arm moved more slowly. These figures do not establish speed-matched physical smoothness.

| Mean per opening | Original | Coupled |
|---|---:|---:|
| Command variation | 10.50 | 4.92 |
| Command turns | 1.74 | 4.64 |
| Velocity variation, rad/s | 57.59 | 28.09 |
| Measured turns | 15.76 | 3.43 |
| Rapid measured turns | 6.98 | .40 |
| Measured RMS speed, rad/s | .847 | .719 |
| Measured RMS jerk / speed, s⁻² | 1,386 | 573 |

Total rapid measured turns fell from 293 to 17. No rapid command turns occurred. The unchanged position limits projected 25 elbow paths and 11 shoulder paths on 25 starts overall. The largest excursion before projection was .00609 rad. No fallback fired. The original inputs through the first cue and commands before that cue matched on every start. All 42 new first movements were reconstructed from the original public forecasts and CL908 donors. Independent tape reissue within budget reproduced the native event digest and five-axis encoder history on 26, including all three changed awards. The remaining 16 ties have only the original active runs and offline checks.

The intervention changes an acquired motor. It offers no isolated evidence for online adaptation. Both players retained their existing optical updates within each start. These repeated development histories do not establish qualification, deployment readiness or a full-game score. A useful next test would distinguish a generally easier outgoing flight from a gain that requires selecting a motion using evidence available before the opening strike.

## Reproduction

Run at the repository root. Keep CL1655 intact. For regeneration use a disposable checkout without the CL1659 trials, results and SVG. The native run including setup, 26 reissues and shutdown used 291.07 CPU seconds. Final scoring used 1.73, plot generation .28 and five tests 2.59. Two preliminary scoring checks used 1.35 and 2.10. Total timed work was 299.12 CPU seconds excluding brief inspection, SVG preview and hashing.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1659_curve_retention/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_curve_retention.py
# Regeneration only
taskset -c 3 .venv/bin/python -m scripts.continual.curve_retention
taskset -c 3 .venv/bin/python -m scripts.continual.curve_retention_score
taskset -c 3 .venv/bin/python -m scripts.continual.curve_retention_plot
```
