# CL1593 · Three rescues came from exchanging striking rates alone

[Protocol](PROTOCOL.md) · [Movement](../../scripts/continual/drive_swap.py) · [Native trials](../../scripts/continual/drive_swap_native.py) · [Scoring](../../scripts/continual/drive_swap_score.py) · [Results](results.json) · [Evidence](trials.json.gz) · [Tests](../../tests/test_drive_swap.py)

**Retain CL908.** Choosing the best response after seeing each outcome could rescue only three of the 62 original faults. All three had already made contact. None of the 36 complete misses became legal. Two newly legal shots survived at nominal and both ±1 mm heights, but using that response throughout displaced 67 nominal and 99 previously stable wins.

Use three existing banks with the same 2,216 optical keys. [CL908](../cl908_intercept_memory/README.md) practiced a stock response, [CL1493](../cl1493_interactive_credit/README.md) a weaker rebound and [CL1498](../cl1498_impact_speed/README.md) a weaker rebound with broader terminal joint rates. For each ordinary follow-up, retrieve with the same public forecast at the original movement cue. Take the intended displacement and meeting time from the first bank and the final five joint rates from the second. Recompute approach rates to preserve the intended endpoint. Use the original direct decoder with bounds and no extra delay. The simulated arm and paddle stayed at stock throughout. No new practice teacher, projected movement search or outcome in the actor.

## Matched native results

All 351 original opportunities, including wins, received all nine movements. Stable means legal at all three heights. Changes are against the original by individual approach. Motion columns average sums of absolute changes over five joints on common nominal prefixes. The peak difference is the median maximum Euclidean joint separation anywhere on the measured prefix in radians.

| Reach / strike bank | Contact | Legal | Saved / lost | Stable | Stable gained / lost | Command variation | Velocity variation | Peak joint difference |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 908 / 908 | 315 | 289 | — | 264 | — | 2.75 | 22.95 | 0 |
| 908 / 1493 | 314 | 270 | 1 / 20 | 230 | 1 / 35 | 3.88 | 30.34 | .123 |
| 908 / 1498 | 291 | 224 | 2 / 67 | 168 | 3 / 99 | 4.13 | 28.61 | .159 |
| 1493 / 908 | 296 | 256 | 0 / 33 | 208 | 3 / 59 | 2.73 | 21.99 | .175 |
| 1493 / 1493 | 293 | 240 | 0 / 49 | 175 | 3 / 92 | 3.86 | 30.76 | .236 |
| 1493 / 1498 | 262 | 186 | 0 / 103 | 117 | 1 / 148 | 4.11 | 28.36 | .279 |
| 1498 / 908 | 305 | 277 | 0 / 12 | 239 | 3 / 28 | 2.82 | 24.10 | .163 |
| 1498 / 1493 | 304 | 255 | 0 / 34 | 200 | 1 / 65 | 3.96 | 31.09 | .211 |
| 1498 / 1498 | 282 | 213 | 0 / 76 | 156 | 1 / 109 | 4.19 | 30.09 | .261 |

Every alternative changed the first issued rate on every approach. There were 158 unanimous legal awards, 59 unanimous nominal failures and 33 failures with no contact under any action. Contact was restored three times without a single additional legal return on those three misses.

- CL909 practice had 141 approaches and 20 nominal faults, none rescued. On every paired example every alternative's award was at most the original award. Any nonnegative local average of those paired differences is also nonpositive. There is no positive advantage to learn here. The registered requirement failed, so no selector was fitted.
- CL914 had 101 approaches and 21 faults. CL1498 terminal rates retained the original reach and saved the third stroke of 10835 at all heights. The original failed all three. CL1493 rates saved the third stroke of 13998 only at nominal height.
- CL1102 had 109 approaches and 21 faults. CL1498 rates saved the third stroke of 9579 at all heights, where the original already returned both perturbations. The later panels were reserved for transfer. Their successes cannot train the proposed comparison after the fact.

## What actually moved

A [secondary measurement](../../scripts/continual/drive_swap_delivery.py) evaluated both successful families on all 351 approaches at the original forecast meeting time. Median commanded joint-reference separation from original was below 10⁻¹⁵ rad for both. Median measured pose separation was .058 rad with CL1493 rates and .128 rad with CL1498. For the two stable rescues it was .067 and .121 rad. The commanded differences on those two shots were below 10⁻¹⁵ and .00019 rad, respectively. Exchanging striking rates also changed the achieved pose. These [measurements](delivery.json) do not isolate the effect of speed alone. Contact near that clock can affect joint readings.

Single-action retrieval, including the decoder and cycling over the nine conditions, took median .66 ms and p99 3.97 ms. No measured call exceeded 16.67 ms. The calculation excludes the camera and actuation. [CL1597](../cl1597_terminal_lag/README.md) tests direct compensation for delivered joint errors. No hardware or end-to-end performance claim.

## Reproduce

Use original development archives. Regenerate native evidence in a disposable checkout without generated trials. All 9,477 interventions passed independent native tape reissue over a common 72-read window with zero command after 46. Original issued rates through recovery, contact and nominal awards matched their game records. Recorded CPU was 345.01 seconds through evaluation, 2.22 for scoring and 1.90 for the secondary measurement, excluding final file compression and process overhead.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 2 .venv/bin/python -m scripts.continual.drive_swap_native
taskset -c 2 .venv/bin/python -m scripts.continual.drive_swap_score
taskset -c 2 .venv/bin/python -m scripts.continual.drive_swap_delivery
taskset -c 2 .venv/bin/python -m pytest -q tests/test_drive_swap.py
```
