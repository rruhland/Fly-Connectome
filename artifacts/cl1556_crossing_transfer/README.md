# CL1556 · Four further stable saves in 140 isolated opportunities

Apply the [CL1552](../cl1552_crossing_edit/README.md) center correction unchanged. On the later CL488 shots it rescued two original faults at all three heights, with two more on CL523. It displaced **no earlier wins** at any height. Eight of 35 edits were on nominal wins. The opposite edit rescued no nominal faults and lost two nominal wins. The five original CL523 opening failures persisted.

[Protocol](PROTOCOL.md) · [Reissue](../../scripts/continual/crossing_transfer.py) · [Evidence](trials.json.gz) · [Scoring](../../scripts/continual/crossing_edit_score.py) · [Results](results.json) · [Tests](../../tests/test_crossing_transfer.py)

| Development group | Opportunities | Edits | Unchanged nominal / stable | Toward | Opposite |
|---|---:|---:|---:|---:|---:|
| CL488 third and later | 74 | 17 | 53 / 48 | 55 / 51 | 51 / 47 |
| CL523 openings | 24 | 1 | 19 / 19 | 19 / 19 | 19 / 18 |
| CL523 later | 42 | 17 | 23 / 21 | 25 / 23 | 23 / 21 |

Stable requires legal at nominal and ±1 mm incoming height. CL488 8941 and 4860 and CL523 3847 and 4082 changed from nominal losses to stable wins. 4099 also regained its −1 mm win. Of four nominal saves, 4860 and 3847 had missed the racket and now contacted. On 8941 the projected crossing distance actually increased 107.7 to 109.5 mm. Changes in direction, timing, speed and optical error prevent attribution to centering alone. The concern matters because the predictor can flag prior wins too.

## Could the arm issue the change in time?

Reconstruct the whole direct movement separately from the cue choice, prior gain, inward count and first five public camera packets. The model-based intervention uses forward projections, so remains an assisted diagnostic. All 140 plans and the original 24 pilot plans matched the historical reissue. Fifteen incorporated a revision. The first eligible decision was read seven, the first changed rate read eight, both after the last possible revision on read four. None of 38 active edits including the pilot overlapped original recovery. Native termination could truncate a pulse, as on 3266. Future public outcomes are used only for scoring. Four transfers had no predicted face crossing and kept their original actions.

The two cuts on 3266 and 9815 ended before the shared forecast crossing. An initial diagnostic stopped on an assertion requiring a measured value there. Keep those values missing and retain both trials in every outcome total. The scoring rerun performed 630 original and changed native trials including independent replay. Unchanged decisions used a single trial per height. Saved prefix inputs and rates allow independent checks of every decision.

## Movement and limits

On 35 edited nominal opportunities, sum absolute changes over all five joints and each shortest shared measured interval. Command variation increased from 123.44 to 143.71. Measured velocity variation rose from 854.40 to 929.79 rad/s. Travel rose from 106.56 to 108.87 rad. Median reference offset at the last common issued step was .084 rad, maximum .212 rad. Recovery may change. This passes the protocol to try complete games. CL488 shares histories with the first pilot. CL523 uses another development roster with the same assisted camera and recovery. No new rally median, qualification or advantage from online learning.

## Reproduce

Use the committed upstream files. The native writer requires a disposable checkout with the output absent. Final capture CPU 56.20 seconds. The initial stopped run consumed 35.34 including imports. Scoring CPU .11.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 3 .venv/bin/python -m scripts.continual.crossing_transfer
taskset -c 3 .venv/bin/python -m scripts.continual.crossing_edit_score --transfer
taskset -c 3 .venv/bin/python -m pytest -q tests/test_crossing_transfer.py
```
