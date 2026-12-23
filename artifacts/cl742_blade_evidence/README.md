# CL742 · The moving paddle is difficult to identify before the second lift

[Protocol](PROTOCOL.md) · [Observer and audit](../../scripts/continual/blade_evidence.py) · [Results](results.json)

**Reject this early visual flag.** With 100 ms left, 70/80 flexible cases already had at least one measured pitch change. The two-frame rule found one flexible case and also flagged one rigid case. Even giving it the true camera age found none at this deadline. This is evidence against relying on a 1 mm visible separation before the second hit in these releases. It does not rule out other optical features, history from earlier movement or a more informative first action.

| Time before earlier second contact | Histories still identical | Median max height gap, mm | Gaps over 1 mm | Nominal false / detected | Age interval false / detected | Known age false / detected |
|---|---:|---:|---:|---:|---:|---:|
| 100 ms | 64 | .126 | 0 | 1 / 1 | 0 / 0 | 0 / 0 |
| 67 ms | 59 | .192 | 2 | 1 / 8 | 0 / 0 | 0 / 4 |
| 33 ms | 59 | .384 | 10 | 9 / 22 | 0 / 0 | 0 / 11 |
| 0 ms | 58 | .629 | 13 | 17 / 34 | 0 / 12 | 0 / 28 |

Use the available external face center at its host timestamp. Estimate height relative to the first five still marks using the supplied 76 mm radius and apparent major radius. Compare with interpolated changes in nominal arm height from quantized pitch joints. After first measured pitch motion, flag when two successive frames exceed the predicted range by over 1 mm. Gaps in face detection break the count. Nominal age is 40 ms. The interval version allows any encoder height in the previous 30–60 ms relative to each mark's receipt. True 40 or 60 ms age is a diagnostic alone. All 17 nominal false flags by contact occurred on the slower setting. The two camera clocks also differ in exposure and illumination.

The paired evaluator compares only prefixes with identical issued commands and simulated joint readings and equal face timestamps. It uses maximum absolute difference in relative observed height through each cutoff. The flag sees only its own stream. The denominator for each flag column is 80 rigid and 80 flexible trajectories at every deadline, including divergent controls and seven missed starts per blade. The 80 pairs come from 16 independent release seeds. CL736 early contributes 24 pairs and CL739 and CL741 together contribute 56. The same missed release appears seven times. Results by seed, condition and camera are saved separately.

In 58 pairs the full joint histories still agreed through the later of the two contacts. On the 51 that activated, median absolute local speed difference was 29.8 mm/s and the maximum was 87.3 mm/s. The active cutoff is 50 mm/s and also requires 45 mm rise. Motion at impact is affected by compliance, crossing time, ball position and tilt. Across all matched prefixes 43 pairs eventually showed a 1 mm difference before command divergence or the end of recording. The median first difference within these 43 came **35 ms after** the earlier second contact.

These are synthetic desk images with CL732 camera changes and CL729 motion disturbance. There is no camera shake compensation, hand motion challenge or real hardware validation here. [CL715](../cl715_visible_settling/README.md) and [CL716](../cl716_settling_switch/README.md) indicate that later observations can still train a response model. Use delayed measured motion on ordinary histories, including misses, and distinguish what is known before and after the first lift.

```sh
python -m scripts.continual.blade_evidence
python -m pytest -q tests/test_blade_evidence.py
```

About .79 Python CPU seconds from saved records.
