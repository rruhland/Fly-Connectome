# CL768 · Flexible motion looks like an older image

[Protocol](PROTOCOL.md) · [Estimator and scoring](../../scripts/continual/image_clock.py) · [Results and per-trace records](results.json) · [Tests](../../tests/test_image_clock.py)

**Stop this estimator.** At 167 ms before the third contact, mean absolute age error was 5.77 ms with the four table response filters and 5.58 ms assuming a rigid arm. Relative to that simple model the filters improved 25 histories and worsened 23. They helped on flex by 1.86 ms and hurt on rigid by 2.23 ms. Dropping the most favorable release left a 0.71 ms disadvantage. Neither the required 10% improvement nor a gain on each blade held.

The motion did carry information. Against the frozen 50 ms estimate and against the broken association, the filters helped on 36 histories and hurt on 12 in each comparison. Mean gains were 4.23 and 4.85 ms and stayed above 3.7 ms after any one release was omitted. This evidence arrived late for the second strike.

## Age from the side view

The primary comparison uses the 48 [CL762 histories](../cl762_rebound_switch/README.md). Each cell gives mean absolute error in ms with the number of estimates within 5 ms in parentheses. All cutoffs use the latest controller read at or before the deadline. The final read is index 59, at 1.967 seconds from release. The frozen estimate always scored 10.00 ms with zero within 5 ms.

| Read cutoff | Four responses | Simple rigid | Broken |
|---|---:|---:|---:|
| 167 ms before second | 10.06 (0) | 10.06 (0) | 10.00 (0) |
| 100 ms before second | 9.94 (2) | 10.05 (4) | 10.00 (0) |
| 167 ms before third | 5.77 (27) | 5.58 (35) | 10.62 (14) |
| 100 ms before third | 5.51 (28) | 5.30 (36) | 10.53 (15) |
| Last read | 4.70 (35) | 5.00 (36) | 11.45 (18) |

Breaking down the third contact result shows how a flexible blade can mimic an older image. On the 40 ms camera with flex the estimator returned a mean of 54.56 ms. By the last read error in this group rose to 17.94 ms and all 12 still missed the 5 ms tolerance. The broken association happened to favor the faster setting. It failed on the slower one.

| Condition 167 ms before third | Histories | Four responses | Simple rigid | Broken |
|---|---:|---:|---:|---:|
| 40 ms rigid | 12 | 1.04 (12) | 2.17 (11) | 8.56 (6) |
| 40 ms flex | 12 | 14.56 (0) | 19.15 (0) | 4.04 (8) |
| 60 ms rigid | 12 | 6.29 (3) | 0.71 (12) | 13.64 (0) |
| 60 ms flex | 12 | 1.18 (12) | 0.30 (12) | 16.24 (0) |
| Negative settling | 16 | 5.11 (10) | 5.68 (11) | 12.34 (4) |
| Zero settling | 16 | 6.05 (8) | 5.66 (12) | 8.48 (8) |
| Positive settling | 16 | 6.14 (9) | 5.41 (12) | 11.04 (2) |

The twelve release seeds repeat across both blades and both laws. Six seeds use each camera. The [two settings](../../scripts/continual/drift_views.py) combine 40 vs 60 ms age with 31 vs 46 ms shutter and .92 vs .84 gain. Settling sign specifies the assigned recurring disturbance rule, which depends on the arm's prior motion. Actual reversals can occur after a cutoff. These data cannot isolate age, blur or illumination. The [CL759](../cl759_tool_prior/README.md) and [CL761](../cl761_common_lift/README.md) checks use the same releases with eight earlier motor variants, 24 traces each. At the primary deadline the filters ranged from 5.47 to 6.67 ms versus 5.66 to 6.57 ms for simple rigid. Individual panels are saved in the results.

## What if the midpoint were known?

Hold the [CL764](../cl764_early_rise/README.md) optical velocities and crossing calculation fixed. Replace only the one-frame timestamp offset by the age available at that read or the exact midpoint in scoring. The latter moved the already early first forecast earlier. Even the second forecast lost precision. Recovering midpoint age alone offers no direct fix for a mixed descent and ascent measurement, blur, or an assumed fixed crossing height.

| Forecast | Valid | Median lead ms | ≥100 / ≥167 ms | Original median absolute error ms | Frozen 50 ms | Estimated | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| First positive velocity | 47/48 | 152 | 39 / 17 | 67.89 | 84.56 | 85.22 | 74.99 |
| Two positive velocities | 48/48 | 118 | 33 / 4 | 7.05 | 12.74 | 11.48 | 10.10 |

## Information boundary and reproduction

At 30 Hz receive integer encoder counts relative to Ready and delivered side-view face detections. The detector's host receipt stamp precedes the read by at least 9 ms. Age runs from exposure midpoint to receipt. Assume equal prior weights on the two candidate ages. Use the [CL743](../../scripts/continual/face_response.cjs) Ready height derivative and convert vertical pixel displacement to mm with a supplied 76 mm radius and the median apparent radius of the first five marks. No correction for camera roll or lens geometry. Ignore missing marks and clear the two-interval displacement history on a miss or a gap over 85 ms.

Interpolate encoder height at each putative exposure time and add the dot product of eight successive height changes with each fixed [CL758 table response](../cl758_table_tool/README.md). Those filters required extra simulated tool experience. Compare predicted and observed displacements over two mark intervals. Discount previous cost by .98 and add half the squared error scaled by 1.5 mm and capped at four scale units before squaring. Weight each hypothesis by the exponential of negative cost and average age across hypotheses. Overlapping windows make this a heuristic estimate. The simple control omits the filters, the broken control shifts encoder history back four reads, and frozen keeps the midpoint of the candidates. All models reset on every drop.

No environment labels, contact times, ball observations or later frames enter age estimation. The evaluator selects deadlines and scores the archived CL764 predictions after all age estimates are committed. No changed commands, contact gains, cross-drop learning or physical readiness are established. A useful next measurement would track a rigid link in the same side view independently of blade displacement during matched changes of age and shutter.

Use the CL762 environment. Approximately 1.54 Python CPU seconds for the evaluation.

```sh
python -m scripts.continual.image_clock
python -m pytest -q tests/test_image_clock.py
```
