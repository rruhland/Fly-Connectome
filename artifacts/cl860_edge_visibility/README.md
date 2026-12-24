# CL860 · Which side of the paddle lost the ball?

[Replay and scoring](../../scripts/continual/edge_visibility.py) · [Offsets, observations and coverage](results.json) · [Tests](../../tests/test_edge_visibility.py)

**Across the paddle was the larger component in 25 of 46 edge misses, including 10 of 13 after runs of at least eight active hits.** Side-camera depth alone cannot explain the losses. On 18 misses the error along the shaft exceeded the 76 mm radius by itself. On 17 others the combined displacement carried the ball beyond the rim while each component remained inside 76 mm.

This is a post hoc diagnostic on the [CL855](../cl855_recall_ends/README.md) simulation. The 46 exits come from eight seeds repeated under different controllers. The 13 longer runs share only three seeds. The cases are dependent and selected for failure. Neither the observation times nor the formulas below were chosen on independent data.

## Reconstructing the exit

Use all 72 completed releases to identify the 46 ending at the edge. Exclude the 26 that settled. Replay the archived preparation and issued references through the assigned [CL854 actuator](../../scripts/continual/recall_plant.cjs). Check all measured readings, every contact and the terminal cause exactly. At the first missed downward crossing of the contact plane, project the [tangent offset](../../scripts/continual/departure.py) into the tilted paddle's instantaneous frame. Here x runs across the face, approximately depth to the external camera. The y axis follows the shaft. The table gives absolute offsets in mm. Across-only and along-only count cases where one coordinate alone exceeded the radius. Neither axis exceeded it simultaneously with the other.

| Longest active run | Exits | Across only | Along only | Diagonal | Larger across | Median x / y |
|---|---:|---:|---:|---:|---:|---:|
| Fewer than eight | 33 | 6 | 17 | 10 | 15 | 25.9 / 76.8 |
| Eight or more | 13 | 5 | 1 | 7 | 10 | 70.7 / 40.2 |
| All | 46 | 11 | 18 | 17 | 25 | 63.5 / 54.3 |

All six exits on 85417 were across-only. All twelve on 85410 and 85413 were along-only. All six on 85401 were diagonal. On 85404, two fell into each category. A displacement at the crossing can reflect launch, earlier impulses and paddle movement. This replay cannot attribute the loss to any one of them.

## What the cameras had delivered

For scoring only, use the last 30 Hz read at least 100 ms before the missed crossing, 101.7–131.7 ms in these cases. All 46 were enabled and 41 had an active pitch readout. Apply the same timing rule to the immediately preceding successful contact. The evaluator knows which read to choose. A running controller would have to estimate that timing.

- **Across.** Take the latest distinct detected wrist ball delivered by that read, with a timestamp at most 85 ms old. Use its horizontal coordinate u and image radius r in pixels. The rough offset is `20 × (u − 239.5) / r` mm, using the nominal ball radius and image midpoint. This ignores camera roll, mounting and perspective changes. The mark is available to the existing detector. The current controller receives an opening drift estimate, without a continuously refreshed wrist coordinate.
- **Along.** Use the public [shaft estimate](../../scripts/continual/shaft_view.py) and a fixed 100 ms projection, `1000 × (y + 0.1 × vy)` mm. Do not impute missing estimates. Hold the projection interval fixed in the timing sensitivity check.

| Minimum lead | Wrist sign correct / available | Wrist MAE mm | Shaft sign correct / available | Shaft MAE mm |
|---|---:|---:|---:|---:|
| 67 ms | 46 / 46 | 13.0 | 41 / 43 | 9.5 |
| 100 ms | 46 / 46 | 13.7 | 38 / 40 | 8.7 |
| 133 ms | 46 / 46 | 14.3 | 34 / 34 | 8.8 |
| 200 ms | 42 / 46 | 18.6 | 12 / 12 | 11.7 |

At 100 ms the opening wrist velocity had the same sign as the terminal across displacement in 23/46 cases and 0/13 long runs. This compares an early velocity with a later position. It does not measure velocity error. Even the updated wrist sign matched 44/46 **preceding successful** contacts. A correct direction alone cannot identify danger.

## Can the larger offset distinguish the last two crossings?

In 34 cases both estimates were available before both crossings. The combined length `hypot(x, y)` was larger before the miss on all 34. Using 76 mm as a threshold flagged only 19 of the 34 misses and also flagged three preceding contacts. Among long runs it flagged four of 12 misses and two preceding contacts. This comparison excludes most successful bounces and all settled flights, so it gives no general false alarm rate.

**Keep 85408 as a counterexample.** Across was larger on all six misses. The wrist sign matched on all six, yet mean absolute across error was 36.1 mm and the combined estimate crossed the threshold on none. A useful next diagnostic would test changes in calibrated wrist position with current shaft evidence at controller-selected times, including earlier mid-run contacts and new seeds. No training, new action, timing change or hardware result.

## Reproduction

Use the [CL855 environment](../cl855_recall_ends/README.md) with Node and the pinned public Desk 65 Git object. From the repository root run the commands below. Replay took 13.07 Python and 4.43 child CPU seconds, 17.50 total excluding tests. The script checks the original hashes. The results retain the two evaluator events and timestamped observations for every exit.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.continual.edge_visibility
python -m pytest -q tests/test_edge_visibility.py
```
