# CL100 · A relative wrist cue survived table switches and failed at first drop

[Protocol](PROTOCOL.md) · [Image feature and replay](../../scripts/continual/handle.py) · [Results](results.json)

**All 16 table decisions matched the true direction in every CL099 camera schedule after prior table experience. Only one of four first-drop decisions matched.** Stop before attributing a single bounce to this cue. No segmentation adjustment.

The wrist camera looks down the handle. Compare the long axis of the red blade to a perpendicular to the direction of the brown handle. Compute this angle in the plane tangent to the visible blade center, weighting individual pixel rays by their solid angle. Store the angle with a direction measured from a subsequent visible impact. The warm version begins with 14 usable CL087 examples. Select the closest angle, using the CL088 within-game reset policy if there is no available match. Warm and cold update on chosen outcomes after each complete game. These are known CL088 trajectories reselected with the original and shifted images. None of the five schedules adds a new game.

| Memory | Correct on original | Original returns / zeros | Forward | Back | Forward then return | Back then return |
|---|---:|---:|---:|---:|---:|---:|
| Warm |16|20 / 3|20 / 3|20 / 3|20 / 3|20 / 3|
| Frozen |16|20 / 3|20 / 3|20 / 3|20 / 3|20 / 3|
| Cold |14|19 / 4|19 / 4|19 / 4|19 / 4|19 / 4|
| Cold wins |7|11 / 10|11 / 10|11 / 10|11 / 10|11 / 10|
| Cold faults |13|18 / 4|18 / 4|18 / 4|18 / 4|18 / 4|
| Cold reversed |1|3 / 13|3 / 13|3 / 13|3 / 13|3 / 13|
| Warm blade axis alone |15|19 / 4|19 / 4|19 / 4|19 / 4|19 / 4|
| Warm angular area |16|20 / 3|19 / 4|14 / 5|15 / 6|16 / 4|

The cold player learned a positive correction on its first win, used that incorrect direction on its second opening, then learned the opposite sign from the failed shot. It had both entries for the third shot. Withholding faults hurt sharply. The gap over faults-only was one return, with no fewer zeros. Warm and frozen tied. Thus the table result supports a better cue and the reliance on feedback for cold acquisition. It leaves no demonstrated behavioral gain from continuing to write after the warm start. [CL101](../cl101_grip_recall/README.md) reserves a new comparison.

**The change of scenery matters.** On the four archived [CL086](../cl086_table_drop/README.md) first images the inferred directions were negative, negative, negative and positive. The actual directions were positive, negative, positive and negative. The largest brown connected component was a floor region touching the right edge on every image. The camera saw the handle, but the measurement used the wrong object. Differences between the tabletop and first drop extend beyond the tested camera perturbations. The photos alone left recall unchanged. The simulation controller did not execute new drops. Cost 2.21 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.handle
.venv/bin/python -m pytest -q tests/test_handle.py
```
