# CL1007 · Much of the effect came from remembering additional views

[Protocol](PROTOCOL.md) · [Visual control](../../scripts/continual/view_control.py) · [Two comparisons](../../scripts/continual/view_control_score.py) · [Results](results.json)

**Twenty-two pairs with measured labels vs 20 when storing pre-drop estimates.** The difference shrank from six in [CL1006](../cl1006_camera_carry/README.md) to two with this stronger control, below the required three. The control still uses the presence of usable optical feedback for admission. The comparison isolates its numerical content. Independent review by learning_audit968 proposed the control before inspecting results.

| On 36 later attempts | Pairs | Through fourth | Active hits | Repeat pairs / 20 | Missed |
|---|---:|---:|---:|---:|---:|
| Store observed flight correction | 22 | 16 | 90 | 15 | 5 |
| Store pre-drop estimate | 20 | 11 | 82 | 14 | 5 |

Both controllers start with identical calibration and run their own physical sessions. Match every public history through the first different command, at 100602, 100615, 100624 and 100635. No immediate difference in pair awards at those four decisions. Four gains and two losses later. Removing the best session left one extra pair. Removing the best gain in hits left four extra. Over 41.33 matched active seconds, measured turns/s were 15.07 vs 14.81, rapid turns/s 2.42 vs 2.20, median jerk/speed 751 vs 722. Three vs five blade flags after preparation. No new misses or starts on the held descents.

Separately replay the first controller's exact observations with updated values replaced by the visual control's own estimates. Assert admission and retrieval source match at every step. The two estimates changed the quantized posture on 30/36 later releases. Compare the signed sum of actual grip tilt and requested pitch using evaluator labels. These are request errors before observing the resulting motion.

| Factual inputs | Cases | Mean absolute error measured / visual | Mean signed error measured / visual |
|---|---:|---:|---:|
| Later | 36 | .71° / .86° | −.10° / −.21° |
| Immediately repeated | 20 | .49° / .84° | −.06° / −.22° |
| Grip changed | 8 | .45° / .44° | .06° / .00° |
| Wrist changed | 8 | 1.54° / 1.32° | −.38° / −.41° |
| Source failed to make a pair | 10 | .34° / 1.28° | −.03° / −.64° |

Errors decreased most when recalling an unsuccessful experience, a selected subset. [CL1011](../cl1011_recalled_lesson/README.md) tests the individual correction with the same past action history.

Use CL1006 dependencies. Run `python -m scripts.continual.native_batch view_control 0 1 2 3` and `python -m scripts.continual.view_control_score`. Recorded Python CPU 249.07 s excluding Node.
