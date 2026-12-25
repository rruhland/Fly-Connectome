# CL1004 · Learning how to move to make a camera measurement

[Protocol](PROTOCOL.md) · [Movement and scoring](../../scripts/continual/motion_axes.py) · [Results](results.json)

**Eighteen of 24 new setups within one degree.** Both prespecified checks narrowly failed. Worst error 2.00053° and mean error 9.2% below the opposing movement, short of 10%. The [first-play comparison](../cl1005_motion_start/README.md) keeps both motions.

Use the 48 public displacements from [CL1003](../cl1003_stroke_view/README.md). Orient each image displacement relative to the initial face and normalize by apparent radius. Fit a linear map from five encoder displacements to the two visual displacements. No camera or tilt labels enter this fit. Its two singular directions, rounded to encoder counts, were (−7, −30, −28, −18, −1) and (21, −30, 13, 22, 5). The comparison uses the first and its negative, or permutes the joint assignments of both learned directions. All use the same cubic interpolation, hold schedule, observation budget and CL1003 geometry readout. The motions are learned once before testing and held fixed. These are controlled empty-space movements with an assumed clear path.

| Estimate | Mean error | Within 1° | Above 2° | Shifted / wide mean error |
|---|---:|---:|---:|---:|
| Assume level | 1.332° | 10 | 8 | 1.286° / 1.379° |
| First image | 1.216° | 11 | 4 | 1.343° / 1.089° |
| First displacement | .820° | 14 | 1 | .881° / .759° |
| Second displacement from rest | .839° | 17 | 3 | .949° / .729° |
| Both learned directions | .702° | 18 | 1 | .778° / .626° |
| Opposing movements | .773° | 15 | 2 | .855° / .692° |
| Permuted assignment | .840° | 16 | 1 | .913° / .768° |

Both directions retained .041° mean advantage vs opposing after removing the largest gain. All three methods produced all observations. Over 3.67 s, median joint path was 9.52°, 12.30° and 9.99° in the order of the final three rows. Peak speed was 9.71, 9.71 and 10.33°/s, median jerk/speed 628, 641 and 647 per second squared. Maximum change from the last pose over the final five readings was below .000001° for all three. This is measured encoder settling in simulation. It does not bound blade vibration during the subsequent return. Peak issued step .176°.

Use CL998 dependencies and run `python -m scripts.continual.motion_axes`. Final run 35.54 Python CPU seconds excluding Node. Repeated the same capture to include the late readings and verified identical scores.
