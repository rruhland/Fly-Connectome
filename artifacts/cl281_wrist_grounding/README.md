# CL281 · What the gripper image predicts before a new stroke

[Plan](PROTOCOL.md) · [Camera capture](../../scripts/continual/ground_views.py) · [Learner](../../scripts/continual/ground_wrist.py) · [Scores](results.json) · [Diagnosis](diagnosis.json)

An RGB view from the compact gripper camera shows the blade and two jaw edges. Learn the likely effect of a tool on a stroke from similar earlier images and observed awards. An action model learned from 103 separate practice inputs supplies likelihoods of left, fault and right. The learner associates those likelihoods with images on 52 other inputs repeated with three physical mounts. Each exposure uses a single uncorrected stroke. No orientation labels enter memory. Each test uses just the image, before a new outcome. Evaluation changes the magnitude of twist from .16 to .13 rad, samples new camera poses and uses 40 other arrivals. Each set has three matched tool variants per input. This is a balanced visual calibration experiment. Only the 40 test launches are independent of practice, and no games are played here.

| Image or update | Correct after 4 / 16 / 52 prior inputs per setting | Neutral / 40 | Negative / 40 | Positive / 40 |
|---|---:|---:|---:|---:|
| Angle relative to gripper | 93 / 95 / 98 | 31 | 40 | 27 |
| Angle relative to horizontal | 64 / 69 / 74 | 29 | 26 | 19 |
| Pixel count | 58 / 57 / 50 | 36 | 11 | 3 |
| Solid angle | 59 / 63 / 59 | 31 | 12 | 16 |
| Wins only | 91 / 96 / 79 | 40 | 13 | 26 |
| Faults only | 27 / 40 / 40 | 0 | 40 | 0 |
| Symmetric prior | 94 / 96 / 80 | 39 | 14 | 27 |
| Shuffled associations | 65 / 26 / 40 | 40 | 0 | 0 |

The jaw reference predicted 37/45, 31/39 and 30/36 across the three panels. No readings were missing. The positive direction failed the 70% requirement. Stop this two-edge readout. Even giving the same kernel correct practice labels yielded only 95/120. The true orientation had the highest average log likelihood under the award model in all three groups. The image feature itself overlapped. In a close camera position, rows used to find the right jaw can include an extra strip of the gripper. On test frame 1 the right boundary jumped from 293 to 336 pixels on row 35 relative to the top of the mask. Check a single uninterrupted edge with new camera perturbations.

Under CL161 settings run ground_views in scripts.continual with stages practice and test and slots 0, 1 and 2, then ground_score and ground_diagnosis. Capture 63.39 CPU seconds and scoring 1.31 seconds, plus the separate diagnostic.
