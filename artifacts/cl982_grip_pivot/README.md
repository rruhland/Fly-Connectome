# CL982 · Distinguishing a new lens from movement of the blade in the gripper

[Protocol](PROTOCOL.md) · [Relative estimator](../../scripts/continual/grip_pivot.py) · [Results](results.json) · [Play test](../cl983_pivot_play/README.md)

**Learning from paired lens displacements helped when the face rotated around a grip 92 mm away.** On 16 repeat visits under the pivot and additional translations, error fell from 1.07° to .58°. One estimate still missed by more than 2°. No new ball trajectory was generated here.

Under a changing grip a fixed lens can see both the angle and the position of the racket change. Train on CL980's grouped views using pairs that include small lens translations within the same original rig. The paired translations have the same feedback label for a given offer. Use a linear fit to predict the difference in optical lessons from differences in six measured ellipse features. Compare the likelihood of the image change within a rig and between rigs with Gaussian covariance estimates. Each earlier lesson suggests a new tilt and receives the corresponding probability as weight. Fall back to the fixed prior when support is low. The 1,495 within-family and 4,500 between-family pairs reuse the same 22 labeled releases. No pivot cases in training.

| Camera relative to face on 16 repeat encounters | Relative fit | CL980 | CL974 fixed | New matching with old slope | Missing | Relative within 1° |
|---|---:|---:|---:|---:|---:|---:|
| Original fixed center | .52° | .62° | .96° | .54° | 1 | 12 |
| Pivot at grip | .77° | 1.00° | 1.25° | 1.19° | 3 | 12 |
| Pivot and ±6/3 mm placement | .58° | 1.07° | 1.08° | 1.04° | 1 | 13 |

All errors are mean absolute, with zero prediction for missing images. Use CL980's exact 24 offers, preserving the original feedback as a diagnostic. At rest translate the lens opposite the motion of the blade center. This leaves the nominal face location in world coordinates unchanged. Additional placements sometimes brought the face back into view, so their apparent advantage over pivot alone should be treated cautiously.

The protocol passed, with a very small margin over CL980 in one omitted-history pivot comparison. On the four immediate returns in the pivot-only condition CL980 did slightly better, .83° vs .88°. On all 24 exposures with additional placement, the relative estimate scored 15 within 1° including only two of eight first visits. Geometry, exposure and grouping remain assumptions. Current public Desk 65 optical summaries lack the stationary wrist measurements required to validate this estimate on hardware.

Run `python -m scripts.continual.grip_pivot` with CL972 dependencies. 9.57 Python CPU seconds.
