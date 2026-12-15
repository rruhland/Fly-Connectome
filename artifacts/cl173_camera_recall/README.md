# CL173 · Remembering a wrist camera adjustment across tools

[Protocol](PROTOCOL.md) · [Re-rendering](../../scripts/continual/camera_recall.py) · [Incremental memory and scorer](../../scripts/continual/camera_recall_score.py) · [Results](results.json)

The earlier CL141 fit reads the red blade angle. If the camera has moved, the estimate is biased. Use the yellow gripper silhouette as a second visual cue. If its mask overlaps a stored one with intersection over union of at least .95, apply the average residual observed under that view. After each opening use only the fifth-packet impulse measurement from CL167 to update that residual. Otherwise skip the write. The value stored describes an error in the visual estimate and can be applied to the next tool.

| Camera order | Frozen | Last error | Last per view | Mean per view | Wins only | Faults only |
|---|---:|---:|---:|---:|---:|---:|
| Roll + then − | .1231 | .0913 | .0619 | .0533 | .0548 | .0852 |
| Roll − then + | .1231 | .0924 | .0689 | .0566 | .0514 | .0978 |
| Compound + then − | .1045 | .0744 | .0493 | .0426 | .0440 | .0705 |
| Compound − then + | .1045 | .0769 | .0545 | .0450 | .0415 | .0795 |

Values are mean absolute rotation errors in radians before receiving each outcome. The camera switched after each block of four starts in A B A B order. The first prediction on each revisit had mean error .015–.032 radians by condition. The nominal CL141 probe stayed at .00686. The three stored masks isolated the original view and both changes. This establishes preservation of an anchored prior. The clean rendered colors and exactly recurring camera poses favor the detector.

Initial blade experience mattered. Cold per-view averaging without the blade fit gave .142 and nearest mask alone gave .219 in all four orders. Mean residuals beat last per view, but pooling wins and faults did not consistently outperform wins only. Across conditions, individual fault updates on the next different tool helped one to three times and hurt zero to two times in five probes. There was no missing-reading imputation.

These are four replays of 16 zero-action table histories, with exact nominal RGB reproduction, simulated wrist image changes only at launch and stereo for tracking the ball. Predictions never influenced the measured trajectories. No behavioral or independent replication claim. Rendering and evaluation used 13.96 CPU seconds excluding imports. Run python -m scripts.continual.camera_recall_score to check. The camera_recall module takes slots 0 through 3 to regenerate images.
