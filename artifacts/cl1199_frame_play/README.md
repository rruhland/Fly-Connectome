# CL1199 · Can the arm start after one framing suggestion?

[Protocol](PROTOCOL.md) · [Study](../../scripts/continual/frame_play.py) · [Replay](../../scripts/continual/frame_play_score.py) · [Results](results.json) · [Tests](../../tests/test_frame_space.py)

**A simulated person aiming the external camera once from a still recovered seven starts across 32 releases.** Four new installations each had eight releases with interleaved heights, delay, changed grip and a return to the earlier grip. Each condition also had four held descents. The simulated person applied [angle advice](../cl1198_frame_space/README.md) with up to .55° error before the normal image calibration. No extra waiting in the controller or hand adjustments. Actual time spent adjusting the camera is unknown. The player received no placement parameters.

| Condition | Starts | Powered second on first drop / 4 | Powered seconds / 32 | Pairs | Triples | Total powered hits | Median / best run |
|---|---:|---:|---:|---:|---:|---:|---|
| Unchanged | 24 | 0 | 15 | 5 | 1 | 24 | 0 / 5 |
| Fixed 5° up | 23 | 1 | 13 | 3 | 1 | 18 | 0 / 4 |
| Guided, joint learning frozen after setup | 31 | 2 | 20 | 5 | 2 | 30 | 1 / 5 |
| Guided, updating | 31 | 2 | 21 | 7 | 3 | 35 | 1 / 5 |

The first contact is passive. A powered hit requires paddle speed above .05 m/s and at least 45 mm of rise. Two guided runs were open at the two-second cutoff. No held activation or sustained preparation flag. All eight unchanged misses lacked paired hand edges at the tenth observation. Guidance restored those edges on every release. A wrist continuity break still blocked 119903.

- Updating the joint model gained 0, 0, 2 and 3 hits by installation, preserving all prior powered seconds, pairs and triples against the matched freeze. Grip learning continued in both. Matched rapid turns were 2.37 vs 2.28/s and jerk per speed 698 vs 740. Both had six powered hits on the four initial drops.
- Against unchanged framing, guided play lost pairs on 119922 and 119934 and a triple on 119934. It gained 5, 2, 5 and −1 hits by installation. Matched rapid turns were 2.49 vs 2.45/s and jerk per speed 705 vs 682. Against fixed tilt, rapid turns rose from 2.20 to 2.56/s, exceeding the 10% allowance. Only one powered hit at .54 rebound across all conditions.
- Keep the learning result separate from the framing intervention. The intervention failed the full comparison. [CL1201](../cl1201_distance_play/README.md) adds a distance adjustment.

Run with Python 3.12, NumPy, OpenCV and Node. The replay checks recorded commands and calibration independently. Python CPU 955.31 s including generation and verification, excluding Node.

```sh
python -m scripts.continual.native_batch frame_play 0 1 2 3
python -m scripts.continual.frame_play_score
```
