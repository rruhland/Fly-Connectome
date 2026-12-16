# CL376 · Waiting for the ordinary cue loses most of the new options

[Plan](PROTOCOL.md) · [Travel calculation](../../scripts/continual/response_window.py) · [All constraints and solutions](results.json)

At recovery, approach a common target under the actual per-joint command caps. At the first inward camera estimate or the later standard cue, permit a different informed movement for each input. Require exact reference positions by five ticks before the rounded deadline. Evaluate the six CL375 stable rescues and every originally legal non-opening offer from CL349 center and frozen. All 76 provided usable windows. The original and CL288 columns show compatible rescues / incompatible prior wins. The final columns optimize over all possible common targets.

| Trigger | Lead | Original | CL288 | Best protecting every win | Maximum rescues / minimum cost |
|---|---:|---:|---:|---:|---:|
| First inward | 5 | 0 / 0 | 2 / 0 | 5 | 5 / 0 |
| Ordinary cue | 5 | 0 / 0 | 0 / 1 | 1 | 2 / 40 |
| First inward | 2 | 1 / 0 | 5 / 0 | 6 | 6 / 0 |
| Ordinary cue | 2 | 0 / 0 | 0 / 0 | 1 | 2 / 8 |

For each case the admissible target is an axis-aligned box, obtained by inverting a saturated reference movement. A binary variable per case selects a subset with a common intersection. Check every recovered solution by issuing the saturated movement analytically. At first sight with five ticks left for final convergence, only the wrist roll intervals conflict. Frozen 15374 conflicts with center 10328 and frozen 3092 leg 7. The first packet precedes the usual trigger by 9–12 ticks on these six shots. The ordinary cue produces many more conflicts, especially elbow travel.

These targets use future information. Available time and original camera readings can change under physical movement. Joint positions can lag the references, the ball can be occluded, and collisions or changes of delivery can invalidate a movement. Exact reference attainment is a diagnostic condition only. Verify a common preparation and conditional response in native play before learning the second movement.

Run `python -m scripts.continual.response_window` with CL161 settings. .61 process CPU seconds for the analysis after imports.
