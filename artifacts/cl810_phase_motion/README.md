# CL810 · Timing differences can change paddle movement even at equal displacement

[Protocol](PROTOCOL.md) · [Mechanical model](../../scripts/continual/phase_motion.cjs) · [Replay](../../scripts/continual/phase_motion_score.cjs) · [Results](results.json) · [Tests](../../tests/test_phase_motion.py)

**Keep this as a stress test only.** One pattern reproduced both early elbow and late wrist motion in the same real hold. Neither reproduced the shoulder reversal on activation 51. Both have larger total error on the 180 held joint intervals than the original quiet model. These seven public activations also informed the challenge design in [CL809](../cl809_held_timing/README.md). They cannot validate the model independently.

At the first unchanged pitch target vector following a change, reduce nominal movement so far in the shoulder and wrist, and increase it at the elbow. Clip each deviation at two counts. Invert all three signs in the second test. Return this difference continuously to zero during the next interval with cubic interpolation, even if the next command changes. Both encoders and the physical pose see the same offsets. No earlier action depends on later commands. This deliberately exaggerates timing variation without a measured mechanism. It does not identify inertia, load, backlash or vibration frequency.

| Held pitch movements in R8 except 56 | Absolute path in counts | Total absolute increment error | Missed / 28 | False / 152 | Exact material adjacent pairs / 14 |
|---|---:|---:|---:|---:|---:|
| Recorded | 149 | 0 | 0 | 0 | 14 |
| Quiet | 156 | 131 | 5 | 12 | 1 |
| Shoulder and wrist later | 159 | 164 | 11 | 21 | 3 |
| Shoulder and wrist earlier | 184 | 181 | 8 | 17 | 1 |

On 58 at +399.44 to +466.60 ms the first pattern reproduced elbow [−5, 0] and wrist [0, −2] vs quiet [−3, −2] and [−1, −1]. At +233.43 to +300.10 ms on 51 the observed shoulder [−4, +2] became [0, −3] or [−3, 0]. No change to the 75 late held joint intervals. Use the two-count threshold, windows and held definition from CL809.

On all 44 [CL807](../cl807_scene_ready/README.md) strongest-match records, replay each unchanged command history retaining its original recurring disturbance. The unmodified arm reproduced every measured joint. Both patterns produced equal and opposite changes on 65 readings in 40 records. Three held descents had a timing alteration during empty preparation. Maximum shift in the rigid base was 2.60 mm. Every unaffected or restored boundary matched the original pose within numerical tolerance. Equal net displacement applies at equal commands only. [CL811](../cl811_scene_switch/README.md) tests closed-loop performance with the corresponding visual and collision changes.

About 3.73 CPU seconds including Node and Git. Run with the original pinned Git object and CL807 records.

```sh
node scripts/continual/phase_motion_score.cjs | diff - artifacts/cl810_phase_motion/results.json
python -m pytest -q tests/test_phase_motion.py
```
