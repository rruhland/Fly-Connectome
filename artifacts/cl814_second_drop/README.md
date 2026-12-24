# CL814 · Carrying response estimates helped contact two and stalled at three

[Protocol](PROTOCOL.md) · [Joint learner](../../scripts/continual/second_drop.cjs) · [Continuing plant](../../scripts/continual/second_drop.py) · [Replay](../../scripts/continual/second_drop_score.py) · [Results](results.json) · [Independent coefficient tests](../../tests/test_second_drop.py)

**Full carry reduced follow-up drops with zero active hits from nine to two. It changed no pair outcomes.** Assigning each pitch joint the next joint's response still reduced those failures to three. Learning just from the separate return to Ready gained two pairs and displaced none, with no gain through fourth. Both methods failed the preregistered behavioral test. Stop treating a better second strike as sufficient evidence of transferable joint learning.

## The second drop

Begin with [CL807](../cl807_scene_ready/README.md)'s strongest-match experience. Among 40 drops use the 24 already ended with permission expired. Eight were still open, one ended with permission and seven never activated. The four held descents were ineligible. Preserve the exact commands, lag, tool and repeated disturbances of each first experience. Use the [CL813](../cl813_return_ready/README.md) one-second coordinated return under a **separate supervised empty-space request**. The earlier permission stays expired. No hardware approval, new autonomous clearance policy or physical verification is implied.

Present a new held ball for .5 s and then release on the same rig, room, grip, law and calibrated joint reference. Use new seeds and fresh camera acquisition timing, detector histories, permission state and ball-flight estimates. Carry actuator state, blade compliance, recent frames for exposure integration and the preceding target across the boundary. The first simulated trajectory is reconstructed from archived receipts. The return and the follow-up offer advance the same mechanical history, with a new local time origin for the next release. There are 24 matched continuations from selected histories and four additional held descents, one per group. This is a two-offer test, with supervision between offers. The learner did not have to estimate the orientation of a new room on the second offer.

## What is learned

For each pitch joint predict the change of its encoder from the preceding eight issued target changes in degrees. Update the [CL739](../cl739_joint_moments/README.md) ridge regression using public encoders rounded to 4096 counts per turn. Keep per-joint sufficient statistics and weights across the physical transition, with fresh short histories at the next offer. In the full variant include preparation, play, motion during holds after the stop and the separate return. The return-only variant starts at the separately confirmed request. The broken association rotates the full history among the three pitch axes. Reset keeps the public table-derived motor and within-attempt learning. All variants retain the same calibrated reference and continue updating within the new activation. Verification reconstructs every previous step, new control receipt and contact. A separate batch least-squares check matched every first readout across 92 activated trials, including any authorized movement before that readout.

| 24 follow-up drops | Active 2 / 3 / 4 | Pairs / through fourth | Zero active | Active / in band | Ended near Ready |
|---|---:|---:|---:|---:|---:|
| Reset response | 15 / 10 / 5 | 10 / 5 | 9 | 35 / 6 | 7 |
| Carry all | 22 / 10 / 3 | 10 / 3 | 2 | 38 / 8 | 8 |
| Rotate axes | 21 / 8 / 3 | 8 / 3 | 3 | 36 / 2 | 11 |
| Return only | 19 / 12 / 5 | 12 / 5 | 5 | 40 / 2 | 8 |

All three variants changed at least one command on every activated continuation. All missed 81422 and none started early or moved relative to Ready during their held descents. Relative to reset, full carry gained seven active seconds and displaced none. Median contact-two surface speed rose from 91 to 152 mm/s and median rise from 77 to 100 mm. **Of the seven new seconds, five met the next ball with the face moving downward, one met it at only +37 mm/s and one never reached contact three.** These are post hoc simulator diagnostics. No contact state reaches the learner. At contact four, full carry gained one and displaced three. Return-only gained its two pairs in different histories. Against rotated it gained five and displaced one. The height band remains uncommon. Best active sequence five across the arms, with a two-second limit on both releases.

Median measured jerk per speed was 708, 697, 682 and 676 s⁻² respectively. Reversals per moving second were 16.05, 15.88, 17.31 and 15.56. Full carry increased median post-expiry travel from 1.22° to 1.35°. Coordinate the remaining upward motion with recovery before interpreting an improved opening as evidence of learning a sustained skill. The [CL812 substitution failure](../cl812_chroma_flank/README.md) remains unresolved by these waits.

Generation and replay used about 387.57 Python CPU seconds excluding Node. Use the CL775 environment with CL807 inputs.

```sh
python -m scripts.continual.second_drop
python -m scripts.continual.second_drop_score
python -m pytest -q tests/test_second_drop.py
```
