# How precisely must the arm reproduce a coached movement?

A compressed two-part movement kept eight previously successful returns and rescued five of eight prior faults. It earned 13/16 with physical replies to all 13. This is a **training diagnostic with the answer provided**. The commands come from coaching the exact same arrival. The direct learner still needs to acquire the movement from its observations.

| First twenty signed commands | Legal | Repaired | Kept | Next legal / offered |
|---|---:|---:|---:|---:|
| Prior unassisted TT503 | 8 | 0 | 8 | 4/8 |
| Exact assisted commands | 14 | 6 | 8 | 11/14 |
| Constant for five ticks | 9 | 3 | 6 | 8/9 |
| Mean over two ticks then mean over three | 13 | 5 | 8 | 10/13 |

We returned to the [TT603](../tt603_finish/README.md) panel of 16 later arrivals, equally split by prior success and opponent width. From the same signed TT503 approach and public cue, apply at most 20 commands from the half-coach demonstration, stopping assistance earlier on visible departure or a point ending. Then resume TT503. For each group of five commands, replace the five active joint rates by the group mean or the two successive means. Leave the gripper alone. Both compressed versions retain the same net signed displacement at complete group boundaries. Changing the timing within a group can alter actual joint velocity and contact. The two-part version also retains more command detail, so these data cannot attribute the advantage solely to a particular timing.

The [registered gate](protocol.json) advanced two-part movements to direct learning. The [48 branches](summary.json) took 113.4 CPU s, excluding initialization and commissioning. During commissioning the constant-rate arm lost 5339 to fixture contact at control 19, earlier than the audit expected. We limited verification to the actions actually issued and reran the identical assignments. All 40 completed tapes from commissioning repeated exactly in actions, observations, events, placements and scores. The early fault remains a loss. None of these trials used a fresh start.

[Code and checks](../../scripts/experimental/tt606_compression.py)

```bash
python -m scripts.experimental.tt606_compression design
for i in 0 1 2; do python -m scripts.experimental.tt606_compression run --part "$i" & done
wait
python -m scripts.experimental.tt606_compression report
```
