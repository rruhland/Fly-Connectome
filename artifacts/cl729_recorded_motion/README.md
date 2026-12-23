# CL729 · Measured joint settling can change which strikes succeed

[Protocol](PROTOCOL.md) · [Disturbance and physics](../../scripts/continual/recorded_motion.cjs) · [Rendered panel](../../scripts/continual/recorded_motion.py) · [Verification](../../scripts/continual/recorded_motion_score.py) · [Results](results.json)

**Keep this as a sensitivity test.** The unmodified controller gained or lost an active pair on six distinct releases across the disturbance directions and blade responses. These are eight offers reused across conditions, with 96 rendered trials in total. The blade and joint effects interact. Selecting the more favorable sign after seeing scores would exaggerate performance.

| Controller and blade | No disturbance | Original direction | Opposite direction | Median absolute change in third speed, mm/s, original / opposite |
|---|---:|---:|---:|---:|
| Reset, rigid | 5/8 | 3/8 | 7/8 | 27 / 27 |
| Reset, flexible | 0/8 | 0/8 | 2/8 | 30 / 27 |
| 50 ms lead, rigid | 7/8 | 6/8 | 7/8 | 47 / 27 |
| 50 ms lead, flexible | 1/8 | 1/8 | 2/8 | 19 / 27 |

An active pair needs second and third surface speeds above 50 mm/s, each producing at least 45 mm rise. The longest uninterrupted active sequence was three. On reset the original perturbation lost 72906 and 72908 on the rigid blade. The reversed perturbation added 72903 and 72904 on the rigid blade and 72902 and 72907 on the flexible one. The lead variant lost 72904 on rigid and gained 72907 on flexible in the two directions respectively. All offers received permission and none had an early write. Median authorization, first write, movement and disturbance onset came at 167, 367, 467 and 490 ms. All branches experienced measured movement changes before the third contact. With reset, subsequent writes changed in 14 and 15 of 16 comparisons by sign. With lead they changed in all 16 for each sign. These are closed-loop effects.

| Across both blades | Reversals | Speed °/s | Jerk/speed s⁻² | Total late travel ° | Near ready |
|---|---:|---:|---:|---:|---:|
| Reset | 7 | 11.2 | 588 | 5.25 | 12/16 |
| Reset, original | 5 | 11.1 | 675 | 5.87 | 12/16 |
| Reset, opposite | 8 | 11.9 | 660 | 5.14 | 11/16 |
| Lead | 13.5 | 13.2 | 706 | 8.55 | 5/16 |
| Lead, original | 12 | 12.4 | 729 | 8.44 | 6/16 |
| Lead, opposite | 15 | 13.7 | 684 | 9.43 | 4/16 |

## What the simulation assumes

Extract three measured encoder traces from the [public Desk 65 log](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv) from the last write selection at +599.46 through +966.36 ms on activation 56. Remove the line between endpoints on each axis. Apply this continuous piecewise-linear deviation once to the physical joint angles starting at the modeled 7 ms receipt of the first shoulder hold or reversal following four counts of travel. Use either polarity or zero, regardless of any subsequent writes or contact. A stationary arm receives no disturbance. Four counts, alignment, reuse of this one history and superposition on the original response are stress assumptions. This can double count motion already in the model. It does not diagnose real inertia, reconstruct sub-frame vibration or validate the arm.

Every modified angle reaches forward kinematics, collision, exposure and next encoder read. The controller receives no event flag. Check nominal poses against CL703 throughout, match sensor and action prefixes through onset, replay every write and contact and verify nominal outputs against CL726. Joint disturbance is independent of the modeled blade and wrist camera deflection. Use CL724 observation and apparatus limitations. No launcher, hardware, real control, native table or safety claim.

CL711 environment with Node and pinned public Git object required. About 255.93 Python CPU seconds excluding Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.recorded_motion "$k"
done
python -m scripts.continual.recorded_motion_score
python -m pytest -q tests/test_recorded_motion.py
```
