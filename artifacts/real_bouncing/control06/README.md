# Control 06 · The inferred grip changes motor performance

[Protocol](PROTOCOL.md) · [Evaluator](../../../scripts/bouncing/grip_score.py)
· [Multi-pose estimate](../body06/README.md)

With a changed grip, correcting the face normal and its joint derivative
recovered **121 vs 21** qualified simulated rises over eight paired drops
with the motor inverse held fixed. Optical updates, height gain and steering
were on in both. The correction beat unchanged and reversed on each drop.
The standard apparatus produced identical actions under all three.

| Simulated grip | Estimate | CL694 | Unchanged | Corrected | Reversed | Level | Online | Cold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Original](standard.json) | +1.92° | 46 | 55 | 55 | 55 | 56 | 50 | 28 |
| [−40°](negative.json) | −37.41° | 10 | 10 | 56 | 16 | 50 | 49 | 16 |
| [+40°](positive.json) | +41.33° | 11 | 11 | 65 | 8 | 50 | 40 | 29 |

All roles use the same learned registration and camera schedule. CL694
uses the original table motor, online updates and no Goal adjustment.
The remaining roles use Goal. Unchanged, corrected, reversed and level
freeze the table inverse. Level infers orientation from the assumption
of a horizontal starting face and the initial encoder reading. Online
uses historical within-drop inverse updates with the corrected mount.
Cold starts that inverse without table training with the same correction.
No hidden twist enters the corrections. The evaluator adjusts the initial
wrist opposite to the mounted twist, which makes the level comparison
important. This experiment tests transfer to a changed attachment while
starting with the blade already near horizontal.

* Corrected minus unchanged gave +9,+9,+14,+14 on negative and
  +14,+13,+14,+13 on positive. First command differences were at
  tick 10. Against reversed, gains were +10,+9,+8,+13 and +14,+14,+15,+14.
* Against the level assumption the deltas were −6,+3,+1,+8 and
  +6,−1,+9,+1. The negative panel depends on its best seed. The level
  estimate is a competitive baseline for a known horizontal start.
* Corrected rises on the two changed panels averaged 40.0 and 27.2 mm
  absolute error from 16 cm compared with 44.4 and 27.0 mm unchanged.
  First 1.5 s counts were 12 vs 10 and 12 vs 11. Optical expiry affected
  one corrected and four unchanged negative trials. Expired steps issue
  zero changes, but passive rebounds still count. Both positive cases
  had zero expiries.
* Online updates reduced corrected totals by 5, 7 and 25 across the three
  conditions. Online outperformed cold in aggregate in all three. The
  action generator uses CL694's internal reference clock. This does not
  establish useful learning from physical command acknowledgements.

```
python -m scripts.bouncing.grip_score
python -m pytest -q tests/test_bounce_mount.py tests/test_bounce_rig.py
```

The estimated roll substitutes only the face direction in the predictor
and recomputes the local tangent. This is never a command to turn the
physical wrist. Newly fitted mounts require their own motion evidence.
The study does not validate a real attachment or altered limb lengths.
