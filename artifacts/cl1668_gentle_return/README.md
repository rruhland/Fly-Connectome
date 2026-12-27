# CL1668 · More powered bounces on gentle simulated drops

**The new motor achieved 35 hits vs 30 on 24 fresh releases and preserved every previously scored hit.** The gains came from the livelier material. The median stayed at one, one opening never started, rapid reversals increased, and the advantage from updating arm memory depended on the setup. The held-out camera placements are development tests within familiar families. Keep the learner experimental.

[Protocol](PROTOCOL.md) · [Play](../../scripts/continual/gentle_return.py) · [Independent replay](../../scripts/continual/gentle_return_score.py) · [Results](results.json) · [Tests](../../tests/test_motor_recourse.py) · [Mechanical timing test](../cl1671_drop_timing/README.md)

## Scenario

[CL1666](../cl1666_shared_departure/README.md) found room for robust movements in low-spin drops with a sufficiently lively surface. This test keeps the acquired [CL1667](../cl1667_motor_recourse/README.md) direct motor unchanged. Four repositioned installations use a wrist camera and an external camera with the existing permission logic. Change pitch to −2.75°, +2.35°, +3.8° and −2.1°, move wrist placements, replace the side-noise draws, swap the actuator assignments and switch the exposure clock compared with CL1652. Drop heights range from 211 to 258 mm by design. Draw lateral launch velocity and spin independently, up to 45 mm/s and 5 rad/s on the main spin axis. Remove one early side-ball detection on alternate offers. These are hypothetical gentle drops. Neither spin nor material parameters have been identified for the real setup.

Each history starts from the table-derived response prior with a practiced bounce motor. After two releases switch restitution from .78 to .62, restore .78 after two more, then finish the six releases with a held control. Four independent runs compare the CL1600 carrier, the flexible actor with online response memory, the same actor starting each offer with the prior, and the same actor with fixed response. All players see their own rendered images and physical readouts. Count consecutive powered impacts after the free first contact, with upward lift >50 mm/s and rise ≥45 mm, strictly before expiry. No active starts on held controls. All four players started 23 of the 24 drops.

| Actor | Total | ≥1 / ≥2 / ≥3 | Opening two / change / return | Hits by installation |
|---|---:|---:|---:|---:|
| Rate carrier | 30 | 23 / 7 / 0 | 11 / 8 / 11 | 10 / 7 / 5 / 8 |
| Flexible online | 35 | 23 / 10 / 2 | 12 / 8 / 15 | 11 / 7 / 7 / 10 |
| Flexible reset | 33 | 23 / 8 / 2 | 10 / 8 / 15 | 10 / 6 / 9 / 8 |
| Flexible fixed | 34 | 22 / 10 / 2 | 13 / 8 / 13 | 10 / 5 / 9 / 10 |

All first offers scored 2, 1, 0 and 2 respectively across the four setups. No player earned four or eight. On the .62 surface, every player got exactly one on each release. More hits on restoration also appeared with resets. The change and return use different launches, so these counts cannot demonstrate retention in isolation.

The flexible player gained one on 166806, two on 166824 and one each on 166829 and 166833 over the carrier. Removing any one setup left a gain of three to five. Versus reset, online gained four and lost two. Removing setup 3 erased the advantage. Versus fixed it gained three and lost two. Removing setup 1 put online one behind. The preregistered check for an advantage from learning failed. The scores also cannot distinguish the value of reassessment from the opening on this roster.

## Smooth control

| Actor | Measured speed °/s | Jerk/speed | Rapid turns shared / full | Median / peak travel after stop |
|---|---:|---:|---:|---:|
| Rate carrier | 17.46 | 496 | 16 / 16 | .721° / 1.698° |
| Flexible online | 17.76 | 482 | 20 / 21 | .291° / 2.151° |
| Flexible reset | 17.40 | 477 | 22 / 22 | .254° / 2.379° |
| Flexible fixed | 17.86 | 468 | 20 / 20 | .773° / 2.258° |

Compare measured motion over common activity except for full turns. The rapid count uses three reads and ignores speeds at or below 3°/s. Post-stop travel uses the previous 133 ms measure. Higher rapid counts and peak travel fail the movement objective even with lower typical travel. [CL1671](../cl1671_drop_timing/README.md) shows how a 20 ms ball lead can erase the gain.

Reconstructed public decisions from delivered marks and encoder history. Replayed 8,400 reads using the recorded detections and gate evidence, and checked the actuator response independently. Cost was 873.15 CPU seconds including verification. No launcher, hardware settings or deployment changes.

To reproduce from the root in a copy retaining the protocol, keep the original CL1667 tables and run the following.

```sh
for g in 0 1 2 3; do
  for mode in carrier flex reset fixed; do
    python -m scripts.continual.gentle_return "$g" "$mode"
  done
  python -m scripts.continual.gentle_return_score "$g"
done
python -m scripts.continual.gentle_return_score
```
