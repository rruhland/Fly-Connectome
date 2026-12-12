# How much reach did TT1473’s fast-wing faults have?

**Physical contact was possible on at least 44 of 48 faults**, which touched the prior paddle. Each of the four untouched faults also had a modeled static contact at its archived stereo sample nearest y = −1.53 m. With a forward face in the winning angle range and a 60 mm inner patch, TT1065 kinematics found plausible poses for 46/48 faults and 23/24 wins. The two remaining faults actually glanced off the rim. [TT1473 wings](../tt1473_unified_wings/README.md) · [TT1065 kinematics](../tt1065_rotary_transfer/summary.json)

| Pose fit at observed contact or sampled receiving position | Wins | Faults with touch | Faults without touch |
|---|---:|---:|---:|
| Static full disk and ball overlap | 24/24 | 44/44 | 4/4 |
| Static 60 mm inner patch | 23/24 | 42/44 | 4/4 |
| 60 mm patch, references from onset | 23/24 | 42/44 | 4/4 |
| 60 mm patch, references from onset +6 | 23/24 | 42/44 | 4/4 |
| 60 mm patch, references from onset +9 | 23/24 | 39/44 | 2/4 |
| Static 30 mm inner patch | 21/24 | 27/44 | 4/4 |

The median contact on faults was 46 mm lower, 29 mm farther back and 15 mm farther from the centerline than on wins. At the reconstructed first touch, the median paddle-plane ball offset was 64 mm on 43 bracketed faults and 53 mm on all 24 wins. The corresponding median pitch was 40.1° and 34.0°. Launch 4360 missed the modeled 60 mm patch by 25.8 mm and launch 5523 by 11.9 mm. Their actual projected offsets were 96 and 90 mm. One observed win also missed the modeled inner patch by 8.2 mm. [Measurements](summary.json)

The fit searches joint angles within the public TT498 stop limits, with 24–43° face elevation and ±11° yaw. This range spans the winning contacts. The full-disk test allows overlap between the 76 mm radius, 6 mm half-thickness paddle and the 20 mm radius ball. The inner tests require the ball center to approach within 5 mm of a disk 26 mm in front of the paddle midplane. Reference tests further shrink each joint range to its archived reference ± the maximum rate times the remaining controls. They allow fractional controls and immediate tracking, so they measure reference travel rather than achieved movement. The solver supplies feasible poses for the positive fits and approximate distances from two search starts for the others.

Faults with contact use the archived first-touch ball and the preceding solver sample reconstruction. Misses use incoming stereo samples at y from −1.72 to −1.37 m and qualify if any sample fits. Kinematic center estimates differed from recorded touch centers by at most 5.4 mm on the 67 bracketed contacts. The stereo errors on misses are unmeasured. The static fits omit arm and table clearance, actuator effort and speed limits on the moving arm, approach direction, and outgoing legality. A later reference window can lose geometric access to a small patch while leaving rim contact possible.

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src .venv/bin/python -m scripts.experimental.tt1525_low_contact_reach
OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src .venv/bin/python -m pytest -q tests/test_tt1525_low_contact_reach.py
```

[Runner](../../scripts/experimental/tt1525_low_contact_reach.py) · [Tests](../../tests/test_tt1525_low_contact_reach.py)
