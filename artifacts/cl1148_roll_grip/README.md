# CL1148 · More useful starts when the camera and grip change independently

[Protocol](PROTOCOL.md) · [Installations](../../scripts/continual/roll_grip.py) · [Replay](../../scripts/continual/roll_grip_score.py) · [Results](results.json)

Four new simulated installations with light backgrounds, flexible blades, delays, different wrist placements and new seeds. The side lens rolls 14–16 degrees between exposures on different offers. The grip angle changes independently. The ball changes on offers two and six, the camera on three and seven, the grip on five and eight. The actuator, gripper view and learner history carry through the eight releases and one held trial on each installation. Use the [CL1147](../cl1147_blade_roll/README.md) rules unchanged. Score the vertical direction near the origin by projection in the evaluator only. No setup index or change signal goes to the observer.

| 32 releases | Angle error | Starts | Active second | Pairs | All active | Median / best run | Preparation flags / 36 |
|---|---:|---:|---:|---:|---:|---|---:|
| Uncorrected | 8.75° | 18 | 16 | 3 | 23 | 0.5 / 5 | 8 |
| Blade | 1.18° | 29 | 24 | 7 | 31 | 1 / 2 | 7 |
| Pose compensation | 0.84° | 29 | 25 | 6 | 31 | 1 / 2 | 8 |
| Additional learned bias | 0.99° | 29 | 25 | 5 | 30 | 1 / 2 | 7 |

Every player lifted the first ball on every setup. Pose compensation made seven active second contacts on eight camera transitions vs four uncorrected, and six on eight grip transitions vs three. At restoration on offer eight both made three of four. It retained every previous active second and pair. Five extra total hits remained after removing the strongest setup. Blade alone lost 114816. Continued bias learning lost a pair on 114823 compared with pose alone. The latest image and pose already give a good estimate here.

**Longer runs regressed.** Two runs through contact four fell to zero for each corrected player. On 114803 the uncorrected player lifted at 79 mm/s on the fourth contact vs 11 for pose. On 114825 it kept the ball on the blade for six contacts vs three. At contact three it was 43 mm from center vs 56 for pose. One open trajectory per corrected player and two uncorrected at two seconds. Four held descents per player remained inactive.

**Movement.** Matched rapid turns 1.91 vs 2.29/s and measured jerk per speed 654 vs 667 for pose vs uncorrected. In the half second before release, windows exceeding 1 mm travel or 50 mm/s appeared on two additional preparations (114803 and 114822) and cleared on two (114804 and 114820). Worst 100 ms travel rose from 3.03 to 4.73 mm. All final 100 ms windows passed. These are simulated tool measurements. Retain the movement criterion. See [CL1152](../cl1152_level_transfer/README.md) for the separate motor memory comparison and [CL1149](../cl1149_roll_challenge/README.md) for limitations of the blade-only observer. No physical readiness claim.

Run `python -m scripts.continual.native_batch roll_grip 0 1 2 3` then `python -m scripts.continual.roll_grip_score`. Generation 691.21 and replay 177.19 Python CPU seconds.
