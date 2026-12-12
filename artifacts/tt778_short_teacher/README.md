# Which short games ended on a recoverable ball?

**The training teacher recovered 13 of the 16 terminal arrivals from [TT775](../tt775_online_clock/README.md) streaks below 30.** This includes nine of ten lateral assignments and four of six compact. Both slow-movement failures in this subset still failed with the teacher. The ordinary movement's failures were recoverable in 13 of 14 cases.

Take the historical game as played up to the final incoming cue, including the learner's posture. Reproduce the signed prefix on the same assigned court with live cameras and TT478. Require the previous 14 public camera and encoder packets and the onset packet to match. Let the frozen TT476 planning teacher act from that instant for up to 34 controls. Each intervention has a separate reissue from the saved native state. The incoming fingerprint, event digest, duration and outcome must match. Only the training diagnostic uses the planner. No teacher enters online evaluation.

The 16 cases were selected by the final outcomes. They contain no successful controls. These are matched opportunities to teach the movement, with no estimate of possible spoiled wins or complete streaks. The teacher also failed on lessons 04, 09 and 15. Use the original [protocol](protocol.json), [report](summary.json) and individual lesson files for training. History index 14 is the cue. Each tape is a sequence of issued rates. Its later observations and award are training labels only.

## How early did the movements differ?

The [post hoc contact audit](contact.json) uses physical events for diagnosis and the TT395 encoder-to-paddle calibration for motion. The earlier independent review's low-contact observation reproduces over all 731 offers. Of 24 arm faults, 20 touched the blade, 11 at least 45 mm below center and eight separated with nonpositive vertical velocity. Of 707 legal returns, 137 also contacted that low, but none separated with nonpositive vertical velocity. The teacher rescued all five downward departures in this short-game sample.

| Median difference across 13 rescues | Cue +6 | Cue +10 | Last shared pre-contact sample |
|---|---:|---:|---:|
| Distance between blade centers | 37.3 mm | 39.1 mm | 76.3 mm |
| Signed vertical shift | −8.3 mm | −6.6 mm | −13.8 mm |
| Angle between face planes | 0.113 rad | 0.159 rad | 0.161 rad |

In the ten rescues where both movements contacted the ball, the contact times differed by at most one control. Earlier movement and orientation differences motivate a test of joint preparation learned from successful recoveries. This observation alone cannot identify which difference mattered. A test of transfer should withhold each evaluation game from its own lessons, compare against the identical unchanged movement, and protect previously successful shots.

[Runner](../../scripts/experimental/tt778_short_teacher.py) · [Teacher execution](../../scripts/experimental/tt765_slow_teacher.py) · [Diagnostic](../../scripts/experimental/tt778_contact_audit.py). Teacher generation and reissue used 268.6 worker CPU seconds. Existing lessons are checked and skipped.

```bash
m=scripts.experimental.tt778_short_teacher
for i in 0 1 2 3; do .venv/bin/python -m "$m" "$i" & done
wait
.venv/bin/python -m "$m" report
.venv/bin/python -m scripts.experimental.tt778_contact_audit
```
