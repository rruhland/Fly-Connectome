# TT1221 · Table-clamp obstruction

**One of 96 earned live deliveries** reached the clamp at the instant
the referee awarded the table bounce. Of 12 untouched deliveries,
the other 11 had an earlier measured crossing of a timed blade patch.
This establishes a geometric opportunity from a previously attained pose.
It does not guarantee recovery from the learner's last swing.

| Live panel | Openings | Earned deliveries | Untouched | Untouched with earlier patch | Clamp blocks |
|---|---:|---:|---:|---:|---:|
| TT1187 | 12 | 26 | 6 | 6 | 0 |
| TT1189 | 13 | 19 | 0 | 0 | 0 |
| TT1203 prior | 13 | 26 | 3 | 2 | 1 |
| TT1203 added | 12 | 25 | 3 | 3 | 0 |

These include repeated physical prefixes. The 146 live shots represent
105 distinct releases by position, velocity and spin. The 96 earned
shots include 79 distinct releases. None of the separate 46 TT1181
historical first-reply probes hit the fixture. One TT1187 shot, launch
4360 leg 5, hit the moving camera foot 131 ms **after** a verified
TT261 crossing. The stationary clamp guard preserves that shot.

## Why a blocked flight was selected

On [TT1203 prior start 04, point 1](../tt1203_fresh_switch/prior-04.json.gz),
launch 8349, the first earned reply landed at x = .02160 m,
y = −1.27303 m. The referee recorded a bounce and a top-plate contact
on the same 480 Hz substep at 2.91250 s. The point ended immediately.
The [TT29 isolated solver](../../scripts/experimental/tt29_rally_physics.py)
models table panels, net, floor and ball. It continued through the missing
plate to a TT256 blade patch at y = −1.643 m. The court's original
collision and award stay in every historical score.

[TT1220](../../scripts/experimental/tt1220_clamp_guard.py) copies the
13 fixed clamp solids into a separate native forecast. For each candidate
it preserves only the path strictly before any fixture hit. A continuous
run of native samples that begins in front of the clamp and stays above
its upper bound skips the second solve. The shortcut and full stationary
simulation agreed on all 192 observed departures. The guard also covers
ordinary and rescue candidates through the common outgoing flight code.
It leaves the learner, live geometry, impacts and scoring unchanged.
Only stationary clamp contacts are forecast. Moving arm and camera
contacts remain possible, as do differences between planned and achieved
paddle motion.

## Physical reissue

The original tape reproduced the obstruction. Reissuing the same opening
and earned arm shot with the guard ruled out four candidate strokes,
including the exact blocked one. With the request unchanged the partner
landed at x = .05502 m, y = −1.19920 m. The held arm touched it
106 ms later. This demonstrates a physical opportunity only. The
existing arm reference was held after the original award and no new
learner score is claimed. Five full control points, covering the deepest
left and right wing shots of TT1187 and TT1189 and the camera-foot
collision, retained the same native events and placements across 2,243
issued commands.

Enter `tt1220_clamp_guard.enabled(arena)` after the desired partner is
installed. Run `python -m scripts.experimental.tt1221_clamp_audit` from
the repository root for the [census and matched reissue](../../scripts/experimental/tt1221_clamp_audit.py).

[Summary](summary.json) · [Observations and source hashes](observations.json.gz)
