# Desk 62 — Two views of Reactive 6

The operator reported choppy motion and poorer bouncing. We reviewed two
ordinary Ready attempts on the black-face grip at 100°/s and output 400.
The cameras delivered about 20 frames per second. Each clip has 32 native
frames per camera, saved as JPEGs before drawing the preview. All times
below are milliseconds from software activation on the host. Camera
timestamps include unknown exposure and transport delay. Apparent
separation and a change in direction are visible. The exact instant of
contact, impulse from the paddle and contribution of blade flex are unknown.

## Attempt 39 — stroke while the ball was held

The table view shows fingers on the ball from the first frame through
+999 ms. The wrist camera sees the ball at its upper edge. Slight downward
hand movement was counted as a release. At −57 ms the hand check for the
wrist fallback logged `attached`. At −9 ms the ordinary table trigger
passed. The measured texture and contour shifts were 0.625 ball radii
against 1.192 radii of estimated ball movement. The ordinary attachment
test requires a ratio of 0.60. The measured ratio was 0.52. The previous
attachment flag applied only to the fallback path.

The visible up, down and up motion also appears in the encoder estimate.
The first lift reached +16.0 mm at +234 ms, the dip reached −6.2 mm at
+399 ms and the second lift reached +25.0 mm at +634 ms. The commands
reversed before the joints caught up. The later descent is visible only
in the numeric marks because this recorder originally stopped at +1 s.
The table ball moved from y=136 to 218 between +2343 and +2487 ms.
The encoder estimate stayed at +23.9 mm from before that descent through
the first two missing marks and the first visible rise. The trigger-based
crossing estimate for this attempt is invalid.

## Attempt 40 — track ended before the ball came back

The ball drops over the middle of the paddle. A long orange streak reaches
the blade in the +88 ms table frame. The ball is above the blade again at
+151 ms. Neither view produced an accepted ball mark on those two samples.
The arm continues to rise during the tracking hold.

| Host time (ms) | Event | Requested lift from initial reference (mm) | Encoder lift from first reading (mm) |
|---:|---|---:|---:|
| 0 | First read, command acknowledged at +10 | 13.2 | 0.0 |
| 35 | Second read, acknowledged at +42 | 19.4 | 0.0 |
| 68 | Third read, acknowledged at +75 | 22.2 | 1.0 |
| 100 | First hold | 22.2 | 7.2 |
| 135 | Hold | 22.2 | 13.7 |
| 168 | Hold | 22.2 | 17.1 |
| 200 | Hold | 22.2 | 20.9 |
| 235 | Terminal read, optical expiry | 22.2 | 22.4 |

These are changes calculated with the same rigid-arm pose model as the
motion report. The initial encoder height was 7.9 mm below the reference.
Similar total displacements do not imply zero absolute tracking error.
Choice took 0.45–0.58 ms on the three writes and bus acknowledgement
took 6.1–6.6 ms from the start of each write.

The first clear ball at +199 ms was read at +235 ms. Reacquisition needs
a second sighting. The next table frame arrived at +248 ms, after the
attempt had ended. Running the orange tracker offline on the saved JPEGs
found (395,247) after the logged (389,260). At a hypothetical +268 ms
read, those marks imply a local rise of 22 mm in 48 ms. The pair satisfies
the existing rising-pair geometry and freshness tests if the timeout is
given one more 33 ms cycle. The detector lacked a fresh blade mark on
both frames. This is a possible recovery, with no demonstrated second
strike. The replay does not simulate a diverging physical trajectory.

The ball is close to the blade again at +392 ms, farther toward the tip.
It continues outward and drops past the end around +791 ms. The desk
observation projects the ball onto the vertical through the original
center. Lateral pixel motion never reaches CL694 as a lateral offset.

## Comparison and follow-up

Five of the eight Reactive 6 records (34–36, 38, 40) expired optically
at 233–235 ms. None of the nine Reactive 5 records (24–32) ended that
way in the first quarter second. Trigger heights differed. The median
estimated height on 24–32 was 102 mm, compared with 185 mm on the six
Reactive 6 records excluding the timeout and visible false start.
These are camera estimates at the trigger, not measured release heights.
The attempts have different initial conditions and evolving motor memory.
They cannot isolate a regression in smoothing or an online learning effect.

Test attachment evidence across adjacent release paths first, then
retention for one more fresh observation when a centered ball returns.
Require measured motion before a new stroke. Compare missed early
releases and false positives on new held and free drops. Test lateral
feedback separately. No changes to motor output, policy or timing were
made for this review.

Future opt-in recordings retain up to 0.6 s of pre-trigger history, the
active attempt and a short tail, capped at 6.5 s after activation. Ending
the session can truncate the tail. Encoding runs on a worker after hold.
The review page leaves camera panels blank outside recorded time. See
[local replay instructions](../../../REAL_BOUNCING.md#local-drop-review).
