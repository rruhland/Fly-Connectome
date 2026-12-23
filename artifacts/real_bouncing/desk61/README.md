# Desk 61 — Smoother lifts on short rebounds

## Nine Reactive 5 drops

The numeric camera, reference and encoder records span local chart entries
24–32. No new video was available. The operator reported more consistent
reaction and no sustained bouncing. The checkpoint went from 34,970 to
47,910 completed motor updates.

All nine first reads at about 33 ms showed zero pitch motion. A lift of
at least 0.25° on the same pitch axis for two consecutive samples first
appeared at 68 ms once and at 99–100 ms eight times. Seven retrospective
plane crossings were estimated at 15–47 ms after activation. Those depend
on an assumed camera delay and do not establish contact. The peak estimated
lift of 16.7–41.1 mm and upward speed of 126–220 mm/s came later.

Of 209 active exchanges, 158 sent new profiles and 51 retained the same
verified goal. Four openings had three or more consecutive unchanged
pitch steps in the early stroke. There were 27 adjacent changes of sign
where both steps on the same pitch axis exceeded 0.18°. In drop 32 the
elbow switched from −0.97° to +0.70° in 33 ms. In several attempts the
controller requested a return while the encoders were still moving upward.

Eight recordings show the ball rising away from the moving face and a
subsequent local low. The first rising pair reached the controller a median
125 ms before the next observed low. The return cue arrived a median 25.5 ms
before it and was already late on three of eight attempts. This comparison
uses the image timestamp for the low. Exposure and USB delay can leave even
less physical time. These are visible separations, not confirmed strikes.

## Reactive 6

The release detector, initial command, velocity setting, output limits and
joint learner stay the same. There is no queued trajectory or predicted
second strike. All adjustments use observations available at the read.

* On confirmed approach, taper the preceding acknowledged upward step into
  the next command. Require the ball to move downward toward the visible
  blade, over center and with clearance. Apply at most once per exposure
  in the first 100 ms, up to half the previous step or 0.68°, whichever
  is smaller. This can add lift even when the latest proposal is zero.
  Do not oppose an explicit lowering command. Apply the usual travel,
  pending lift and pitch limits.
* In a short rise below 3.8 apparent ball radii of center separation, use
  the recovery correction once per image, reduce it to 40% and preserve
  active upward proposals. The larger rise and near-face unload paths
  remain available.
* When the last accepted pitch step was at least 0.26°, limit the first
  step in the opposite direction to 0.34°. This applies during the
  near-face unload as well. It does not delay the opening.
* Drop 29 ended after 41.89 ms of status checks, including three wrist
  roll temperature confirmations that discarded a single outlier. The
  64.28 ms sample gap interrupted the stroke. For one verified outlier
  during active tracking, the owner can now skip that sample, verify
  fresh feedback and retain the existing goal. It must see new optical
  motion before resuming. No action is inferred across the gap. The
  pending inverse history is cleared while learned weights are kept.
  Unknown or repeated faults remain ineligible. Tested on a fake bus.

## Matched comparisons

Each replay starts with the same saved state and feeds back its own
rounded targets. The camera observations and encoders are fixed after
divergence, so these comparisons describe proposals only. The first
target matched on all nine. RMS is the root mean square change between
successive pitch increments, averaged across drops. The early target is
the approximate vertical displacement from the third command via the
local arm tangent. A flat step means all three pitch goals stayed fixed
during one of the first five exchanges.

| Version | RMS change | Reversals | Flat steps | Early target | Peak target |
|---|---:|---:|---:|---:|---:|
| Reactive 5 | 0.477° | 27 | 14 | 15.7 mm | 30.2 mm |
| Smaller opposing step alone | 0.458° | 27 | 14 | 15.7 mm | 30.0 mm |
| Opening continuation alone | 0.452° | 28 | 9 | 18.5 mm | 30.3 mm |
| Short rise correction alone | 0.407° | 7 | 16 | 15.7 mm | 30.4 mm |
| Reactive 6 | 0.367° | 7 | 10 | 18.5 mm | 30.3 mm |
| Reactive 5 with motor readout frozen at start | 0.480° | 27 | 14 | 15.7 mm | 30.1 mm |
| Reactive 6 with motor readout frozen at start | 0.354° | 7 | 8 | 19.0 mm | 30.0 mm |

The change reduced RMS on eight of nine recordings and increased it
slightly on drop 25. On ten earlier damped recordings, RMS fell on eight,
rose on two, and pooled reversals fell from 26 to 12. Both comparisons
use prior data. The frozen control shows that the improvement can be
explained by output shaping alone. There is no new evidence of an online
learning advantage or improved physical bounce height.

A separate 30 Hz response model fits each axis using the other eight
attempts and drives both command streams through the same model. Mean
modeled RMS acceleration fell from 198 to 159°/s², with seven improvements
in nine attempts. The original encoders measured 284°/s² by the same
finite difference, so the model understates abruptness. Mean absolute
baseline error was 0.18° shoulder, 0.17° elbow and 0.28° wrist flex.
Closed-loop validation on the arm remains outstanding.

## Reproduce locally

```powershell
$env:MUJOCO_GL = 'glfw'
.venv\Scripts\python -m scripts.bouncing.glide_audit --controls --detail
.venv\Scripts\python -m scripts.bouncing.glide_audit --earlier --detail
.venv\Scripts\python -m scripts.bouncing.reaction_timing_audit
.venv\Scripts\python -m scripts.bouncing.joint_report --speed 100
```

The dashed overlay in the local report compares Reactive 6 goals with
recorded Reactive 5 goals at the same exchange times. Only the blue
goals were actually sent. Select elbow flex on drop 32 for an example.
Use `--damping glide1` for subsequent Reactive 6 timing audits.
