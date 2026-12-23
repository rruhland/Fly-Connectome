# Desk 64 — Reactive 8

## What changed

Review of the two recorded Reactive 7 drops showed a strong lift followed by
a hold in one and a late, weaker lift followed by a downward movement in the
other. The ball moved toward the tip both times. Motion at the instant of
contact is uncertain with 20 fps cameras. All results below are offline.

* [Opening](../../../scripts/continual/bounce_response8.py) divides signed
  travel around 100 ms by the actual first pitch demand. A quarter of the
  new response enters the weight each time, bounded to retain at least half
  the wrist allowance. Delayed, missing and interrupted openings are skipped.
  A new Ready pose starts at zero. The CL694 motor still saves its learning.
* [Stroke](../../../scripts/continual/bounce_stroke8.py) shares a same-direction
  opening with more weight on the fast, high-leverage elbow. At most 3.4°
  total on this path, under the existing 3° per-axis opening ceiling.
  A delayed first request can still open normally. With visual approach
  and measured upward movement the controller can yield some of the raised
  target toward the starting pose. It begins before visual confirmation of
  the rebound, while delayed physical motion continues upwards.
* [Rebound](../../../scripts/continual/bounce_rebound8.py) checks separate
  ball and blade motion, observed slowing and descent. The wrist can
  corroborate one missing trough. A low rise lets the joints reload together
  using the acknowledged lift as a scale. A high, fast rise leaves more time
  for recovery. Repeat approaches use a narrower near-face band. Commands
  retain the learner's differential input. Pan and roll retain direct
  steering. No generated ball state or timed sequence enters the controller.
  Optical holds clear phase and velocity history. The stuck-ball handler
  takes precedence. Replay verifies the logged phase of every affected read.

## Matched offline comparison

Fit a causal response curve for each pitch joint on 40 preceding 100°/s
records at output 400. Evaluate on ten later Reactive 7 logs, including
two paired video recordings. Reissue the actual proposals first. Replay
each alternative on the same observations and initial motor memory, feeding
back its own rounded commands. Retain the original camera release context.
The between-drop comparison uses the preceding recorded encoder response.
The later five logs are a transfer check, not blind validation. No simulation
state, offline response model or future exposure is available to the live
controller.

| Mean per attempt, ten logs | R7 | R8 |
|---|---:|---:|
| Modeled speed near first arrival, mm/s | +87.4 | +103.2 |
| Modeled peak displacement, mm | 20.8 | 24.3 |
| Reads moving all three pitch targets | 8.9 | 11.5 |
| Reads leaving all three targets still | 8.8 | 6.1 |
| Maximum change of a pitch increment, degrees | 1.424 | 1.143 |
| RMS change of pitch increments, degrees | 0.323 | 0.303 |
| Modeled pitch acceleration RMS, degrees/s² | 114 | 126 |
| Adjacent reversals across three pitch axes | 0.7 | 5.3 |

The extra recovery and drive require reversals. There were fewer pauses and
smaller command changes overall, but estimated acceleration rose and five
of ten individual tapes had larger increment RMS. Mechanical smoothness
needs a live comparison. First arrival speed improved in eight, fell in
two (41 and 49). The extra five averaged 79.2 to 100.4 mm/s. Earlier
Reactive 5/6 records 24–40 gave mixed results. Excluding 33 (short) and
39 (vetoed), mean pitch increment RMS was 0.301 vs 0.304 degrees. Short
records with gaps can look worse. Optical holds were kept.

| Velocity window, mm/s | R7 encoders | R7 model | R8 model | R8 timing range |
|---|---:|---:|---:|---:|
| 41 first arrival | +178 | +172 | +139 | +90 to +155 |
| 41 return | −12 | −7 | +50 | +12 to +80 |
| 42 first arrival | +58 | +56 | +93 | +26 to +145 |
| 42 return | −81 | −96 | +20 | +3 to +75 |

First arrival uses the old starting-plane estimate. For the return, use
the frames surrounding contact minus a 30–90 ms camera delay, yielding
300–410 ms and 252–360 ms from trigger. Report a 66 ms central difference
around the midpoint and sensitivity to moving that midpoint across the
window. The ranges only vary timing. First speed error on the ten R7
logs averaged 9.3 mm/s absolute, reaching 47 on one. The model also
understates measured acceleration. It cannot reproduce flex, lash,
spin or how an earlier strike changes the ball trajectory.

Waiting for separation to start unloading gave −48 and −41 mm/s on the
two returns in the first prototype. Encoder recovery started at +68 and
+67 ms in the selected build, then visible separation at +200 and +167 ms
allowed another drive. Closing the loop on the fitted pitch encoders
instead of using recorded encoders yielded +52 and +23 mm/s on return.
Shifting the assumed servo lag by ±12 ms still gave positive midpoint
estimates. Nine of ten tapes supplied a rebound cue. One lost too much
evidence. Frozen within-drop motor readout and fixed zero pitch weight
matched the new first speeds. The evidence favors the controller change
and removal of excessive suppression. It does not establish an advantage
from learning, a physical strike or sustained bouncing.

## Repeat

From the project root with private clips and numeric logs in runs/ready,
using the local virtual environment, run

```powershell
python -m scripts.bouncing.reactive8_audit --controls
python -m scripts.bouncing.clip_review runs/ready/clips/1798055941999498100.zip runs/ready/clips/1798055948389627300.zip --compare-reactive8 --out runs/ready/clips/reactive8.html
```

For an attended drop test see [the launcher guide](../../../REAL_BOUNCING.md).
Compare signed first-arrival speed, the visible return stroke, near-tip
drift and the reset. Keep all recordings and local learning state private.
