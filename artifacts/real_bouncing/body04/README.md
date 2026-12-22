# Body 04 · Forecasts on the real SO-101 encoder trace

[Protocol fixed before scoring](PROTOCOL.md) ·
[Aggregate measurements](scores.json) ·
[Predictor](../../../scripts/continual/bounce_servo.py) ·
[Replay](../../../scripts/bouncing/servo_score.py)

The 200 ms screen passed narrowly. Updating the memory beats freezing
on four axes. Gains are small enough to need replication on other sessions.
The elbow, both payload subsets and the 100 ms comparison favor freezing.
The stored native reference edges the learner at 200 ms.

| Horizon | Held-out axis measurements | Online | Frozen | Cold | Reversed | Native | Ramp | Still |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 33 ms | 283 | .028 | .023 | .031 | .025 | .019 | 1.324 | .008 |
| 100 ms | 265 | .158 | .151 | .170 | .574 | .175 | 3.441 | .275 |
| 200 ms | 271 | .340 | .349 | .350 | 3.519 | .339 | 4.421 | 1.745 |
| 300 ms | 274 | .458 | .630 | .477 | 7.706 | .484 | 4.619 | 3.794 |

Mean absolute encoder displacement error in degrees. A single write can
move multiple axes, and the same command contributes to multiple horizons.
At 200 ms the first five averaged .252° online vs .256° frozen and .328°
cold. Elbow error was .326° vs .298° frozen. In the payload comparison
19 trials per condition had measurements at 200 ms, with online .724°
loaded and .543° unloaded vs .666° and .497° frozen respectively.
Availability of both labels does not ensure the exact same pairs at every
horizon. No payload labels were used in learning.

The CL651 comparator uses the pooled 1,149 public transitions of Body 01.
At 33 ms it scores .894°. The extrapolation assumes initial rest with
reference equal to the measured position and supplies the entire raw goal
change converted to radians. This is a deliberate out-of-domain test.
A single native target can exceed one table action by a large factor.
CL694 could still transfer task information such as where to intercept.
A delayed step response cannot establish delay under continuous retargeting.

## Reproduce locally

```
python -m scripts.bouncing.servo_score <private-calibration-export>
python -m pytest -q tests/test_bounce_servo.py
```

The loader verifies the trace, actions, stored native model and payload
annotations against the local manifest. It uses the earlier study's split
time and the latest raw torque limit observation, with position timestamps
at host read midpoints. Writes use host completion. In this open recording,
the number of dropped samples is unknown. Of 331 motion writes, 303 have
eligible requests. A new motion or direct position write ends observation.
The historical native model used its own step eligibility criteria. The
reference reproduces that model's delayed acceleration, cruise, braking,
directional cap and endpoint offset.

The memory fits a regularized linear correction to a nominal 80 ms
delayed trapezoid using a shared bank of delays and axis, sign and limit
features. Coefficients are learned from the recorded motions in memory
only. The wrong-association control reflects each training action about
the starting encoder value. All axes and horizons for each new write are
scored before any of them enter memory. These were older arm movements
with different attachments. The result does not validate paddle tracking,
streaming, or a bounce. Neither raw samples nor fitted parameters are
included. Reproduction requires access to the original private export.
