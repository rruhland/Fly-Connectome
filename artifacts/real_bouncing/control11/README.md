# Control 11 · One-release rehearsal

[Protocol](PROTOCOL.md) · [Development](dev.json) · [Nominal](nominal.json) ·
[Load](load.json) · [Lag](lag.json) · [Rehearsal](../../../scripts/bouncing/attempt_score.py)

| Policy | Nominal | Load | Lag | Total | First 1.5 s | 12–20 cm | Expired |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Passive hold | 15 | 14 | 13 | 42 | 42 | 13 | 0 |
| CL694 | 37 | 19 | 14 | 70 | 45 | 28 | 2 |
| Goal frozen inverse | 23 | 30 | 23 | 76 | 46 | 38 | 4 |
| Goal selective updates | 23 | 30 | 26 | 79 | 46 | 42 | 3 |
| Goal full issued updates | 22 | 18 | 22 | 62 | 44 | 28 | 1 |
| Cold | 25 | 14 | 12 | 51 | 40 | 16 | 3 |

On each of 12 initial conditions the camera pipeline saw a release. Seven
triggers came at 133 ms, three at 200 ms and two at 233 ms. No joint target
moved in the stationary prefix. A development assertion found a rounding
difference from CL458 startup. The attended code discards the first two
empty proposals and retains the actual held target. The 8° reference
constraint clipped five decisions for selective learning and six frozen.
A censored trial reached the time limit. Expiry ends a rehearsal early,
so later passive bounces cannot add to its score.

Selective updates improved on hold eight times, tied twice and lost
twice. They beat full updates five times and lost once. The entire
three-rise improvement over freezing came on seed 12504. This fails the
robustness check after removing the largest gain. Compared to CL694,
four wins and five losses included an 18 vs 6 loaded win and a 4 vs 13
nominal loss. Keep the original, frozen and selective controllers available.
Timing and missing sightings still materially affect outcomes.

This is the first test here of the passive waiting interval and the
asynchronous image marks in the single-release runner. It still has
idealized receipt delay, simulated dynamics and synchronous survey data.
The servo bus is in memory and time is virtual. A separate real,
stationary six-second camera poll yielded 118 aligned pairs. Time from
the table frame stamp to the first eligible control read was median
71 ms and p95 87 ms. This excludes camera exposure latency and motor
transport. No trial here established a physical bounce.

Use the [Control 07 environment](../control07/README.md). Run
`python -m scripts.bouncing.attempt_score dev nominal load lag` and
`python -m scripts.bouncing.practice --demo`. The latter saves a private
numeric log and checks its requests against reconstructed proposals.
Seed 474 produced five rises and 66 exchanges on the demo. Two independent
edits to exchange 38, changing the issued or requested movement, were
both detected. Replay conditions on recorded optical points and feedback.
It cannot verify the original image reconstruction or prove contact.
