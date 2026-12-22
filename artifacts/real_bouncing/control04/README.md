# Control 04 · Estimating delay did not fix strike timing

[Protocol and amendment](PROTOCOL.md) ·
[Model](../../../scripts/continual/bounce_lag.py) ·
[Evaluator](../../../scripts/bouncing/lag_score.py)

The revised model distinguished all three delay conditions by the end
of each held episode. Advancing the table inverse still **failed** the
predeclared comparison. Keep the current live shadow unchanged.

| Four drops each | CL694 | Cold | Goal frozen | Adaptive lead | Constant | Wrong association |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Development](dev.json) | 18 | 17 | 46 | 34 | 26 | 45 |
| [Development revised](revised-dev.json) | 18 | 17 | 46 | 21 | 28 | 37 |
| [Nominal](revised-nominal.json) | 66 | 20 | 62 | 62 | 11 | 62 |
| [33 ms](revised-delay.json) | 20 | 19 | 45 | 40 | 25 | 55 |
| [67 ms and load](revised-load.json) | 10 | 16 | 15 | 16 | 12 | 23 |

Counts are qualified simulated rises. Nominal final lag estimates were
all below .01 tick. Estimates were 1.73–1.94 ticks under two ticks of
delay and 3.96–4.00 under four. Under the largest shift, adaptive height
error averaged 55.4 mm vs 41.4 mm without correction. Wrong pairing
actually won both delayed panels. A change in timing alone can move the
ball into a more favorable trajectory. These paired trials do not show
a causal performance benefit from correct lag estimation.

A shared linear impulse response predicts the next 30 Hz joint change
from the preceding 12 reference increments on the 60 Hz clock, including
zero between writes. Four time shifts compete on clipped absolute errors
with exponential forgetting. The earlier estimate uses CL651 table
movements alone. The revision updates the response on two archived CL694
drops and changes how timing is applied as described in the protocol.
No score, contact or true delay reaches the policy. Lag traces are in
60 Hz ticks, one entry per command opportunity through expiry, including
diagnostic estimates in the uncorrected roles. "Goal frozen" freezes
the motor inverse only. Optical updates and steering continue.

```
python -m scripts.bouncing.lag_score dev
python -m scripts.bouncing.lag_score --revised dev nominal delay load
python -m pytest -q tests/test_bounce_lag.py
```

Use the same Windows MuJoCo rendering setup as Control 01. Tiny image
differences can change closed-loop totals. The additional latency is an
experimental intervention in the simulator. It is not a measurement of
the present arm or evidence of a physical bounce.
