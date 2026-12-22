# Vision 10 · Resolving an impact seen at two different times

[Protocol](PROTOCOL.md) · [Estimator](../../../scripts/continual/bounce_range.py)
· [Development](dev.json) · [Nominal](nominal.json) · [Load](load.json)
· [Lag](lag.json)

The wrist mark aligned to a fixed frame may interpolate through a sharp
reversal. When stereo misses the fixed ray unusually far near the face,
use the last two paired observations on descent to predict lateral
position. Pick the closest point on the fixed ray. Keep ordinary stereo
after gaps, for rapid sideways motion, for nearly vertical sight lines
and for corrections exceeding 55 mm. The adaptive threshold is three
times the median error above 75 mm, floored at .8 mm after four sightings.
The fixed comparator uses 1.5 mm throughout.

On the same 710 available optical points during plain selective play,
adaptive correction changed 106, reducing their mean position error
from 21.88 to 14.05 mm with 24 regressions. Fixed changed 74, reducing
mean error from 25.28 to 13.75 mm with nine regressions. These means
cover different sets. Each method saved about 1.2 mm averaged over
all available frames. Truth at exposure is evaluator-only. Neither
method increases the number of paired detections.

## Closed loop

Four fresh drops per column. First counts events by 1.5 seconds, band
counts 12–20 cm, MAE is measured against 16 cm on qualified flights
only and cap counts runs reaching the six-second simulation limit.

| Controller | Nominal | Load | Lag | Total | First | Band | MAE mm | Cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CL694 | 25 | 17 | 26 | 68 | 41 | 35 | 46.0 | 0 |
| Selective with extra Goal cues | 31 | 25 | 36 | 92 | 43 | 52 | 41.8 | 0 |
| Plain frozen | 35 | 23 | 23 | 81 | 42 | 43 | 41.1 | 1 |
| Plain selective | 43 | 23 | 23 | 89 | 42 | 49 | 40.7 | 1 |
| Adaptive range frozen | 51 | 29 | 52 | 132 | 45 | 95 | 31.4 | 5 |
| Adaptive range selective | 49 | 34 | 44 | 127 | 45 | 89 | 34.2 | 4 |
| Fixed range selective | 56 | 35 | 47 | 138 | 45 | 102 | 31.2 | 6 |
| Adaptive range cold | 25 | 16 | 19 | 60 | 49 | 18 | 62.8 | 0 |

Adaptive range gained 38 over plain selective, 26 excluding the best
change. Nine wins, one tie and losses of 2 and 12 on 13203 and 13204.
The fixed tolerance won four, tied seven and lost one against adaptive.
Learning this threshold offered no demonstrated benefit. Adaptive range
selective lost five to its own frozen motor despite a six-rise gain on
13302. The comparison with cold supports carrying the table inverse.
The fixed version needs its own matched motor controls. Small panels,
rendered images, clean clocks and a simulated drive limit interpretation.

The [extra Goal cues](../control13/README.md) are omitted in all range
conditions. The table drive, approach steering, mount correction and
arrival prediction remain. No simulator state is passed to the policy.

Under the [Vision 09 environment](../vision09/README.md), run
`python -m scripts.bouncing.range_score dev` and then
`python -m scripts.bouncing.range_score nominal load lag`.
