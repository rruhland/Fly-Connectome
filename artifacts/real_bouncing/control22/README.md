# Control 22 · Continuous correction from measured steering effects

[Protocol](PROTOCOL.md) · [Learner](../../../scripts/continual/bounce_steering.py)
· [Driver](../../../scripts/bouncing/center_score.py)
· [Replay](../../../scripts/bouncing/steering_report.py)

The correction direction mattered. The online version beat reversal by
56 rises, but lost 19 to fresh PAN and 36 to frozen PAN on 14 new
releases. Keep this controller in simulation. The public observation
and response measurement can be used during replay of physical logs.

## Mechanism and development

Use the [Control 21](../control21/README.md) response measured on 146
visible returns after randomized steering changes. With offset measured
in 20 mm units and cue in 0.04 m/s units, the correction is
`−b d / (1 + b²)`, limited to a norm of one. Here d is the predicted
two-axis return offset and b is the fitted scalar response. This
regularized inverse gives a continuous signal at every eligible forecast.
The original table motor converts the cue into direct joint increments.
Measured outcomes arrive only after a verified command, later feedback
and the observed descending ball. The controller receives no score,
contact truth, regime, switch label or future observation.

On the same eight development releases, online steering moved all 89
eligible approaches vs five of 84 for the threshold method. It observed
80 matched outcomes. The [mixed](screen/mixed.json) and [loaded](screen/load.json)
scores totaled 98 online, 94 fresh PAN, 87 carry PAN, 87 both memories,
109 fixed steering, 94 location only and 63 reversed. The online result
had 75 target-band rises vs 66 fresh. It passed the development screen,
though removing the largest gain reversed the advantage over fresh.

## Held results

Each panel began with separate histories. Switch used two nominal,
two mixed and two loaded releases, retaining the current learner
throughout. The camera survey restarted at regime entry. The table
camera turned at 400 ms on every release. Each difference compares
independent closed-loop trials on the same seed.

| Method | [Nominal](held/nominal.json) | [Load](held/load.json) | [Switch](held/switch.json) | Total | First 1.5 s | 12–20 cm | Height MAE, mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh PAN | 48 | 42 | 95 | 185 | 52 | 112 | 36.67 |
| Carry PAN | 43 | 39 | 74 | 156 | 53 | 85 | 39.67 |
| Online steering | 35 | 43 | 88 | 166 | 55 | 109 | 34.00 |
| Both memories | 47 | 36 | 67 | 150 | 52 | 100 | 34.34 |
| Fixed steering | 50 | 46 | 74 | 170 | 54 | 107 | 34.23 |
| Location only | 46 | 36 | 90 | 172 | 54 | 106 | 37.34 |
| Reverse | 23 | 32 | 55 | 110 | 53 | 68 | 37.50 |
| Cold motor | 16 | 16 | 30 | 62 | 51 | 26 | 53.25 |
| CL694 | 4 | 4 | 6 | 14 | 14 | 14 | 15.32 |
| Frozen PAN | 53 | 48 | 101 | 202 | 52 | 124 | 35.08 |
| Reset steering | 49 | 40 | 82 | 171 | 54 | 113 | 33.37 |

Online retains the steering response but starts the motor at the table
fit each drop. Both retains the steering and motor fits. Reset learns
both during play and restarts both each drop. Fixed holds steering at
the probe fit with normal within-drop motor learning. Location keeps
the fitted intervention slope but uses just the incoming offset. Reverse
flips the online signal. Cold has no acquired table inverse and uses the
probe-trained steering. Original CL694 lacks PAN and earns one rise on
each release. Frozen PAN fixes the motor inverse, with the usual camera
updates and table steering.

| Online minus comparator | Wins | Ties | Losses | Gain | Without largest gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh PAN | 5 | 1 | 8 | −19 | −25 |
| Carry PAN | 7 | 1 | 6 | +10 | +1 |
| Both memories | 6 | 5 | 3 | +16 | +4 |
| Fixed steering | 5 | 4 | 5 | −4 | −11 |
| Location | 4 | 3 | 7 | −6 | −12 |
| Reverse | 11 | 2 | 1 | +56 | +47 |
| Frozen PAN | 2 | 3 | 9 | −36 | −41 |
| Reset steering | 4 | 7 | 3 | −5 | −11 |

The online learner changed issued targets in all 14 drops, earliest at
exchange 27 including the 500 ms stationary prefix. It corrected all
150 eligible turns and received 132 labels. On each panel the first
rise sequences matched exactly across online, both and reset. Later,
18103 earned 7 online vs 18 reset and 17 fixed. At 18305 the transition
to load cost ten vs fresh PAN. Three extra early rises over fresh did
not compensate for shorter later sequences. This rules out deploying
the continuous correction unchanged. In particular, the direction
contrast alone is insufficient evidence for adding more steering.

## Check early forecasts on a practice recording

The report observes the table player's early arrival estimates with
zero additional steering. It reconstructs issued angles, encoder feedback
and the later visible return, and verifies the original decisions by
replay. It compares mean Euclidean error and the number of predicted
offsets pointing more than 90 degrees away from the observed one. Each
file starts with the same randomized probe fit. It cannot send actions.

| Local demo | Exchanges verified | Matches / turns | Predicted median lead | Online / fixed / location error, mm |
| --- | ---: | ---: | ---: | ---: |
| PAN | 195 | 15 / 16 | 126.90 ms | 8.56 / 8.70 / 12.04 |
| SWEEP | 120 | 7 / 9 | 144.15 ms | 10.87 / 10.88 / 21.48 |

These demos overlap development seeds. The lead is estimated by the
player, and the error uses measured camera positions. Neither is an
independent simulator score. No physical bounces were collected.

Run under the [Windows practice setup](../vision09/README.md).

```powershell
python -m scripts.bouncing.center_score --continuous mixed load
python -m scripts.bouncing.center_score --continuous --held nominal load switch
python -m pytest -q tests/test_bounce_steering.py
python -m scripts.bouncing.practice --demo-pan
python -m scripts.bouncing.practice --demo-sweep
```

Pass the two saved numeric log paths as arguments to
`python -m scripts.bouncing.steering_report`. The same audit accepts
verified PAN and SWEEP logs from Ready.
