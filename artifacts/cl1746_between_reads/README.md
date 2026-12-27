# CL1746 · What the encoders miss during a strike and after a stop

**The new panel's one-power advantage disappeared with identical commands and
identical joint positions at every read.** Motion between reads changed by
less than .048° per joint. After expiry, two matching encoder packets still
coincided with appreciable simulated blade motion on 173 of 202 holds.
Keep the original safeguards. Test the response between samples before
relying on a small gain. Measure actual blade movement independently of
encoder settling when assessing readiness.

[Plan](PROTOCOL.md) · [Replay](../../scripts/continual/between_reads.py) ·
[Scoring](../../scripts/continual/between_reads_score.py) · [Results](results.json.gz) ·
[Follow-up plan](HOLD.md) · [Observer](../../scripts/continual/between_reads_hold.py) ·
[Forecasts](hold.json.gz) · [Tests](../../tests/test_between_reads.py)

![The elbow matches at every reading, yet the second powered rise falls below threshold. The flexible blade continues moving after two unchanged readings.](observability.svg)

The figure uses one combined movement on 172603. The left panel subtracts
the usual linear motion from a path that progresses earlier within each
segment. All three pitch axes change. The right panel compares the usual
response with the same trajectory rendered with blade compliance disabled.
The two panels ask separate questions on the same commands.

## During play

Reissue all 216 histories from [CL1741](../cl1741_timing_margin/README.md).
Change how shoulder, elbow and wrist flex move up to each 32 ms response
knot. Ahead and behind preserve the direction and endpoint speeds of each
undisturbed segment. The cubic rounds the velocity discontinuity after
the modeled 7 ms write and allows overshoot. Add the same recorded settling
disturbance. All five positions match exactly between paths at 30 Hz.
Maximum error against the independent CL1494 joint model was 1.74 × 10⁻¹⁴
degrees or less. Original nominal contact fields matched within 2 × 10⁻¹³.
Tests compare every contact with the original evaluator on 2,808 reissues.

Each entry gives consecutive powered lifts at 45 / 50 mm summed over 24
offers. Count from physical contact two, with surface speed above 50 mm/s
and contact before expiry. The last column takes each offer's minimum
over the linear path and both monotone changes at 13 offsets within ±10 ms.

| Panel and movement | Linear | Ahead | Behind | Cubic | Monotone and timing minimum |
|---|---:|---:|---:|---:|---:|
| Earlier original | 36 / 34 | 36 / 34 | 33 / 32 | 36 / 34 | 28 / 28 |
| Earlier preparation | 36 / 33 | 34 / 34 | 35 / 33 | 35 / 34 | 30 / 29 |
| Earlier timing | 34 / 34 | 32 / 32 | 34 / 34 | 34 / 34 | 31 / 30 |
| Earlier combined | 39 / 38 | 38 / 38 | 39 / 38 | 38 / 38 | 34 / 33 |
| New original | 26 / 25 | 26 / 25 | 27 / 26 | 27 / 26 | 25 / 23 |
| New preparation | 27 / 26 | 27 / 26 | 27 / 26 | 27 / 26 | 25 / 22 |
| New timing | 26 / 25 | 27 / 25 | 27 / 25 | 27 / 25 | 25 / 23 |
| New combined | 27 / 27 | 27 / 26 | 27 / 27 | 27 / 27 | 25 / 21 |
| New combined with startup timing | 27 / 26 | 27 / 25 | 27 / 26 | 27 / 26 | 25 / 23 |

At nominal timing the earlier combined movement gained three powers at
45 mm with none lost. Two gains survived both monotone changes. On 172603
the second powered rise fell from 45.26 to 42.90 mm. On the new setups the
one gained opening survived. The original gained a second power on 173704
when moving behind, at a radius of 75.85 mm on a 76 mm disk. The combined
movement earned one there. Omitting the best setup, the combined advantage
was +2 / +1 / +4 on the earlier setups and 0 / 0 / −1 on the new ones for
linear / ahead / behind. Reversing the settling polarity gave new margins
of 0 / 0 / −1. Suppressing it gave +2 / +2 / +2.

The 45 mm minima above reached one, two and three powers on 20 / 7 / 1
earlier original offers and 22 / 10 / 2 combined. New counts were 19 / 5 / 1
and 19 / 6 / 0. All four medians were one. Four first offers contributed six
earlier powers and two new powers per player in this comparison. No path
at recorded timing earned a fourth. These histories include prior bounce
practice. Altered physics uses fixed camera decisions and expiry. Only the
archived trajectories had coupled optical feedback.

## What kept moving

Use the same active window per tape for 206 activations. Ten never
activated and four remained open. Speed and jerk divided by speed are
medians over movements. Turns are total sign changes above 3°/s on each
axis in pan, shoulder, elbow, wrist and roll order. Compare jerk within
a clock. Piecewise interpolation at 600 Hz emphasizes the model's corners.

| Series | RMS speed °/s | Jerk / speed s⁻² | Turns by joint |
|---|---:|---:|---|
| Issued 30 Hz | 24.02 | 528 | 0 / 726 / 734 / 745 / 258 |
| Sampled 30 Hz, all paths | 18.52 | 471 | 0 / 727 / 697 / 734 / 226 |
| Linear 600 Hz | 18.73 | 53,893 | 0 / 782 / 744 / 749 / 268 |
| Ahead 600 Hz | 18.94 | 52,279 | 0 / 794 / 750 / 765 / 268 |
| Behind 600 Hz | 18.97 | 54,943 | 0 / 808 / 744 / 764 / 268 |
| Cubic 600 Hz | 18.96 | 30,209 | 0 / 856 / 809 / 806 / 268 |

The cubic lowered normalized jerk by 44% while increasing turns from 2,543
to 2,739. Its median blade travel over the next 500 ms after expiry rose
from 12.09 to 12.19 mm. For the linear path, joint travel had median .119°
and maximum 3.303°. The largest excursion beyond any joint's start-to-end
interval was .390°. Extend the final hold in 35 of 202 histories to cover
the full half second. No commands change during the extension.

At the first pair of equal five-axis counts following expiry, check the
next 100 ms for excursions over 1 mm or speeds over 50 mm/s. Linear,
behind and cubic flagged 173 of 202. Ahead flagged 172. The only disagreement
was startup timing on 173733. In the exploratory follow-up, setting both
flex gains to zero on the same linear paths left **six flags**.
This isolates model sensitivity. The cause and duration of any physical
vibration remain unknown.

## Could the camera warn us?

The [follow-up](HOLD.md) used the pitch encoder history up to the equal
readings and side-camera paddle centers available by expiry. Carry learns
two vibration frequencies across movements while refitting gains on the
current stroke. Reset uses this stroke alone. Frozen keeps the first fit.
The simulation family motivated the frequency range. The observer received
no actual frequencies or setup labels. Error is mean absolute error of the
larger of excursion in mm and speed divided by 50 mm/s.

| Original player | Histories | Carry | Reset | Frozen | Generic | Single mode |
|---|---:|---:|---:|---:|---:|---:|
| Earlier first | 4 | 1.24 | 1.24 | 1.24 | 2.43 | 1.01 |
| Earlier later | 19 | .84 | 1.60 | 1.23 | 1.53 | .98 |
| New first | 3 | .62 | .62 | .62 | .47 | .68 |
| New later | 18 | 1.85 | 1.88 | 1.79 | 1.61 | 1.25 |

The earlier carry advantage over frozen vanished without setup three.
After restoration on the new panel, carry error was 2.16 against 1.78
reset and 1.00 with one mode. Across all players the first equal reading
fell within the archived trace on 197 holds. Five used the generic fallback
for insufficient observations. Carry missed 15 of 168 flags and issued nine
false warnings on the 29 others. The five holds needing extra encoder
samples all had motion flags. All outcomes are repeated simulation cases.
This screen supports neither a stop indication nor an automatic restart.

## Reproduce

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) at the
repo root. Check the retained outputs directly with

```sh
sha256sum -c artifacts/cl1746_between_reads/files.sha256
.venv/bin/python -m scripts.continual.between_reads_score
.venv/bin/python -m pytest -q tests/test_between_reads.py
```

For a fresh reconstruction in a separate copy with only the generated
archives and figure absent, run the following in order. The retained replay
and forecast runs used 16.02 and 4.41 CPU seconds including compilation.
The archives include CPU measurements which vary by run.

```sh
.venv/bin/python -m scripts.continual.between_reads
.venv/bin/python -m scripts.continual.between_reads_hold
MPLBACKEND=Agg .venv/bin/python -m scripts.continual.between_reads_plot
```
