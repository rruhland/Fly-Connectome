# CL1766 · Which timing can Desk 65 resolve?

**The next image stamp is predictable given its frame index. The return
forecast still misses by about one frame.** A 25-phase model of the public
stamp sequence predicted 73 of 80 later stamps within 1 ms. At the next
visible low on six later attempts, smoothing the rising arc reduced mean
absolute time error from 39.18 to 37.31 ms. A fixed 30 Hz fit gave 37.12 ms.
Omitting movement 58 reversed the smoothing gain. Keep the clock comparison
for offline evaluation. This test provides no physical exposure or contact
times.

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/desk_pace.py) ·
[Optical results](results.json.gz) · [Phase challenge](PHASE.md) ·
[Phase results](phase.json.gz) · [Stamp test](DELIVERY.md) ·
[Stamp results](delivery.json) · [Checks](../../tests/test_desk_pace.py)

## When did the next low appear?

Use [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65)
attempts 51–58. Freeze the first accepted low with two successive rises at
the second rise receipt. All eight supplied the three consecutive positions.
Follow [CL1664](../cl1664_grant_clock/README.md) on retained, reconstructed
and in-range positions. Use all available frame stamps through the second
rise for the clock. Keep rejected coordinates out of every estimate.
Fit the gap under gravity at 20 mm per held radius. Predict when it will
return to the first low height. As a second test, predict the downward
crossing halfway between that low and the first rising image. Grade this
one by interpolating two subsequent retained marks.

These are relative ball-to-face trajectories. Motion of the paddle enters
the gap. Exact exposure ages and separate ball positions are unavailable.
Only the local timestamps are reproduced from [CL1761](../cl1761_exposure_pace/PROTOCOL.md).
The full player's trajectory fit and activation logic are outside this test.

| Later measurements | Count | Host | Learned | Fixed 30 Hz | Phase alone | Velocity part | Reversed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Accepted low | 6 | 39.18 | 37.31 | 37.12 | 38.98 | 37.52 | 41.06 |
| Accepted descent crossing | 5 | 26.26 | 24.34 | 24.48 | 29.66 | 22.40 | 29.60 |
| Raw low | 7 | 42.17 | 38.09 | 37.94 | 43.29 | 36.97 | 46.24 |

Mean absolute errors in ms relative to activation's clock. Phase shifts the
old fit by the latest corrected frame offset. Velocity part takes the remainder
of the change. On first attempt 51 low error rose 9.51 → 12.62 ms while
crossing error fell 23.93 → 20.53. On the six later accepted lows, signed
bias changed from −29.46 to −28.60 ms. Four improved and two worsened.
Accuracy within one 30 Hz period went from three to four with none displaced.
The later low's image stamp was a median 109 ms after the forecast receipt.
For later crossings, two improved and three worsened. Within-period accuracy
went from two to three. Median stamp lead was 92 ms and the shortest 16 ms.
An image stamp may follow actual exposure by more than this lead.

| Attempt | Forecast receipt ms | Learned change ms | Predicted low ms | Accepted low ms | Crossing ms |
|---|---:|---:|---:|---:|---:|
| 51 | 200 | −3.1 | 290.5 | 303.1 | 253.0 |
| 52 | 233 | +17.3 | 346.3 | — | — |
| 53 | 233 | −10.2 | 347.9 | 421.3 | 397.0 |
| 54 | 233 | −4.0 | 425.5 | 452.7 | 414.6 |
| 55 | 167 | −3.0 | 233.1 | 206.9 | 182.6 |
| 56 | 166 | +1.4 | 227.6 | 260.3 | 207.9 |
| 57 | 166 | +1.3 | 231.1 | 260.9 | — |
| 58 | 233 | +19.7 | 322.1 | 356.7 | 325.5 |

Only 52 and 58 have a 48 ms interval in those three source marks. On both,
the host and learned estimates preceded even the left neighbor of the next
raw low. The entire 17.26 and 19.72 ms shifts therefore helped for every
possible event between its neighboring images. The raw low on 52 at
389.11 ms had no accepted counterpart. On 57 the first later accepted mark
already fell below the crossing level. Removing 58 from the later comparison
leaves **36.16 → 37.86 ms** on lows and **23.18 → 26.05 ms** on crossings.

The paired change in absolute loss is monotone in the target time, so its
extremes occur at the two bracket endpoints. Allow each target to vary
independently. On the later accepted lows the mean saving over host ranges
from .42 to 3.49 ms, and over fixed from −.29 to +.07 ms. The crossing
intervals are 1.62 to 3.86 and −.25 to +.14 ms. These bounds assume the
respective image brackets, with no claim that they contain an impact.

At 16 and 24 mm per radius learned low error was 56.24 and 23.45 ms on
the same later attempts. Using the [CL1514](../cl1514_setup_lesson/README.md)
two-mark secant instead, smoothing increased low error 32.46 → 34.79 and
crossing error 17.39 → 19.58. Scale and choice of source positions matter
more than the extra period fit in this small development comparison.

## Could the benefit be only a clock artifact?

[Rotate](../../scripts/continual/desk_pace_phase.py) the host rounding phase
on exactly the same coordinates, preserving frame order. Under a uniform
33.28 ms exposure hypothesis with 16 ms quantization, each block of 25
steps has 23 short and two long intervals. Relative to the same parabola
on the ideal clock, host phase alone moved the estimate by 6.56 ms on
average. Smoothing cut this to 1.10 ms and fixed 30 Hz gave 1.05 ms.
With a long source step the change was 16.29 → 1.29 ms. Against the
accepted low's index on the uniform grid, error over all phases instead
went from 31.88 to 32.37 ms. These are controlled sensitivity results.
The real exposure schedule is unknown.

## What can be predicted independently?

[Use only the stamp sequence](../../scripts/continual/desk_pace_delivery.py).
At the forecast receipt retain the two or nine rounding phases matching
every observed interval to within 1 ms. Include one additional same-batch
stamp on 58. Take the median predicted future stamp for each of the next
ten frame indices. At least one phase matched all ten later intervals
on every attempt, with multiple possibilities on three attempts.

| Mean absolute error ms | Last stamp + 32 ms per frame | Fixed 30 Hz | Fitted period | Matching phases |
|---|---:|---:|---:|---:|
| All 80 subsequently delivered images | 6.64 | 6.08 | 6.77 | .97 |
| 78 also stamped after the forecast | 6.80 | 6.21 | 6.91 | .99 |
| At seven supplied low indices | 6.86 | 7.50 | 8.60 | .13 |

The next stamp on 52 and 53 had already occurred by the receipt that
fixed the forecast. They drop out of row two. Worst matching-phase error
was 15.79 ms on 56. The last row supplies the ordinal retrospectively.
The host clock alone cannot tell which image will show the next low.
CL1514 already examined these schedules, so this remains a within-record
forecast check. No change to deployment, settings or motion.

## Verify

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) with
the public Git object available. From the repository root run

```sh
sha256sum -c artifacts/cl1766_desk_pace/files.sha256
.venv/bin/python -m pytest -q tests/test_desk_pace.py
```

To reproduce with the generated results absent in a separate copy, run

```sh
.venv/bin/python -m scripts.continual.desk_pace
.venv/bin/python -m scripts.continual.desk_pace_phase
.venv/bin/python -m scripts.continual.desk_pace_delivery
```

The three retained runs used .46 Python CPU seconds in total. The saved
CPU fields vary by run. Tests compare smoothed times to the CL1761
implementation and verify the original secant, observation boundary,
interval bounds, missing labels, archive contents and phase schedule.
