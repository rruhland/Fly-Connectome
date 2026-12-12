# TT1405 · How far could a faster block take mixed play?

**Test earlier lowering on both wings above 4.75 m/s.** This exploratory
cutoff catches 14 distinct failures with three incumbent wins at risk.
It leaves 22 other failures. No new stroke was executed.

## What repeated

| Prior tape | Median | First earned legal / seen | First fast wing per point | Later fast wings in that point |
|---|---:|---:|---:|---:|
| TT1286 | 3 | 9/12 | 4/11 | 1/2 |
| TT1355 | 2.5 | 9/12 | 5/10 | 1/2 |
| TT1366 | 2 | 8/12 | 3/9 | 0/2 |
| TT1391 | 2 | 8/13 | 2/7 | 0/0 |

Use all 48 historical starts, including failed feeds and the TT1391
replacement opening. All 49 playable openings scored. For each earned
delivery, hash the shot and entire point event sequence through the
incoming bounce. Verify the same public preparation and onset packet,
award and diagnostic labels on duplicates. There were 59 singleton
histories, 17 seen twice, three seen three times and three seen four times.
Thus 66/114 earned awards become 46/82 across distinct physical prefixes.
Memory digests can differ. These are overlapping branches from the same
12 assignments. Changed strokes alter later arrivals. Repeated wings
require survival of earlier wings and their 2/6 success cannot identify
a sequence penalty.

## Which errors a block might address

Mirror [TT1385](../../scripts/experimental/tt1385_low_starts.py) across
the centerline. Use the first public swing reading, longitudinal speed
above 4.25 m/s and linear lateral projection past ±20 cm at y = −1.53 m.
The prior returned 6/18 left, 5/13 right and 35/51 elsewhere. On 14/20
wing losses and 2/11 wing wins the ball left rising above 4 m/s with
less than 2.5 m/s forward speed, the [TT1310](../tt1310_height_readout/README.md)
criterion. No other failure had that signature. Departure is a diagnostic
only. Of 16 other failures, six lacked contact.

| Speed cutoff | Mixed earned wins at risk / seen | Winning openings selected | TT1389 fixed left saves / losses |
|---|---:|---:|---:|
| 4.25 | 11/31 | 3 | 5/1 |
| 4.75 | 3/17 | 0 | 5/1 |
| 5.00 | 1/10 | 0 | 2/0 |
| 5.25 | 0/6 | 0 | 1/0 |

The cutoff was chosen after inspection. [TT1389](../tt1389_native_direction/README.md)
provides 18 historical single-stroke comparisons. Three share exact mixed
prefixes (6381, 8862, 2871), with one save on 2871. Treat all as development.

**Short falsification.** Freeze the existing left block. Practice the same
early shoulder and elbow lowering on separate right arrivals with a
separately rewarded constant roll offset. Compare against prior on the
first 12 eligible paired approaches from unused mixed launches, one
per launch. Apply the 4.75 rule to openings too. Stop if either side
has no net gain or an opening regresses. Require three net saves to
extend to whole games. Missing coverage is inconclusive. Use only public
vision and encoders during the swing. A quarter of eligible faults saved
with all wins retained would yield roughly three to four extra awards
on these 82 fixed approaches.

## Remaining budget

With one certain opening and 29 earned deliveries, a constant independent
failure rate would need to stay below about 2.36% for half to reach 30.
Even granting perfect repair of **all** fast wings above 4.25, the first
earned failure rate is 3/26 and later failures are 13/56. Holding the
first rate fixed leaves a later budget of 1 − (0.5 × 26/23)^(1/28) =
2.02%, against 23.2% observed after removing those losses. The pooled
later residual is similar at 15/65. This calculation freezes exposure
and assumes a constant later hazard and no replacement feeds. It cannot
predict continued play or establish a ceiling on a changed player.

[Source](../../scripts/experimental/tt1405_mixed_budget.py) · [Rows, hashes and sensitivity](summary.json) · [Tests](../../tests/test_tt1405_mixed_budget.py)

Run `.venv/bin/python -m scripts.experimental.tt1405_mixed_budget` from the repository root.
