# TT1226 · High arcs and outer wings

The [TT1225 partner](../../scripts/experimental/tt1225_height_wings.py)
delivered three high balls and two wide right balls through independently
timed blade positions on the first 16 eligible TT1181 replays. No left
crossing met that test. These are development cases, reused while tuning
the search. The experiment measures the partner only.

| Measure on the same 16 earned replies | TT1180 | TT1225 |
|---|---:|---:|
| Legal partner deliveries | 16 | 16 |
| Actual flight crossed a timed blade position | 16 | 16 |
| High / right / left at a timed blade position | 0 / 0 / 0 | 3 / 2 / 0 |
| High / right / left at y = −1.40 m | 0 / 0 / 0 | 3 / 2 / 1 |
| High / right / left at y = −1.10 m | 0 / 1 / 0 | 0 / 2 / 0 |
| Missing comparisons at y = −1.10 m | 2 | 1 |
| Two or more major changes from the opening | 11 | 8 |
| Opposite sides, both at least 12 cm from center | 7 | 5 |
| Median absolute change in speed along y | 0.751 m/s | 0.940 m/s |
| Median interval between far paddle strikes | 1.616 s | 1.645 s |
| Ordinary partner fallback | 2 | 1 |

High means z ≥ 1.25 m. Right and left mean x ≥ 0.40 m and x ≤ −0.40 m.
The [TT1185 comparison](../../scripts/experimental/tt1185_switch_audit.py)
uses the y = −1.10 m crossing and actual bounce depth. Missing comparisons
contribute to neither change counts nor medians of differences. The
extra height and wing coverage cost some changes and did not shorten
the median interval in this sample.

## Which requests reached the intended position?

Of seven regular, six high, two right and one left requests, five of
the nine special requests produced timed crossings in the intended region.
All five also had a matching forecast. Times below run from separation
from the far paddle. Positions are ball centers in meters on the actual
post-bounce flight.

| Launch | Region | Time (s) | x | y | z |
|---:|---|---:|---:|---:|---:|
| 7951 | high | 0.9031 | 0.0283 | −1.3308 | 1.2557 |
| 8207 | high | 0.8803 | 0.1529 | −1.2343 | 1.2566 |
| 12323 | high | 0.9133 | 0.2382 | −1.2786 | 1.2969 |
| 8285 | right | 0.6176 | 0.4037 | −1.3561 | 1.0243 |
| 14816 | right | 0.5750 | 0.4063 | −1.3553 | 1.0195 |

Launch 7805 reached x = −0.403 m at y = −1.40 m. It crossed a supported
blade position elsewhere on the flight, but none verified at x ≤ −0.40 m.
The three missed high requests reached z = 1.237, 1.196 and 1.245 m at
y = −1.40 m.

## Method and scope

We replayed the original opening and issued arm commands through the
first earned legal return of each point. The event prefix and the
partner's incoming ball and carriage matched the archived TT957 point
in both conditions. The learner's existing arm reference was held
after the award. The held arm made one incidental touch under TT1180
and none under TT1225.
A timed position is a patch previously attained by the arm with time to
reach it. It does not prove the arm can recover there from the last swing.

The [probe](../../scripts/experimental/tt1226_height_probe.py) follows
the TT1015 convention on uninterrupted native samples between table
separation and the next impact or stop. It checks TT273 patches and
actual touches, then tries TT256 and TT261 if both were absent. A
separate extended TT261 and TT273 search gave the same sector counts.
Both partners used the [TT1220 clamp guard](../tt1221_clamp_audit/README.md).

TT1225 retains TT1180 for ordinary requests. For high and wing requests
it extends the incoming forecast from 0.95 to 1.16 s and ranks candidate
flights at the requested depth without TT54's 1.20 m height ceiling.
It prefers a verified patch in the requested region. A reachable nearby
flight or the existing search can still win if the attempt fails.
The native impact checks, paddle limits, live contacts and referee apply
throughout. Requests stay inside the partner.

Enter `tt1225_height_wings.enabled(arena)` in the existing game context.
It installs TT1180 and TT1220. Reproduce this development probe from
the repository root with `python -m scripts.experimental.tt1226_height_probe`.

[Summary](summary.json) · [Both sets of trajectories and source hashes](pairs.json.gz)
