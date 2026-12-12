# How much could a wider practice grid cover?

A grid spanning lateral position, depth and vertical speed could put a prior successful approach near **28 of 44** later misses in camera coordinates. Only **three** had such neighbors from at least five distinct successful launches. More shifts on the same few approaches leave large gaps.

| Variations per earlier approach | Misses with a nearby variation of an earlier win | From at least five winning launches | With any earlier approach including failures |
|---|---:|---:|---:|
| Original only | 12 | 0 | 22 |
| Lateral and depth, 49 | 21 | 2 | 30 |
| Lateral and vertical speed, 49 | 23 | 3 | 32 |
| Depth and vertical speed, 49 | 21 | 3 | 29 |
| All three, 343 | 28 | 3 | 33 |

Use the [TT1130](../tt1130_crossed_swings/README.md) mixed archive and its +6 timing. TT969 gets the 45 unusual TT957 approaches. TT994 gets those and the 53 unusual TT969 approaches. The first two columns use only the 28 and 58 respective earlier wins. Each approach contributes at most once to a target, regardless of how many grid points fit. The [TT1131](../tt1131_practice_recurrence/README.md) archive also includes standard shots, familiar approaches and earlier launches within a cohort. Those additional sources are excluded here.

First apply the optical bounce estimate where applicable. The unaltered crossing matches all 98 archived projections to 1e−12 in scaled units. On the free flight after any pending bounce, use seven levels per axis. Horizontal position varies in 15 mm steps to ±45 mm. Vertical velocity varies by 0.10 m/s per step to ±0.30 m/s, changing projected height by up to 45 mm over 150 ms. Count a match within the TT988 radius in six projected coordinates.

This exploratory screen measures proximity alone. There is no guarantee a shifted flight is physically supplied, sensed the same way or legally returnable by the earlier swing. [Earlier stereo checks](../tt1042_rendered_shifts/README.md) concern horizontal translations only. The modest difference between the 49-point grids and the scarcity of distinct launches argue for collecting new approach trajectories before scaling shifted labels. No inference-time search or live game was performed.

[Measurements and input digests](summary.json) · [Source](../../scripts/experimental/tt1132_practice_axes.py) · [Tests](../../tests/test_tt1130_crossed_swings.py)

Run `.venv/bin/python -m scripts.experimental.tt1132_practice_axes`. Verify all three studies with `.venv/bin/python -m pytest -q tests/test_tt1130_crossed_swings.py`.
