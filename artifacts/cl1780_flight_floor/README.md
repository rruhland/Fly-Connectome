# CL1780 · Save some upward travel for the next flight

**Some weak drops can produce two consecutive useful flights.** The search found 15 timing-robust pairs in 56 offers when allowed to change the first authorized movement without adding rapid turns or substantial travel after expiry. Waiting for the first rising observation reduced this to nine. The ordinary player produced five. No movement found three across all timings.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/flight_floor.py) · [Results](results.json.gz) · [Tests](../../tests/test_flight_floor.py) · [Hashes](files.sha256)

## Where the next lift came from

All .62 releases in the later [CL1755](../cl1755_strike_lookup/README.md) and ordinary [CL1774](../cl1774_landing_play/README.md) films are included. On 52 of 56 reference trajectories the third physical impact occurred. Four left the disk. Three of the 52 occurred after expiry. The target starts on physical impact two. Each scored rise must reach 45 mm before another interruption of the streak, with the impact strictly before expiry. Every 45 mm streak here also passed the extra test of upward paddle speed above 50 mm/s. Score nominally and by the minimum over 13 timing shifts in ±10 ms.

| Earliest change | Quiet required | Nominal lifts / pairs | Minimum lifts / pairs | Minimum 50 mm pairs | Median minimum height through two, mm | Measured rapid turns |
|---|---|---|---|---:|---:|---:|
| Ordinary | — | 61 / 10 | 52 / 5 | 5 | 23.3 | 29 |
| Activation | No | 80 / 26 | 70 / 18 | 6 | 40.2 | 23 |
| Activation | Yes | 74 / 21 | 67 / 15 | 6 | 36.8 | 11 |
| First rise | No | 73 / 22 | 61 / 15 | 6 | 34.3 | 23 |
| First rise | Yes | 64 / 13 | 55 / 9 | 4 | 32.3 | 10 |
| Two observations | No | 75 / 23 | 63 / 16 | 7 | 34.6 | 28 |
| Two observations | Yes | 63 / 12 | 55 / 8 | 6 | 29.6 | 10 |

The quiet activation search gained eleven timing-robust pairs and lost one. On the eleven gains, median local upward speed at the first eligible impact fell from 241 to 105 mm/s. On the next impact it rose from 197 to 383 mm/s. Median nominal rises changed from **76 and 35 mm** to **59 and 51 mm**. Tightening the height to 50 mm lost many openings. The number of timing-robust 50 mm openings fell from 46 to 32. A single height threshold hides real costs.

Each offer received a separate assisted search on the original optical film. Fit joint-rate changes with three timing shifts and check on thirteen. Quiet means no more measured or issued rapid pitch turns on this offer and at most .2° more travel after expiry. The independent searches have no nesting guarantee. They use future outcomes for selection and do not bound feasibility or establish a deployable skill. The [next fit](../cl1781_rise_reserve/README.md) tests whether the result is learnable. Used 42.87 CPU seconds.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.flight_floor
.venv/bin/python -m pytest -q tests/test_flight_floor.py
```
