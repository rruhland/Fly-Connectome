# CL1776 · Did stronger hits keep the ball going?

**No release gained or lost a consecutive rise of at least 45 mm.** The [CL1774](../cl1774_landing_play/README.md) motor earned four more powered lifts by moving up faster during contacts. Across all 24 fresh attempts, the reference and the new motor achieved exactly the same sequence lengths when judged on rise alone. The weakest evidence for longer play is the very attempt that accounts for half the powered gain.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/landing_exchange.py) · [Contact audit](../../scripts/continual/landing_exchange_visible.py) · [Measurements](visible.json) · [Chart](../../scripts/continual/landing_exchange_plot.py) · [Results](results.json.gz) · [Tests](../../tests/test_landing_exchange.py) · [Hashes](files.sha256)

![Paired powered lifts, rises and speed](contacts.svg)

## What can be counted?

The [supplement](VISIBLE.md) uses only the actual coupled histories. Ignore the initial unpowered bounce. Count until expiry or the first failed condition. A physical contact may be too small to resolve on camera. The extra criteria describe the measurements, without changing the definition of a powered lift.

| Condition | Prior | Active | Without side | Frozen |
|---|---:|---:|---:|---:|
| Any subsequent contact | 71 | 72 | 71 | 73 |
| At least 45 mm rise | 39 | 39 | 40 | 39 |
| Also upward speed above zero | 35 | 37 | 38 | 37 |
| Also above 50 mm/s | 32 | 36 | 34 | 33 |
| Also above 75 mm/s | 31 | 33 | 33 | 33 |

The first two players both reached one, two and three 45 mm rises on 21, 13 and five attempts, respectively. Median two. No four or eight. On weak releases the two players achieved 13 such rises and on lively releases 26. The extra low contacts in the weak group, 35 → 38, do not show sustained usable height. Lively contacts fell 36 → 34.

## Repeat each motion on every film

Keep each of the four players' visual histories, non-pitch commands and stop decisions in turn. Reissue the six pitch policies with their own encoder feedback and identical initial estimates. Reproduce every diagonal pitch command, measured trajectory, contact and both grades over 13 timing offsets. The two extra policies remove the learned response gain alone or remove side and freeze the observer. This is a controlled diagnostic. Only the four diagonal trajectories were rendered in closed loop.

All four camera histories gave the same nominal 45 mm grades for each primary controller **on every release**. Sums for the six policies in order were 32, 36, 34, 33, 34 and 34. The original and active per-release 45 mm minima summed to 31 and 33 on all four histories. A different camera history changed some other minima. None of these comparisons establishes independence from the actual camera signal common to the players.

- **177404** gave the active version its only extra opening, worth two powers. Paddle speed rose from 1.4 to 51.8 mm/s. Without side it was 42.2 and frozen it was 48.4. A one-count difference on the elbow distinguished active from frozen at command index 11 after the passive prefix, then a one-count wrist difference distinguished active from erase at 12. The new opening failed six of 13 timing shifts. The original already reached 81.9 and 84.1 mm. Raw subsequent contacts fell from five to four.
- **177406** reached a second lift with all three new variants. Prior speed 42.3 mm/s and rise 70.5 mm. Active 141.0 mm/s and 104.5 mm. Both new lifts held at every tested offset.
- **177408** gained the third lift at 67.5 mm/s and 73.9 mm, up from −15.1 mm/s and 52.7 mm. It survived all 13 offsets. Frozen gave 36.7 mm/s. Removing side in the frozen motor also recovered this nominal third lift. Effects of learning and side feedback interact. Raw subsequent contacts fell from four to three.

The practical test should track **both** powered input and playable height on the next flight, including changes in continuous lateral margin and whether the next strike is possible. Use the whole attempt including lost arrivals. Keep the 50 mm/s gate for comparability. A count alone hides whether the learner created a new playable opportunity. Crossed reissue 17.51 CPU seconds. Contact audit 1.94.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.landing_exchange
.venv/bin/python -m scripts.continual.landing_exchange_visible
.venv/bin/python -m scripts.continual.landing_exchange_plot
.venv/bin/python -m pytest -q tests/test_landing_exchange.py
```
