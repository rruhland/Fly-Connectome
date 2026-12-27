# CL1784 · A visible mistake can change the next drop

**The memory changed four later choices. It lost a pair against ordinary motion.** The first drop in each setup used the original controller. No new evidence for a performance benefit. Both alternatives had already practiced bouncing.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/travel_play.py) · [Results](results.json.gz) · [Tests](../../tests/test_travel_play.py) · [Hashes](files.sha256) · [Live rates](../../scripts/continual/travel_play.cjs) · [Memory](../../scripts/continual/travel_play_memory.py) · [Verification](../../scripts/continual/travel_play_score.py) · [Comparison](../../scripts/continual/travel_play_summary.py)

## A repeated setup

Use six new simulated setups with four drops each. Keep the mount, camera schedule, rebound and quick joint response family through each set of four. Vary release height, drift, spin and the new Ready observations. Four further holds stayed inactive. The only memory across starts in this study is the action value from the last drops. Each attempt rebuilds the body observer from its table-derived prior and 60 Ready receipts, then updates during movement. Each possible action has its own entire camera and body trajectory. Verify every issued command, measured pitch trajectory and simulated contact. Within a launch both decisions start from identical preparations. No action sees the other outcome.

The [memory](../../scripts/continual/travel_play_memory.py) starts both estimates with one observation worth 40 mm and chooses the higher one, breaking ties toward ordinary rates. After each drop the [optical observer](../../scripts/continual/bounce_value.py) estimates the two rises after the initial rebound from a stationary side camera. The smaller rise, capped at 50 mm, updates only the chosen action's mean. Preserve unknown readings as missing. The changed rates use direction 14 from [CL1783](../cl1783_travel_lesson/README.md), chosen from earlier simulations.

| Player | Powers by attempt across six setups | Powers / 13-shift minimum | 45 mm rises | Reach one / two / three powers | Lost openings | Rapid measured / issued |
|---|---|---|---:|---|---:|---|
| Ordinary | 7 / 9 / 8 / 7 | 31 / 30 | 31 | 18 / 10 / 3 | 0 | 11 / 17 |
| Always changed | 4 / 7 / 7 / 7 | 25 / 24 | 29 | 16 / 6 / 3 | 2 | 7 / 8 |
| Learn from optics | 7 / 9 / 7 / 7 | 30 / 30 | 30 | 18 / 9 / 3 | 0 | 11 / 17 |
| Change after first | 7 / 7 / 7 / 7 | 28 / 27 | 29 | 17 / 8 / 3 | 1 | 4 / 9 |
| Wrong credit | 7 / 7 / 8 / 7 | 29 / 28 | 30 | 17 / 9 / 3 | 1 | 11 / 14 |

All medians one. No runs of four. The learned choice stayed ordinary on all eight livelier releases and earned the same 15 powers. On the first setup it saw a minimum rise of 27.4 mm and switched. The next 27.5 mm measurement was just enough to keep it switched. On the third drop ordinary would have earned two vs one changed. Across weak releases the always-changed controller cut measured rapid turns from nine to zero, while losing one power.

All six original blanks came after only three or four active decisions. A deliberately removed side reading coincided with a natural detector loss. No two-arc reward arrived on those starts. See [CL1786](../cl1786_gap_cost/README.md) and [CL1787](../cl1787_intact_play/README.md) for the controlled comparison. Used 365.42 CPU seconds.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
for a in 0 4 8 12 16 20 24
do
  .venv/bin/python -m scripts.continual.travel_play "$a" "$((a+4))"
  .venv/bin/python -m scripts.continual.travel_play_score "$a" "$((a+4))"
done
.venv/bin/python -m scripts.continual.travel_play_summary
.venv/bin/python -m pytest -q tests/test_travel_play.py
```
