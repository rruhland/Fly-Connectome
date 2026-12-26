# CL1245 · Use calibration to recognize a familiar actuator response

[Protocol](PROTOCOL.md) · [Match](../../scripts/continual/setup_match.py) · [Checks](../../scripts/continual/setup_match_score.py) · [Tests](../../tests/test_setup_match.py) · [Results](results.json)

Compare encoder changes over three intervals against the change predicted by each fixed response from commands issued during calibration. Minimize mean absolute error across three joints. The same 110 public reads and commands were available for all three candidates before a drop. Select a complete uninterrupted [CL1244](../cl1244_body_cross/README.md) history whose learner already updated on that prefix. There are two distinct setup traces per order across four rooms. The weakest match made the opposite choice in each case.

| Simulated order | Closest of three | Total powered vs table | Through third vs table | Through fourth vs table | Matched rapid turns/s | Jerk per speed /s² |
|---|---|---:|---:|---:|---:|---:|
| Native | Personal | 50 vs 47 | 16 vs 14 | 4 vs 2 | 2.57 vs 2.76 | 667 vs 677 |
| Exchanged | Cyclic | 53 vs 47 | 16 vs 15 | 4 vs 1 | 2.83 vs 2.75 | 666 vs 670 |

**No promotion.** The pair gain over table vanished outside the best room in each order. Lost pairs on 123812 in native and 123830 in exchanged order. Median run 1.5 and one missed activation each. No held activation or sustained preparation flags. Matched against unchanged personal mapping, rapid turns in exchanged order rose from 2.63 to 2.94/s. The seven-candidate comparison recognized the exact simulated order in every trace. [CL1246](../cl1246_response_match/README.md) runs that choice in the player.

On Desk 65 use earlier attempts 41–50 for the response estimate. Based only on the complete activation 51, both banks selected the original assignment. Across 52–58 the updated fit predicted three-read joint displacement with mean error .1670° vs .1770° table, .1757° cyclic and .1690° for the next best assignment. Each attempt receives equal weight. Predictions use actual intervening commands. Update after each tape. Same body, eight familiar records, no real action or contact inference.

Run `python -m scripts.continual.setup_match_score`. Python CPU 5.29 s.
