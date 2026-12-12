# Can local failure evidence protect earlier returns?

One extra return survived on [TT1508](../tt1508_all_replies/README.md). The result depends on how we count experience. **Keep this as a historical diagnostic.** I examined both evaluation panels during development. Their launches and release fingerprints are disjoint from practice, but this is exploratory evidence from fixed arrivals, with no new games or measured streak improvement.

| Historical panel | Prior | Veto and majority | Saves | Lost | Without veto |
|---|---:|---:|---:|---:|---:|
| Practice excluding each query launch | 24/72 | 33/72 | 9 | 0 | 37/72 |
| All TT1508 replies | 13/25 | 14/25 | 1 | 0 | 10/25 |
| TT1504 wings | 1/8 | 1/8 | 0 | 0 | 2/8 |

The direct readout uses [TT1500](../tt1500_cross_arrivals/README.md) and [TT1515](../tt1515_wrist_servo/README.md) legal awards. Standardize the six folded camera features from TT1453, five folded joint angles and five reference errors by their practice standard deviations. For each earlier launch keep the closest observation, then take the nearest four. A single incumbent win vetoes replacement. Otherwise use the alternative with the most votes if at least three earlier arrivals earned a legal award with it. Ties favor the first index. Action 0 retains the incumbent, 1–76 select histories, 77–108 select joint settings and 109–140 select wrist feedback. Source folds withhold all observations and demonstrations from the query launch and release. Only public onset observations enter a new query.

Of twelve TT1508 misses, six had no winning alternative, four had one but triggered the veto, and one picked a losing action despite four earlier successes. The sole save came on launch 14025, reply index 7 in the panel. History 12 won three votes. One came from the launch that produced the demonstration. Discounting such votes across all histories removes the save under strict majority, though plurality still earns it. Five neighbors also save it without losses. Three neighbors displace a win, while six through eight never switch. Across TT1504, the veto blocks all five recoverable misses.

A camera-only vote saved nothing on TT1508. Adding joint position sufficed for the one save. Including reference errors mainly helped on practice. Removing the veto saved two TT1508 misses but spoiled five wins. A better rule would need evidence about when the incumbent will fail as well as which alternative to use.

[Results and sensitivity checks](summary.json) · [Runner](../../scripts/experimental/tt1560_credit_veto.py) · [Tests](../../tests/test_tt1560_credit_veto.py)
