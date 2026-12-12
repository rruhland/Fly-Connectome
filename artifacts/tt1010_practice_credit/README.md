# Does a failed probe help choose the next one?

[Design](protocol.json) · [All decisions](summary.json) · [Implementation](../../scripts/experimental/tt1010_practice_credit.py)

Start with previously collected matched intervention awards from a source course. On a target miss, try one change, reveal its award and stop at the first legal repair. When a probe fails, reduce the weight of earlier examples on which it succeeded by a factor of ten. Keep the tried outcomes for future practice. Count one per attempted change plus one for an unresolved miss. Budgets are two for margin and pitch, four for right and unusual. Random draws without replacement are exact expectations.

| Practice source and target | Possible repairs | Recovered | Random cost | Empty | Frozen | Carry | Keep new errors only | Keep new rewards only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TT886 to TT887 | 6/9 | 6 | 17.33 | 16 | 17 | 17 | 17 | 17 |
| TT956 to TT978 | 7/13 | 6 | 48.42 | 47 | 41 | 42 | 41 | 42 |
| TT966 first to last 12 games | 6/9 | 5 | 19.33 | 19 | 19 | 17 | 17 | 18 |
| TT991 first to last 12 games | 5/12 | 5 | 51.28 | 53 | 43 | 43 | 40 | 44 |

Neither planned test passed. On TT991, excluding earlier original wins raised cost to 50 and excluding earlier original faults raised it to 48. Carrying new outcomes failed to improve on freezing there. Conditioning on which probes failed never reduced total cost against simply using the action rates. A successful probe ends the search. That means successful probes need not come from comparable examples.

Each panel uses an independent memory. Full source trial costs are in the results and excluded from target totals. The experiment reuses historical practice outcomes, including the three alternative representations in TT991 and both planes in TT978. TT991 had one original disagreement, excluded here. Some TT957 and TT969 approaches contribute to multiple panels. No rollouts or game scores.

Run `python -m scripts.experimental.tt1010_practice_credit run`.
