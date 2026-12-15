# CL253 · A failure on one opening helped on a different launch

[Protocol](PROTOCOL.md) · [Native replication](../../scripts/continual/risk_repeat.py) · [Scorer](../../scripts/continual/risk_repeat_score.py) · [Results](results.json) · [Tests](../../tests/test_serve_transfer.py)

The primary rule passed on the separate 32 historical CL152 launches. At the first public incoming cue, compare the forecast and joint reading with 80 earlier openings. If the closest example ended in an arm failure, issue the direct CL241 movement from rally practice. Otherwise keep TT2051. These launches are disjoint from the 80 risk examples, the earlier 32 comparison launches and the rally practice bank. The 80 examples contain no outcomes for switching to the alternative. No adjustments to the motor, distance or rule after CL252.

| Choice | A legal / 16 | B legal / 16 | Stable total | Switched to early | Saved / displaced |
|---|---:|---:|---:|---:|---:|
| Original | 14 | 13 | 23 | 0 | — |
| Wide turn | 15 | 13 | 24 | 0 | 1 / 0 |
| Always early | 8 | 10 | 14 | 32 | 5 / 14 |
| Five neighbors | 15 | 13 | 24 | 1 | 1 / 0 |
| Packet only | 14 | 14 | 24 | 2 | 1 / 0 |
| Nearest | 15 | 14 | 25 | 5 | 2 / 0 |
| Nearest with new original outcomes | 15 | 14 | 25 | 5 | 2 / 0 |

Stable means a legal return also survived both ±1 mm perturbations. All five interventions won. The earlier loss on launch 3334 triggered the rescue on 9630. The earlier loss on 14247 triggered the rescue on 12750. The other three switches preserved existing wins. Three original failures remained on launches 13755, 6131 and 5889. All three had a legal alternative but the policy did not switch. Both the original and the nearest rule made four of the first five. Adding subsequent awards on original movements changed no choices. Outcomes on substituted movements were never treated as evidence about the original.

**Scope of the evidence.** Across [CL252](../cl252_opening_risk/README.md) and this repeat, nearest preserved all 55 original wins and rescued five of nine original faults. Four distinct prior losses supplied the five rescues. With the failure records removed, only successful original examples remain and the rule never switches. The policy is designed to use the previously learned movement as a fallback. These data show benefit from retaining failure labels on different inputs. They do not show acquisition of a new corrective movement from a fault or an advantage of ongoing writes. The first panel of CL252 and both of CL253 each gained just one. Removing the best launch from any of those panels erases that panel's gain.

An exploratory combination using the wide turn only where nearest retained the original would make 31 and 30 on the two 32-start rosters. This was calculated after seeing the comparisons. Keep it separate from the registered result. Neither comparison plays out a different opponent reply. These are historical opening awards, ineligible for the complete streak milestone.

Run `python -m scripts.continual.risk_repeat cuts trial`, then `python -m scripts.continual.risk_repeat_score` in the CL161 environment. 603 branches plus native replays, 193.64 worker CPU seconds.
