# CL339 · Separate a temporary camera revision from a persistent change to the table

[Plan](PROTOCOL.md) · [Update and opening test](../../scripts/continual/separate_surprises.py) · [Paired trials](../../scripts/continual/separate_trials.py) · [Verification](../../scripts/continual/separate_score.py) · [Scores](results.json)

On 15198 the third incoming camera estimate changed from −3.78 to −4.82 m/s in depth within two control ticks. The ball bounced eight ticks later. The old surface update treated a 124 ms arrival error as evidence for a changed table. The longitudinal coefficient entering the next game reached −.152 on the ordinary table. The next two starts failed immediately.

Compare the newest predicted speed with drag-based free flight over those first two ticks. When the expected bounce lies later, use the squared speed discrepancy to weight how much of the change in the predicted crossing to attribute to this flight. Remove that fraction from the error entering long-term table memory. The policy still updates immediately when the crossing measurement arrives, including on faults. The current attempt uses the previous estimate. The correction is a designed assignment of error between two time scales.

With the same prior histories, the next opening read −.016. On 3499 and 9880 the revised policy made a legal return versus none originally. Reset and robust downweighting also regained both. All missed 12084. Initial offline checking detected that CL313 held after contact whereas CL338 recovered on outbound packets. For the final twelve attempts the full rendered recovery controller ran through first resolution. The original policy reproduced every observed packet, command and event.

| Memory | Regular legal / stable | Muted legal / stable | Muted legal by group | Muted targets |
|---|---|---|---|---:|
| Old empirical | 56 / 51 | 38 / 17 | 21, 8, 9 | 33 |
| Separated | 55 / 51 | 37 / 19 | 19, 8, 10 | 32 |
| Reset | 58 / 56 | 4 / 0 | 0, 2, 2 | 3 |
| Robust weight | 56 / 51 | 27 / 10 | 11, 7, 9 | 21 |

The second comparison reuses CL310's 40 arrivals with both targets, regular and muted surfaces. Start each group, side and table independently. Optical observations used for updates preceded contact. Native stability requires legal returns under both additional ±1 mm trials. Both archival controls reproduced their earlier commands and results. All four motivating launch IDs recur in these 40 histories. Excluding their scored shots only, muted totals in row order were 35, 34, 4, 24. That calculation retains the same prior writes. It is not independent replication.

**Pass to active development checking.** The separated rule kept 37 of 38 in aggregate on the muted table, gaining three and losing four against the original. It beat robust weighting by ten and reset by 33. Its first attempts, second attempts, attempts three through five and later attempts produced 0/6, 4/6, 8/18 and 25/50 legal returns on muted. These are different inputs. Reset scored zero through attempt five and 4/50 subsequently. No superiority to the original across the paired benchmark.

With CL161 settings run `python -m scripts.continual.native_batch separate_surprises 0 1 2`, then `python -m scripts.continual.native_batch separate_trials 0 1 2 3` then `python -m scripts.continual.separate_score`. Worker CPU 124.65 seconds excluding compilation, scoring and the superseded opening check. Maximum measured separated write 11.30 ms under load.
