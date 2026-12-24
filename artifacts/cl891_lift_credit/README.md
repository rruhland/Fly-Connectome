# CL891 · Extra drive after the first camera update cost two sustained runs

[Protocol](PROTOCOL.md) · [Pitch policy](../../scripts/continual/lift_credit.cjs) · [Simulation](../../scripts/continual/lift_credit.py) · [Replay](../../scripts/continual/lift_credit_score.py) · [Evidence](results.json) · [Tests](../../tests/test_lift_credit.py)

**Stop the stronger response.** On eight familiar two-second drops, using it only before the first optical rebound confirmation matched the active strike count of ordinary control on every drop. Using it only after confirmation reproduced the sustained losses seen with stronger control throughout. A pair gained on 86923 and a pair lost on 86901 canceled. On 86908 and 86916 the arm lost the fourth hit. Late and full strength shared these outcomes even though their commands differed.

| Bounded response conditioning | Pairs / through fourth | Active / near 16 cm | Edge / open | Jerk per speed | Reversals/s | Excursion ° |
|---|---|---|---|---:|---:|---:|
| None | 5 / 3 | 19 / 8 | 2 / 3 | 706 | 17.14 | .121 |
| Early only | 5 / 3 | 19 / 8 | 3 / 2 | 701 | 15.83 | .034 |
| Late only | 5 / 1 | 14 / 6 | 5 / 1 | 656 | 17.25 | .131 |
| Throughout | 5 / 1 | 14 / 6 | 5 / 1 | 663 | 16.20 | .114 |

Use the first two drops and the wait per [CL869](../cl869_rebound_power/README.md) room. Keep learning from the current encoders and optics. At each decision use the plain or bounded inverse according to the public count of confirmed flights. The latter treats candidate increments as bounded within the conditional mean. Both always respect the physical reference and command limits. The prior two methods supply the controls. Verify unchanged history through divergence, bounded readouts, optical timing and native desk replay. Early used the stronger response on 33 reads, late on 181. Every method had seven active seconds, missed 86915, and made no play writes on the four waits. Excursion uses 500 ms after four common expiries. Censored counts and assisted preparation on reused development cases. No transfer or retention claim.

Run `python -m scripts.continual.lift_credit` then `python -m scripts.continual.lift_credit_score` with CL869 dependencies. Generation and verification took 75.13 and 10.17 Python CPU seconds excluding Node.
