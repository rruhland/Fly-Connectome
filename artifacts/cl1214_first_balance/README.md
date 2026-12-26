# CL1214 · Can the arm lift the falling ball and still reach the next bounce?

[Protocol](PROTOCOL.md) · [Joint readout](../../scripts/continual/first_balance.cjs) · [Trial](../../scripts/continual/first_balance.py) · [Audit](../../scripts/continual/first_balance_score.py) · [Results](results.json) · [Tests](../../tests/test_descent_clock.py)

**The new motor powered the first contact on 13 of 32 drops. Only five continued to a powered second.** It kept the second velocity and pitch goals while conditioning the same current joint increment on an additional velocity at the earlier predicted crossing. Each speed uses the four table-derived surface responses. Balance asks for zero opening speed. Lift uses the original falling-ball effort. [CL1177](../cl1177_opening_drive/README.md) had switched entirely to the first approach. [CL1166](../cl1166_linked_impacts/README.md) combined two velocities as one outcome.

Four [CL1199](../cl1199_frame_play/README.md) simulated installations, each with eight varying drops and a held descent. Joint learning continues unless frozen after preparation. Optical grip updates remain active. No change in release authorization or write limits. All 31 starts had an available prediction before impact with median lead 72 ms. Power requires paddle speed above 50 mm/s and ball rise at least 45 mm. Total hits include first contacts. Pairs and triples count consecutive hits beginning with the second contact.

| Condition | First speed mm/s, median | Powered first | Second | Both | Pairs | Triples | All hits | Offers with a hit | Median / best run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Guided | −19 | 0 | 21 | 0 | 7 | 3 | 35 | 21 | 1 / 5 |
| Balance | −2 | 0 | 19 | 0 | 6 | 1 | 29 | 20 | 1 / 4 |
| Lift | 40 | 13 | 15 | 5 | 3 | 2 | 35 | 23 | 1 / 4 |
| Balance, frozen | 0 | 0 | 20 | 0 | 5 | 3 | 31 | 20 | 1 / 5 |

On the four first drops, lift powered two openings. All methods powered two seconds. Lift got six hits on the eight weakest rebounds vs one guided, but fourteen vs eighteen on the strongest. Lift displaced seven earlier powered seconds, five pairs and one triple. Against guided, matched rapid turns were 2.61 vs 2.43/s and jerk per speed 718 vs 691. Balance with ongoing learning displaced two seconds vs balance frozen. No new sustained preparation flag or held activation. Two lift runs open at two seconds. Reject both approaches for deployment. [CL1216](../cl1216_moving_start/README.md) tests the subsequent timing error.

Independent replay reconstructed 73, 74 and 73 joint decisions with the additional constraint for balance, lift and balance frozen. A short inactive segment on 119917 left jerk per speed undefined in comparisons of lift to frozen controls. Both medians in those comparisons use paired defined windows. Turn rates retain the full matched duration. The first audit failed during that aggregation after four group checks. Python CPU 586.42 s for generation and successful audit, plus about one audit for the failed attempt. Node excluded.

```sh
python -m scripts.continual.native_batch first_balance 0 1 2 3
python -m scripts.continual.first_balance_score
```
