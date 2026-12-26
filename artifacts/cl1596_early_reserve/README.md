# CL1596 · A rising opening can leave room to strike again

[Protocol](PROTOCOL.md) · [Optimization](../../scripts/continual/early_reserve.py) · [Results](results.json) · [Tests](../../tests/test_early_reserve.py)

**On 39 of 53 simulated activations an upward movement could attain the earlier median Desk lift within 5 mm while still moving upward at 50 mm/s at 300 ms.** For 150 mm/s this fell to 27. Both estimates of arm response must agree on the success of the same movement. No ball was present in this calculation.

Use the table estimate and its update after Desk attempts 41–50, the pitch tangent, and eight later encoder lifts in [CL1590](../cl1590_matched_opening/README.md). The median was 21.82 mm at 200 ms. CL1546 even and locked clocks share releases. The mixed panel contributes 21 activations. Group by the three equal starting pitch reference offsets relative to the center of the permitted travel.

| Start in counts | Activations | Maximum 200 ms lift, mm | Match and >50 mm/s | Match and >150 mm/s |
|---|---:|---:|---:|---:|
| −14 or −13 | 14 | 19.2–20.0 | 0 | 0 |
| −6 or −5 | 12 | 24.0–24.6 | 12 | 0 |
| +4 through +7 | 27 | 26.1 | 27 | 27 |

Peak lift alone was available within tolerance throughout. On the most restricted starts even the earlier Desk response alone failed the 50 mm/s condition. Those starts lacked the remaining travel for this type of motion. The optimization allows joint-specific timing, one direction until the tenth exchange and a stationary target on that exchange. Its speed uses the fitted response at 267 and 333 ms. The result does not bound trajectories that reverse, allow different timing or move additional axes.

Using each recorded lift on links with similar visible flights instead gave 7/10 possible matches on even, 7/7 locked and 2/2 mixed for >50 mm/s. At >150 these became 3/10, 3/7 and 1/2. Some links share the same motion. The proposed commands would themselves change the visual flight. This is a motion diagnostic only. [CL1600](../cl1600_monotone_drive/README.md) trains from powered outcomes without issuing any optimized witnesses.

Run `python -m scripts.continual.early_reserve` with the public Desk Git object and output absent. A pilot took 17.47 CPU seconds with three solver timeouts. The longer cap resolved all cases in 20.71 CPU seconds. Multiple optima may give different command sequences.
