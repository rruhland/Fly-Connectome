# Control 14 · Corrected stereo in the practice runner

[Protocol](PROTOCOL.md) · [Nominal](nominal.json) · [Load](load.json)
· [Lag](lag.json) · [Runner](../../../scripts/bouncing/practice_score.py)

Twelve new simulated releases per controller. Same timing and conditions
as Control 13. Fixed 1.5 mm discrepancy tolerance for the three RANGE
variants. Early counts the first 1.5 seconds, band counts 12–20 cm
and height error averages over qualified rises only.

| Controller | Nominal | Load | Lag | Total | Early | Band | 16 cm MAE mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Passive | 13 | 14 | 14 | 41 | 41 | 14 | 53.3 |
| CL694 | 36 | 19 | 15 | 70 | 42 | 32 | 47.7 |
| DROP | 27 | 27 | 28 | 82 | 45 | 49 | 35.8 |
| RANGE | 54 | 37 | 28 | 119 | 48 | 76 | 35.9 |
| RANGE-FROZEN | 65 | 38 | 38 | 141 | 48 | 93 | 33.6 |
| RANGE-COLD | 17 | 18 | 16 | 51 | 49 | 16 | 60.2 |

RANGE beat DROP by 37, including a 13-rise gain each on 13503 and
13504. It lost six on 13604 and five on 13701. It beat CL694 on 11
of 12 drops but lost one rise on 13604. Keeping the acquired table
inverse helps relative to cold. Updating from actual commands lost
22 to freezing, with three gains, four ties and five losses. Frozen
retains optical tracking, mount recovery and the table drive and
steering. Compare all three manually selected modes during physical
testing. No automatic changes to the active controller.

Run `python -m scripts.bouncing.practice_score` in the
[Vision 09 environment](../vision09/README.md). Separately the
`practice --demo-range` development run scored 15 with 14 optical
candidates. Offline replay checked 195 exchanges, 129 optical
reconstructions, 12 range changes and 17765 motor updates.
