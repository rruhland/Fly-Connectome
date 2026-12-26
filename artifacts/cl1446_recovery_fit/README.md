# CL1446 · What did the motion penalty cost?

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/recovery_fit.cjs) · [Launch](../../scripts/continual/recovery_fit.py) · [Verification](../../scripts/continual/recovery_fit_score.py) · [Results](results.json) · [Tests](../../tests/test_recovery_fit.py)

**The new readout reduced rapid direction changes on both surfaces. It lost three of the eight three-hit runs in aggregate.** Stop at this comparison. The predeclared test required preserving total hits and repeated powered runs before comparing frozen learning.

Replace only the renewed pitch readout of [CL1442](../cl1442_renew_motion/README.md) with the [CL1438](../cl1438_renew_lift/README.md) fit trained with motion costs. Both players update the arm profile. Active feedback starts from the same four simulated setups and 32 release seeds per surface panel. All 64 releases activated, all eight waits stayed inactive. The same active pitch step and position limits applied to all methods. The effect of the training cost alone is unidentified because the readout features also changed.

| Panel | Hits | Drops with ≥1 / ≥2 / ≥3 | By setup | First drops | Before / during / after change |
|---|---:|---|---|---|---|
| Livelier | 39 | 21 / 13 / 5 | 5, 6, 12, 16 | 1, 2, 1, 2 | 15 / 13 / 11 |
| Original | 24 | 17 / 7 / 0 | 4, 2, 6, 12 | 1, 0, 0, 2 | 9 / 8 / 7 |

| Fit vs reuse | Matched s | Issued rapid turns/s | Measured rapid turns/s | Issued jerk/speed | Measured jerk/speed | 133 ms travel |
|---|---:|---|---|---|---|---|
| Livelier | 29.77 | 1.310 / 2.284 | .672 / 1.008 | 570 / 573 | 496 / 517 | 1.197° / 1.411° |
| Original | 23.37 | 3.253 / 4.365 | 1.156 / 1.241 | 657 / 671 | 553 / 554 | .596° / .578° |

On livelier surfaces, 142029 and 142035 improved, with losses on 142010, 142024, 142026 and 142034. On the original surfaces only 142033 lost. Against the older one-period motor the fit gained on five and displaced one on the livelier panel, scoring 39 vs 33. On the original panel it matched every earlier score. The two motion rates on the livelier panel were 1.273 vs .826 issued and .551 vs .654 measured against that older motor. Each comparison uses common exposure per matched pair and can have a different length.

Rebuild with `python -m scripts.continual.native_batch recovery_fit 0 1 2 3`, then slots 4–7. Run `python -m scripts.continual.recovery_fit_score cl1434`, repeat with cl1420 and once with no argument. Python and JavaScript readouts were also checked separately on 99 inputs. CPU 339.47 s for completed slots and about 81 s for replay and scoring.
