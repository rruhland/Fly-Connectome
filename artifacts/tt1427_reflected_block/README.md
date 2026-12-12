# Right-wing transfer with no new motor fitting

On the 11 TT1280 historical approaches with onset y velocity below −4.75 m/s and projected x above 0.20 m, **earlier memory saved one additional shot** with no displaced wins. This fell short of the two required. Stop direct reflection as a standalone improvement.

| Policy | Legal returns | Lost incumbent wins |
|---|---:|---:|
| Prior player | 4 | 0 |
| Reflected static block | 2 | 2 |
| Reflected practiced block | 2 | 3 |
| Prior memory choosing between prior and practiced | 5 | 0 |

The [controller](../../scripts/experimental/tt1427_reflected_block.py) reflects the optical x components, joint pan and wrist roll around the forward-facing calibration from TT1065. It leaves shoulder, elbow and wrist bend unchanged. There is no assumption that the true arm has exact mirror symmetry. The [TT1402 memory](../tt1402_prior_memory/README.md) reads the actual unreflected camera and body measurements to choose whether to retain the incumbent. It selected the new stroke on two shots. Launch 6801 gained a legal return. The other attempt, 13884, still failed.

The [TT1405](../tt1405_mixed_budget/README.md) speed threshold was chosen retrospectively. No new right-side labels trained the block. The native evaluator reissued the original actions and both reflected alternatives with live vision, checking arrivals and the full event stream. The protected score combines those same observed decisions. The isolated shots end at the arm award or loss. There is no full-game evidence for the reflected rule.

[Protocol](protocol.json) · [Results](summary.json) · [Checks](../../tests/test_tt1400_mixed_block.py)
