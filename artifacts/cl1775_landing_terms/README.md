# CL1775 · The learned response gain changes sign between panels

**The controller benefited from its estimated arm response on 88 development offers. The same input cost lifts on 24 other arms.** The first result was chiefly a property of the practiced motor. Updating online added a smaller benefit. Do not assume that every usable motor needs the same response sensitivity.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/landing_terms.py) · [Results](results.json.gz) · [Tests](../../tests/test_landing_terms.py) · [Hashes](files.sha256)

[CL1772](../cl1772_landing_gain/README.md)'s score-only motor changed five contributions to joint rates. The time-dependent constant, effect of the Ready joint position, early side projection, current estimate of response to commands and feedback from the last issued rate. A sixth factor allows the whole controller to update its response estimate on encoder readings after Ready. Cross all 64 combinations. Each variant gets its own body measurements with the original optical history and limits. No retraining. Match the on/off combinations from the preceding study at all three common timings. Repeat on [CL1765](../cl1765_drive_choice/README.md)'s reference films, each from a different first attempt.

The table gives Shapley values in total lifts, averaging each contribution over all orders in which the factors could have been added. The shifted minimum uses just three timings, nominal and ±10 ms. It can therefore be higher than the 13-offset minimum in CL1772. Numbers across contributing rows add up to the difference between endpoints before rounding. No independent-trial inference from 64 reissues.

| Factor | 88 nominal | 88 minimum | 24 nominal | 24 minimum |
|---|---:|---:|---:|---:|
| Frozen original | 106 | 85 | 32 | 32 |
| Rate bias | +3.33 | +3.03 | +.47 | −.03 |
| Ready position | +.68 | +1.83 | +.55 | +.48 |
| Projected side | −1.35 | +1.37 | +.87 | −.68 |
| Response estimate | +5.83 | +10.47 | −1.73 | −1.15 |
| Previous rate | +2.23 | +3.25 | −.82 | −.53 |
| Online updates | +1.27 | +3.05 | +.67 | +.92 |
| Active new | 118 | 108 | 32 | 31 |

Indices 0–63 are a bit mask in the table's order from least to most significant. Removing only the new response term from the active motor cost seven lifts on 88 and **gained three** on 24. Removing only the side projection took measured rapid pitch turns from 56 to 45 on 88 and 14 to 11 on 24. With active updates disabled the new motor earned 115 and 31. The original active motor earned 107 and 33.

On each of the five saved openings in the 88, the original first power already had a 50 mm rise but failed to clear 50 mm/s. All were retained without the side projection. Without the learned response term there were 75 openings instead of 79. Test effects on forthcoming movements separately from movement estimates.

## What came from the table prior?

On the 24 additional arms, the original active motor earned 33 with each initialization. With the new rate law, starting cold with the same Ready data earned 34 / 33 at 45 / 50 mm. The table prior without conditioning earned 35 / 34. Combining the table prior with Ready earned 32 / 31. It lost two and three respectively with no displaced wins in the other direction at 45 mm. The corresponding measured rapid pitch turns were 19, 16 and 14. Columns 64–67 hold cold original and new then unconditioned original and new. No evidence of better play from combining the table prior and Ready here. 17.11 CPU seconds.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.landing_terms
.venv/bin/python -m pytest -q tests/test_landing_terms.py
```
