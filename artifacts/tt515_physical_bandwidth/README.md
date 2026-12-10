# Learning how broadly to average earlier movements

TT503 inherited the rule to combine 60 neighbors from the much larger unpartitioned TT487 motor bank. We optimized that single rule against actual direct-arm play. We fitted local joint feedback with 16, 60 or 192 neighboring examples from the same original demonstrations and played every option on the same 12 assigned starts. Selection used average log(1 + earned returns), which gives immediate faults and typical games more influence than a single long rally. The original signed control tape was reissued in the same accelerated physical court before comparison.

| Complete streaks | Original 60-neighbor median / zeros / total | Selected 16-neighbor median / zeros / total |
|---|---:|---:|
| 12 calibration starts | 2 / 2 / 38 | 4 / 0 / 57 |
| 12 remaining starts from the same roster | 4.5 / 1 / 82 | 3 / 0 / 60 |
| 16 starts from a different roster | 5 / 0 / 105 | 3 / 3 / 62 |

The narrower fit paid all 24 openings on the first roster, then spoiled three previously paid openings on the other roster. The very broad 192-neighbor fit reached 21 on one calibration start but had two immediate faults and was not selected. Keep the original feedback rule. These reused comparisons do not constitute novel qualification or online adaptation. [Preassigned rule](protocol.json) · [Scores](results.json)

Reproduce with `python -m scripts.experimental.tt515_physical_bandwidth` under the project's single-thread EGL environment. The 60-neighbor comparison reuses complete archived stock games after native sentinel verification. Each changed actor runs through the ordinary camera, actuator, referee and reactive opponent loop.
