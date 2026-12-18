# CL564 · Prediction improved earlier than control

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/quick_response.py) · [Verification](../../scripts/continual/quick_response_score.py) · [Evidence](pilot.json) · [Predictor](../cl563_exchange_lag/README.md)

The warm joint inverse, survey, crossing estimate and learned interaction coefficients stay active. On each moving axis estimate how much the response differs from the one learned in table play. Offset the unrounded reference by up to one encoder count before the standard limits and rounding. Fit the next prediction to the action actually issued. The comparison either uses the previous residual directly or reverses the adjustment.

| Qualified flights | High negative | Shifted positive | Total |
|---|---:|---:|---:|
| Predicted correction | 5 | 10 | 15 |
| Last residual | 8 | 12 | 20 |
| Reversed correction | 7 | 9 | 16 |
| CL560 online | 7 | 13 | 20 |
| CL560 frozen | 7 | 16 | 23 |
| CL560 cold | 6 | 5 | 11 |
| Stationary | 3 | 3 | 6 |

**Stop this compensation.** It changed the second and third moving writes at ticks 12 and 14, much earlier than the slow inverse on these releases. The high case ended on a rim or underside after 2.43 s and the shifted case dropped after 4.47 s. Both lost flights. Predicting joint position at a sampling instant does not tell us whether canceling that difference improves velocity during impact. A one-count change can also alter later measurements and commands.

Run `python -m scripts.continual.native_batch quick_response 0 3` under CL524 settings and `python -m scripts.continual.quick_response_score`. All six new native records passed masked reissue and event checks, with matched observations up to the first different command. Primary, 130.54 CPU seconds including scoring.
