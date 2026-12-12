# Validate the recovered practice bank

**Use the 620 real windows for new training.** Reissuing the recorded commands in the isolated model correctly labeled 453/482 native successes and 134/138 failures. Balanced accuracy was 95.5% overall and 95.5% on the 217 oblique arrivals. Cost was 48.6 CPU seconds including a comparison policy.

| Modeled movement | Legal out of 620 | Good setup | Lateral legal out of 217 | Lateral good setup |
|---|---:|---:|---:|---:|
| Actual signed suffix | 457 | 270 | 130 | 63 |
| TT655 direct | 510 | 338 | 154 | 83 |

These modeled effects are estimates. The actual signed arm earned 482. Its future actions are only supplied to the retrospective replay, never to the direct policy. TT655 used earlier arm response interventions from some of these same training lineages.

## Coverage of historical pupil approaches

Use Euclidean distances in the six normalized TT655 camera coordinates. Compare the nearest of 960 earlier teacher movements and the nearest of 620 TT678 pupil windows. The earlier bank was larger, but missed much of the oblique distribution. No physical arrival fingerprint occurred in both this bank and either of the TT643 panels.

| Separate historical approaches | Closer match from TT678 | Median distance to teacher | Median distance to TT678 |
|---|---:|---:|---:|
| TT568 all | 81/148 | .358 | .324 |
| TT568 lateral | 42/51 | .619 | .374 |
| TT571 all | 95/178 | .345 | .327 |
| TT571 lateral | 54/62 | .575 | .366 |

Closer observations do not establish that the available movements will transfer. The TT678 bank contains failures as well as successes and multiple branches per parent.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt679_followup_check.py)

```bash
m=scripts.experimental.tt679_followup_check
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
python -m "$m" report
```
