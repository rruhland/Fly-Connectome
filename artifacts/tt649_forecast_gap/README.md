# Separating movement and observation errors

**Changing the forecast to the actual commands repaired none of the three TT648 errors.** It introduced a fourth at 10904. That stroke contacted at +22, after reverting to stock at +20. An accurate label for the original forecast can be coincidental.

| Public history | Proposed movement errors | Actual TT645 errors | Actual stock errors | Correct cost ordering on changed pairs |
|---|---:|---:|---:|---:|
| Previous 24 controls and current observation | 3/24 | 4/24 | 1/24 | 5/6 |
| Complete optical and encoder replay | 2/24 | 3/24 | 0/24 | 6/6 |

The full reconstruction corrected both labels on 9662. Errors on the two issued tapes fell from five to three, short of the required halving. Keep the inexpensive grader for practice screening. The relative cost comparison looks useful but six changes are too few to assume reliable rankings elsewhere. Continue to verify any candidate under native physics.

Both reconstructions were evaluated from the same +10 public observation. Full replay verified every overlapping ball estimate, encoder and reference. Only the retrospective grader used future actions. Total cost 33.2 CPU seconds excluding worker initialization.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt649_forecast_gap.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt649_forecast_gap "$i" & done
wait
python -m scripts.experimental.tt649_report
```
