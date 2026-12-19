# CL596 · Separate steering from joint adaptation

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/side_retest.py) · [Verifier](../../scripts/continual/side_retest_score.py) · [Evidence](results.json) · [Tests](../../tests/test_drift_echo.py)

The extra half of transverse approach velocity gained 0, 2, 3 and 7 qualifying flights over the original CL593 player. Both rigs gained and removing the largest improvement left five. The new response lasted 6.00, 3.35, 6.00 and 5.05 s, reaching the time limit twice. Across CL594 and CL596 it scored 104 vs 73 with seven wins and one tie on related settings.

Against the identical response with its joint inverse frozen, the differences were +1, 0, +5 and −2. Removing the best gain reversed the sign. The alternative using table mistakes for steering lost eight and six on A and gained seven and ten on B. That version changes first contact and how the survey is used too. Do not infer that mistakes are unhelpful. Take the unchanged simple response to [CL598](../cl598_side_transfer/README.md).

Use CL524 settings and run `python -m scripts.continual.native_batch side_retest 0 1 2 3`, then `python -m scripts.continual.side_retest_score`. Primary implemented and verified this study. Reported CPU seconds were 502.88.
