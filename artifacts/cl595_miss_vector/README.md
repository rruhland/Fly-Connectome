# CL595 · Practice with zero-contact observations

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/miss_vector.py) · [Verifier](../../scripts/continual/miss_vector_score.py) · [Evidence](results.json) · [Tests](../../tests/test_drift_echo.py)

The independent review by table_leverage identified discarded directional information. We used the simulator's closest ball and paddle centers exclusively for an offline practice teacher. All initial scores and probes matched. Replayed the solver and checked selected commands at five heights.

For 8395, 6273 and 11280 the best nominal separations in mm changed from approximately 99, 126 and 123 to 99, 89 and 91. All three still missed on all 126 nominal probes each. A hit at a different height cannot rescue a missed nominal shot. The remaining two cases already had enough contacts for the original fitting method. Of 126 probes, 14892 hit 110 times with zero legal returns and 4491 hit 112 times with 84 legal. Only the latter had a five-height solution in both studies. These negative results apply to this search space and budget.

Use CL524 settings and run `python -m scripts.continual.native_batch miss_vector 0 2 3`, then `python -m scripts.continual.miss_vector_score`. Primary implemented and verified this study. Reported CPU seconds were 92.41.
