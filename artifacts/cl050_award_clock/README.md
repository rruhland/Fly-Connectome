# CL050 · Time since the last award did not generalize well enough

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/award_clock.py) · [All decisions](results.json)

The CL048 stand looked easy to anticipate. Its 13 low arrivals triggered at 22–38 controls after the previous public credit, while the eight higher shots triggered at 54–59. Waiting forty controls to start raising the arm would have separated all of them. The same elapsed-time trigger on 43 historical approaches in TT2260 and TT2290 correctly identified 15 high demands, missed four and would have disturbed five low strokes. Precision .750 and recall .789 missed the required .80. Correct preparations would have started 17 ticks early at the median versus six from CL007's visual cue.

| Group | Higher identified | Low triggered | Median lead on true positives |
|---|---:|---:|---:|
| TT2260 | 8/11 | 3/14 | 15.5 |
| Other motor TT2280 | 6/8 | 2/10 | 17 |
| TT2290 | 7/8 | 2/10 | 17 |
| TT2290 frozen wait learned on TT2260 | 6/8 | 1/10 | 8.5 |
| TT2290 continuing | 5/8 | 1/10 | 8 |
| TT2290 reset | 5/8 | 2/10 | 9 |

The learned wait tracked the running longest low interval plus two controls. Its prior after TT2260 was 49 ticks. Stop the clock trigger. This was a public timing screen without movements. Reproduce with `.venv/bin/python -m scripts.continual.award_clock` from the repository with PYTHONPATH=.:src.
