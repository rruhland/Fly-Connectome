# CL243 · What did success labels buy?

[Protocol](PROTOCOL.md) · [Implementation](../../scripts/continual/nominal_bank.py) · [Results by arrival](results.json)

On the 52 historical CL241 inputs we removed the preference for examples that also survived a 1 mm perturbation in both directions during practice. The middle rule still discarded nominal failures. Forecast, readout and practice data stayed fixed.

| Practice information | A legal / stable of 23 | B legal / stable of 29 | Changed choices vs preceding rule |
|---|---:|---:|---:|
| Outcomes hidden | 15 / 13 | 17 / 13 | — |
| Recall only legal strokes | 15 / 13 | 18 / 15 | 14 |
| Also favor stable strokes | 15 / 13 | 20 / 17 | 5 |

Neither increment reproduced on A. On B, excluding failures saved launches 10701 and 6396 and displaced 8776. Preferring stability saved 7124 and 11102 without displacement. Stability requires extra simulator branches in practice. Its benefit on B cannot be assumed available from ordinary play.

Deleting all 111 failed practice examples produced identical full commands at all 52 cues. The current rule learns a repertoire from successes. It has no use for retained faults once that repertoire has been built. A useful test for a future learner is whether deleting those experiences changes subsequent behavior **and costs wins on different launches**.

Run `python -m scripts.continual.nominal_bank` under CL161 settings. 50 nominal commands had a previously graded exact match including their prefix. The two additional native branches both failed. About 10.25 worker CPU seconds.
