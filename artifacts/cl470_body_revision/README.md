# CL470 · A public mid-swing revision gained legal returns but lost stability

[Plan](PROTOCOL.md) · [Readout](../../scripts/continual/body_revision.py) · [Verification](../../scripts/continual/body_revision_score.py) · [Results](results.json) · [Tests](../../tests/test_revisable.py)

Learn [CL469](../cl469_effect_cloud/README.md) corrections using only B and omit the entire evaluated launch from teaching examples and their successful anchors. Reconstruct every fold and command. The sensed model adds camera and current body information 14 ticks before rounded predicted arrival. All alternatives changed the commanded movement on every offer. Only one revision is permitted. The two histories share launches and some identical decisions.

| Method | A legal / stable | B legal / stable | A saved / displaced | B saved / displaced |
|---|---|---|---|---|
| Original | 53 / 49 | 60 / 56 | — | — |
| Current observations | 54 / 47 | 64 / 58 | 3 / 2 | 4 / 0 |
| Initial cue and intention | 53 / 48 | 61 / 56 | 1 / 1 | 1 / 0 |
| Average | 53 / 46 | 60 / 55 | 0 / 0 | 0 / 0 |
| Shuffled | 54 / 44 | 61 / 55 | 2 / 1 | 3 / 2 |

Only one and two of the sensed model's rescues were stable. Its mean distance from the full teacher coefficients was 1.117 and 1.162 vs 1.099 and 1.110 for predicting zero. Fitting coefficient distance would miss the difference in physical outcomes. Stop the readout because stability fell in A. Further work should address the earlier trajectory and evaluate the effect on the next shot, including the altered body state. This is supervised acquisition. The last complete live median remains two.

From CL469 run `python -m scripts.continual.native_batch body_revision 0 1 2 3` then `python -m scripts.continual.body_revision_score`. Primary, 1,951 branches, 110.49 worker CPU seconds.
