# CL1013 · A smaller effect from individual mistakes

[Protocol](PROTOCOL.md) · [Interventions](../../scripts/continual/repeat_lesson.py) · [Checks](../../scripts/continual/repeat_lesson_score.py) · [Results](results.json)

**The earlier two-save result did not replicate.** Replacing only the measured correction from a failed drop cost one successful pair on 12 uses of eight sources. The prior [development panel](../cl1011_recalled_lesson/README.md) remains separate.

Each time a [CL1012](../cl1012_variable_setup/README.md) learner retrieved a flight measurement, reissue the complete prior actuator history and reconstruct blade flex. At that same observed wrist image, keep the chosen source and relative correction but substitute its pre-drop prediction. Check every preceding command and encoder reading, common physical prefix and exact traces when quantization leaves the action unchanged. End each comparison after the current two-second observation.

| Source and delay | Uses | Pairs measured / replaced | Through fourth | Active hits |
|---|---:|---:|---:|---:|
| Failure, immediate | 6 | 4 / 3 | 4 / 1 | 19 / 12 |
| Failure, later | 6 | 2 / 2 | 1 / 1 | 8 / 8 |
| Success, immediate | 12 | 8 / 9 | 5 / 4 | 30 / 27 |
| Success, later | 14 | 11 / 10 | 9 / 7 | 48 / 40 |
| All | 38 | 25 / 24 | 19 / 13 | 105 / 87 |

All 12 failure-source postures changed. The sole save, 101233 after 101232, disappears when omitting its source or session. Measured turns/s 14.88 vs 14.40 and jerk/speed 714 vs 659. Rapid turns/s 2.467 vs 2.228, up 10.7% on 12.57 matched seconds, just over the limit. Successful sources changed 22 postures, gaining 101220 and losing 101244. Four vs three blade flags overall, six missed releases each and no early writes. Keep learning from the combined history as a candidate. This test does not establish a reliable pair advantage from a single mistake.

Run `python -m scripts.continual.native_batch repeat_lesson 0 1 2 3` then `python -m scripts.continual.repeat_lesson_score`. 265.02 Python CPU seconds excluding Node.
