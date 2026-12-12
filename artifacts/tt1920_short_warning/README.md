# How early can we warn about a short interior return?

A landing estimate from the incoming camera track and recorded blade motion flagged **3 of 14** interior own-half losses on the four later TT1820 panels. Its five alerts included two other faults and **zero of 59 legal returns**. The alerts that caught the target came 121–135 ms before contact. All five interior own-half losses in TT1703 escaped the threshold.

TT1820 identified 36 such losses among 214 distinct earned shots. We fit on TT1366, TT1451, TT1502, TT1507 and TT1543 and scored TT1605, TT1652, TT1703 and TT1745 using those fitted models. Launch IDs and measured release fingerprints were excluded across the split. The evaluated pool includes rim contacts and misses because the player must choose whether to warn before the contact class is known.

| Predictor | Later ROC AUC | Brier score | Alerts | Target losses alerted | Prior wins alerted |
|---|---:|---:|---:|---:|---:|
| Onset camera | .584 | .120 | 11 | 3 | 2 |
| Arrival camera | .595 | .125 | 9 | 1 | 3 |
| Arrival camera and pose | .526 | .132 | 8 | 0 | 2 |
| Landing estimate | .689 | .113 | 5 | 3 | 0 |

Each model uses ridge logistic regression. Each threshold admits at most two of 54 development wins. With five alerts each in a retrospective ranking comparison, the onset camera caught two target losses and alerted on one win. The arrival camera and arrival camera plus pose each alerted on one win and caught zero target losses. The landing estimate also improved on the .120 Brier score of assigning the development prevalence of 22/108 to every later shot.

The target rate was 3/5 among landing alerts and 11/101 on quiet shots. A launcher-cluster bootstrap gave a 95% interval of −.168 to +.317 for the AUC gain over the same-clock camera and 0% to 100% for the alert target rate. This is an exploratory historical split. Several candidate clocks and features were examined on this archive, and the interval is conditional on the reported comparison. The alerts show a small cluster of potentially useful warnings. The recorded outcomes cannot establish the success rate of a replacement stroke.

The warning uses the first public packet at or after control +4 where the incoming ball is estimated to be within six controls of a conservative receive depth. TT1065 converts encoders into blade pose. Two recent encoder samples and the motor reference project the paddle ahead. A normal reflection approximation and gravity produce one scalar landing estimate. The estimate ignores spin, net encounters and detailed contact dynamics. Timestamps from the referee are used after scoring to measure lead. On all 196 historical contacts the arrival packet preceded contact by at least 92 ms.

[Scoring receipt](summary.json) · [Extractor and evaluation](../../scripts/experimental/tt1920_short_warning.py) · [Tests](../../tests/test_tt1920_short_warning.py)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.experimental.tt1920_short_warning
.venv/bin/python -m pytest -q tests/test_tt1920_short_warning.py
```
