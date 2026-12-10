# TT547 — Teach the physically issued command rather than an absolute reference

Actual issued joint commands are a better label for the first teacher decision than its requested reference, on held teacher recordings. Carrying the pupil's own previous action residual made later predictions materially worse. The recurrent actor did not qualify for physical games.

## Distinguishing the hypotheses

TT486 already tried learning all actually issued actions from public action history, using a sticky mode classifier. TT480 learned an attained six-clock encoder transition and a separate inverse. TT497 rehearsed already paid examples to protect a correction. TT503, TT506 and TT507 train on desired reference corrections. TT506 remembers where the current decision started, but does not carry an actual motor residual. TT513 altered which physically feasible movement the teacher selected. TT547 instead holds the teacher, sensory key, local affine fit and original cheap servo fixed. It tests a specific attainable action representation and a stable signed innovation about immediately previous executed motion, as separate mechanisms.

At a new public five-clock opportunity the predictor learns the actual clipped signed correction relative to TT503's exact raw-plus-seven-sample cheap motor. For the next clocks a stable, data-fitted scalar combines the arm's actual previous residual with a separately fitted current innovation. There is no queued trajectory or use of a scored or private variable as input. When a new opportunity starts or the clock leaves an opportunity the old residual is not used. Readouts use the same k=60 sensory key and regularization as TT503. Only already physically paid approaches supply new signed labels. All archive indexes are audit evidence, not actor inputs.

The tape calibration reproduced every one of the 117,026 physically issued teacher commands exactly using the saved reference, per-actuator joint limit and normalized rate. At first decision clocks, 6,578 of 24,265 joint-axis desired rates exceeded the actual .8 rail. In 2,148 first-clock axis observations the desired reference differed materially from the cheap servo, but it caused the same issued command. The latter is not a useful difference to imitate at that moment.

## Whole-release observation test

All results here are closed-loop with respect to the pupil's own previous output but **not** its own physical path. Every method sees the same factual withheld teacher stereo, encoders and reference. Folds hold out all examples from entire releases, including their later balls.

| Paid last-eight-clock slice, 9,680 decision clocks | Command RMSE, release-average | Strong wrong signs |
| --- | ---: | ---: |
| Original TT503 desired-reference algorithm, fold excluded | .4080 | 5,769 |
| Stateless signed target, paid examples | .3911 | 5,611 |
| Recurrent signed innovation, pupil history | .4594 | 7,415 |
| Unavailable at deployment, actual teacher history | .3436 | 4,165 |

The recurrence failed against TT503 on all 12 held releases. It improved the adjacent-clock slew diagnostic slightly (.3886→.3818) in this slice, but did not reproduce the actual movements. Applying the known teacher's previous residual closes much of the gap. That true teacher value, unlike the pupil's own prediction, contains information about the teacher's currently selected movement. It is not a deployable input. The diagnostic found no autonomous competence justifying native games for this recurrent model. Primary evaluation consumed 8.49 CPU seconds without rendering or physics rollouts.

## Isolating the first signed label

The separate paired ablation uses the identical paid sample rows, folds, neighbors, phase, fitting regularization and motor rails for both classes. Only the fitted target changes. It is diagnostic and leaves the recurrent study's original gate in place.

| Equal paid training examples | Desired-reference target | Signed issued target | Releases with lower signed-target error |
| --- | ---: | ---: | ---: |
| All 4,853 first opportunity clocks, mean RMSE | .5011 | .4673 | 11/12 |
| 2,061 first clocks near paid impact, mean RMSE | .4705 | .4434 | 10/12 |
| All first clocks, strong wrong signs | 3,979 | 3,871 | |
| Late paid first clocks, strong wrong signs | 1,654 | 1,578 | |

This distinguishes a genuine initial label effect from training on paid versus failed examples. It does not show that a better signed onset will pay on its next ball. A phase-zero-only physical test, with TT503 doing the subsequent clocks and an equally fitted reference-target control, is separate TT549. [Frozen protocol](protocol.json) · [Held temporal comparison](held-action-prediction.json) · [Equal-label ablation](label-isolation.json)

```bash
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt547_signed_innovation fit
python -m scripts.experimental.tt547_label_ablation
python -m pytest -q tests/test_tt547_signed_innovation.py
```
