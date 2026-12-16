# CL307 · Direction was learned, but legal returns fell

[Plan](PROTOCOL.md) · [Actor](../../scripts/continual/motion_student.py) · [Capture](../../scripts/continual/student_capture.py) · [Native shots](../../scripts/continual/student_trials.py) · [Audit](../../scripts/continual/student_score.py) · [Results](results.json)

A ridge motor trained on 960 observations from 96 CL305 attempts at twelve launches. The teacher still positioned and accelerated the arm until five ticks before forecast arrival. Only the final movement was replaced. The cue, forecast, direction goal, motion trend and table-derived wrist estimate are supplied. The new readout recalculates rates from its own feedback every tick for up to ten ticks. No online writes. The 28 other development launches used one attachment each and two side requests. No independent games.

| Final motor | Contacts | Legal | Requested half | Both halves / 28 | Student saved / displaced targets |
|---|---:|---:|---:|---:|---:|
| Learned | 44 | 20 | 18 | 7 | — |
| Reversed practice labels | 42 | 12 | 4 | 0 | 14 / 0 |
| Remove encoder error | 43 | 21 | 20 | 7 | 3 / 5 |
| Geometric | 44 | 30 | 28 | 12 | 1 / 11 |
| Continue | 50 | 26 | 13 | 0 | 10 / 5 |
| Continue and undo roll | 50 | 26 | 13 | 0 | 13 / 8 |
| Teacher | 48 | 43 | 39 | 17 | 0 / 21 |

Fail the advancement rule. The learned motor beat reversed goals on each panel, but lost 12 legal returns and saved two versus geometry. On all 21 teacher targets lost, contact still occurred. Twenty were illegal and one landed on the wrong side. The target omits impulse magnitude. The net command residual over up to three steps is applied immediately in a single cycle. That choice can overcorrect repeated deviations. This rules out this specific implementation as a replacement. It leaves the value of public feedback open. Independent read-only critique by architecture_confound identified this units issue and the loss breakdown. The primary compared references in the stored trials. At the fifth command the mean joint-vector distance to teacher in units of one full reference step was 3.23 for learned, 1.35 for geometry and 1.96 for continuing.

Training capture and evaluation took 180.81 worker CPU seconds. One of 545 student calls exceeded 16.67 ms under load, with p99 6.37 ms and maximum 30.58 ms. Timed around the actor only. Every accessed encoder row matched final native replay and the audit reissues all decisions. No camera timing or hardware claim. In a scratch checkout with CL161 settings run each slot 0–3 of `python -m scripts.continual.student_capture SLOT`, then similarly `student_trials`. To audit the saved trials run `python -m scripts.continual.student_score`.
