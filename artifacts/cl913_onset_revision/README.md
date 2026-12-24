# CL913 · A motor response can change the stroke already underway

[Protocol](PROTOCOL.md) · [Native interventions](../../scripts/continual/onset_revision.py) · [Audit](../../scripts/continual/onset_revision_score.py) · [Results](results.json) · [Tests](../../tests/test_travel_calibration.py)

**The player recognized the active drive setting on 116 of 118 approaches and matched the informed controller's total.** It started every movement with the ordinary stroke. Two cycles later it chose which of two learned body models better predicted the response to the first command, using encoders rounded to one count. A predicted weaker body led to a six-cycle blend toward the lower-speed movement with a smooth repayment of the missing displacement. All first two cycles matched exactly across the possible actions. The classifier only reads the prefix. A matched simulation branch for each alternative permits evaluating other choices on the same arrival.

| Selection | Normal legal / stable | Weaker legal / stable | Total legal / stable |
|---|---:|---:|---:|
| Keep stock stroke | 48 / 45 | 28 / 18 | 76 / 63 |
| Always blend | 38 / 33 | 33 / 24 | 71 / 57 |
| Setting supplied at tick two | 48 / 45 | 33 / 24 | 81 / 69 |
| Predicted at tick two | 48 / 45 | 33 / 24 | 81 / 69 |
| CL912 carried from last action | — | — | 80 / 69 |
| CL912 game reset | — | — | 81 / 69 |

The new rule gained eight nominal wins and displaced three. All six switch trials identified the drive but every simultaneous control tied at four legal and three stable. Mean absolute command variation rose from 2.830 to 2.866 versus stock. Mean peak component change fell from .209 to .204. These are rate sequence measurements, excluding recovery and actual tracking. Each stable result required legality with the same commands at nominal and ±1 mm.

The 59 CL510 arrivals in both conditions are the same held decisions as [CL910](../cl910_travel_calibration/README.md), also used by [CL912](../cl912_onset_model/README.md). The comparison uses a different first movement from CL912 on some decisions. These are familiar practice settings in a simulator with synchronized encoders, a repeatable posture and no additional serial delay. Recognition could rely on tiny timing and displacement effects. It shows rapid selection using earlier learned models. Those models do not update in this assay. No claim of sustained learning on a new body, physical readiness or a game win. The next test should cross unseen actuator delays, motor strengths and starting positions.

Run `python -m scripts.continual.native_batch onset_revision 0 1 2 3` then `python -m scripts.continual.onset_revision_score`. Recorded CPU 92.60 seconds.
