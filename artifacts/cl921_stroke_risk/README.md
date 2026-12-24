# CL921 · Learning from mistakes identified 14 failures with one false alarm

[Protocol](PROTOCOL.md) · [Predictor and scoring](../../scripts/continual/stroke_risk.py) · [Results](results.json) · [Tests](../../tests/test_stroke_attribution.py)

**Predict the risk of the movement the arm is about to attempt.** Use the forecast to retrieve the current CL908 stroke. Project the position of the ball and the proposed joint reference through the learned optical body at the intended strike time. Measure the component of the ball-to-center distance parallel to the face. This estimate ignores execution error and any later correction. CL919 showed that even this approximate distance is informative.

For each new stroke, average earlier binary failures with Gaussian weights on distance differences at 15 mm scale, plus a .15 failure prior with unit weight. After receipt of a legal return or terminal fault, add the outcome. Use 159 prior CL909 follow-ups, then score 113 CL914 follow-ups in order including 24 faults. Exclude serves and opening returns. Neither controller nor physical state is changed by this replay. The cue and forecast retain task assistance.

| Memory at the cue | Brier error | First 12 games | Faults flagged | Successful shots flagged |
|---|---:|---:|---:|---:|
| Earlier practice and updates | .0841 | .1376 | 14 | 1 |
| Practice fixed | .0877 | .1401 | 14 | 1 |
| Cold updating | .0996 | .1721 | 12 | 3 |
| Rotated outcome order | .1778 | .2608 | 0 | 0 |
| Similar arrival, all history | .1255 | .1991 | 3 | 0 |
| Failure frequency | .1703 | .2449 | 0 | 0 |

Brier error is mean squared probability error, lower is better. Count predictions at least .5 as warnings. The arrival comparison uses the same prior with six forecast coordinates scaled as in CL908. Carry cut error by 33% against that comparison and 16% against cold. Its small 4% improvement over fixed did not change warning counts. In a follow-up check the summed squared error advantage remained positive after excluding the best game against each of those three controls. This passes the development test for a probability estimate. It establishes neither more returns nor generalization to another body. CL919 already examined both panels. A fresh test is essential.

## Earlier visibility

The first inward reading came a median 11 controls before the cue on both panels. Predict the later forecast from local affine regression on earlier pairs of projected first readings and cues. Assume the initial ready reference. The historical flight extrapolator failed to reach the plane within its horizon on 95 of 159 practice and 65 of 113 evaluation readings. After encountering that error, retain those rows and give all predictors .15 on a missing projection. Exclude only unavailable inputs from the projection fit. Carry Brier .1554, six true warnings and four false alarms. Only five came at least four cycles ahead on a fault. See [CL922](../cl922_inward_evidence/README.md) for an intermediate observation.

Run `python -m scripts.continual.stroke_risk` with CL909, CL914 and CL908 dependencies. Recorded CPU 1.48 seconds.
