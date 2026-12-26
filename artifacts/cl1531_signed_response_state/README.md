# CL1531 · Predicting the asymmetric response of a moving arm

**Reject this predictor.** Learning how each joint responds to position error and recent speed improved the estimated speed of the unchanged movement. When the command changed, the midpoint between opposite strokes was harder to predict than assuming zero shift. The largest shoulder errors occurred on approaches with much larger lag than practice covered.

[Protocol](PROTOCOL.md) · [State model](../../scripts/continual/signed_response_state.py) · [Runner](../../scripts/continual/signed_response_state_score.py) · [Results](results.json) · [Tests](../../tests/test_signed_response_state.py)

## Reverse the split and refit

[CL1526](../cl1526_signed_response/README.md) found asymmetric measured joint responses on two precisely mirrored pairs of applied commands. This pilot reversed the halves. Training used all 21 CL632 branches on 37 approaches from games 12–23. Scoring used all 56 CL880 signed triples on games 0–11. The original archive matching, disjoint launch checks and history boundaries remain in force. These are reused, assisted development launches. CL1526 had used the current test launches for fitting on different probes. It had never scored their CL880 changes. All models were fit anew, with no launch shared between practice and test here.

There were 16,779 training intervals, no truncated practice windows and all 112 test reads available. One model per joint learned the next encoder increment from position, newly applied reference gap, two recent encoder increments and the applied increment in reference. The nonlinear version adds piecewise linear functions of speed and the gap after subtracting different multiples of speed. Both versions limit predicted increments to that joint's training range. Each arm rolls forward from read four on its own clipped reference tape. No future encoders, material or outcomes enter the predictions.

## Changes in delivered motion

Mean absolute errors with equal launch weight, using the two reads before rounded arrival. Odd means half the difference between the two signed movements. Even measures their midpoint relative to the unchanged movement. Point speed in m/s includes face rotation. Loft is in degrees.

| Model | Odd speed | Odd loft | Even speed | Even loft | Even distance (mm) |
|---|---:|---:|---:|---:|---:|
| Nonlinear state | .0770 | 1.708 | .0968 | 1.980 | 11.52 |
| Linear state | .0865 | .676 | .0952 | 1.923 | 8.01 |
| Per-joint commands | .1010 | .489 | .0738 | 1.056 | 4.44 |
| Coupled linear differences | .0870 | .499 | .0755 | 1.142 | 4.79 |
| Duplicate channels | .0894 | .479 | .0762 | 1.093 | 4.59 |
| Shuffled command histories | .0911 | .952 | .0873 | .749 | 3.28 |
| Predict zero change | .0840 | .920 | .0873 | .838 | 3.61 |

The nonlinear fit improved unchanged-stroke speed error to .056 m/s from .083 linear and .122 with the common command filter. Loft errors there were .93°, 1.20° and 1.54°. For the changes, balanced odd speed and loft sign accuracy reached .604 and .595, but only two of six loft decreases were identified. Even signs scored .707 and .619, with 15/27 positive and 65/85 negative speed changes detected. Even speed errors increased on eight launches and loft errors on nine against the per-joint command filter. Neither met the required reduction. Removing the single most favorable launch left larger errors against all three primary controls on both measures.

The two damping conditions had already produced different encoders on three approaches by the earlier read and seven by the later read. Restricting to the other 49 approaches retained all twelve launches. Even errors remained high at .0960 m/s and 2.170°, against .0687 and 1.062° per-joint. Agreement across damping conditions cannot guarantee that the movement was free of contact.

## Where it broke

An exploratory check after scoring compared the newly applied reference with the encoder at that read. The largest positive gap on the second joint in practice was 3.46 strides. In eight test cues the measured gap exceeded this, reaching 9.55 strides. Exactly those eight cues had a nonlinear prediction error above .25 rad on that joint at a scoring read, peaking at .738 rad. No other joint crossed .25 rad. The forecast alone exceeded the practice maximum on nine cues and reached 17.02 strides despite bounded predicted increments. This is evidence of extrapolation and accumulating error. It does not identify the physical cause. All cues stayed in the score.

Check whether practice covers the measured lag during sustained demand and braking before using a learned correction. The gap warning was discovered on these data and requires a separate test. No active, online, hardware or qualification result.

## Reproduce

The scoring run used 4.57 process CPU seconds on core 3. Four new tests and the nine CL1526 tests passed.

```sh
export PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.continual.signed_response_state_score
taskset -c 3 .venv/bin/python -m pytest -q tests/test_signed_response.py tests/test_signed_response_state.py
```
