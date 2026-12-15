# CL113 · Predicting the effect of changed joint commands

[Plan](PROTOCOL.md) · [Native intervention](../../scripts/continual/phase_response.py) · [Scorer](../../scripts/continual/phase_response_score.py) · [All effects](results.json)

The learner predicted how a different movement would shift the blade with 9.03 mm mean error. **The available timing changes could rescue only one additional higher arrival through both endpoint checks.** Stop the timing variants. No stroke selection or live credit.

From the last common body observation 100 ms before the [CL112](../cl112_motion_memory/README.md) measurement, forecast the difference between each of 16 retimed commands and the ordinary TT2051 stroke. Each joint advances or delays its reference by a tick. No alternative observations enter memory. Learn from the ordinary motion only after making all predictions. All 1,037 nominal command tapes were distinct within arrival. The measurement was available for all options on 60 of 61 arrivals, with no preceding contact. Case 59 remained in outcome totals. Average the 16 vector errors within each arrival before averaging the arrivals.

| Predictor | Mean error in change, mm |
|---|---:|
| Carry | 9.03 |
| Frozen | 9.02 |
| Cold | 10.23 |
| Wins only | 9.06 |
| Faults only | 9.21 |
| Global | 9.93 |
| Nearest | 14.72 |
| Fixed speed | 13.77 |
| Follow reference | 22.38 |
| Predict no change | 13.99 |

The nearest example performed well on ordinary movement and poorly on changes. Local regression passed both forecast comparisons in both time blocks. Freezing after practice was sufficient.

On 61 historical rapid responses the ordinary motor returned 38. In hindsight the union returned 40, adding 20 and 57. Requiring nominal and both ±1 mm initial height shifts gave 35 to 38, adding higher 20 and lower 28 and 56. None of the fixed changes improved either total. The opportunity threshold was four additional arrivals with at least two higher. The three heights are a screen. Intermediate shifts can fail. Native trials numbered 2,277 and took 74.39 CPU seconds plus 7.43 for analysis.

Run the scorer on the recorded trials. Regeneration in a separate checkout changes timing metadata and file hashes.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.phase_response
.venv/bin/python -m scripts.continual.phase_response_score
.venv/bin/python -m pytest -q tests/test_phase_response.py
```
