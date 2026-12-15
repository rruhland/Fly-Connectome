# CL082 · Small changes broke returns after the ball touched the racket

[Protocol](PROTOCOL.md) · [Native replays](../../scripts/continual/contact_band.py) · [Audit](../../scripts/continual/contact_band_score.py) · [Results](results.json)

**All 17 displaced returns still made contact.** Of 11 nominal successes from the CL079 full correction, 82 of their 99 replayed variants remained legal. Eleven departures had nonpositive forward velocity and six went forward without scoring. Other inputs contributed nine additional wins. The learned pose won more often at every displacement than either comparator. Two of its 18 inputs stayed legal throughout.

| High inputs | Nominal | Nominal and both endpoints | All nine | Awards across 162 variants |
|---|---:|---:|---:|---:|
| TT2051 | 3 | 0 | 0 | 36 |
| Nearest | 3 | 2 | 2 | 35 |
| Learned pose | 11 | 5 | 2 | 91 |

| Vertical displacement in mm | −1 | −.75 | −.50 | −.25 | 0 | +.25 | +.50 | +.75 | +1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TT2051 | 7 | 6 | 5 | 5 | 3 | 2 | 3 | 3 | 2 |
| Nearest | 5 | 6 | 6 | 5 | 3 | 2 | 2 | 3 | 3 |
| Learned pose | 9 | 11 | 12 | 12 | 11 | 8 | 8 | 10 | 10 |

The learned pose scored 36/72 variants on CL048 and 55/90 on CL064. Three CL064 nominal successes survived both endpoints yet failed on intermediate shifts. A fixed endpoint test can overstate reliability. Keep the nine-point check on finalists and continue counting the original stable measure for comparison. Grade typical performance separately from passing all shifts.

**Exploratory explanation.** Among the nominal successes, the 11 nonforward cases all had in-plane separation between ball and racket centers of 82.4–95.8 mm at the recorded approach, median 85.8 mm. The 82 legal cases were between 15.7 and 78.3 mm, median 53.8. This TT2032 geometry measure suggests edge contact. It uses simulator diagnostics, cannot enter the controller and does not establish a causal threshold. The six forward faults included hits much closer to the center.

The same public commands were issued in every variant after displacing the ball at commitment. All nominal approaches and previous endpoint awards on winning inputs matched [CL079](../cl079_face_map/README.md). These 486 native trials cost 17.57 CPU seconds. They reuse 18 recorded arrivals. They do not measure camera uncertainty, sustained play or real transfer.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.contact_band
.venv/bin/python -m scripts.continual.contact_band_score
.venv/bin/python -m pytest -q tests/test_contact_band.py
```
