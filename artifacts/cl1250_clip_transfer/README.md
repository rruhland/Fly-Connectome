# CL1250 · What one earlier stationary drop predicts

[Protocol](PROTOCOL.md) · [Timing replay](../../scripts/continual/clip_transfer.py) · [Tests](../../tests/test_arm_cycle.py) · [Results](results.json)

Could a learner bring useful experience from a different camera position? Take a single public height ratio from each of four [simulated clips](../cl1225_passive_view/README.md), with no active movements. An operator would need to associate each clip with the correct ball and paddle. The first panel matches the initial rebound, the second uses approximate matches. The adjacent-room mismatch exchanges low and high initial rebound. Both panels change the ball on the third release and restore it on the sixth. Only the online models use later observations, after each offer. The forecasts all use the same stored action histories.

Mean absolute timing error at the second contact in ms. Each row uses only offers with both an opening estimate and a second collision. None was estimated after contact. This is a timing comparison at a common observation. On one offer per panel the online estimates extended about 6 ms beyond the opening window at that instant. The simulated player checks that window anew.

| Panel and releases | Scored | Population | Clip | Mismatched | Online | Clip + online |
|---|---:|---:|---:|---:|---:|---:|
| CL1227 first | 4/4 | 37.06 | 21.56 | 41.45 | 37.06 | 21.56 |
| First two | 8/8 | 35.92 | 21.15 | 39.02 | 24.88 | 16.77 |
| Changed | 11/12 | 38.82 | 44.65 | 21.49 | 24.37 | 23.97 |
| Restored | 11/12 | 35.40 | 22.24 | 42.62 | 25.51 | 26.26 |
| All | 30/32 | 36.79 | 30.17 | 33.91 | 24.92 | 22.89 |
| CL1238 first | 4/4 | 50.67 | 35.33 | 43.08 | 50.67 | 35.33 |
| First two | 7/8 | 44.76 | 33.07 | 36.56 | 38.09 | 29.57 |
| Changed | 10/12 | 50.26 | 52.42 | 34.81 | 27.34 | 27.15 |
| Restored | 12/12 | 47.97 | 33.31 | 43.12 | 23.43 | 22.74 |
| All | 29/32 | 47.98 | 39.84 | 38.67 | 28.32 | 25.91 |

Two rooms improved on the first two drops and two worsened in each panel. Excluding the best room leaves 25.4% and 4.7% lower error respectively. The approximate case fails the 10% bar. One opening was missed in each panel. One and three second contacts respectively were unavailable. The clip became stale when the ball changed. Online updates helped across both panels, even without a clip. No extra setup requirement justified. See [CL1251](../cl1251_clip_play/README.md) for actual simulated play.

Run `python -m scripts.continual.clip_transfer`. Python CPU 1.55 s.
