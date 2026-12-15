# CL271 · Exact incoming flight still leaves thirteen misses unsolved

[Protocol](PROTOCOL.md) · [Practice reconstruction](../../scripts/continual/miss_practice.py) · [Scoring](../../scripts/continual/miss_practice_score.py) · [Results by launch](results.json)

The 15 complete misses on [CL242](../cl242_recall_games/README.md) earned arrivals resisted the alternatives in CL261 and CL270. We restored each native state at the earliest public decision. We kept the same cue time, joint state and [CL240](../cl240_optical_practice/README.md) practice teacher, substituting its view of the incoming flight. The later stereo estimate is available only retrospectively. The last comparison uses privileged no-arm flight for diagnosis. No teacher or simulator state is supplied to the player.

| Teacher input | At least one option | Touch | Legal | Stable | First loaded legal |
|---|---:|---:|---:|---:|---:|
| Timely camera forecast | 13 | 1 | 1 | 1 | 0 |
| Later camera estimate supplied early | 15 | 3 | 2 | 2 | 2 |
| Native future flight | 15 | 3 | 2 | 2 | 2 |

Counts are inputs among the same 15. Each condition allows up to four restricted, four wider and four travel-limited proposals. Stability requires the same movement to succeed under both ±1 mm perturbations. Launch 4626 was solvable under all three. Later vision and native flight added 4177. Both were in A. No B case had contact. A privileged future did not improve coverage over the late public estimate. The experiment does not prove that these balls were physically unreachable.

**Exploratory finding.** On the eleven inputs whose later optical height at the receive plane was below 1 m, the teacher with native flight found 57 populated proposal slots including duplicates. None touched. At the closest approach of each option, the center of the blade was at least 133 mm above the ball after rounding, with a median of 204 mm. The following reproduces the diagnostic from the stored native approach rows.

```python
import numpy as np
gaps = []
for panel in (0, 1):
    with np.load(f'artifacts/cl271_miss_practice/trial-{panel}.npz') as d:
        low = d['later'][:,1] < 1.
        entries = np.isfinite(d['target'][low,2,...,0])
        a = d['approach'][low,2][entries]
        gaps.extend(a[:,6]-a[:,3])
print(len(gaps), min(gaps), np.median(gaps))
```

**Stop adding samples to this teacher.** Its static screen can accept a posture far from the one actually achieved during a swing. Test whether starting the movement earlier changes that result before spending more on forecasting or teaching. Account separately for collision clearance, static loading and finite movement time.

All original misses and native approaches reproduced. Across the 15 inputs we simulated 246 distinct command sequences including the original, 288 branches with perturbations and 25.57 worker CPU seconds including setup. Run `python -m scripts.continual.miss_practice 0`, repeat with 1, then `python -m scripts.continual.miss_practice_score` under CL161 settings.
