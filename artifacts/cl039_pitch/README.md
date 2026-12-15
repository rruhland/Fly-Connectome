# CL039 · Pitch control improved, but the intended lift sometimes reversed

[Plan](PROTOCOL.md) · [Motor and simulation](../../scripts/continual/pitch.py) · [Transfer](../../scripts/continual/pitch_score.py) · [Results](results.json) · [Matched timing check](../cl040_authority/README.md)

The learned TT1065 optical arm map supplies two linear constraints on three joint changes. Specify height and pitch independently, solve for a small shoulder, elbow and wrist adjustment, then apply the TT2051 direct ramp. The control rotates the same joint changes through a common random rotation, preserving length. Both methods use the CL026 stand, earlier encoder references and recorded optical onsets. The learned action bank uses no future flight or teacher. Only practice tests all alternatives. No new games.

| High arrivals | Legal | Also legal with both ±1 mm shifts | Stable face returns |
|---|---:|---:|---:|
| TT2052 practice, original | 46/83 | 35 | 35 |
| Practice, any coordinated | 67 | 51 | 51 |
| Practice, any rotated | 57 | 48 | 48 |
| Rapid, original | 8/27 | 8 | 8 |
| Rapid, any coordinated | 9 | 9 | 9 |
| Rapid, any rotated | 11 | 11 | 11 |
| Rapid, fixed coordinated | 7 | 7 | 7 |
| Rapid, local coordinated | 9 | 9 | 9 |
| Rapid, fixed rotated | 8 | 8 | 8 |
| Rapid, local rotated | 9 | 8 | 8 |

Any means separate hindsight per approach. Pick the most often rewarded option from all practice or just the 12 closest optical keys. Each practice action gets one binary native outcome. Local selection recovered arrival 20 without losing any original wins, matching the coordinated ceiling. Fixed selection lost 36. Local rotated gained 57 and displaced 36 on the shift test. In the coordinated condition, adding unchanged low shots gives 39/61 legal and 36/61 paired for local selection versus 38/61 and 35/61 for the original. No online update in the rapid archive. The training and test launches are disjoint but both archives have been used in development.

On 57 common hits, changing the joint sum by +0.14 rad at the 60 mm target reduced the mean absolute face elevation difference relative to the original from CL030's 4.88° to 3.02°. On the 16 rapid arrivals originally missing contact, the median height change at each movement's own closest approach or hit was −38 mm for the nominal 60 mm pitch-preserving request. On the 12 TT2052 noncontacts it was +48 mm. This exploratory comparison confounds movement and time. Check it at one public clock in CL040.

**Stop this bank.** A better average face angle did little for rapid coverage. Runtime 46.96 CPU seconds for 2,938 native trials including rechecks.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Optional recapture
# .venv/bin/python -m scripts.continual.pitch
.venv/bin/python -m scripts.continual.pitch_score
.venv/bin/python -m pytest -q tests/test_pitch.py
```
