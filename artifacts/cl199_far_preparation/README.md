# CL199 · The arm reached its target more closely, but a mismatched target did as well

[Protocol](PROTOCOL.md) · [Native trial](../../scripts/continual/far_preparation.py) · [Command reconstruction](../../scripts/continual/far_preparation_score.py) · [Results](results.json)

Test all 40 [CL198](../cl198_far_cue/README.md) triggers from the two main rosters. Replay the native rally to the fifth incoming observation. Branch the exact same state. Late starts at the ordinary near-net cue. Early begins at the fifth observation. Scrambled also begins then, with the early target from a different arrival. All three aim again at the ordinary cue, select the arc or pan from the ordinary onset estimate, then refresh once six controls later. All original branches matched the nominal outcome and joint readings at onset.

| Roster / preparation | Contact | Legal | Also legal at ±1 mm | Median joint error, rad |
|---|---:|---:|---:|---:|
| CL152 original | 13 | 8 | 7 | .772 |
| Late | 15 | 5 | 4 | .709 |
| Early | 15 | 7 | 5 | .320 |
| Scrambled | 13 | 7 | 6 | .393 |
| CL163 stock original | 13 | 9 | 7 | .831 |
| Late | 17 | 11 | 8 | .765 |
| Early | 17 | 12 | 10 | .417 |
| Scrambled | 16 | 13 | 11 | .591 |

Error is the maximum absolute joint difference at onset from the new near-net preparation target. The original player never had to minimize it. On CL152 early added 7438 and 13365 but lost 10938, 13311 and 12977. All three losses already occurred with late preparation. On CL163 early added three and lost none. Two were already saved by late. The mismatched cue kept every early win in both groups and added a further stable win on 15198.

**Stop this choice of early target.** A more accurate arrival at an intended joint posture did not yield more legal returns than the scrambled control. The test does not separate benefits from simply departing the old posture and from moving toward a particular smaller target set. The 41 and 37 unflagged earned arrivals stay as originally observed. If one leaves those outcomes unchanged, the early totals on fixed inputs are 33/61 and 32/57 vs original 34/61 and 29/57. These are not reconstructed rally totals.

All 480 native branches used archived optical tracks, including after motion changed. A change in visibility would require live verification. The two offset checks keep the issued commands fixed. No new starts or player changes. Cost 232.79 worker CPU seconds. Run `python -m scripts.continual.far_preparation` to generate missing shards with four workers and `python -m scripts.continual.far_preparation_score` to reconstruct and grade the commands.
