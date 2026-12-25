# CL1115 · Twenty-three reliable rescues survived starting at recovery, none survived waiting for the incoming observation

[Protocol](PROTOCOL.md) · [Motion](../../scripts/continual/recovery_clock.py) · [Results](results.json) · [Tests](../../tests/test_recovery_clock.py)

The [CL1111](../cl1111_free_stance/README.md) teacher had an unlimited preparation interval. Here it gets the real number of control cycles available after the previous stroke, still with knowledge of the eventual cue. Test all 65 flagged follow-ups in the original two panels. Exclude one opening. The original direct player made 27 of these 65. Of 38 misses, 24 previously had a full-preparation rescue at nominal and both ±1 mm heights.

| Start of movement | Legal | Saved / lost vs original | Stable | Retained of 24 previous rescues |
|---|---:|---:|---:|---:|
| Four cycles into recovery | 46 | 26 / 7 | 42 | 23 |
| Previous legal receipt | 23 | 8 / 12 | 18 | 6 |
| 16 cycles before first inward reading | 21 | 11 / 17 | 18 | 10 |
| 8 cycles before | 7 | 4 / 24 | 7 | 4 |
| 4 cycles before | 2 | 1 / 26 | 2 | 1 |
| First inward reading or usual cue | 0 | 0 / 27 | 0 | 0 |

The recovery-start teacher saved 24 previous nominal failures stably. One of these was outside the earlier set of 24. Of that earlier set, it retained 19 of 20 low and all four high rescues. This is one fitted strike per offer. Ordinary strokes still succeed from the later times. Intervals measured backward from future sight are diagnostic only and clipped to the available window. The samples do not give exact deadlines.

Replay each preceding game to recovery, then isolate the arm under the native speed, torque and clearance checks. Retain recorded commands until the tested change. At the ordinary cue place the resulting arm and held tool into the original incoming state. Replay the strike and both height changes. Under unchanged commands maximum encoder discrepancy through the cue was below 1e−12 rad and every original award matched. This comparison fixes opponent and optical history. No player or complete game improvement is claimed.

Recorded CPU 611.10 s. Rebuild in a disposable checkout with the historical dependencies. Reuse committed captures when verifying pinned outcomes.

```sh
python -m scripts.continual.native_batch recovery_states 0 1 2 3
python -m scripts.continual.native_batch recovery_trials 0 1 2 3
python -m scripts.continual.recovery_score
```
