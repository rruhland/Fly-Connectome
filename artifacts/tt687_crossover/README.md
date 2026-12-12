# Separate the incoming ball and the starting arm

**Neither factor alone explains the loss of transfer.** On 23 A arrivals the TT686 skill after A repaired a TT655 failure. After swapping only the starting arm, 12 of those cases already worked with TT655, two became legal because of TT686, and three regressed. After swapping the ball alone, only one additional rescue remained. The learner needs to deal with both changes.

| Among the 23 original repairs | TT655 legal | TT686 legal | Gains | Losses | Forced earlier correction legal |
|---|---:|---:|---:|---:|---:|
| Original | 0 | 23 | 23 | 0 | 23 |
| Different starting arm | 12 | 11 | 2 | 3 | 11 |
| Different ball | 5 | 6 | 1 | 0 | 8 |
| Both | 15 | 17 | 3 | 1 | 15 |

Pair each of 116 A arrivals with the closest of 101 B observations by public six-dimensional optical input at cue +10. The chosen B observations cover only **48 distinct shots**. In all 116 pairings the corresponding B sight and posture together gave 74 legal with TT655, 74 with TT686 and 81 with the forced earlier correction. Seven gains from forcing the correction came from different A shots paired to **the same B observation 288**. A pairing count cannot be used as an independent shot count.

The two crossed conditions use synthetic combinations of real observations. For a new posture the nominal grader reconstructs that arm from its 25 public samples. For a new ball we replace the position and velocity at the decision clock and issue the direct drive appropriate to that input. Only the forced comparison receives the paired A correction. Training evaluation took 18.3 CPU seconds. No live play.

[Protocol and pairs](protocol.json) · [Summary](summary.json) · [All grades](outcomes.npz) · [Implementation](../../scripts/experimental/tt687_crossover.py)

```bash
python -m scripts.experimental.tt687_crossover design
python -m scripts.experimental.tt687_crossover run
```
