# What changes when the teacher's correction is applied live?

**Fresh vision retained all nine repairs. Recomputing the approach with real feedback retained six.** The same teacher chose when and how to intervene in all comparisons. Each of the ten starts was a previously failed opening. Successes elsewhere were not tested.

| Execution | Legal / 10 | Changed approach tapes | Changed camera estimate at +10 |
|---|---:|---:|---:|
| TT721 archived adjusted commands and final sight | 9 | — | — |
| Same adjusted commands, live vision | 9 | 0 | 1 |
| Live TT553 plus same change each tick, live vision | 6 | 8 | 1 |

The losses at indices 23, 43 and 45 had unchanged final camera readings. The norm of the handoff joint difference relative to using the archived tape was 153, 124 and 182 mrad respectively. The larger error of 254 mrad at 25 still earned a legal return. The old movement controller reacts to the posture it reaches and can change the effect of an additive command. [TT723](../tt723_motor_copy/README.md) tests accounting for the earlier correction inside that feedback.

Every short tape was reissued from the cue and checked against native events, duration, score and incoming ball. The ten paired repeats took 43.7 CPU seconds. On the first launch a snapshot rejected stale opponent entries from an earlier replay. The [amendment](protocol.json) gives each replay its own context. The single completed [original case](initial-16.json.gz) had identical results after retry. Initial launch costs are excluded.

[Initial design](initial.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt722_opening_refresh.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt722_opening_refresh "$i" & done
wait
python -m scripts.experimental.tt722_opening_refresh report
```
