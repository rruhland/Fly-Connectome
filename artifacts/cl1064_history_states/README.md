# CL1064 · Calibration changed the movements and left all 153 awards unchanged at the cue

[Protocol](PROTOCOL.md) · [Capture](../../scripts/continual/history_states.py) · [Branches](../../scripts/continual/history_effect.py) · [Audit](../../scripts/continual/history_effect_score.py) · [Results](results.json)

Replay every approach from the [CL1059](../cl1059_body_games/README.md) and [CL1062](../cl1062_sample_games/README.md) fixed and combined players. These are 48 games on 12 reused starts, with repeated and related shots. Reconstruct optical memory, sent commands, clipping, target and observations. At each actual cue, preserve the physical state, nominal command tape and previous issued commands. Recondition the joint reader on the same prefix with four different memory contents. An additional diagnostic receives exact response and applied reference. All 153 original branches reproduced their outcomes. The normal branches use public encoders as motion unfolds.

| History that reached the shot | Opportunities | Returns with or without sample | Pitch reference error without → with sample, degrees | Privileged saves / losses |
|---|---:|---:|---:|---:|
| Fixed | 49 | 37 | .944 → .774 | 3 / 2 |
| Fixed plus sample | 45 | 33 | .865 → .680 | 2 / 0 |
| Combined | 30 | 18 | .711 → .463 | 0 / 0 |
| Combined plus sample | 29 | 17 | .897 → .638 | 0 / 0 |

Error compares applied and intended joint references after each write for up to 20 shared ticks. The sample reduced the count of pitch increments at the applied limit from 153 to 102 across the four panels. Median observed jerk per speed changed from 743 to 740, 737 to 733, 887 to 886 and 818 to 767 per second squared. Adding or removing just the table history also preserved each award. Switching both memory components together displaced one win.

## Where the full games separated

All four histories returned ten of twelve openings. On the two largest fixed-set losses, selected after scoring, the sampled player went from nine returns to one and twelve to four. The second incoming bounce on start 2 moved 5.2 cm horizontally and came 115 ms earlier from point start. Both arms were within .04 degrees of their intended initial reference at that cue. Even exact drive information failed to rescue the sampled branch. On start 7 the fifth bounce shifted 15.0 cm and came 248 ms later from point start. Joint distance to the intended reference rose from .36 to 1.45 degrees. Exact drive information saved that opportunity.

Changing a command earlier can change the opponent's reply, recovery, future optical learning and the next arrival. The branches isolate a local intervention only. They cannot assign the earlier cause. The [CL1063](../cl1063_sample_cuts/README.md) movement result on a different set of arrivals did not generalize to immediate awards here.

Run `python -m scripts.continual.native_batch history_states 0 1 2 3`, repeat with `history_effect`, then `python -m scripts.continual.history_effect_score`. Recorded Python CPU 294.73 seconds. Assisted simulation only.
