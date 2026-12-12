# What can the training coach recover on the current drive's own faults?

**18 of 24 misses repaired with all 20 successful controls preserved.** Reproduce every TT708 ordinary-drive terminal fault plus the first actual receipt from each of the 24 streaks. Four failures were openings, giving 44 distinct interventions on the historical roster. The successful controls are all openings. No successful later shots were tested.

| Matched arrivals | Count | Original | Coach | Gains | Losses |
|---|---:|---:|---:|---:|---:|
| First ball | 24 | 20 | 23 | 3 | 0 |
| Later failures | 20 | 0 | 15 | 15 | 0 |

Replay all signed commands from launch under TT478, observing the live camera. Require exact TT712 public sensor histories from 14 ticks before the original cue through the cue. Activate the frozen TT476 planning teacher on that same observation. Stop its commands at visible departure or 20 ticks and hold through award. Check prior digest unchanged, incoming fingerprint, duration, events and outcome for all 44 independent reissues from the cue. The runs used 577.5 CPU seconds. This measures physical movement capacity. Different actions can lead to different next arrivals. There are no complete-game, clearance or direct learning claims here.

The six failures have lesson indices 16, 18, 22, 26, 30 and 41. Each file contains the public camera readings, angles and references around the cue, issued commands and a native replay record. For training use history index 14 at onset. Later samples may provide labels, never earlier inputs. [TT740](../tt740_movement_code/README.md) tests a compact way of expressing the movement.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt738_drive_coach.py)

```bash
m=scripts.experimental.tt738_drive_coach
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
python -m "$m" report
```
