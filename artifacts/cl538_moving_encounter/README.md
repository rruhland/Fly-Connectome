# CL538 · Better timing predictions still lost flights

[Plan](PROTOCOL.md) · [Controller](../../scripts/continual/moving_encounter.py) · [Checks](../../scripts/continual/moving_encounter_score.py) · [Evidence](results.json)

Use the registered gripper angle from one tick before the actual write. Make this reading available before the deferred internal motor update. Predict the ball's descent to the latest observed blade plane. When the CL537 local model gives a nearby closing estimate, use its stationary or moving prediction and adjust the incoming velocity to the predicted time. There is no fixed initial horizontal plane in either replacement. Both retain the original reciprocal response, learned joint updates, initial response basis, gravity prior and assumed registration. The changed timing path also uses a shorter optical fit near the face. This is a combined controller comparison.

| Consecutive qualified flights | High lower | High upper | Shifted lower | Shifted upper | Total |
|---|---:|---:|---:|---:|---:|
| CL524 fixed height | 17 | 15 | 9 | 11 | 52 |
| Current pose held stationary | 9 | 18 | 8 | 11 | 46 |
| Extrapolate blade motion | 11 | 10 | 6 | 14 | 41 |

Both new versions changed a command at tick 14 on all four drops, after the first contact. Moving used the local calculation on 93, 115, 26 and 76 writes, respectively. Shifted lower expired at tick 118 for moving, 104 for stationary and 342 for CL524. All commands reproduced from masked encoder recordings. **Keep CL524 as the timing comparator. Stop this replacement.** It lost eleven flights across the high pair and tied the combined shifted count. Good prediction on the historical path failed to carry over to controlling the path itself.

Use CL505 settings with private simulation registration. Run `python -m scripts.continual.native_batch moving_encounter 0 1 2 3` then `python -m scripts.continual.moving_encounter_score`. Primary, following direct_motion review, 223.43 worker CPU seconds, 74.38 seconds elapsed.
