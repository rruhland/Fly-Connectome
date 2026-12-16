# CL358 · One revised joint command affected the next return

[Protocol](PROTOCOL.md) · [Native trial](../../scripts/continual/cycle_authority.py) · [Verification](../../scripts/continual/cycle_authority_score.py) · [Scores](results.json)

Start from the 70 [CL346](../cl346_local_effects/README.md) native states and its frozen player. Keep the original public cue and subsequent measurements until the first incoming [CL357](../cl357_contact_lead/README.md) warning. This extra channel sees a three-tick-old camera packet and current encoders. Revise one command at that tick. Return immediately to the same direct joint servo, now responding to the updated reference. Each option has identical pre-intervention actions. The complete baseline outcomes were reproduced. These branches stop at the resolution of the offer. They do not measure a streak.

58 warnings, all preceding contact by at least 2.37 ticks, 48 with at least four ticks left. Median lead 4.25 ticks. No perturbation created or removed a hit. Among 32 original faults, 21 received a warning. Seven faults had a legal alternative, five on A and two on B. Four had a stable alternative including both ±1 mm shifts, three on A and one on B. Ten previously won offers had at least one losing alternative. This is a hindsight union.

| One tick, command index from zero | Legal | Requested half | Stable | Saves / losses | Median exit velocity change, m/s |
|---|---:|---:|---:|---:|---:|
| Unchanged | 38 | 34 | 26 | 0 / 0 | 0 |
| +.32 on 0 | 34 | 30 | 27 | 0 / 4 | .174 |
| +.32 on 1 | 37 | 33 | 25 | 0 / 1 | .000 |
| +.32 on 2 | 36 | 32 | 25 | 1 / 3 | .062 |
| +.32 on 3 | 37 | 33 | 27 | 2 / 3 | .151 |
| +.32 on 4 | 38 | 34 | 26 | 0 / 0 | .051 |
| −.32 on 0 | 38 | 34 | 27 | 2 / 2 | .155 |
| −.32 on 1 | 36 | 32 | 26 | 0 / 2 | .024 |
| −.32 on 2 | 38 | 33 | 29 | 4 / 4 | .179 |
| −.32 on 3 | 43 | 40 | 36 | 6 / 1 | .263 |
| −.32 on 4 | 36 | 32 | 26 | 0 / 2 | .050 |

**Advance to live games.** Minus .32 on joint 3 changed the departure velocity vector by more than .10 m/s in 52 of 58 warned cases and raised median normal speed .095 m/s. Legal returns rose 15 → 20 on A and remained 23 on B. Stable counts rose 11 → 18 and 15 → 18. This was selected after examining ten perturbations. Generalization and the benefit of online adaptation require a separate comparison. [CL359 protocol](../cl359_live_warning/PROTOCOL.md)

Under CL161 settings run `python -m scripts.continual.native_batch cycle_authority 0 1 2 3` then `python -m scripts.continual.cycle_authority_score` in a scratch checkout. 1,452 native branches, 76.29 successful worker CPU seconds.
