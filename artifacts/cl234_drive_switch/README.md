# CL234 · Weak torque changes the need for early motion

[Plan](PROTOCOL.md) · [Native trials](../../scripts/continual/drive_switch.py) · [Scoring](../../scripts/continual/drive_switch_score.py) · [Results](results.json)

At the paid cue on each of 62 historical [CL227](../cl227_successors/README.md) inputs, change the five drive axes on the rollout model to 70% position and damping gains **and** 70% force limits. Separately delay delivery two ticks (33 ms) with an empty queue, then combine. A phase lead pursues the next reference sooner subject to the original joint and rate limits. Early means choosing it at the cue. Reactive means starting after six unchanged commands. For now the evaluator supplies the setting. This is a control test on fixed encounters and incoming histories.

| Condition and assigned lead | Median encoder gap A / B at tick 5, mrad RMS | Unchanged legal A / B | Early legal A / B | Reactive legal A / B | Stable unchanged → early → reactive |
|---|---:|---:|---:|---:|---:|
| Normal, 0 | 0 / 0 | 23 / 11 | 23 / 11 | 23 / 11 | 22 → 22 → 22 |
| Weak, 1 | 22.6 / 24.1 | 10 / 5 | 12 / 7 | 14 / 8 | 12 → 13 → 13 |
| Delayed, 2 | 58.5 / 38.2 | 23 / 10 | 21 / 11 | 23 / 12 | 21 → 22 → 26 |
| Combined, 3 | 64.0 / 43.9 | 5 / 2 | 10 / 6 | 10 / 6 | 4 → 12 → 12 |

Advance weak and combined only. Delay alone failed the prespecified rule. Waiting for five encoder readings gave as many or more nominal returns than acting from the start on the advanced conditions. Test within-shot inference, retaining delay as a nuisance. No demonstrated need for carrying the setting across shots. The combined condition remains well below nominal even if identified.

All original approaches, nominal and stable outcomes reproduced. A prefix consistency check in setup caught TT2160 writing teacher data over trace row zero. Use the original public joint reading for row zero. This check now requires identical first seven encoder samples across all late interventions, including the initial observation. No subsequent encounter measurements enter control. The CL231 and CL233 scheduled measurements are well after row zero.

Run python -m scripts.continual.drive_switch to generate missing shards then python -m scripts.continual.drive_switch_score under the CL161 environment. Successful capture and checks used about 90 worker CPU seconds and 3,004 branches.
