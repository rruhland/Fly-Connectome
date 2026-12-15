# CL294 · Two earlier stroke identities explain the three gains over freezing

[Protocol](PROTOCOL.md) · [Read interventions](../../scripts/continual/stroke_writes.py) · [Results](results.json)

Match all 118 CL293 online choices and frozen choices. Keep the actual previous selections and outcomes of the online player, including losses. At each new query temporarily change the information available in memory, then return to the factual record. These paired decisions isolate the direct cause of an action change on this record. They cannot show how a new game unfolds after a change.

| Read rule | Original legal / stable | Prepared legal / stable |
|---|---:|---:|
| Full factual history | 34 / 27 | 34 / 28 |
| Practice alone | 33 / 27 | 32 / 27 |
| Suppress later wins | 33 / 27 | 32 / 27 |
| Suppress later faults | 34 / 27 | 34 / 28 |
| Reverse later awards | 34 / 28 | 30 / 25 |
| Move later awards to the next ranked demonstration | 33 / 27 | 32 / 26 |
| Most recent launch plus practice | 33 / 27 | 33 / 28 |

* Original, launch 4625. A previous success with demonstration 112 on 10818 was individually necessary for the change. It replaced a losing third choice with a legal second choice. The rescue failed the ±1 mm check.
* Prepared, launch 3499. A success with demonstration 359 on 15198 was individually necessary for the stable rescue.
* Prepared, launch 13476. The same demonstration 359 had wins on 15198, 3499 and 4542 plus a loss on 12087. Removing any single earlier launch left this decision intact. Withholding the wins removed the gain. This rescue failed the ±1 mm check.

Ablating fault writes changed one prepared choice without affecting its award. There is evidence of reward-dependent reuse on different inputs. The three gains share two stroke identities and only one was robust. Combined with the losses against first choice in CL293 and the shuffled control, this is insufficient to advance the player. Run stroke_writes under scripts.continual in the CL161 environment. About 1.35 CPU seconds.
