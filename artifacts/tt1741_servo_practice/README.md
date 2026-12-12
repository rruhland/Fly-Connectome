# When feedback changes the value of an elbow correction

Across 85 historical fast-wing arrivals, the [TT1702 elbow release](../tt1702_elbow_timing/README.md) recovered seven faults and lost one win when the rest of the signed commands stayed fixed. With [joint feedback restored](../tt1740_refresh/README.md) it recovered two and lost one. Nine outcomes for that release changed between evaluators. All ordinary awards and separation velocities on original contacts were verified.

| Trials on the same 85 arrivals | Incumbent | Advance | Elbow release | Release plus shoulder |
|---|---:|---:|---:|---:|
| Original subsequent commands | 29 | 33 | 35 | 35 |
| Recompute joint servo | 29 | 31 | 31 | 31 |
| Also revise control-ten readout | 29 | 31 | 30 | 31 |

There were 46 earlier arrivals and 39 later, separated by launch and release. Add ten signed joint changes to the original eight options. On earlier data choose highest total with one additional penalty per displaced win and break ties by index. The selected reverse advance earned 12/39 on the later set versus 14/39 ordinary. Yet eleven of 25 later faults had at least one successful alternative. Earlier coverage was only seven of 31. There is little direct evidence for which intervention will generalize. Sampled actions are training probes, and the 85 arrivals include multiple shots from some launches.

## Choosing from observed reward patterns

[TT1743](../tt1743_reward_patterns/summary.json) stored the 18 outcomes for each earlier approach. The selector weighted cases by the [TT1730](../tt1730_approach_history/README.md) optical projection and blade lag, discounting repeated launch IDs. Online, only the public reward of the chosen action raised the weight of similar cases where the same action earned that reward. The policy favored a positive paired gain after a half standard error penalty. The cold control began with independent uniform Beta counts.

| Later 39 | Original | Online | Frozen | Cold | Shuffled | Wins only | Losses only | TT1602 ridge |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Legal returns | 14 | 14 | 16 | 13 | 16 | 16 | 17 | 15 |

Online changed every stroke and saved none. It disagreed with frozen selection on 35/39. Restricting each launch to the first intervention gave 12/34 vs 11 original. These are isolated trials with inherited optical observations, studied after inspecting the action coverage. Retire this selector.

[Practice plan](protocol.json) · [Outcomes](practice.npz) · [Summary](summary.json) · [Practice runner](../../scripts/experimental/tt1741_servo_practice.py) · [Online selector](../../scripts/experimental/tt1743_reward_patterns.py)
