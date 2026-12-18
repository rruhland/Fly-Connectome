# CL475 · More low returns, no stable rescues

[Plan](PROTOCOL.md) · [Probes](../../scripts/continual/early_flex.py) · [Checks](../../scripts/continual/early_flex_score.py) · [All interventions](results.json)

Independent review by early_table identified a difficult subset of the [CL467](../cl467_revisable/README.md) histories. Public forecast height below 1 m and descending velocity accounted for half the failures. The shoulder and elbow often commanded further movement against their lower reference limits. Test movement earlier in wrist flexion using ten interventions from the cue, varying displacement before the last five ticks and independent drive near contact. Each altered commands on every selected shot. Reproduce all 161 original outcomes. Stability requires legal awards at nominal and both ±1 mm shifts.

| History | Selected | Original legal / stable | Best common nominal change legal / stable | Any legal / stable | Stable rescues of failures |
|---|---:|---|---|---|---:|
| A | 15 | 3 / 0 | 6 / 2 | 9 / 3 | 0 |
| B | 15 | 3 / 3 | 6 / 1 | 7 / 3 | 0 |

The common nominal change applied −.16 rad before five ticks to arrival then repaid it over eight. The table shows hindsight. Both histories overlap. In A, any intervention reached 4 of 7 short and 5 of 8 long. In B the counts were 5 of 6 and 2 of 9. No stable gain on both histories met the loss bound. Stop the family. Timing and articulating a single joint can change awards without making those gains robust. No live improvement tested.

From CL467 run `python -m scripts.continual.native_batch early_flex 0 1 2 3` then `python -m scripts.continual.early_flex_score`. Primary with early_table, 819 branches, 68.53 worker CPU seconds.
