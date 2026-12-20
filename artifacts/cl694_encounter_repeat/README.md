# CL694 · Joint learning helped during the first drop in two simulation panels

[Protocol](PROTOCOL.md) · [Study](../../scripts/continual/encounter_repeat.py) · [Verification](../../scripts/continual/encounter_repeat_score.py) · [Evidence](results.json) · [Tests](../../tests/test_donor_precision.py)

Start with eight CL651 games, using the pooled memory from [CL683](../cl683_held_transfer/README.md). Test four new releases after the exploratory [CL692](../cl692_second_encounter/README.md) finding. Both active and joint-frozen arms have the same camera learning, motor initialization and feedback. Only the active inverse refits its command prediction from current public measurements and issued actions. Both start each release with zero drop practice. Cold clears the joint inverse but retains visual and response knowledge. The last two arms use an earlier drop on the same or different setup. Reconstructed the updates and issued commands from public histories, checked input prefixes, timing and awards. No censoring on the second panel.

| Arm | CL692 total | CL694 flights | CL694 total |
|---|---:|---|---:|
| Updating from table memory | 32 | 8 9 8 13 | 38 |
| Joint-frozen | 23 | 7 4 8 12 | 31 |
| Cold updating | 22 | 4 7 5 5 | 21 |
| Carry same | 35 | 8 9 6 15 | 38 |
| Carry other | 41 | 6 9 7 12 | 34 |

**Retain online joint learning in this configuration.** Gains over frozen were 9 and 7, with 4 and 2 after removing each panel's best gain. Six paired gains, two ties and no losses across the eight drops. Both rigs and both detection schedules benefited in aggregate on each panel. The camera pairs and changed body settings repeat. Releases and table histories differ. The first comparison was exploratory. Cold lost in total but beat the active table motor on one detection schedule of the first panel. No replicated gain from carrying the earlier drop, and no setup-specific recall claim.

**Most of the benefit comes after first contact.** First changed commands relative to joint-frozen occurred at cycles 40, 12, 14, 38 then 38, 22, 14, 42. Measured angles changed one cycle later. Only the second CL692 release changed before contact. That release tied. Every paired gain began with identical commands through first contact. This compares the effect of new motor learning with the same acquired controller, not the timing of first motion. Source of the improvement within the regression remains unresolved.

**Hardware caveat.** The measured motor p99 reached 29.17 ms on the new panel under load, above one 16.67 ms cycle. All 4,455 simulator loops with rendering exceeded that interval. No hardware access. Both methods rely on registered cameras, static alignment, a supplied encounter plane and the table response. There is no outgoing bounce target. These are simulated first drops.

With the local wrist simulation profile run `python -m scripts.continual.native_batch encounter_repeat 0 1 2 3` then `python -m scripts.continual.encounter_repeat_score`. Primary design and verification. CPU 316.58 s.
