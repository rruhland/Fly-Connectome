# Three online players on the same new mixed starts

[Enrollment](protocol.json) · [Scores and first matched decisions](summary.json) · [Code](../../scripts/experimental/tt994_mixed_reflex.py) · [Learning audit](../tt1014_live_credit/README.md) · [Next-shot outcomes](../tt1027_reply_transfer/README.md)

**Keep the incumbent.** The unfamiliar-shot correction raised the median from four to five, but its first matched interventions saved one shot and spoiled another. The required net was two. No player reached 30.

| Player | Median | Legal | Zero | Longest | Replies | Edits | First matched saves / losses at +10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Prior](prior.json) | 4 | 168 | 0 | 28 | 168/168 | 0 | — |
| [Unusual](unusual.json) | 5 | 177 | 0 | 21 | 177/177 | 30 | 1 / 1 |
| [Risk](risk.json) | 4 | 140 | 1 | 16 | 140/140 | 25 | 0 / 2 |

All players continue independently from the same TT969 prior memory, plus the TT1014 practice checkpoint. They use public observations and direct joint commands. The [response fit](../tt1001_exit_reflex/README.md) used paired simulator measurements in practice. The deployed reflex applies one correction to the current movement. Unusual admits it outside the TT988 familiarity threshold. Risk admits it when the online estimate predicts fewer faults. All three update their own estimate after the observed award. All carry timing and skill memory. The partner follows TT817. All 24 assignments per role went through actual arm failure. No role lost an opponent reply. Unusual earned three of five touches above the high threshold, seven of fourteen low, 27 of 32 left and 14 of 19 right. The categories can overlap.

The first changed command can come earlier or later than +10. Only changed commands at +10 with the same incoming flight count in the last column. The majority of the paired scores reflect different later arrivals. In the [next-response comparison](../tt1027_reply_transfer/README.md), the net advantage came from cases where the partner selected a different target.

Collection paused to check apparent missing decisions and resumed under the unchanged protocol. The 14-command left skill falls outside the ten-command reflex. The audit reconstructed all 34 such exclusions and 135 risk updates. The few available paired outcomes give no evidence for improvement over frozen risk estimates.

Use `python -m scripts.experimental.tt994_mixed_reflex report` to recompute from the 72 games. Each game includes its initial and resulting memory, observation windows, executed commands, native events, actual deliveries and rewards.
