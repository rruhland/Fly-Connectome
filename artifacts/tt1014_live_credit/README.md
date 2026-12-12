# Did continued updates change live decisions?

[Plan](protocol.json) · [Every decision](summary.json) · [Audit](../../scripts/experimental/tt1014_live_credit.py) · [Game archive](../tt994_mixed_reflex/protocol.json)

Replay the actual [TT1014](../tt1014_gate/README.md) learner over all 24 TT994 risk games. The risk matrices matched every start and endpoint. There were 135 eligible movements, 33 offered changes and 25 edits. Separately reconstruct the left specialist from public observations through +10. Every one of 34 selected left strokes reached that time, with 15 on prior, 10 on unusual and nine on risk. All had 14 controls in the movement block. The correction requires exactly ten. No eligibility existed at +10 or in the eventual award record on these left strokes.

For each comparison, present the same risk player's actual history, including which intervention was taken. Filter its earlier observations or replace the starting memory. Count alternative awards only where prior or unusual played the opposite action on the same launch and point, with identical prefix commands and observations through the decision, identical correction and a different actual +10 command.

| Passive alternative | Changed choices | Matched | Risk player saved | Risk player spoiled |
|---|---:|---:|---:|---:|
| Freeze TT1014 carried state | 6 | 3 | 0 | 1 |
| Add only wins | 3 | 2 | 0 | 1 |
| Add only errors | 1 | 1 | 0 | 0 |
| Start before TT969 practice | 11 | 8 | 0 | 1 |
| Start empty | 24 | 15 | 0 | 3 |

On the final start, after eleven returns, the risk player edited a shot that the unchanged action returned legally. Freezing or adding only wins would have left that shot unchanged given the actual earlier experience. The other two matched frozen differences were ties. Three differences had no observed alternative. Continued learning affected commands, with no observed extra rescue over freezing. This comparison cannot score the resulting streaks because the alternative actions would have changed later deliveries.

Run `python -m scripts.experimental.tt1014_live_credit run`.
