# Where both kinds of feedback changed actual joint commands

[Plan](protocol.json) · [Command comparisons](summary.json) · [Code](../../scripts/experimental/tt933_label_actions.py)

For all five first differences against cold in the first 24 TT905 games, take the factual history up to the decision. Independently remove all successes or all faults from the timing fit and left selection history. Check the resulting player against the active commands of each physical branch using that branch's own later camera and encoder observations. Verify the common approach and both recorded awards. No unexecuted action receives a label. This is a retrospective analysis of local decisions selected by disagreement.

| Start, one-based | Prior legal returns in point | Actual carried and cold results | Effect of filtering feedback |
|---|---:|---|---|
| 8 | 4 | Legal, fault | Faults alone reproduce the losing specialist stroke |
| 11 | 98 | Fault, fault | Wins alone change movement without changing credit |
| 12 | 1 | Legal, legal | Faults alone change movement without changing credit |
| 14 | 49 | Legal, fault | Faults alone reproduce the losing specialist stroke |
| 20 | 0 | Legal, fault | Wins alone reproduce the losing ordinary stroke |

At start 20, the player predicted 14.023 controls at the timing decision. The later optical estimate was 14.600. Removing faults gave 13.973 and weighting them equally to wins gave 13.9996, both below the slow threshold of 14. The normal learner gives faults four times the timing weight.

These comparisons show that earlier successes and mistakes both affected useful movements. The frozen TT892 memory reproduced every carried decision on the first half. The result does not establish that additional TT905 training improved play over freezing, nor does it score an entire ablated policy. Start 12 alone accounts for 152 of the 187 additional returns over cold despite both versions returning the first changed shot.

Run `python -m scripts.experimental.tt933_label_actions run`.
