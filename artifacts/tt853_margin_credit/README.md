# Can the following stroke teach the previous one?

A fresh Sol review suggested using the next approach's predicted distance from the paddle center as a graded signal, even when the arm returned successfully. Evaluate the 128 matched pairs from TT582. Rehearse the ordinary TT848 controller from the cue, using each branch's own preceding encoder history and optical observations. Read its predicted offset after the usual adjustments at +10. This diagnostic omits the slow movement. No alternative was selected during live play.

| Prefer the branch with | Net next returns in TT848 rehearsal | Net observed next returns under TT553 |
|---|---:|---:|
| Greater previous depth minus width | 12 | 19 |
| Smaller projected incoming width | −12 | −13 |
| Lower absolute incoming sideways speed | 2 | 5 |
| Smaller predicted paddle offset | 18 | 17 |

The offset won on eleven of 32 roots in rehearsal with no net negative root. Across the 13 TT848 first-change pairs where both paid and received a reply, it correctly ranked both cases with different subsequent awards. This is evidence for using the signal after a reply. It leaves open whether the arm can choose an earlier stroke that will induce a better reply. Only eight of 32 roots had the same sign for the motor effect on offset across all four opponent draws. [TT854](../tt854_flight_effect/README.md) checks transfer.

[Protocol](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt853_margin_credit.py). Run `python -m scripts.experimental.tt853_margin_credit run`. Fixed a reporting error in the initial run by giving the shared aggregation routine four roles instead of five. Same cases and gate.
