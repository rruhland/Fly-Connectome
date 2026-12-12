# The one changed game against frozen memory

[Design](protocol.json) · [Results](summary.json) · [Attribution](../../scripts/experimental/tt939_online_difference.py)

On TT905 assignment index 41, second incoming shot, the initial optical observations and physical delivery matched. The frozen selector preferred the left specialist with estimated success 0.65751 versus 0.65391 for ordinary. Since enrollment, the player had recorded 73 wins and two faults on the ordinary motor in left contexts. These raised the local estimate to 0.65977. The ordinary stroke paid. The specialist failed. The full online streak reached 80 versus one frozen.

Rebuilding the estimate with new wins alone reproduced every active command in the winning branch. Faults alone reproduced the losing branch. Substituting either frozen or current timing memory gave the same result. Removing any one of the sixteen earlier contributing games left the decision intact. These are post-hoc comparisons on recorded observations through this choice. The 79-return gap is driven by one changed decision, offering little evidence for a typical effect size. For an earlier decision affected by fault feedback see [TT933](../tt933_label_actions/README.md).

Run `python -m scripts.experimental.tt939_online_difference run`.
