# Do the learned joint segments improve TT553?

**Stop.** The [TT607](../tt607_joint_segments/README.md) mixed movement repaired three historical faults and lost three previously successful shots. It failed the limit of one loss. TT553, the mixed arm and a timing control all scored 24/32 on the target ball and 19/24 on the following opportunity. TT478 returned all 24 legal shots in each arm. These are different downstream trajectories.

The comparison covers every later TT553 arrival in [TT573 expanded practice](../tt573_new_motor_effects/expanded/independent-coverage.json). These 32 historical parents are separate from the TT476 training releases and from the 16 earlier TT607 cases. They were already used in other exploratory work. TT553's exact archived signed approach and public cue led to all three branches. Each original zero-action suffix was checked against the source game. The new arm mixed TT607's predicted rates equally with live TT553 feedback. The control averaged the two predicted rates into one preserving nominal signed displacement, then mixed it with TT553 in the same way. Both refresh from their own observations. The downstream TT553 controller and any clipping can produce different displacement in each arm.

| Action | Newly legal | Previously legal lost |
|---|---|---|
| Two rates with TT553 | 5984, 7376, 7296 | 7773, 9418, 13371 |
| Single rate with TT553 | 7376, 7296 | 10659, 7773 |

The new arrivals and the new partner controller both changed from TT607. This test directly measures benefit to TT553 and cannot separately attribute the loss of advantage to either change. No unobserved fresh games were assigned. The 64 new branches cost 227.5 process CPU s. Independent reissue of all six switched outcomes took another 35.0 CPU s. All 2,467 signed commands reproduced native events and placements with CAD clearance.

[Protocol](protocol.json) · [Results](summary.json) · [Independent replay](signed.json) · [Transfer test](../../scripts/experimental/tt609_segment_transfer.py) · [Public decision and raw command checks](../../scripts/experimental/tt607_report.py)

```bash
python -m scripts.experimental.tt609_segment_transfer design
for i in 0 1 2; do python -m scripts.experimental.tt609_segment_transfer run --part "$i" & done
wait
python -m scripts.experimental.tt607_report --transfer
```
