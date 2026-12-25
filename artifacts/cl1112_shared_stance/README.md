# CL1112 · One waiting posture retained little of the assisted gain

[Protocol](PROTOCOL.md) · [Candidate bank](../../scripts/continual/stance_bank.py) · [Learning](../../scripts/continual/shared_stance.py) · [Results](results.json) · [Tests](../../tests/test_shared_stance.py)

Use 159 CL909 follow-ups for practice. Each optical cue gives 32 offline candidate strikes. For a proposed waiting posture, take the lowest sum of estimated fit error, excess travel cost and normalized travel cost **within each example**, then average log of one plus that value across examples. Coordinate search from the original and CL604 poses produced one fixed five-joint posture in radians of (−.169, −1.295, −1.352, .700, −.645). No CL914 outcome enters this fit.

For each of 113 CL914 follow-ups, restore the original state at first inward sight and replay the earlier player. For changed postures give the arm an assisted transition and settling interval as in CL1111. All preparations passed initial checks. Reuse the recorded optical packets. Wait for the ordinary cue, supply the eventual cue early for diagnosis, or learn an approach rate from the first packet. Reconsider the strike at the cue from the reached state. All new roles rely on the off-line teacher's candidate set at this stage.

| Pose and timing | Legal | Saved / lost | Stable | Stable saves of 24 losses | Variation |
|---|---:|---:|---:|---:|---:|
| Original direct player | 89 | 0 / 0 | 84 | 0 | 3.45 |
| Usual, wait | 52 | 0 / 37 | 37 | 0 | 3.79 |
| Usual, future cue early | 80 | 4 / 13 | 66 | 3 | 3.35 |
| CL604, wait | 28 | 1 / 62 | 23 | 1 | 4.39 |
| CL604, future cue early | 42 | 4 / 51 | 31 | 2 | 4.29 |
| Learned, wait | 68 | 2 / 23 | 58 | 2 | 3.98 |
| Learned, future cue early | 77 | 4 / 16 | 64 | 3 | 3.49 |
| Learned, prior and updates | 76 | 4 / 17 | 63 | 3 | 4.00 |
| Learned, prior frozen | 77 | 4 / 16 | 64 | 3 | 3.99 |
| Learned, empty then update | 74 | 4 / 19 | 63 | 3 | 4.16 |
| Learned, shifted associations | 67 | 3 / 25 | 57 | 2 | 4.55 |

Stability requires all three height checks. Variation sums absolute rate changes including boundaries, averaged across proposals. Preparation and recovery are excluded. First-packet prediction uses CL927 local regression and updates with the candidate rate only after the cue. Carried updates changed 107 movements against frozen. Mean rate error fell from .02372 to .02347 rad per cycle, against .03086 cold and .04675 shifted. Carry won 23 then 53 across the two halves, frozen 23 then 54. The 30 warnings gave 11 legal with carry and 11 with the original. Much of the cost came from ordinary arrivals.

The acquired pose helped when waiting. The usual posture with advance knowledge beat the learned one with the same advantage. The [CL1111](../cl1111_free_stance/README.md) opportunity depends on distinguishing widely separated solutions much earlier, or finding others. Stop this shared-pose fit. No promotion, new games or retention claim.

Run in order with the committed CL914 and CL928 archives. Recorded CPU 160.85 s.

```sh
python -m scripts.continual.native_batch stance_bank 0 1 2 3
python -m scripts.continual.shared_stance
python -m scripts.continual.native_batch shared_stance_trials 0 1 2 3
python -m scripts.continual.shared_stance_score
```
