# CL923 · A different starting posture lost 19 wins to save two

[Protocol](PROTOCOL.md) · [Teacher](../../scripts/continual/reverse_reach.py) · [Native trials](../../scripts/continual/reverse_trials.py) · [Scoring](../../scripts/continual/reverse_score.py) · [Results](results.json) · [Tests](../../tests/test_reverse_reach.py)

**Stop this posture change.** All 66 strokes flagged in [CL919](../cl919_landing_freedom/README.md) were replayed in the native arena. The original direct controller won 28, including 16 at all three heights. The teacher tried four groups of eight starts covering opposite pan directions and racket faces. The optical body model chose the pose, impact time and speed for a centered return. Seeds can converge to the same solution. Each joint's travel limit used the larger 95th percentile of five-cycle average speeds in CL488 stroke and recovery, subject to the existing command limit.

| Control | Contacts | Legal | Saved / displaced | Stable | Stable saves across all four groups |
|---|---:|---:|---:|---:|---:|
| Fitted from recorded cue | 35 | 17 | 0 / 11 | 7 | 1 |
| Fitted from mixed posture | 24 | 11 | 2 / 19 | 0 | 0 |

The teacher chose by model cost before scoring. Stability requires nominal and ±1 mm initial ball height. Both mixed saves were fragile, one on a high and one on a low ball. It also lost an opening. The last column gives hindsight credit to any group that rescued a nominal fault at all heights.

The assisted arm moved to CL604's frozen posture over 50 cycles and settled for 46 more with the ball away. Transfer only the arm and grasped tool into the recorded cue state. All passed the initial clearance check. The simulation preserved the original ball, opponent and recorded public flight estimate. This does not test an actual recovery transition or changed views. Native legal outcomes include the normal guard. No breakdown of later violations. No deployed changes.

Run `python -m scripts.continual.native_batch reverse_trials 0 1 2 3` then `python -m scripts.continual.reverse_score`. Recorded CPU 76.34 s.
