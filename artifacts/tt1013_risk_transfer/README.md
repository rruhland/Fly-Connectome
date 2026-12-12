# Learning when to withhold a correction

[Protocol](protocol.json) · [Chronological decisions](summary.json) · [Code](../../scripts/experimental/tt1013_risk_transfer.py) · [Carried state and sensitivity](../tt1014_gate/README.md)

At +10 use the predicted paddle offset and ball exit from the original drive, an approximate ballistic projection, and the optical familiarity measured at +6. Train two regularized linear fault scores on 109 TT1000 approaches. One learns from original awards and the other from the mean of ten intervention outcomes. The intervention average initializes the score for a different corrective action, the TT1001 learned adjustment. This approximation can be wrong.

On each eligible TT969 approach use the offered TT1001 adjustment only if it has a lower estimated fault score. Add the observed feature outer product to the selected action's matrix after its award. A fault also adds the feature vector to that action's target sum. The learner receives one binary result. Other columns of historical practice outcomes are reserved for comparisons.

| Risk policy on 119 eligible approaches | Edits | Saved | Lost | Net |
|---|---:|---:|---:|---:|
| All TT1001 offers | 33 | 5 | 2 | 3 |
| Restrict to unusual +6 TT988 optics | 21 | 5 | 1 | 4 |
| Empty and learning | 13 | 1 | 1 | 0 |
| Frozen after TT1000 | 13 | 1 | 0 | 1 |
| Add new wins only | 9 | 1 | 0 | 1 |
| Add new faults only | 23 | 2 | 2 | 0 |
| Carry both | 16 | 3 | 0 | 3 |

No opening win was lost. Carry beat the four learning controls, but missed the planned four net gains and tied taking all offers. Restricting corrections to unfamiliar observations earned one additional net return. The full TT1001 corrective model was identical in all conditions including the empty selector. Training and evaluation use distinct launch IDs. TT969 outcomes and TT988 support findings were previously examined.

These are single responses from archived intervention trials. Future observations and the ordinary motor's history always follow the earlier game. Reactive play, sustained acquisition and fresh streak performance remain untested here.

Run `python -m scripts.experimental.tt1013_risk_transfer run`.
