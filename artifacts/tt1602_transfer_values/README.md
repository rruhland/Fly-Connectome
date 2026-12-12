# Learning the value of the stroke actually used

A kernel ridge fit predicts legal outcomes for 60 movements and the ordinary finish from the [public camera and arm features at +6](../tt1546_early_alert/README.md). Every new observation produces a score for each action. The learner changes the stroke if the ordinary score is below 0.5 and the best alternative leads by more than 0.1. It emits only the selected movement with no simulation or backpropagation. These scores are unbounded estimates.

After the award, the learner records 0.35 times the difference between the observed binary reward and the predicted score of the chosen stroke. Each subsequent decision weights that error by similarity of camera and body observations and by correlation of practice outcomes across actions. The new evidence persists across games. Only the practicing teacher can try alternative actions on a given historical incoming ball. Test updates receive the single chosen outcome.

| Earlier practice | Ordinary | Online | Frozen | Cold | No sharing | Shuffled | Greedy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed, withholding query launch, 82 | 46 | 47 | 46 | 41 | 47 | 45 | 47 |
| TT1502 after mixed, 15 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| TT1543 after both, 29 | 17 | 18 | 17 | 15 | 18 | 17 | 16 |

Each comparison excludes matching launch IDs and release fingerprints from practice. In the mixed comparison new feedback is accumulated within each held launch. In each transfer comparison experience is accumulated in game order. These are original physical approaches with no changed follow-ups. All roles share available movements. Cold starts without paired values and breaks ties by index. The online player matched the independent-update control and missed the required gains. The only additional return on transfer led to [a live causal check](../tt1603_live_credit/README.md).

[Plan](protocol.json) · [Scores](summary.json) · [Learner](../../scripts/experimental/tt1602_transfer_values.py)
