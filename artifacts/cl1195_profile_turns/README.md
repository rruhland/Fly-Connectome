# CL1195 · Personal experience missed five abrupt shoulder turns

[Protocol](PROTOCOL.md) · [Usage](../../docs/reconstruction/BOUNCE_CHECKS.md#carry-motion-experience-across-saved-recordings) · [Log review](../../scripts/continual/profile_turns.py) · [Replay](../../scripts/continual/profile_turns_score.py) · [Results](results.json) · [Tests](../../tests/test_arm_profile.py)

Use the same recorded commands as [CL1194](../cl1194_arm_profile/README.md). Score 591 individual joint intervals, including 216 on held targets, pooling readings here. The 181 earlier material moves include six reversals by [CL848](../cl848_hold_risk/README.md)'s two-count definition. All six were at the shoulder. Each prediction preceded the corresponding measurement. Count a call when the predicted opposite change is at least two counts.

| Start and learning | All MAE ° | First five MAE ° | Held MAE ° | Turn MAE ° | Correct / false calls |
|---|---:|---:|---:|---:|---:|
| Table + 41–50, continuing | .08688 | .09002 | .06499 | .20204 | 1 / 0 |
| Table + 41–50, frozen | .08737 | .09186 | .06543 | .20175 | 1 / 0 |
| Table at 51, continuing | .09320 | .11214 | .06751 | .18236 | 1 / 3 |
| Reset table each time | .10464 | .15082 | .07379 | .19316 | 2 / 2 |
| Generic at 51, continuing | .09163 | .10146 | .06740 | .22428 | 1 / 1 |
| Generic + 41–50, continuing | .08566 | .08523 | .06460 | .21139 | 1 / 0 |

**The strongest early gain comes from prior real movements.** Generic initialization plus practice was slightly better on average than using the table fit with the same practice. Both missed all three reversals during holds. The table fit alone and reset reproduced [CL1073](../cl1073_innovation_memory/README.md).

| Activation | End ms | All targets held | Prior ° | Resumed prediction ° | Measured ° |
|---|---:|---|---:|---:|---:|
| 51 | 300.1 | yes | −.350 | −.081 | +.170 |
| 52 | 300.1 | yes | −.440 | −.109 | +.180 |
| 53 | 799.9 | no | −.170 | +.235 | +.520 |
| 56 | 266.1 | no | −.170 | +.079 | +.260 |
| 56 | 799.2 | yes | −.170 | ≈0 | +.170 |
| 57 | 566.0 | no | −.260 | +.145 | +.180 |

Only activation 53 passed the call threshold. No predictor qualifies. The review locates events after observing them and cannot certify settling or establish a cause. Run `python -m scripts.continual.profile_turns_score` with the public Desk 65 Git object. Python CPU .15 s.
