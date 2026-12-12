# Conditioning the swing on the arm's starting posture

[Design](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt1007_conditional_swing.py)

The [TT1006](../tt1006_stroke_transport/README.md) demonstration library grew from 3,204 to **3,487** paid trajectories. Prior mixed and specialist practice supplied 269 further examples. TT914, TT938 and TT953 supplied 14 repairs. Exclude duplicate public observations from those additions and keep all TT969 launches separate.

Use the observed joint positions, increments and reference errors at control six. The weighted mean counts demonstrations with similar starting posture more heavily. The conditional estimate fits all the time-aligned future drives jointly against posture and optical differences by local regression. The limit estimate reduces the weight of a demonstration if moving the commanded references that far would exceed the available control time.

| Direct drive | Legal of 53 | Native faults saved | Native wins lost |
|---|---:|---:|---:|
| TT1006 library with posture weighting | 29 | 6 | 7 |
| TT1006 library with conditional estimate | 28 | 6 | 8 |
| Expanded library with time alignment | 29 | 7 | 8 |
| Expanded with posture weighting | 31 | 7 | 6 |
| Expanded with conditional estimate | 29 | 6 | 7 |
| Expanded with limit estimate | 28 | 7 | 9 |
| Mean of posture, conditional and limit estimates | 31 | 7 | 6 |
| Conditional estimate with posture weighting | 30 | 7 | 7 |

The native prior earned 30 and the scorer reproduced 52 of 53 labels. In a separate diagnostic, **14 of the 23 faults defeated all twelve nearest time-aligned demonstrations**. For each case the twelve were retrieved using camera measurements alone. A choice among them could not have repaired half the faults. No imitation rule advanced to live play.

Run `python -m scripts.experimental.tt1007_conditional_swing run`.
