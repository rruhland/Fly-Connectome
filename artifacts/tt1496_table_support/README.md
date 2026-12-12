# TT1496 · Do older table records contain gentle impacts?

**Only one of 786 accepted table measurements falls in the observed bounce range.** That approach was 2.121 m/s, compared with the [TT1495](../tt1495_transfer_support/README.md) range of 1.155–2.173 m/s and median of 1.571 m/s. The estimated point lay 78.7 mm from the center of a 76 mm blade. Tracking and body-fit errors make its contact surface uncertain. It would be a poor sole example for learning centered, gentle returns.

| Archived observations | Windows | With outgoing track | Accepted by TT1066 | Median approach (m/s) | In bounce range | Below 2.5 m/s | 2.5 to under 3.038 m/s¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [TT1155 broad practice](../tt1155_practice_archive/README.md) | 696 | 634 | 606 | 4.294 | 1 | 1 | 5 |
| [TT882 slow activations](../tt882_slow_tempo/README.md) | 53 | 51 | 47 | 3.821 | 0 | 0 | 2 |
| TT392 and [TT427](../tt427_mixed_history/README.md) | 149 | 149 | 138 | 4.027 | 0 | 1 | 0 |
| After removing eight overlapping TT856 windows | 890 | 828 | 786 | 4.225 | 1 | 2 | 7 |

¹ The exact upper cutoff is the lowest TT1066 training speed, 3.0375517 m/s. The bounce range lies inside the below-2.5 column.

The [script](../../scripts/experimental/tt1496_table_support.py) applies the original [TT1066 estimator](../../scripts/experimental/tt1066_collision_transfer.py) to optical readings and joint angles. The two older archives store full histories. We open a window on the first visible approach beyond y = −0.5 m with y velocity below −0.85 m/s and end it on the first visible reversal above +0.85 m/s. Their denominator counts completed optical reversals only. Other archives supply their own windows. We deduplicate by record, point and window index. Multiple strokes in one game are correlated. The records describe selected historical practice, with no claim to cover every prior game.

For the nine accepted measurements below the original fit's speed range, the estimated radial offset was 49–79 mm. This uses the TT1066 crossing time, ball motion under gravity, interpolated paddle center and normal from the preceding encoder reading. It is a diagnostic estimate. Neither radius nor public award filters the count. The only in-range record is [TT957 early-13](../tt957_mixed_practice/early-13.json.gz), point 0, window 2. [Results and source keys](summary.json) use zero-based indices, with start tick in place of window index for TT392 and TT427.

## What to try next

Use gentle table feeds to a nearly stationary, vertical blade. Vary the incoming speed and aim near the center. Strongly withdrawing the paddle can prevent a visible return. Log the fraction of attempted feeds with both an incoming and outgoing track, especially near the +0.85 m/s detection threshold. Bin the estimated normal speed and distance from center before fitting. If enough centered strikes span the bounce range, test their median rebound estimate against the original and an equal number of ordinary table strikes. Keep the existing controller and compare first-flight height error and losses under matched new drops. This proposal has no simulated result yet.

Reproduce from the repository root without simulating.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:src
.venv/bin/python -m scripts.experimental.tt1496_table_support
.venv/bin/python -m pytest -q tests/test_tt1495_transfer_support.py tests/test_tt1496_table_support.py
```
