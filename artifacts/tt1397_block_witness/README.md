# An early low block saved two of seven matched left drives

Across eight complete paired practice starts, the incumbent missed all seven matching fast left opportunities. The [practiced block with constant roll adjustment](../tt1388_block_direction/README.md) saved two. Both subsequent fast left drives failed. The narrow pilot passed its progression criteria. The median remained **one return**.

| Measure | Prior | With block |
|---|---:|---:|
| Scores in order | 1, 2, 0, 1, 1, 1, 1, 1 | 1, 2, 0, 2, 1, 1, 1, 2 |
| Total legal arm returns | 8 | 10 |
| Arm returns on all fast deep left shots | 0/7 | 2/9 |
| Physical opponent replies | 8/8 | 10/10 |
| Immediate failures | 1 | 1 |
| Reissued commands | 1,794 | 1,860 |
| Racket contacts | 32 | 35 |

Slots 15 and 19 gained a return each. A failed opening feed in slot 15 added nothing. All seven first uses matched in point launch, preceding actions, public history and current optical and body packet. Later balls depended on earlier outcomes. Both players started from the same TT994 memory, then carried their own updates. The new block was taught from earlier successes and mistakes and stayed fixed during these games. No online improvement can be inferred from this comparison.

These are historical TT957 openings with a specialized TT1300 opponent and the original mount. The block has yet to show a gain against rapidly changing mixed shots, on the corrected wrist camera assembly or on hardware. Use it experimentally with a retention control. Protect the standard policy.

[TT1395 comparison](../tt1395_block_games/README.md) · [TT1396 credit record](../tt1396_marked_block/README.md) · [Paired audit](summary.json) · [Incumbent replay](prior.json) · [Changed replay](fixed.json) · [Checks](../../tests/test_tt1397_block_witness.py)

To reissue all 3,654 native controls and reproduce the paired audit from the repository root, use the existing environment.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
for role in prior fixed
do
  .venv/bin/python -m scripts.experimental.tt1397_block_witness witness "$role"
done
.venv/bin/python -m scripts.experimental.tt1397_block_witness compare
```
