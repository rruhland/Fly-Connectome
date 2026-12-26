# CL1554 · Did bounce practice improve blade speed back at the table?

[Protocol](PROTOCOL.md) · [Evaluator](../../scripts/continual/first_return_speed.py) · [Tests](../../tests/test_first_return_speed.py) · [Results](results.json) · [Original intervention](../cl1550_relative_inverse/README.md)

**No.** On first movements back on the same body, six bounce updates reduced mean joint position error from .442 to .409 counts and blade center error from .171 to .123 mm. They increased mean absolute normal speed error from 1.63 to 1.75 mm/s. Direct uncorrected requests did better at 1.33. An additional exchange of delay reversed half the stronger movements' signs.

## First movement only

Reconstruct all four CL1550 response estimates from the executed table and bounce commands and freshly rounded encoders. Check the coefficients before and after bouncing to 10⁻¹². In a separate copy, reissue the **same** six bounce command histories after swapping the shoulder and elbow response curves. Leave the table history and reversal disturbances intact. This isolates the body that generated the bounce lessons. Each return probe starts independently from its assigned memory and continues updating from its own commands and encoders.

Take the first complete camera crossing window from each of the 24 CL486 online live-0 development games, disjoint in launch ID from CL1550. Reissue small pitch movements from rest at 30 Hz. The desired motion is still the mean effect of uncorrected requests on the four donor arms. Center that desired trajectory at the measured table posture at crossing. Keep pan and roll fixed. Use [TT1065](../../scripts/experimental/tt1065_rotary_transfer.py) to convert two successive poses to the signed speed of the blade center along the desired forward normal at crossing. This is an estimated quantity at a public clock. The arm is moving at reduced scale. No ball, successful hit, hardware validation or qualification is implied.

## Error at the optical crossing

Each cell gives mean absolute signed speed error in mm/s, then the number within 10 mm/s out of 96. The same 24 starts repeat across four histories. Delay holds each command back one additional exchange (33.3 ms) before applying it. Exchanging the response on return swaps only shoulder and elbow. There is no delay in that column.

| Motion prior or policy | Same arm | Extra delay | Exchanged arm |
|---|---:|---:|---:|
| Table + six bounce movements | 1.75 / 95 | 12.80 / 34 | 3.83 / 81 |
| Table + first bounce | 1.95 / 94 | 12.78 / 35 | 3.72 / 84 |
| Table only | 1.63 / 96 | 12.54 / 36 | 3.74 / 84 |
| Table + six on exchanged response | 3.05 / 85 | 10.98 / 45 | 1.96 / 96 |
| Direct requests | 1.33 / 96 | 12.03 / 38 | 1.33 / 96 |
| Half-error feedback | 1.45 / 96 | 17.40 / 6 | 1.45 / 96 |

Matching the arm during bounce mattered in both directions. On the original arm six matching lessons saved eleven and displaced one vs exchanged lessons. On the exchanged arm the exchanged lessons saved fifteen and displaced none. Neither matching version beat direct requests.

On the original arm six lessons vs table alone changed two first increments and 71 movements before the crossing. They gained no passes and displaced one. On launch 11479 after the fourth history, target 25.65 mm/s, delivered speed fell from 16.64 to 14.73. Direct reached 24.86. In 22 of 96 comparisons position error improved over the whole movement while speed error worsened at the crossing. Mean loft error fell from .023° to .015°. Beginning with table memory alone, measured jerk per speed rose from 594 to 619 s⁻² after six lessons, with mean speed 7.1 vs 7.2°/s. Mean travel after expiry rose from 1.80° to 1.82°.

Only ten of the 24 targets exceeded 10 mm/s in magnitude, all forward. Each policy got all 40 signs right at ordinary timing, including on the exchanged arm. With extra delay, full memory missed 20 signs, table alone 19, direct 18, exchanged lessons 16 and feedback 26. The delayed full learner lost two passes vs table alone with none gained. The exchanged bounce history had worse position tracking than full memory under delay (1.492 vs .953 counts), yet produced more accurate speed. Reject the transfer claim for speed and do not select another correction using this panel.

## Reproduce

The CL1550 results and their pinned dependencies must be present. Three tests passed. Run used 14.43 CPU seconds. The output opens exclusively.

```sh
export PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_first_return_speed.py
.venv/bin/python -c 'from scripts.continual.first_return_speed import main, Path; main(Path("/tmp/cl1554.json"))'
```
