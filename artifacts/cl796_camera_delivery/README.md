# CL796 · Real changes in frame spacing cost three sustained sequences

[Protocol](PROTOCOL.md) · [Acquisition](../../scripts/continual/camera_delivery.py) · [Audit](../../scripts/continual/camera_delivery_score.py) · [Results](results.json)

**Keep slower external delivery and missed marks in transfer tests.** On [CL794](../cl794_early_revision/README.md)'s paired 24 releases, change the side stream to 48 ms spacing, or remove the first upward mark after verification, or move its center halfway back toward the preceding height. Preserve phase, wrist acquisition, host costs, exposure profile and actual delivery. The latter two changes occur in the delivered detections and both fired on 24/24 releases. Later observations and movement evolve freely. The renderer's tracker still has the initial detection. No effect on the four held descents in each arm. No early writes.

| Change | Missed release | Timely second / third | Active pairs / through fourth | Total active / in band | Zero active | Near Ready | Reversals/s | Jerk/speed s⁻² | Post-stop ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0 | 22 / 18 | 17 / 13 | 73 / 32 | 3 | 1 | 15.31 | 667 | 1.74 |
| 48 ms | 1 | 18 / 10 | 15 / 10 | 60 / 28 | 6 | 3 | 15.43 | 665 | 1.55 |
| Remove | 0 | 0 / 15 | 15 / 12 | 64 / 26 | 5 | 1 | 15.88 | 654 | 1.68 |
| Bias | 0 | 24 / 16 | 17 / 13 | 68 / 35 | 5 | 2 | 14.84 | 656 | 1.76 |

Timely means a [CL793](../cl793_rising_evidence/README.md) two-rise forecast available before confirmation with 100 ms remaining. This diagnostic runs beside the unchanged motor. A missing mark resets the velocity estimator, costing two successive differences. Availability before confirmation then fell to zero at the opening. [CL795](../cl795_desk_landmarks/README.md) used a different raw-mark criterion. A biased mark gave 24 timely estimates yet raised median absolute error from 10.3 to 45.9 ms. With 48 ms spacing one new sequence through fourth came at the expense of four. Removing a mark cost one such sequence with no gains. No estimated frequency of these faults on real hardware. Two seconds only. About 266.98 Python CPU seconds excluding Node and an initial failed summary using an unavailable command field.

## Reproduce

Use the [CL775 environment](../cl775_launch_energy/README.md) and the committed source records from earlier studies. Run from the repository root.

```sh
python -m scripts.continual.camera_delivery
python -m scripts.continual.camera_delivery_score
python -m pytest -q tests/test_camera_delivery.py
```
