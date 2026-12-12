# Align the drive with expected arrival time

On 349 earlier TT708 receipts, resampling the teacher drives at the same remaining flight time improved nominal returns from 319 to 331. Only seven of the 15 modeled rescues were also actual original failures. Unchanged rehearsal matched 339 native outcomes. These histories were already used to diagnose timing.

| Direct readout | Legal | Rescued | Spoiled | Opening rescues / losses |
|---|---:|---:|---:|---:|
| TT655 | 319 | 0 | 0 | 0 / 0 |
| Crossing coordinates | 328 | 12 | 3 | 2 / 0 |
| Aligned demonstrations | 331 | 15 | 3 | 3 / 0 |
| Original plus alignment difference | 320 | 3 | 2 | 1 / 0 |

The learned readout uses the same 960 earlier examples and encoder feedback as TT655. At the decision ten ticks after onset, project the current camera estimate to y = −1.53 m. Use the crossing time, lateral position, height and three velocity components for local affine regression. For the aligned arm linearly interpolate each neighbor's ten drive commands so that their time remaining matches the requested phase. Clamp outside the learned interval. [TT674](../tt674_crossing_skill/README.md) previously tested crossing features alone on a different roster.

The original recorded projections changed little during typical drives. After three controls median absolute changes were 0.10 tick, 0.60 mm laterally and 1.72 mm vertically. After five they were 0.14 tick, 0.81 mm and 2.45 mm on 341 still-visible incoming estimates. This is agreement between camera estimates. The reported policy only uses the initial reading and ongoing joint feedback.

Readout preparation took 0.11 CPU seconds and grading 24.1 after setup. Phase alignment qualified for a [separate comparison](../tt737_phase_transfer/README.md).

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt736_phase_field.py)

```bash
python -m scripts.experimental.tt736_phase_field run
```
