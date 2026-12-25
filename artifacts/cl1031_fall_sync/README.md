# CL1031 · The falling ball reveals clock disagreement

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/fall_sync.py) · [Results](results.json)

**On 12 delay changes the raw camera contrast cut absolute timing error from 16.42 to 3.99 ms. On 32 stable offers the same calculation increased it from 4.28 to 6.30 ms.** All cases include missing measurements at their previous arm estimate.

Each camera supplies a stationary vertical position and the image displacement during descent. Fit a line through the square root of downward displacement against receipt time. For approximately constant acceleration from rest, its zero crossing estimates when the drop became visible to that camera. Subtract the two times and add the result to the startup side age, assuming equal initial ages and an unchanged wrist clock. No release time label or shared simulator time origin required.

On [CL1029](../cl1029_changing_clock/README.md) adaptive records, use packets through the first provisional opening or changed command. Quiet observations end 350 ms after first visible side movement, so they have a longer window.

| At deadline | Seen | Arm prior | Raw contrast | Subtract first bias | Wrong sign |
|---|---:|---:|---:|---:|---:|
| Later releases | 43/44 | 7.59 | 5.67 | 6.12 | 20.41 |
| Changed | 11/12 | 16.42 | 3.99 | 4.55 | 18.43 |
| Stable | 32/32 | 4.28 | 6.30 | 6.71 | 21.16 |
| Active | 35/36 | 7.50 | 5.29 | 5.55 | 19.85 |
| Quiet | 8/8 | 8.00 | 7.35 | 8.69 | 22.96 |
| Held control | 4/4 | 3.50 | 9.17 | 9.09 | 13.67 |

One tick earlier, 37/44 available with 5.29 ms mean error for raw. Both missed starts on the changes are included. The held controls also moved in both images. **This estimate cannot authorize release.** Same simulated wrist age throughout each session and fixed views during each offer. No actuator change. Reject unconditional replacement. [CL1032](../cl1032_clock_mix/README.md) tests how much it relies on wrist timing.

Run `python -m scripts.continual.fall_sync`. .75 Python CPU seconds.
