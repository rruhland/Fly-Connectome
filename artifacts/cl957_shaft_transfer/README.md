# CL957 · Fresh releases rewarded learning within a drop. Carrying updates displaced an earlier win.

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/shaft_transfer.py) · [Checks](../../scripts/continual/shaft_transfer_score.py) · [Results](results.json)

**Within-drop learning passed its comparison with original. Continued steering memory failed.** On 16 fresh simulated drops the original made 101 active strikes. Starting the steering fit empty on each drop made 136. The advantage stayed positive without the best room (+13). On first releases it tied original twice and improved twice. Median longest run remained three. The supplied centering rule made 153 with 94 in the target band.

| Steering | First four / later twelve | Total | Near 16 cm | Pair / fourth | Median | Edge / open | Lower / higher rebound |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 20 / 81 | 101 | 39 | 14 / 9 | 3 | 8 / 2 | 25 / 76 |
| Supplied position feedback | 48 / 105 | 153 | 94 | 14 / 11 | 3.5 | 6 / 5 | 21 / 132 |
| Learn from zero each drop | 47 / 89 | 136 | 79 | 14 / 9 | 3 | 5 / 5 | 24 / 112 |
| Previous fit locked | 49 / 113 | 162 | 64 | 13 / 10 | 4 | 5 / 6 | 20 / 142 |
| Previous fit and new lessons | 48 / 92 | 140 | 69 | 13 / 10 | 3 | 6 / 5 | 20 / 120 |

The first four column totals one first release in each room. Eight releases per rebound level. All policies missed the same two, all four holds stayed idle. Counts are censored at eight seconds. Active means upward face speed above 50 mm/s and rise of at least 45 mm. The first passive contact earns nothing. A pair requires active second and third contacts. Frozen here locks the steering coefficient only. Other learning continues in every arm.

Learned from the eight [CL956](../cl956_shaft_learning/README.md) drops, the prior starts at 5.533 per second. Combine the position regression statistics with a single regularizer. Each of the four rooms begins independently with four new releases and a hold. Vary grip, ball restitution and tool flexibility within room. Use the CL864 camera and body families, newly rendered calibration and assisted preparation. Only the two steering statistics persist. The response estimator and transient perception restart. The comparison measures bounce-to-bounce learning with a table-derived motor.

The carried fit led reset by four, falling three behind without its best room. It lost one active pair compared to original and reset. On 95714 it got two active strikes versus 22 with the learned coefficient locked. [CL958](../cl958_steering_history/README.md) isolates that loss. Nearly all extra success came on higher rebound. No steering approach recovered the weaker-ball deficit.

| Motion | Reversals per moving s | Jerk / speed | Median excursion ° |
|---|---:|---:|---:|
| Original | 17.70 | 613 | .053 |
| Supplied | 17.82 | 636 | .043 |
| Reset | 17.15 | 629 | .005 |
| Locked | 17.78 | 622 | .082 |
| Carry | 18.08 | 620 | .092 |

Matched two-second movement windows and eight common simulated stops. The longer excursion after carrying memory warrants caution. The controller still uses optical assumptions, calibration and a supplied direction-to-joint mapping. These results do not qualify hardware or demonstrate transfer between sports. Replayed the memory chronology, camera and actuator evidence, joint updates, stops and contacts. Recorded Python CPU 767.20 s excluding Node.

```sh
python -m scripts.continual.shaft_transfer prepare
python -m scripts.continual.native_batch shaft_transfer 0 1 2 3
python -m scripts.continual.shaft_transfer_score
```
