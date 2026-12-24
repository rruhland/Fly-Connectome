# CL786 · Replacing the departing velocity recovers only part of the lost sequences

[Protocol](PROTOCOL.md) · [Intervention](../../scripts/continual/launch_components.py) · [Verification](../../scripts/continual/launch_components_score.py) · [Scores](results.json)

**The teacher's outgoing velocity was insufficient.** Each [CL783](../cl783_opening_information/README.md) substitution lost four active sequences through fourth vs the full teacher. With public angle, transplanting all three velocity components recovered two. With the shared response, one recovered and another was displaced. No comparison cleared the three-rescue gate.

| Opening and substitution | Pair / through fourth | Active | Settled / edge / open | Through fourth gained / lost vs recipient | Flexible gain |
|---|---:|---:|---:|---:|---:|
| Full teacher | 15 / 11 | 53 | 6 / 6 / 4 | — | — |
| Public angle | 16 / 7 | 46 | 9 / 5 / 2 | — | — |
| Angle plus horizontal | 16 / 8 | 47 | 8 / 5 / 3 | 1 / 0 | 0 |
| Angle plus vertical | 16 / 8 | 50 | 7 / 5 / 4 | 1 / 0 | 0 |
| Angle plus both | 16 / 9 | 50 | 8 / 5 / 3 | 2 / 0 | +1 |
| Shared response | 12 / 7 | 40 | 8 / 7 / 1 | — | — |
| Response plus both | 14 / 7 | 42 | 10 / 5 / 1 | 1 / 1 | 0 |

Horizontal only and vertical only both rescued 77506 rigid. Both together also rescued 77508 flexible. On the response change, full velocity rescued 77506 flexible. The paired second-to-fourth gain after trimming the best seed was zero, zero, one and −1 respectively. With either component or both replaced, later issued commands and measured movement changed in every case. First movement differences came a median 161, 208, 161 and 172 ms after the collision. Median second rise changed by 0, +1.8, +1.8 and −2.3 mm respectively.

Keep the same recipient's prior history, joint commands, movement, contact position, normal, camera and actor. Change only the departing velocity at impact two to the corresponding [CL781](../cl781_cross_blade/README.md) flex-source values. The scorer recomputes the original teacher and checks for exact agreement up to the intervention, unchanged velocity components, later actuator receipts and regenerated contact paths. Each of 64 new runs has its own later optical observations and movement. Both source and recipient are assisted. This intervention can inject energy. A different arm position and a few milliseconds of timing error can still matter even with identical departing velocity. The test cannot assign the remaining deficit solely to recovery.

Median measured reversals per moving second were 17.47, 17.27, 17.96 and 15.74 on the four substitutions, jerk per speed 625, 627, 622 and 621 s⁻² and post-expiry path 1.46°, 1.45°, 1.32° and 1.56°. Two seconds only. No independent retention, waiting or hardware trials. Use CL775 environment. Generation and final verification about 219.81 Python CPU seconds excluding Node. The first audit reused the motion field name for a change timestamp. Final scoring keeps those fields separate.

```sh
for i in 0 1 2 3
do
    python -m scripts.continual.launch_components "$i"
done
python -m scripts.continual.launch_components_score
python -m pytest -q tests/test_launch_components.py
```
