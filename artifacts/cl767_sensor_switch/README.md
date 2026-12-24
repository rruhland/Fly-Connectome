# CL767 · Rebound changes cost far more fourth hits than either camera change

[Protocol](PROTOCOL.md) · [Renderer](../../scripts/continual/sensor_switch.py) · [Verification](../../scripts/continual/sensor_switch_score.py) · [Results](results.json)

**Prioritize recovering energy and travel.** Neither image-age nor shutter change reached four changed outcomes on three releases. Even with early differences in the motor commands, each changed only two active pairs and two sequences through fourth. Rebound changed 18 fourth-hit outcomes across six releases. The lower restitution setting ended with the ball settled in all 32 trials. No early movements or missed releases in this panel. Only released balls were evaluated.

| Factor, smaller → larger | Second-third gained / displaced | Through fourth gained / displaced | Active hit difference | First different command / movement lead ms |
|---|---:|---:|---:|---:|
| Exposure age 40 → 60 ms | 1 / 1 | 0 / 2 | −11 | 212 / 178 |
| Shutter 31 → 46 ms | 1 / 1 | 1 / 1 | −1 | 147 / 113 |
| Restitution .70 → .84 | 6 / 0 | 18 / 0 | +79 | 128 / 95 |

The 32 pairings per factor hold the other two settings and the release fixed. Command and movement lead are the median times to the earlier of the two third hits. A difference in any joint counts. The movement difference preceded third contact on 32, 29 and 24 of the 32 pairs respectively. A camera change can affect a detected position before the changed ball is visible.

| Condition / 32 | Active second | Pair | Through fourth | Zero active | Active / in band | Open | Terminal near Ready |
|---|---:|---:|---:|---:|---:|---:|---:|
| 40 ms | 24 | 21 | 13 | 4 | 92 / 20 | 11 | 6 |
| 60 ms | 24 | 21 | 11 | 4 | 81 / 18 | 12 | 6 |
| 31 ms | 24 | 21 | 12 | 4 | 87 / 17 | 12 | 7 |
| 46 ms | 24 | 21 | 12 | 4 | 86 / 21 | 11 | 5 |
| .70 | 24 | 18 | 3 | 8 | 47 / 0 | 0 | 6 |
| .84 | 24 | 24 | 21 | 0 | 126 / 38 | 23 | 6 |

All eight variants shared the same initial observations and actions through the second collision on each of eight fresh releases. All 64 runs reached third contact. The host receipt stamp determines which sensor renders a frame, including the wrist. The first four seeds started at 40 ms age and the last four at 60 ms. Switching to older images can compress the interval between exposure midpoints even though host delivery stays regular. The renderer uses the actual collision only to impose the interventions. The motor only gets the original public inputs. Keep [CL761](../cl761_common_lift/README.md) assumptions and the repeated [CL753](../cl753_repeat_settling/README.md) motion disturbance. All end at exactly two seconds. These tests do not establish the real ball's elasticity or sensitivity to other camera shifts.

| Median motion | Reversals / moving s | Issued / measured jerk per speed s⁻² | Travel after expiry ° |
|---|---:|---:|---:|
| 40 ms | 16.08 | 1398 / 729 | 1.62 |
| 60 ms | 15.92 | 1313 / 681 | 1.21 |
| 31 ms | 15.85 | 1273 / 671 | 1.33 |
| 46 ms | 16.07 | 1344 / 697 | 1.46 |
| .70 | 15.44 | 1434 / 724 | 1.55 |
| .84 | 16.81 | 1166 / 626 | .59 |

Travel uses only runs whose writes expired in the allotted time. Motions have unequal durations, especially across rebound settings. No improvement in recovery or sustained performance can be inferred from the open high-rebound runs. [CL768](../cl768_image_clock/README.md) checks whether arm motion can help estimate image age on earlier histories.

Use the CL759 environment. About 199.07 Python CPU seconds for generation and 8.69 for verification excluding Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.sensor_switch "$k"
done
python -m scripts.continual.sensor_switch_score
python -m pytest -q tests/test_sensor_switch.py
```
