# CL762 · The same arm motion led to six or 15 runs through the fourth contact

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/rebound_switch.py) · [Audit](../../scripts/continual/rebound_switch_score.py) · [Results](results.json) · [Channel timing](../../scripts/continual/rebound_contrast.py) · [Timing data](channels.json) · [Completed records](../cl763_switch_ends/README.md)

**The response to changed ball physics came late.** Keep [CL761](../cl761_common_lift/README.md) gradual unchanged. In all 24 comparisons the two arms and the original trial had identical commands, measured angles and delivered observations through the second collision. Keep the same initial passive bounce. The environment changes restitution from the second impact onward. The controller sees neither the change nor any collision label. The tests reuse twelve releases on both blades with their staggered camera speeds, joint orders and recurrent disturbances.

| Restitution after first | Second | Second and third | Second through fourth | Zero active | Active hits | Open at 2.033 s | Terminal near Ready |
|---|---:|---:|---:|---:|---:|---:|---:|
| .70 | 21 | 13 | 6 | 3 | 43 | 1 | 4 |
| .84 | 21 | 20 | 15 | 2 | 85 | 12 | 3 |

The last read at 2.000 s integrates motion to 2.033 s. At exactly 2.000 s, active hits were 43 and 82. Other counts in this table are unchanged. The [crossed replay](../cl765_cross_restitution/README.md) checks the contribution of command differences.

Raising restitution added nine uninterrupted sequences through fourth across seven release seeds, three gains on flex and six rigid. No losses. Median second outgoing vertical speed rose from 1.219 to 1.439 m/s. The next impact followed after 238 vs 281 ms, with median surface speed 127 vs 206 mm/s. All 48 trajectories reached the third hit. The two conditions averaged different lengths of motion. Median measured reversals per moving second were 15.8 vs 16.5, jerk per speed 740 vs 588 s⁻². No missed activations or early writes. Neither setting is calibrated to the real ball. This is sensitivity to an external change. No evidence that online learning generated these gains.

## Timing after the same second collision

Compare the first numerical difference in a channel between paired histories. Measurements are at the available read, before subsequent action. The controller uses a provisional forecast until the optical window updates. Each median is paired before aggregation.

| Channel | Time after impact, ms | Lead before .70 third, ms | Lead before .84 third, ms | At least 100 ms lead, .70 / .84 |
|---|---:|---:|---:|---:|
| Ball packets | 76 | 171 | 213 | 23 / 24 |
| Projected side estimate | 78 | 161 | 203 | 19 / 22 |
| Issued pitch-joint references | 143 | 96 | 140 | 11 / 18 |
| Measured pitch angles | 177 | 63 | 107 | 8 / 13 |
| Requested encounter time | 186 | 63 | 107 | 2 / 13 |
| Requested impact speed | 189 | 63 | 107 | 1 / 13 |

Earlier command differences can result from changes to the lateral angle request. A changed mark can be very small and cannot on its own identify the new response from sensor noise. The paired differences are visible only to this analysis. The controller gets one history. [CL720](../cl720_rising_pair/README.md) already tested shortening the optical window. Test whether the early evidence supports a trustworthy revision before changing the controller.

Use the CL759 environment. Generation about 155.11 Python CPU seconds excluding Node. The test of completion also requires CL763.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.rebound_switch "$k"
done
python -m scripts.continual.rebound_switch_score
python -m scripts.continual.rebound_contrast
python -m pytest -q tests/test_rebound_switch.py
```
