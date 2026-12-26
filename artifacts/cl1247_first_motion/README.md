# CL1247 · Five intervals can give the wrong answer on real movements

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/prefix_response.py) · [Replay](../../scripts/continual/prefix_response_score.py) · [Results](results.json)

Use each of the last eight Desk 65 activations as a separate first movement, with an initial personal response from 41–50. At five intervals use [CL1245](../cl1245_setup_match/README.md) to select the closest updated model among table and six assignments of the physical response. Soft weights decay by a factor of e per encoder count of mean absolute error. Forecast the remaining movement on the same tape from intervening commands. No future encoder enters these predictions. Simulated rows use the same historical commands with two actuator orders and either no recurring movement or the signed disturbance derived from 56. All are development data.

Mean absolute three-interval joint error in degrees, averaged by attempt. The final column counts choices matching the original or exchanged channel assignment. Real movements can differ from the stored responses even on the same device.

| Source | Table | Personal | Closest | Uniform | Soft | Expected / 8 |
|---|---:|---:|---:|---:|---:|---:|
| Recorded | .1741 | .1526 | .1561 | .1592 | .1544 | 5 |
| Native quiet | .0799 | .0542 | .0542 | .0738 | .0575 | 8 |
| Native + | .1373 | .1185 | .1185 | .1294 | .1214 | 8 |
| Native − | .1202 | .1053 | .1053 | .1222 | .1087 | 8 |
| Exchanged quiet | .0875 | .1138 | .0580 | .0892 | .0657 | 8 |
| Exchanged + | .1475 | .1638 | .1190 | .1418 | .1246 | 8 |
| Exchanged − | .1263 | .1486 | .1096 | .1281 | .1150 | 8 |

On 54, 56 and 58 the closest model exchanged shoulder and wrist responses. At ten intervals only 58 still favored that assignment. The forecast windows also change. On the five-interval test, lift error was 1.50 mm vs 1.48 personal and 1.89 table. Omitting 56 left joint errors .1478° vs .1483° personal but lift errors 1.43 vs 1.41 mm. The simulator's consistency overstated the real evidence. Reject automatic reassignment after one brief movement. These tests cannot authorize any physical change.

Run `python -m scripts.continual.prefix_response_score`. Python CPU .27 s excluding Node. Repeated with identical numerical output after separating the module name from CL216.
