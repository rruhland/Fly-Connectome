# CL1787 · More visual evidence did not rescue the memory rule

**Keep the ordinary player.** Delivering a previously omitted camera observation recovered nine powers for all five policies. The alternative joint rates lost six powers compared with ordinary rates in both conditions. Learning from two visible rises lost one, even with the extra readings.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/intact_play.py) · [Results](results.json.gz) · [Tests](../../tests/test_intact_play.py) · [Hashes](files.sha256) · [Controller comparison](../../scripts/continual/intact_play_score.py) · [Value memory](../../scripts/continual/travel_play_memory.py)

Complete the paired comparisons of [CL1784](../cl1784_travel_play/README.md) and [CL1786](../cl1786_gap_cost/README.md). On 12 affected releases rerun the alternative rates with the camera interruption removed. Keep real detector losses in the simulated images. Reissue the original and changed movements, match original trajectory outcomes against CL1786 and apply the same online action selection to these intact histories. Reuse the 12 other paired attempts from CL1784. Estimate motion from the whole trajectory. Rapid counts include both starting and stopping.

| Camera receives detected marks | Powers by attempt | Total / timing minimum | 45 mm rises | Reach one / two / three powers | Measured / issued rapid | Median |
|---|---|---|---:|---|---|---:|
| Ordinary | 10 / 11 / 10 / 9 | 40 / 39 | 41 | 22 / 15 / 3 | 29 / 38 | 2 |
| Always changed | 7 / 9 / 9 / 9 | 34 / 31 | 38 | 20 / 11 / 3 | 25 / 34 | 1 |
| Optical learning | 10 / 11 / 9 / 9 | 39 / 39 | 40 | 22 / 14 / 3 | 29 / 38 | 2 |
| Change after first | 10 / 9 / 9 / 9 | 37 / 34 | 38 | 21 / 13 / 3 | 24 / 35 | 2 |
| Wrong credit | 10 / 9 / 10 / 9 | 38 / 34 | 39 | 21 / 14 / 3 | 27 / 39 | 2 |

All 16 weak ordinary drops earned at least one power. The alternative cut measured rapid turns from 27 to 19, losing one of nine weak pairs. On eight lively drops it raised the same turn count from two to six and lost five of 15 powers. No four-power run. The panel is small, has prior bounce practice and uses a narrow fast response family.

The four consecutive missing rewards on setup two became four high rewards with better reception. These reinforced the original action. Correctly assigned credit led to exactly the same choices with either camera condition. Assigning credit to the wrong action changed the choices in two setups. No new acquisition claim. Improving the reward will not by itself make this new action a better choice. Used 115.05 additional CPU seconds.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
for i in 4 12 20
do
  .venv/bin/python -m scripts.continual.intact_play "$i"
done
.venv/bin/python -m scripts.continual.intact_play_score
.venv/bin/python -m pytest -q tests/test_intact_play.py
```
