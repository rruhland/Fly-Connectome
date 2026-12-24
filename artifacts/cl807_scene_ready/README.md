# CL807 · Remembering a room helped through the third strike

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/scene_ready.py) · [Verifier](../../scripts/continual/scene_ready_score.py) · [Counts and paired trials](results.json) · [Tests](../../tests/test_scene_ready.py)

**Earlier observations helped. Updating the visual memory beyond one informative flight failed the longer sequence test.** On the same four [CL805](../cl805_scene_vertical/README.md) histories, each arm independently acquires its own records, serializes them and uses them to prepare for the next offer. All arms share the [CL802](../cl802_learned_ready/README.md) one-second empty Ready interval, direct joint limits, public table-derived prior and online within-drop controller. Each physical start is from rest. Contact one is passive. An active contact needs upward surface speed above .05 m/s and at least 45 mm subsequent rise. A pair requires both contacts 2 and 3 active, through fourth also requires contact 4 active. The height band is 140–180 mm.

| Familiar encounters, 32 | Mean tilt error ° | Active 2 / pairs / through fourth | All active / in band | No active | Ended near Ready |
|---|---:|---:|---:|---:|---:|
| Reset | 1.72 | 20 / 6 / 4 | 37 / 11 | 12 | 8 |
| Pooled without registration | 2.20 | 21 / 10 / 7 | 46 / 12 | 11 | 10 |
| Latest informative | .90 | 21 / 15 / 11 | 59 / 13 | 11 | 9 |
| First informative | .78 | 23 / 16 / 12 | 66 / 19 | 9 | 11 |
| Strongest registered | .43 | 22 / 19 / 11 | 65 / 16 | 10 | 12 |

The strongest match gained 14 pairs and displaced one against reset. The net by history was 0, +4, +4, +5 and by grip +7, −1, +7. Through fourth, seven gains and no losses. On first reentry it scored two pairs to zero for latest, tying first. On familiar visits vs latest it gained five and displaced one pair with two gains and two losses through fourth. Vs first it gained three pairs and lost one through fourth. The full memory failed the stronger preregistered comparison. The largest serialized history reached 294,414 bytes. Each diagnostic selector maintained all records but used only the specified subset.

On all 40 offers, strongest scored 22 pairs and 12 through fourth vs reset 9 and 5. The eight unfamiliar encounters yielded three pairs and one through fourth in both. All five conditions missed the same seven releases. No early activation or relative target change on four held descents per condition. No false reference on first visits. Strongest pairs by exposure across the four histories were 1, 3, 2, 3, 2, 3, 2, 2, 2, 2. The first visit to scene B was exposure five.

**Movement remains a concern.** On familiar offers, median preparation travel was 1.74° with zero movement in the last six intervals. Combined measured path rose from 13.41° to 19.95°. During play, reversals per moving second rose from 15.0 to 16.8 and jerk per speed from 602 to 689 s⁻². Median path after expiry fell from 1.83° to .93°. Seven strongest episodes remained open at the two-second cap vs four reset. The extra strikes change motion duration. These results do not establish smooth sustained play, first-drop calibration, table retention or physical readiness. See [CL811](../cl811_scene_switch/README.md) for replication and [CL813](../cl813_return_ready/README.md) for supervised recovery.

After CL805, use the CL775 environment. About 660 Python CPU seconds excluding Node. Recompute preparation from the estimator, validate every receipt and collision, rebuild memory from current observations, and require exact original traces whenever the role abstained.

```sh
python -m scripts.continual.scene_ready
python -m scripts.continual.scene_ready_score
python -m pytest -q tests/test_scene_ready.py
```
