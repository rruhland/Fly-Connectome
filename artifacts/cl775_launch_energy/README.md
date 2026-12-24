# CL775 · A stronger second rebound bought 47 ms before the next strike

[Protocol](PROTOCOL.md) · [Intervention](../../scripts/continual/launch_energy.py) · [Audit](../../scripts/continual/launch_energy_score.py) · [Scores](results.json)

**Prioritize the second strike.** On the same 16 starts, supplying extra vertical velocity on hit two saved five active pairs, gained five active sequences through fourth and displaced one. Four different releases contributed gains. The net through fourth remained +2 after removing the best release. Supplying this extra velocity only later gained three and displaced one with no net flexible gain. The [CL778](../cl778_assisted_opening/README.md) assisted teacher tests whether movement can buy a similar benefit without changing the collision response.

| Added vertical velocity | Active 2+3 | Active 2–4, rigid / flex | Active hits | 140–180 mm | Settled / edge / open | Ended near Ready |
|---|---:|---:|---:|---:|---:|---:|
| None | 11 | 5 / 2 | 37 | 0 | 10 / 6 / 0 | 2 |
| Second only | 16 | 7 / 4 | 50 | 5 | 6 / 7 / 3 | 1 |
| Third onward | 12 | 7 / 2 | 52 | 10 | 4 / 6 / 6 | 2 |
| Second onward | 16 | 6 / 4 | 59 | 26 | 0 / 5 / 11 | 0 |

All 64 offers activated without an early write. Median activation, first write and movement above .17° were 183, 217 and 317 ms after release. All initial rebounds were passive and all second hits were active. Activity requires upward local paddle speed above 50 mm/s and rise at least 45 mm. With extra energy only on hit two, median rise increased from 96 to 132 mm, the next flight interval from 278 to 324 ms, and third rise from 77 to 102 mm. Supplying both changes gave a 142 mm third rise. More height increased time at risk of drifting off the blade. The through-fourth effect is non-additive. All comparisons stop at exactly two seconds. A live flight at cutoff has unknown final length.

Eight fresh releases were paired on two blades, with both actuator orders, [repeated settling](../cl753_repeat_settling/README.md) of either polarity or zero, the two rendered camera views, supplied nominal geometry and the [CL761](../cl761_common_lift/README.md) gradual actor. After the passive first hit use .70 restitution. On selected hits only, the evaluator replaces the vertical outgoing component with its .84 equivalent at the same geometry and velocity. The two horizontal components keep their .70 values. This deliberately artificial diagnostic changes physics while keeping information available to the actor unchanged at the intervention. No carried bounce memory, new player, waiting-only trial or hardware test.

The verifier checks trajectory hashes, observations, permissions, issued commands and contact paths. The first affected collision must have identical history and local state in paired worlds. Later exposures and decisions are generated in closed loop. Tests independently compare the vertical component to a full .84 world. About 228 Python CPU seconds including audit, excluding Node. Use the CL769 environment with the pinned Desk 65 object.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.launch_energy "$k"
done
python -m scripts.continual.launch_energy_score
python -m pytest -q tests/test_launch_energy.py
```
