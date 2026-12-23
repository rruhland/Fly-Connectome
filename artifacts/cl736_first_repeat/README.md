# CL736 · The extra second-and-third pairs did not extend into longer active runs

[Protocol](PROTOCOL.md) · [Environment wrapper](../../scripts/continual/first_repeat.cjs) · [Rendered trials](../../scripts/continual/first_repeat.py) · [Verification](../../scripts/continual/first_repeat_score.py) · [Results](results.json)

**Keep early preparation as a comparison only.** Eight fresh releases, each on six physical variants, with identical inputs across controllers until the first changed command. Earlier preparation gained six pairs and displaced one. Only three distinct releases improved on net. The three runs active through the fourth were **one release, 73605 on the rigid surface, under the three disturbance signs**, the same for all controllers. No active-through-fourth wins on flexible. Replication, recovery and learning screens failed.

| Across 48 offers per controller | Active seconds | Pairs | Through fourth | All active | Longest | Ended near ready |
|---|---:|---:|---:|---:|---:|---:|
| CL726 lead | 48 | 18 | 3 | 70 | 4 | 23 |
| CL735 early | 48 | 23 | 3 | 74 | 3 | 20 |
| Early with fixed timing, coefficient and ratio | 47 | 22 | 3 | 74 | 4 | 24 |

| Active pairs out of eight per cell | Lead | Early | Early fixed |
|---|---:|---:|---:|
| Rigid, no settling disturbance | 6 | 6 | 5 |
| Rigid, original | 3 | 5 | 5 |
| Rigid, reversed | 6 | 5 | 6 |
| Flexible, no disturbance | 1 | 2 | 1 |
| Flexible, original | 1 | 2 | 2 |
| Flexible, reversed | 1 | 3 | 3 |

Lead to early gained three pairs with the normal camera clock and two with slow delivery of older images. Omitting the best seed still gave two. Against fixed, early gained two and lost one, with no net gain after removing the best. The fixed arm still observes the ball and body online and uses the acquired table inverse. It fixes actuator advance at two reads, effort coefficient at the table value and provisional speed ratio at 0.8. The earlier cue uses the same supplied 0.8 on both arms before the first measured label.

There were no missed or premature activations. All first strikes were passive. The median first write advanced from 383 to 267 ms, but median movement onset shifted from 500 to 483 ms. Median second and third rise changed from 84 and 49 mm to 87 and 54 mm. The fourth hit remained on the face in 36 early trials vs 37 lead. Mean fourth radius with missing at 76 mm grew from 51.5 to 54.3 mm. Across five joints median reversals rose from 11 to 12, speed from 13.3 to 13.5°/s and jerk per speed from 650 to 659 s⁻². Total late movement grew from 19.37 to 22.66°. The early controller lost three near-ready endings.

The CL729 disturbance wrapper now accepts a public policy and a separate simulator configuration. Verified the original result hash and replayed CL735 lead and early commands, including swapped bodies, with no disturbance. The signs stress an unmodeled motion from one recorded hold. No physical validation, sustained transfer or real safety evidence. No change to live or native players. CL711 environment and Node. About 452.89 Python CPU seconds excluding Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.first_repeat "$k"
done
python -m scripts.continual.first_repeat_score
python -m pytest -q tests/test_first_repeat.py
```
