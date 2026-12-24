# CL763 · Longer bounces exposed an edge-control problem

[Protocol](PROTOCOL.md) · [Extension and verification](../../scripts/continual/switch_ends.py) · [Results](results.json)

All 13 [CL762](../cl762_rebound_switch/README.md) open trajectories ended during the observation extension. Continue all original comparisons, retaining 35 trials already terminated. Higher restitution favored the arm strongly but the ball then usually left the paddle at the rim.

| After first contact | Active contacts | Within 140–180 mm | Median longest | Best | ≥4 / ≥8 | Edge / settled | Near Ready |
|---|---:|---:|---:|---:|---:|---:|---:|
| .70 | 43 | 0 | 2 | 5 | 2 / 0 | 5 / 19 | 5 |
| .84 | 195 | 85 | 5.5 | 28 | 13 / 9 | 21 / 3 | 3 |

In the .70 condition the single still-live trial added two impacts, both passive. In the .84 condition twelve trials added 114 impacts, 110 active. The longest individual run, release 75911 on rigid, reached 28 consecutive active hits over .458 to 8.808 s. Median rise was 118 mm. All 28 were below the 140–180 mm band. The trial ended at the edge and still moved .82° in aggregate after command expiry. Counts of terminal posture combine different waiting windows. These are completions of the same roster, with no added training or replication.

Extend from the start through 60 s including held references. Verify every earlier action and sample, allow a last rise to finish, then reproduce the extended policy and the changed collision response. Use the CL762 environment. About 216.00 Python CPU seconds excluding Node.

```sh
python -m scripts.continual.switch_ends
python -m pytest -q tests/test_rebound_switch.py
```
