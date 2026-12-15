# CL091 · A single fault often changed the next choice elsewhere

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/interference.py) · [Individual probes](results.json)

**The CL090 shared update changed 75 of 149 decisions on later inputs from different launches.** Two changes saved a legal return and five displaced one. Among the 75 more distant pairs, 31 choices changed, with zero legal gains and one loss. The predeclared warning fired, but the outcome margin in the distant group is one. These pairs overlap and cannot be treated as independent games.

| Source of update | Probes | Changed | Legal saved / lost | All-nine saved / lost |
|---|---:|---:|---:|---:|
| Success | 57 | 15 | 1 / 1 | 1 / 1 |
| Fault | 92 | 60 | 1 / 4 | 2 / 3 |
| Fault, nearer | 53 | 36 | 1 / 3 | 1 / 1 |
| Fault, farther | 39 | 24 | 0 / 1 | 1 / 2 |

Replay the exact learner from [CL090](../cl090_drive_recall/README.md). Immediately before and after each actual update, ask the corresponding predictor what it would choose on each remaining input with a different launch. Score these two choices independently. Neither probe feeds the policy. The median split uses Euclidean distance in CL063 mirrored optical keys. Sixteen updates had eligible later probes. Of the twelve originating in faults, three caused a net loss across their probes, none caused a net gain. Some errors convey useful information, but these weights spread their influence widely.

The average optical distance between the incoming shot and the selected demonstration grew from 1.42 frozen to 2.73 online on CL087, and from 1.65 to 3.61 on CL088. During the second panel, online choices ranked 19th on average under the frozen score. The first study mixed one weight per entire 61-action practice set with one weight per single deployment observation. This gives each online trial 61 times the individual offline weight. The observations also differ in selection bias. Neither cause is isolated here. Keep the scores fixed and test a new mechanism on separate data. No new physics, approximately .18 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.interference
.venv/bin/python -m pytest -q tests/test_interference.py
```
