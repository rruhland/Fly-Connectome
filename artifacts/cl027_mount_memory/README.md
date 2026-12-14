# CL027 · Outcome-based recall chose a weaker stroke

[Protocol](PROTOCOL.md) · [Implementation](../../scripts/continual/mount_memory.py) · [Decisions, posterior probabilities and displacement](results.json)

**Keep TT2051.** On each mount, first count how often the 64 fixed movement rules earned legal returns across the 14 earlier low arrivals. Practice on the stand picked TT2051 itself. The single rule selected on the clamp won on just one of 20 later arrivals on that body, versus five for TT2051. On the stand TT2051 won 17 and the rule from clamp practice won ten. Even supplying the correct mount does not ensure retrieval of a better action.

Test whether an ordinary reward can restore a previous motor preference when the active mount is hidden. Each run visits five arrivals on one mount, ten on the other and five on the first. The two directions share the same 20 later arrivals and cannot count as independent replications. Only the played action's legal bit updates the belief in which body is active. The agent has no access to other outcomes, stress grades or trajectory IDs. Each movement still depends on public camera and body observations. The simulated switch preserves recorded onset poses. A real mount change may be obvious from vision or calibration.

| Decision across both orders | Wins / 40 | Also legal through ±1 mm | Wins after return / 10 |
|---|---:|---:|---:|
| Update on both outcomes | 16 | 16 | 4 |
| Successes only | 17 | 17 | 4 |
| Errors only | 16 | 15 | 5 |
| Freeze equal mixture | 17 | 17 | 4 |
| Clamp practice only | 11 | 9 | 2 |
| Supply mount identity | 18 | 15 | 5 |
| Cold greedy | 5 | 2 | 0 |
| Stand practice only or original TT2051 | 22 | 18 | 7 |

Neither predeclared criterion passed. The unchanged TT2051 had a high starting score, so no newly learned preference improved it. Stop inference on these two banks. The outcome replay took about 0.03 CPU seconds using CL024 and CL026 records. No additional native trial.

```sh
PYTHONPATH=.:src .venv/bin/python -m scripts.continual.mount_memory
PYTHONPATH=.:src .venv/bin/python -m pytest -q tests/test_mount_memory.py
```
