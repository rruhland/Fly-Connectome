# CL221 · The four low strokes did not transfer

[Protocol](PROTOCOL.md) · [Capture](../../scripts/continual/low_capture.py) · [Public control](../../scripts/continual/low_recall.py) · [Native trials](../../scripts/continual/low_recall_trials.py) · [Scoring](../../scripts/continual/low_recall_score.py) · [Results](results.json)

The first stable aim-aware movement from each of [four practice arrivals](../cl220_low_aim/README.md) reproduced its command sequence from the original cue. On disjoint CL163 stock launches, the new controller triggered 11 times and **lost six legal returns without saving one**. Stop this retrieval rule. Retain the original player.

At the first paid incoming optical sample, forecast the arrival, choose the nearest same-side example for wide low arrivals, and retime its joint trajectory by the difference in public estimated arrival time. The original controller continues outside that region. The learner sees no future ball or simulator truth. Each intervention starts from the actual previous stroke and recovery in the historical game. These are matched alternatives at fixed inputs, not new complete games.

| Policy | A legal / stable of 28 | B legal / stable of 29 |
|---|---:|---:|
| Original | 13 / 11 | 16 / 10 |
| Nearest, original clock | 10 / 10 | 12 / 7 |
| Farthest, retimed | 11 / 10 | 13 / 8 |
| Nearest, retimed | 11 / 10 | 12 / 7 |
| Online or launch reset | 11 / 10 | 12 / 7 |

The original returned seven of the eleven changed inputs. Of the four original misses, neither retimed example saved any. Only three inputs had any successful retimed choice. The first change in each panel displaced a stable win (11689 leg 1 and 14491 leg 1). Updating scores from signed outcomes under a local distance weight never changed a decision.

A retrospective join of [CL214](../cl214_stand_screen/results.json) by launch and leg shows a mismatch in the target population. Only two of eight forward-low replies triggered this rule. It touched the missed one on 8864 but did not earn a point, and it displaced the win on 15350. The training successes all came from relatively wide forecasts. The other six replies were narrower. Nine of eleven triggers belonged to other historical reach groups, including successful deep shots. No gate was retuned from this observation.

Replay, native trials and rechecking 57 original results took 146.21 worker CPU seconds including 270 short branches. Run `python -m scripts.continual.low_capture` to generate missing capture shards, then `python -m scripts.continual.low_recall_trials` and `python -m scripts.continual.low_recall_score`. Each model's memory starts empty per panel. All methods have the same launch order. Full scripts use the CL161 environment.
