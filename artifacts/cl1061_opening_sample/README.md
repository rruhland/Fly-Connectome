# CL1061 · Eight previous commands helped identify the current arm

[Protocol](PROTOCOL.md) · [Native samples](../../scripts/continual/opening_sample.py) · [Scoring](../../scripts/continual/opening_sample_score.py) · [Results](results.json)

Use the first three moving drops in each [CL1056](../cl1056_unfamiliar_settling/README.md) session. Replay the initial four pitch changes on the native table arm with intervening holds, eight 60 Hz writes and nine encoder readings. Each practice movement starts at a separate CL510 table opening state. Reissue each under all four CL1059 synthetic drives. No drive identity enters inference. Retain the unordered CL1057 bounce bank. Condition the likelihood on the public observations and the native starting reference.

| Evidence | Drive strength MAE over 48 crossings | 12 assigned before games |
|---|---:|---:|
| Earlier bounce movements and the current sample | .064 | .067 |
| Current motion only | .116 | .113 |
| Earlier movements without the sample | .280 | .280 |
| Same commands observed on the opposite drive | .520 | .522 |

With both sources of evidence, shoulder, elbow and wrist errors were .084, .074 and .033 on the full crossover. All three improved vs current motion only. The assigned twelve are a subset. The 48 combinations reuse 12 command sequences. This is a familiar family of motor gains. The gain estimator assumes a particular command interface. Its applicability to real dynamics remains unknown.

The native evaluator verified the branches independently. Each simulated sample takes about 133 ms, excluding reset, clearance and preparation. It is a replayed prior experience in a separate state. No physical motion, task reward, live ball control or real setup identification follows from this diagnostic. [CL1062](../cl1062_sample_games/README.md) checks subsequent complete simulated games.

Run `python -m scripts.continual.native_batch opening_sample 0 1 2 3` followed by `python -m scripts.continual.opening_sample_score`. Recorded Python work 35.09 CPU seconds.
