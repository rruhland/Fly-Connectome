# CL977 · Filtering predicted reversals lost play

[Protocol](PROTOCOL.md) · [Direct controller](../../scripts/continual/undo_play.cjs) · [Trials](../../scripts/continual/undo_play.py) · [Replay](../../scripts/continual/undo_play_score.py) · [Results](results.json)

**Keep CL972 unchanged.** The online correction reduced measured rapid turns by 5% at matched durations, lost 13 active hits and displaced one pair. A constant cut rapid turns by 20% but lost seven hits and the same pair on 97235. Each intervention lost one pair on the weaker ball. Predicting that a command will be revised is insufficient evidence that it should be suppressed.

| Correction | Pairs / through fourth | Hits / near 16 cm | Best / live at 8 s | Matched rapid turns/s vs original | Full rapid turns/s |
|---|---:|---:|---:|---:|---:|
| CL972 original | 19 / 13 | 207 / 100 | 23 / 5 | — | 3.07 |
| Online | 18 / 13 | 194 / 93 | 23 / 6 | 2.56 vs 2.70 | 2.48 |
| Frozen after CL970 | 18 / 13 | 190 / 91 | 24 / 6 | 2.49 vs 2.67 | 2.38 |
| Constant | 18 / 13 | 200 / 86 | 24 / 5 | 2.40 vs 3.00 | 2.44 |

All 32 offers count, with median longest two, three missed activations, no early play and four inactive held descents for each arm. Five pairs on 16 weaker drops for every correction vs six originally. The online variant gained hits on three starts and lost on five. The 16-hit gain on 97211 was offset by losses of 15 on 97230 and 11 on 97208. Removing its largest gain left a deficit of 29. All 29 active starts changed commands. Both the frozen and constant controls beat the online variant on full rapid turns/s. Matched windows use the shorter active time in each comparison, giving the online variant and original 75.47 seconds each vs 82.27 and 85.07 full. Per-second total turns were 18.02 vs 18.55 matched. Median jerk per speed 636 vs 642 matched and 664 vs 644 full.

Initialize from [CL976](../cl976_turn_replay/README.md). During each attempt, estimate the fraction of each proposed change reversed on the next raw request. Update online with the initial prediction weighted as two samples. Reduce by the predicted fraction rounded to encoder counts. Record only actually sent increments in body and action learners. The constant uses the training mean .1672. Keep steering, motor adaptation and release unchanged. Use recorded CL972 combined preparation per start to isolate in-flight corrections. Simulated two-camera play begins with passive contact. This does not evaluate the consequences for later calibration. Verify each public prefix until divergence, reconstruct every update and receipt, replay commands and motion, and check the learned body posterior.

Run `python -m scripts.continual.undo_play prepare`, `python -m scripts.continual.native_batch undo_play 0 1 2 3` and `python -m scripts.continual.undo_play_score` with CL972 dependencies. Generation and audit used 755.47 Python CPU seconds excluding Node.
