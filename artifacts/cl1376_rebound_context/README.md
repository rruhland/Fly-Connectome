# CL1376 · Teaching the pitch motor to use a prior rebound

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/rebound_context.py) · [Screen](../../scripts/continual/rebound_context_score.py) · [Fit](fit.json) · [Results](results.json)

The direct motor uses 44 coefficients plus 44 gains multiplied by clip((prior − .62)/.11, −1, 1). Initialize with the average and half difference of the two CL1367 specialist motors. Compare with a generalist trained from their average with zero gains. Keep body estimates and optical timing. Each search sees the same 44 rounds of 88 candidates and 32 examples, followed by selection on 384 samples from 64 practice starts. For training only, simulate an earlier lesson from the slow material parameter plus Gaussian noise of .042 standard deviation, omitted 17% of the time. Vary fast response over .55–.68, slow adjustment across five values between −.10 and +.15 and shoulder response independently.

On the selection set, second hits / pairs / triples changed from 300 / 54 / 2 to 294 / 87 / 2 with context and from 294 / 43 / 0 to 289 / 81 / 1 without. On the three [CL1375](../cl1375_speed_loss/README.md) laws the screen uses the **true slow parameter** as the prior. Same 32 drops reused three times, including one miss each time.

| Motor | Consecutive powered hits summed | Pairs |
|---|---|---|
| Trained, assisted | 73 | 12 |
| Same, neutral | 70 | 10 |
| Same, reversed | 53 | 3 |
| Generalist | 65 | 9 |
| Initial, assisted | 68 | 9 |
| Initial, neutral | 64 | 7 |
| Initial, reversed | 58 | 3 |
| Weak | 62 | 2 |
| Lively | 62 | 9 |

Small assisted gain. Test on fresh camera histories with only completed public feedback available to the motor. No evidence here of successful online adaptation.

Run `python -m scripts.continual.rebound_context` then `python -m scripts.continual.rebound_context_score`. CPU 52.82 seconds excluding external processes.
