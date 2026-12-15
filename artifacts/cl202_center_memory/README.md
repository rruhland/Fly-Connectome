# CL202 · Anticipating an off-center hit did little for stroke choice

[Protocol](PROTOCOL.md) · [Capture](../../scripts/continual/center_capture.py) · [Learning](../../scripts/continual/center_memory.py) · [Evaluation](../../scripts/continual/center_memory_score.py) · [Results](results.json)

At the first cue, predict the 3D miss for each movement from a reflected optical flight estimate. Combine the estimated chance of passing within 80 mm and local practice rewards for close passes. After executing one movement, learn only from its legal bit and the closest approach reconstructed using the tick-six optical forecast and the measured encoder path. All 1,860 nominal branches matched original approaches and legal bits. The optical packet precedes contact. The recordings assume the same incoming observations across movement alternatives. Occlusions could change in live play.

| Player | A legal / stable of 23 | B legal / stable of 29 | Practice retained after A / B of 103 |
|---|---:|---:|---:|
| Reward only | 16 / 12 | 18 / 15 | 72 / 72 |
| Binary proximity | 15 / 12 | 18 / 14 | 71 / 71 |
| Distance alone | 12 / 10 | 15 / 13 | 56 / 56 |
| Frozen or reset | 15 / 10 | 18 / 13 | 68 / 68 |
| Online | 15 / 10 | 17 / 13 | 69 / 68 |
| Wins only | 15 / 10 | 17 / 13 | 69 / 67 |
| Faults only | 15 / 10 | 17 / 13 | 69 / 68 |
| Cold choice | 12 / 9 | 18 / 14 | 48 / 53 |

Stable requires legal at both ±1 mm shifts too. Online scored four and three of the first five, tying frozen. None of 50 individual updates changed the immediate next choice. The accumulated changes displaced one frozen win. Retention here is an in-sample recount. Cold still has access to all acquired motors.

Reconstructed separation differed from native pre-step distance by median 18.6 and 18.5 mm. This includes comparing different instants. Before moving, predictions differed by 25.3 and 31.2 mm. Mean squared error on interior hits was .140 / .194 against .145 / .184 from binary practice. Stop this predictor. [CL203](../cl203_motion_steps/README.md) uses the encoder observations directly.

Run center_capture in the CL161 native environment to regenerate. Recount with `OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src .venv/bin/python -m scripts.continual.center_memory_score`. CPU 28.79 seconds.
