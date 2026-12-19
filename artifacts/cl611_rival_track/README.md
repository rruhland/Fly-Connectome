# CL611 · Read the rival racket before the incoming ball

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/rival_track.py) · [Verifier](../../scripts/continual/rival_track_score.py) · [Evidence](results.json) · [Tests](../../tests/test_local_dynamics.py)

Replayed 48 native games to collect three stereo pairs per follow-up at 30 Hz. Racket color and moments were available for 129 of 140, including 87 of 94 test examples. We used 46 examples from the first twelve games to start, updated after each completed game and predicted a later public cue. Missing features fall back to the ball. The deadline was selected eight ticks before inward sight with hindsight.

| Test | Lateral MAE in cm | Sign errors / 94 | Second panel errors / 42 |
|---|---:|---:|---:|
| Ball | 19.01 | 38 | 15 |
| Ball and racket | 18.24 | 34 | 12 |
| Shuffled | 19.18 | 43 | 17 |
| Frozen | 19.17 | 37 | 16 |

The combined model detected one of eight steep cues with one false alarm. Capture and readout took 27.4 ms median and 143.1 ms p99 in this shared environment. This exceeds a 60 Hz cycle and sometimes even a 30 Hz frame interval. The lateral comparison passed for information only. See [CL612](../cl612_public_lead/README.md) and [CL613](../cl613_posture_sign/README.md) for the failed application.

Run `python -m scripts.continual.native_batch rival_track 0 1 2 3`, then `python -m scripts.continual.rival_track_score`. Primary implemented and verified this study. Reported CPU seconds were 210.3.
