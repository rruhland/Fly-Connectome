# CL594 · Predict lateral drift across encounters

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/drift_echo.py) · [Verifier](../../scripts/continual/drift_echo_score.py) · [Evidence](results.json) · [Tests](../../tests/test_drift_echo.py)

Each new optical forecast can revise the latest estimate. Count only one transition per forecast encounter. The independent variable is transverse approach velocity and the response includes the last extra cue under a unit response assumption. The new cue is bounded at .08 m/s. The first approach and first physical contact stay identical to CL591. The first action changes at ticks 24, 24, 26 and 24 for both the learned and fixed extra responses. All accepted proposals were checked by replay.

| Six-second window | High A | High B | Shifted A | Shifted B |
|---|---:|---:|---:|---:|
| Original response | 11 | 5 | 11 | 5 |
| Original frozen | 11 | 5 | 14 | 5 |
| Learned persistence | 15 | 7 | 13 | 12 |
| Reversed | 8 | 3 | 11 | 9 |
| Fixed extra | 17 | 7 | 14 | 13 |

Learning gained 15 flights over the original and lost four against the simple comparator. Its durations were 6.00, 3.12, 4.55 and 5.38 s vs 6.00, 3.10, 4.85 and 5.95 with fixed extra steering. The fixed response still updates its joint inverse. Carry only that alternative to [CL596](../cl596_side_retest/README.md). This is a design panel with an engineered distinction between the initial fall and later approaches.

Use CL524 settings and run `python -m scripts.continual.native_batch drift_echo 0 1 2 3`, then `python -m scripts.continual.drift_echo_score`. Primary implemented and verified this study. Reported CPU seconds were 437.77.
