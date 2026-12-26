# CL1257 · Similar opening motion protected one skill but missed useful experience

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/camera_context.py) · [Score](../../scripts/continual/camera_context_score.py) · [Tests](../../tests/test_camera_future.py) · [Results](results.json)

Store up to 64 activations separately. Recall their regression statistics at the first usable trio of each new drop according to distance relative to 31 simulated opening examples. Use both motion and clock information or motion alone. Every delivered label immediately updates the active fit. The stored increments exclude all recalled observations. No manual session boundary beyond ordinary activation starts.

Absolute error in held radii, lateral / vertical. Uninterrupted is online from the original simulator donor with only earlier target-domain lessons. Single keeps all experience in sequence. The last row interposes one of the four simulated rooms between Desk 65 recordings 54 and 55. Four replays share the same final 59 labels.

| Forecast set | n | Uninterrupted | Single | Motion and clock | Motion only |
|---|---:|---:|---:|---:|---:|
| Desk later | 115 | .470 / 1.569 | .470 / 1.569 | .669 / 1.659 | .674 / 1.654 |
| Simulation return first | 78 | .265 / 1.133 | .694 / 1.601 | .293 / 1.175 | .265 / 1.131 |
| Simulation return later | 707 | .286 / 1.076 | .412 / 1.413 | .288 / 1.078 | .286 / 1.066 |
| Desk return | 236 | .472 / 1.405 | .672 / 1.382 | .700 / 1.249 | .713 / 1.220 |

Motion-only recall preserved simulated image accuracy but mostly behaved like resetting. On the first simulated returns the mean sum of recalled activation weights was .0014. Both methods missed the lateral bar on real recordings. [CL1258](../cl1258_camera_credit/README.md) tries predictive credit. No motor experiment.

Run `python -m scripts.continual.camera_context_score`. Python CPU 2.78 s.
