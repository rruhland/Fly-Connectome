# CL1275 · Learning what the paddle does after a joint movement

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/blade_learning.py) · [Scoring](../../scripts/continual/blade_learning_score.py) · [Results](results.json) · [Tests](../../tests/test_blade_learning.py)

**The initial calibration reduced conditional speed error about 42% on both panels. Updating from play footage erased part of that benefit.** Reuse the existing 110 startup measurements and delivered paddle centers in a simulated fixed camera. The joint response remains adaptive throughout. Estimate image motion using local Ready kinematics and the earlier camera age estimate. Project out movement explained by rigid motion. Fit a nonnegative mixture over the CL1038 damped response grid, with total gain at most one. Carry sufficient statistics for the residual only. For the update comparison, add each completed attempt before forecasting the next one.

| MAE mm/s | Scored | Table filters | CL1049 one mode | Startup mixture | Swapped startup | Mixture updating |
|---|---:|---:|---:|---:|---:|---:|
| CL1253 first releases | 8 | 54.0 | 25.7 | 29.2 | 39.5 | 29.2 |
| Later | 60 | 61.8 | 44.4 | 35.4 | 43.6 | 47.5 |
| All | 68 | 60.9 | 42.2 | 34.7 | 43.1 | 45.4 |
| CL1272 first releases | 8 | 59.6 | 24.9 | 28.5 | 40.6 | 28.5 |
| Later | 65 | 64.6 | 47.1 | 38.0 | 47.6 | 43.9 |
| All | 73 | 64.0 | 44.6 | 36.9 | 46.8 | 42.2 |

Use the [CL1274](../cl1274_contact_motion/README.md) conditional evaluation with known contact times and subsequent commands. Both panels use the same four setups. After removing any one setup the startup mixture stayed below 61% of the original error. Single-mode startup also improved over the table mean, especially on the first releases. CL1039 previously tested one mode in play. Take the stronger overall multi-mode fit to [CL1276](../cl1276_fitted_play/README.md). Updating from play did worse on later contacts in three of four leave-one-room-out comparisons per panel. Image timing and how much motion is observed change during play.

Desk 65 optical.csv stores face availability and relative ball measurements. It lacks the moving face coordinates required by this estimator. There is no physical validation or new requirement to move the arm. Run `python -m scripts.continual.blade_learning_score`. Python CPU 2.02 s excluding child processes.
