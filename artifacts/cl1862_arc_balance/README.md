# CL1862 · Combine the visible paddle with the change in the ball's motion

**18 of 19 unequal pairs ordered correctly on the familiar films.** One reversal and two false changes remain. This passed the ordinary-camera criterion. Losing one frame in four at one phase caused .35 count error per episode and failed the robustness criterion. [CL1863](../cl1863_arc_choice/README.md) tests ordinary delivery in new simulations.

Infer relative exposure time from frame order on a nominal 30 Hz clock, preserving estimated integer gaps and fitting a shared offset to host stamps. Use this clock only to review a completed drop. Average [CL1861](../cl1861_arc_credit/README.md)'s two optical speed estimates where available. If one is missing use the other. No simulated times or contact labels enter the estimate. Both methods use the camera, so their errors can be correlated.

| Evidence | Missing / extra powers on 141 | Correct / reversed changes on 19 | False changes on 50 | Wrong openings / pairs |
|---|---|---|---|---|
| Both, regularized time | 7 / 4 | 18 / 1 | 2 | 4 / 5 |
| Both, host stamps | 5 / 5 | 17 / 1 | 3 | 2 / 6 |
| Paddle only | 9 / 4 | 18 / 1 | 2 | 5 / 6 |
| Inverse impact | 15 / 4 | 17 / 1 | 0 | 5 / 7 |
| Fixed .70 | 10 / 10 | 14 / 0 | 2 | 12 / 6 |
| Height only | 2 / 14 | 15 / 0 | 3 | 5 / 8 |
| CL1861 height | 1 / 15 | 14 / 0 | 4 | — |

The visible paddle alone matched the sign result. Host stamps gave the lowest total individual count error. The combined estimate fit 218 powers against 221, missing seven and adding four. It called a −2 change on 182006 where the actual difference was +1. Errors on 181320 and 182003 turned ties into −2 and +1. No independent test of those alternatives was used to choose the estimator.

On 72 ordinary offers count error averaged .042. Remove each fourth exposure entirely, starting at four phases. The errors were .153, .194, .222 and .347 vs .139, .181, .153 and .208 for host stamps, and .097 each for height alone. The latter can still credit a passive movement. Shifting encoder time by 33 ms either way left the combined error at .042. In the [results](results.json.gz), rise and speed diagnostics always describe the shared regularized combined estimator, even under alternate count headings. Its rise error was 3.78 mm on 256 estimates and speed error 20.91 mm/s on 375. CPU 2.19 s.

[Grading implementation](../../scripts/continual/arc_balance_score.py)

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/arc_balance.py) · [Tests](../../tests/test_arc_balance.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.arc_balance_score
.venv/bin/python -m pytest -q tests/test_arc_balance.py
```
