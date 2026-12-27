# CL1850 · Use Ready to reconsider which arm is attached

**The preparation carries useful evidence before the first command.** On the separate [CL1849](../cl1849_response_library/README.md) simulated histories, early two-read error on first use fell from .918 to .541 encoder counts. At the body switch it fell from 2.344 to 1.185. Current preparation alone got 1.044. The distinction matters. A good first stroke on a new setup needs current evidence even when an old skill is available.

![Early movement errors on first use, switch and return for each simulated panel](comparison.png)

[Plot source](../../scripts/continual/ready_posterior_plot.py) · [Replay](../../scripts/continual/ready_posterior_score.py)

## Evidence before movement

Before each of the 108 synthetic test motions, take the small commands from a CL1820 Ready history and replay them from rest on the current simulated arm. Rotate the first 18 preparation histories by movement and setup. Keep the original active measurement series unchanged. The independent preparation and test each start settled at relative zero. Verify all six active movements per history against CL1849, including early errors when preparation is erased. For the 72 [CL1840](../cl1840_kernel_recall/README.md) development films, use each actual recorded preparation and ordinary movement. Three inactive offers supply no scored motion. These simulations include earlier bounce practice in their action trajectories.

Use 59 changes bracketed by 60 samples. Under each learned response, convolve the command changes with the response and accumulate the predicted encoder movement. Compare to measured displacement from the start through eight further reads after the last command change, capped at available observations. Use .75 times the sum of log(1 + squared error/4) per joint as a cost. This discounts correlated observations. Reweight each of the population, recent and history distributions separately by relative likelihood. Infer the three mixing weights from joint evidence using a product across axes. Continue learning from the actual movement. The independent comparison updates each distribution but keeps the original mixing weights. Wrong preparation uses the same commands on the other synthetic arm, or the next history's own preparation on the films where commands can also differ.

## Results

First five available predictions of displacement two reads ahead. Mean absolute error in encoder counts. Familiar combines repeats and restorations. Erased omits only the preparation. Single conditions only the population on the current preparation before learning online. Latest can recall the most recent movement. Generic starts from the same varied bodies as Full with generic movement practice.

| Panel and window | n | Full | Erased | Single | Latest | Independent | Wrong | Narrow | Generic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Separate first | 18 | .541 | .918 | .541 | .541 | .541 | 1.268 | 1.141 | .546 |
| Separate change | 18 | 1.185 | 2.344 | 1.044 | 1.185 | 1.497 | 2.835 | 2.171 | 1.178 |
| Separate return | 18 | .595 | 1.002 | .631 | .798 | .700 | 1.316 | 1.104 | .595 |
| Separate repeats | 18 groups | .541 | .807 | .923 | .537 | .608 | 1.658 | 1.895 | .543 |
| Original familiar | 31 | .911 | 1.391 | 1.741 | 1.116 | 1.157 | 2.264 | 3.942 | .918 |
| Original first B | 8 | 2.735 | 3.051 | 2.174 | 2.729 | 2.795 | 3.545 | 4.208 | 2.750 |
| Varied familiar | 11 | .904 | 1.242 | 1.295 | 1.191 | 1.032 | 1.622 | 3.937 | .861 |
| Varied first B | 5 | 1.830 | 1.816 | 1.375 | 1.834 | 1.687 | 2.340 | 3.148 | 1.820 |

On the synthetic switch, the mean population weight rose to .805. On return, the history weight reached .781. Omitting any one pair still gave at least 1.071 / .324 count benefit from preparation on the switch / return. On return the benefit over latest survived at .152 counts but the comparison with single reversed under one omission. First-read errors on the switch were .951 prepared vs 2.036 unprepared and .834 single. Generic practice stayed competitive.

**The bounce screen failed.** The older updating Ready predictor in CL1840 scored 2.116 / 1.673 on original / varied familiar movements and 2.080 / 1.910 on first B. Its matched active recall scored .775 / .835 and 2.283 / 1.748 respectively. First use of the new method beat the original Ready estimate 1.717 vs 2.202 and 1.269 vs 1.632. Original first B regressed, with only .308 average weight on the population. Some varied switches change only the ball. Keep the bounce actor unchanged. [CL1851](../cl1851_body_tracking/README.md) asks the narrower question of whether this approach can control joint tracking.

The earlier public Desk CSV lacks these preparation readings. No real-arm calibration result, new ball play, deployment change or claim that the specific table movements were essential.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/ready_posterior.py) · [Tests](../../tests/test_ready_posterior.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.ready_posterior_score
.venv/bin/python -m scripts.continual.ready_posterior_plot --record
.venv/bin/python -m pytest -q tests/test_ready_posterior.py
```
