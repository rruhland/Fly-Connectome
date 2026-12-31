# How closely can the simulated paddle reproduce prior Desk 65 motion?

**The measured-arm replay can reproduce much of the lateral drift. The cause is still ambiguous.** Drive the [responsive desk](../cl1953_field_court/README.md) with encoder trajectories from the [eight shared activations](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65). Initialize the incoming ball from three side marks. Use no later corrections. Receiving one interval at a time reproduced the batch playback for the shortlisted cases. This is one way of grounding a simulation in what the real arm actually did.

Of 4,099 hypotheses, #553 ranked first on recordings 51–54. It matched the two lows and both projected coordinates within the declared tolerances on three of these four and three of 55–58. Its median signed displacement over all eight was +2.16 held radii compared with +2.41 observed. The nominal model gave −.56. Scoring uses mean absolute errors in held radii and in milliseconds on 55–58 below.

| Hypothesis | Joint matches | Horizontal | Vertical | First low | Second low | Cost |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | 1/4 | 1.369 | .667 | 8.6 | 28.0 | 1.468 |
| Previous tilt | 2/4 | .652 | .612 | 8.5 | 24.6 | 1.046 |
| Previous spin | 2/4 | .588 | .664 | 8.6 | 26.7 | 1.067 |
| Selected #553 | 3/4 | .421 | .690 | 11.0 | 34.2 | 1.121 |
| Alternative #2960 | 3/4 | .484 | .555 | 9.3 | 29.6 | 1.007 |

The selected model improves over nominal in composite cost and matches. Both earlier alternatives have lower later cost. #553 uses 35 ms optical age, a scale factor of .87 at the search boundary, 6.12° effective tilt, +1.12 rad/s spin and speed-dependent damping. #2960 uses 45 ms, .93, .40°, −25.19 rad/s and constant restitution. The fitted parameters describe competing explanations. **Do not change a physical angle or timing setting from these results.** Desk 65 is reused development data. Optical lows are approximate, the recovered descent can use marks after activation and the paddle trajectory is externally supplied. No prediction of how it will respond to new commands follows from this experiment.

Carry all eight [preselected configurations](selection.json) into simulation without selecting on the later four results. The [numeric archive](fit.npz) stores all settings, incoming estimates and costs. Scored CPU cost 4.04 seconds.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/desk_fit48.py) · [Tests](../../tests/test_desk_fit48.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.desk_fit48
taskset -c 0 .venv/bin/python -m scripts.continual.desk_fit48_check
.venv/bin/python -m pytest -q tests/test_desk_fit48.py
```
