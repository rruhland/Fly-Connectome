# CL1725 · A small Ready adjustment changed the next flight consistently

All 22 readable paired first flights changed drift in the same direction. A one-degree increase in the wrist estimate moved the observed first arc by **−40.1 mm/s** on average after trimming. Across four setups the individual estimates were −39.9, −37.1, −39.6 and −39.7. Leaving one setup out gave −39.1 to −40.8 mm/s per degree. Transfer the first value to [an online calibration test](../cl1726_adaptive_level/README.md).

[Protocol](PROTOCOL.md) · [Flight measurement](../../scripts/continual/preparation_arc.py) · [Simulation](../../scripts/continual/preparation_effect.py) · [Independent checks](../../scripts/continual/preparation_effect_score.py) · [Results](results.json) · [Tests](../../tests/test_preparation_arc.py)

Replay the [CL1709 roster](../cl1709_plant_switch/README.md) with new images throughout. Apply a constant +1.2 or −1.2 degree intervention to the input estimate for each entire history. The existing reference function converts it to a bounded joint request with the opposite sign. Average summed pitch targets were −1.077° and +1.307° across drops. Actual motion still depends on joint gain, lag, disturbance, camera and the user's simulated mount. The estimate refers to the requested input, including any later effects on the history.

The observer segments the arcs using public vertical speed. Take the longest pair of observations at approximately equal height on ascent and descent, interpolating the return point where possible. Use at least 96 ms of baseline and interrupt on gaps over 115 ms. Divide the difference in apparent horizontal speeds by the 2.4° difference in requested correction. Remove one eighth rounded down at each tail before averaging. No hidden angle, contact or simulator output enters this measurement.

The second arc had 19 readable pairs. All signed changes also agreed there with a trimmed average of −57.6 mm/s per degree. Larger selection effects are possible because there must be a visible second flight. The positive and negative interventions earned 26 and 33 total powers at 45 mm, 25 and 32 at 50 mm. These practice interventions begin on the first offer, unlike the online comparison. All eight holds stayed inactive.

All 4,200 reads were reissued. On 170933 under the negative shift the standard player moved one encoder count on each pitch axis one read before the first opening forecast. The CL1705 independent reconstruction assumed those events were simultaneous. The supplementary check verifies bounds on this legacy movement, reconstructs the subsequent learned rates, and keeps the complete ordinary replay and actuator checks. No evaluator changes to logged contacts or awards.

### Reproduction

Start in a clean checkout with this study's generated outputs absent. Use Python 3, OpenCV, Node, C++ and EGL in the repository environment. Keep one numerical thread per worker.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
for g in 0 1 2 3
do
  .venv/bin/python -m scripts.continual.preparation_effect "$g" positive
  .venv/bin/python -m scripts.continual.preparation_effect "$g" negative
  .venv/bin/python -m scripts.continual.preparation_effect_score "$g"
done
.venv/bin/python -m scripts.continual.preparation_effect_score
.venv/bin/python -m pytest -q tests/test_preparation_arc.py
```

298.49 CPU seconds including final verification. The initial verification pass used roughly another minute. Timing receipts affect hashes.
