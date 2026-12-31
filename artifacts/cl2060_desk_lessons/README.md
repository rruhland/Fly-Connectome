# CL2060 · Can the arm learn extra bounces from mechanical practice?

**Stop this version.** More first successes did not translate into more sustained play. On 144 previously unseen offers the trained feedback opened 66 times versus 63 for its starting motor. It lost two pairs and one triple overall. The same acquired movement with memory held fixed earned more pairs than the updating learner.

[Acquisition plan](ACQUIRE.md) · [Training records](fit.json) · [Public pilot replays](pilot.json.gz)

Start with the [CL2039 movement](../cl2039_response_rate/README.md). Practice on 24 synthetic setups with six independent offers per setup. A privileged offline teacher searches three signed movement corrections that must tolerate early, nominal and late positive response. Of 143 activations, 60 improved the mechanical target. Replaying the actual feedback and expiry rules kept 49 improved demonstrations. Fit a three-rate correction from 5,144 examples of current and recent public observations plus prior experience using 256 fixed random features and regularized least squares. Anchor to previously acquired controls on their own observations. No teacher timeline or hidden parameters in the tested player.

Another 24 installations, six offers each, include delays, changing effective response, tool flex, spin and tilt. Cameras use synthetic projected marks with responsive occlusion and stopping. Keep all waits. The main score requires powered contacts and 45 mm rise plus clearance above the moving blade. Each row starts from the same prior. The masked fit removes material history from the new rate map, preserving the earlier feedback loop.

| Player | First success | Two | Three | Two at 50 mm |
|---|---:|---:|---:|---:|
| Earlier, updating | 63 | 19 | 3 | 15 |
| Earlier, frozen | 62 | 18 | 3 | 16 |
| Trained, updating | 66 | 17 | 2 | 11 |
| Trained, frozen | 64 | 19 | 3 | 15 |
| First update only | 68 | 14 | 2 | 11 |
| Masked fit | 67 | 16 | 0 | 13 |
| Reversed context | 62 | 16 | 1 | 15 |

On first attempts the trained arm opened 10/24 versus 8/24, with two pairs versus three. Measured normalized jerk averaged 368 versus 409 on this panel. Exact chronological replay checked public decisions and memory for 60,480 reads including repeats, 909 distinct traces. The score criterion failed. Do not spend a second panel or claim physical readiness. A per-read average of demonstration actions can lose the timing needed for repeated contacts. Test sustained control directly under changing optics and physics.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/desk_lessons60.py) · [Tests](../../tests/test_desk_lessons60.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.desk_lessons60_bank start
taskset -c 0 .venv/bin/python -m scripts.continual.desk_lessons60_bank teach
taskset -c 0 .venv/bin/python -m scripts.continual.desk_lessons60_learn
taskset -c 0 .venv/bin/python -m scripts.continual.desk_lessons60_panel pilot
taskset -c 0 .venv/bin/python -m scripts.continual.desk_lessons60_score
.venv/bin/python -m pytest -q tests/test_desk_lessons60.py
```
