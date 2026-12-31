# CL2107 · Wait for the ball to rebound, then learn the stroke

**The stroke was useful in practice, but often started an impact too late at the desk.** No hardware changes. [CL2106](../cl2106_wrist_entry/README.md) started from a descent. Here the arm stays still through a falling and a subsequent rising optical secant near the paddle. Only later strikes with upward paddle speed above 50 mm/s and simultaneous ball rise and separation of at least 45 mm earn credit.

### Does training a later start help?

Learned 48 bounded rate-feedback coefficients by population search over 400 generations in varying bodies. During this practice, a nine-coefficient filter learns from the last issued rates and the apparent movement of the blade. No backpropagation. [Public cross-check](checks.json) across four memory conditions with zero and random weights, 4,287 active exchanges and three flight thresholds. An initial mismatch in an integer braking limit was traced to the multiplication order of the optical steering terms in the simulator. Matching the public readout resolved it before training, without changing the old sources.

[New installations](screen.json), six attempts in each of 384 simulated setups. Simplified image model. 2,269 starts in all conditions, including zeroes from missed cues in the denominator.

| Feedback on the same optical turn | Openings | Pairs | Triples | Pairs on 1,152 flexible-tool offers |
|---|---:|---:|---:|---:|
| Earlier cold CL2039 | 833 | 253 | 76 | 127 |
| CL2096 residual trained during descent | 1,051 | 346 | 105 | 174 |
| Trained after upturn, tool estimate frozen | 1,159 | 368 | 90 | 181 |
| Reset estimate at each drop | 1,158 | 369 | 93 | 182 |
| Carry estimate with reversed influence | 1,149 | 347 | 79 | 175 |
| Carry estimate normally | 1,165 | 371 | 90 | 180 |

Eight pairs gained, six displaced vs resetting. Removing the best room leaves one extra pair. On flexible tools, three gained and five displaced. Acquisition improved the first two returns, while online contribution was small and mixed. The earlier residual scored more triples.

### What reached the reconstructed desk?

Fixed neutral posture. Eight repeated historical drops under each of eight models. The prior curve association now also learns on completed attempts in every row except both frozen. Powered openings / pairs. No triples.

| Player | Ordinary | Extra 160 mm |
|---|---:|---:|
| Earlier CL2039 with upturn | 32 / 1 | 11 / 0 |
| New frozen both | 28 / 1 | 13 / 2 |
| New tool estimate frozen | 30 / 1 | 13 / 0 |
| New updating both | 31 / 1 | 13 / 1 |
| CL2106 earlier start | 42 / 3 | 28 / 9 |

All 64 ordinary attempts started after the first impact, a median 141 ms before the second. On the higher drops 50 activated. Only 13 before the second impact. **All 13 scored an opening**. The median lead among the 50 was negative 101 ms. At 50 mm the acquired online player had 13 openings and zero pairs at +160 mm, 25 and one at the original height. Mean measured normalized jerk was 449 and 623 respectively. The score target for broad rendering failed. 30,720 public commands verified. Study counters total 243.50 CPU seconds, excluding debugging and initialization overhead.

The separate [rendered negative check](HAND.md) activated on all 16 free releases after first contact, no still or lowering-and-braking examples, but eight of 16 descents followed by rises with closed fingers. The detector cannot authorize movement. Recover earlier incoming motion across identity gaps and test the impulse hypothesis.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rebound_practice107.py) · [Tests](../../tests/test_rebound_practice107.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rebound_practice107_train verify
taskset -c 0 .venv/bin/python -m scripts.continual.rebound_practice107_train fit
taskset -c 0 .venv/bin/python -m scripts.continual.rebound_practice107_screen
taskset -c 0 .venv/bin/python -m scripts.continual.rebound_practice107_panel 160 0
taskset -c 0 .venv/bin/python -m scripts.continual.rebound_practice107_hand
taskset -c 0 .venv/bin/python -m scripts.continual.rebound_practice107_score
.venv/bin/python -m pytest -q tests/test_rebound_practice107.py
```
