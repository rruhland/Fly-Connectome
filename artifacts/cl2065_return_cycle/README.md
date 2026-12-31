# CL2065 · An adaptive three-joint movement learned from complete flights

**Better predictions, no consistent improvement in bounces.** After training from scratch, the learner earned 21 pairs on 144 varied offers, equal to its frozen copy and the previous updating player. It had fewer triples than either. On reconstructions of the user's desk it improved on the matched freeze by a single pair. Keep CL2039 for further simulation and investigate the shoulder.

[Practice screen](screen.json) · [Transfer plan](TRANSFER.md) · [Motion question](REACH.md) · [Shoulder and contact measurements](reach.json) · [Training motor](../../scripts/continual/return_cycle65.hpp)

### What learned

A jointly trained recurrent response receives the latest optical gap and speed, their changes, lateral marks, movement of three measured joints, references and previously issued rates. It proposes three rates subject to braking and travel bounds. An adaptive linear predictor learns what height and speed observations will arrive four control reads later. Every available target can train the next prediction regardless of contact outcome. Only the predictor persists between drops. The controller has no contact flag, ideal phase, target stroke, teacher, time since activation or parameter labels. This is a fresh motor with bounce practice. It does not demonstrate transfer from table tennis.

Both untrained populations used 480 rounds of 28 proposals plus the current mean on ten matched three-offer installations, 417,600 simulated offers per condition. Start with easier near-center drops then increase motor, material, optical and launch variation. Use the measured-response court with a cheaper one-camera projection during practice. Test with the earlier paired observation and expiry path, maintaining independent chronological histories. The independent comparison had no predictor during acquisition or evaluation. Unchanged weights with feedback writes disabled isolate the effect of adaptation. All controls respect the simulated 34-count travel limit and 8/4 rate and acceleration limits while active.

### Paired camera test

Each cell is openings / pairs / triples per entire panel, including the one and ten waits respectively. A run starts at the second actual collision. Each powered hit requires upward surface speed over 50 mm/s and simultaneous 45 mm rise and clearance before expiry. No run reached eight.

| Policy | 24 new setups × 6 | Eight desk hypotheses × 8 |
|---|---:|---:|
| Updating | 82 / 21 / 5 | 37 / 5 / 0 |
| Reset between drops | 80 / 20 / 7 | 35 / 4 / 0 |
| Frozen | 80 / 21 / 6 | 33 / 4 / 0 |
| Immediate response without recurrent feedback | 84 / 21 / 6 | 32 / 7 / 0 |
| Independently trained without prediction | 83 / 23 / 6 | 35 / 7 / 0 |
| CL2039 updating | 85 / 21 / 7 | 36 / 7 / 0 |

On the first exposure to each new setup, both the new and earlier players opened 13/24 and reached four pairs. Over all 144 releases, updates gained and lost two pairs relative to frozen. Removing the strongest desk setup erases the one additional pair. For the new arm, mean absolute error in forecasting normalized observed gap fell from .356 to .209 with updates, versus .304 with a reset each drop. Speed error fell from .411 to .315. These measurements reflect the agent's own changing observations, scaled and clipped. Measured rapid turns/s and mean subsequent held travel were 3.89 and 11.73 counts vs 5.11 and 14.61 for CL2039 on the varied panel. On the desk comparison normalized jerk increased 371→401.

### Travel diagnosis

On the desk projections the shoulder was already at the lower command limit on all 53 second and all 15 third encounters reached by the new arm. Of 37 successful second hits, only 15 had a third encounter before expiry. Seven of the ten failed third encounters still had enough upward speed. The ten selected [CL2057 teacher triples](../cl2057_desk_authority/README.md) used the shoulder limit once at the second and never at the third, with median requested positions −30, −10.5 and +1.5 at contacts two through four. The 15 [CL2060](../cl2060_desk_lessons/README.md) robust practice triples also used that limit only twice at the third. This outcome-selected mechanical comparison motivates learning to recover range. It does not show that the shoulder caused the losses.

Tests compared C++ practice rolls to the original actuator, kinematics and flight grading. Python regenerated the discrete controls and learned memory from earlier public observations on the practice screen and on 74,880 paired reads. The paired simulations use projected detections. No sustained advantage qualified for MJPG here. No hardware, approval of movement or real-world safety claim.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/return_cycle65.py) · [Tests](../../tests/test_return_cycle65.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.return_cycle65_fit verify
taskset -c 0 .venv/bin/python -m scripts.continual.return_cycle65_fit carry
taskset -c 0 .venv/bin/python -m scripts.continual.return_cycle65_fit frozen
taskset -c 0 .venv/bin/python -m scripts.continual.return_cycle65_screen
taskset -c 0 .venv/bin/python -m scripts.continual.return_cycle65_live shift
taskset -c 0 .venv/bin/python -m scripts.continual.return_cycle65_live proxy-same
taskset -c 0 .venv/bin/python -m scripts.continual.return_cycle65_score
taskset -c 0 .venv/bin/python -m scripts.continual.return_cycle65_reach
.venv/bin/python -m pytest -q tests/test_return_cycle65.py
```
