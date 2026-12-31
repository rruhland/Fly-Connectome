# The same first rebound can hide two different control problems

**The second impact is a key measurement.** In 27 active simulations with speed-dependent material, hold the first collision and departure fixed. Freeze the effective material at that first impact, preserving the radial recoil. On the same [teacher movements](../cl2057_desk_authority/README.md) nominal pairs fell from 15 to six and triples from 11 to one. Also freezing the radial dependence gave seven pairs and one triple. On the earlier learned player's tapes the corresponding pair counts were eight, two and four. The constant-material half of the experiment was invariant to these freezes.

| Nominal simulation, same feedback windows and references | Openings | Pairs | Triples | Fours |
|---|---:|---:|---:|---:|
| Three-response teacher in speed-dependent setups | 27 | 15 | 11 | 3 |
| Same first response, constant material | 25 | 6 | 1 | 0 |
| Same first response, constant effective ratio | 26 | 7 | 1 | 0 |
| Substitute only the other tool's flex modes | 26 | 7 | 0 | 0 |
| Substitute only the other contact law | 17 | 2 | 0 | 0 |
| Substitute only the other starting spin | 23 | 11 | 8 | 2 |
| Substitute only the other face inclination | 27 | 16 | 7 | 2 |

The first two substitutions use one matched ratio per simulated movement. Each reproduces all first collision records to 1e−12, and timing, location radius, lift, ball height and closing speed at the next collision where present. The effective second ratio changed by a median −.061 for the first substitution. Actual photos and forecasts could be much less precise. Even a perfect measurement of one drop's first rebound cannot identify the conditional response by itself.

The remaining substitutions pair the first four and second four CL2048 models in their preassigned order. They can change the opening. All 32 combinations of two flex modes as a unit, normal law, friction, spin and tilt are in [the replay archive](responses.json.gz). The body change consists of the simulated flex oscillators, keeping the arm geometry and measured joint path fixed. Marginal pair effects in the speed-dependent half averaged −9.75 for replacing the contact law and −4.5 for changing the flex modes across the other parameter choices. Starting in the constant half, the opposite changes averaged +6.25 and +5.75. On those 27 cases the original joint teacher gave zero pairs. Swapping the contact law alone or the flex modes alone gave only one each.

Use multiple speeds and later visible turns to train and evaluate memory. The two halves are previous simulated hypotheses on the same user's eight historical inputs. No physical material, mode, diagnosis or hardware authorization follows from these interventions. All ten originally inactive offers remain failures and excluded from changed-motion comparisons. CPU cost 2.54 seconds.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/desk_law58.py) · [Tests](../../tests/test_desk_law58.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.desk_law58
.venv/bin/python -m pytest -q tests/test_desk_law58.py
```
