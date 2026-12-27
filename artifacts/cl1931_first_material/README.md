# CL1931 · The early lift survives responsive camera feedback

**Five of twelve weak openings, up from one.** The same twelve ordinary openings survived, but all three ordinary pairs disappeared. Ready calibration with the learned [CL1926](../cl1926_impact_coverage/README.md) broad motor made 17 total powers against 16 with rehearsal, and 15 vs 10 at 50 mm under every timing perturbation. The earlier history is a poor guide to a new ball when it changes often.

[Public direct rates](../../scripts/continual/first_material.cjs) · [Chronological scoring](../../scripts/continual/first_material_score.py) · [Chosen observations](history.json.gz)

Render the broad motor on the 24 earlier [CL1909](../cl1909_motion_return/README.md) starts, including the inactive soft release. Both no-release checks stayed inactive. The old rehearsal records provide the matching alternative. Verify equal observations until first different action, reissue all commands with feedback, check contacts independently and grade the 13 timing variants within ±10 ms. All 24 broad nominal counts agree individually with the fixed-camera CL1926 reissue. This is confirmation under responsive optics on the *same* releases.

| Movement or choice | Soft / ordinary powers | Openings / pairs | 45 / 50 mm floors | Measured / issued rapid turns | Speed °/s | Jerk per speed | Tail ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rehearsal | 1 / 15 | 13 / 3 | 13 / 10 | 10 / 8 | 19.82 | 454 | .415 |
| Broad | 5 / 12 | 17 / 0 | 15 / 15 | 6 / 5 | 20.77 | 429 | .453 |
| Latest | 4 / 12 | 16 / 0 | 13 / 12 | 8 / 3 | 20.37 | 437 | .466 |
| Half decay | 4 / 12 | 16 / 0 | 14 / 13 | 8 / 3 | 20.42 | 438 | .509 |
| Reversed | 2 / 14 | 14 / 2 | 15 / 13 | 6 / 10 | 20.47 | 441 | .432 |
| Current true material | 5 / 15 | 17 / 3 | 16 / 13 | 10 / 9 | 20.36 | 440 | .405 |

Using the first visible rebound of each chosen movement, start with broad and prefer rehearsal at or above .58 for the next release. Four setups with switches on drops three and five. Across each fixed movement the low was readable on 22 of 24. The three earlier pairs were at 190901, 190905 and 190921. All three occur on the first offer, restoration or change, when there is no useful current material evidence at the start of preparation. The latest rule recovered none of them. Mean and first frozen policies earned 15 and 16 powers. Neither the first drop nor hidden changes can be solved reliably by carrying the previous coefficient.

The new motor's measured rapid turns and normalized jerk were lower overall at 4.8% greater speed. Travel over 500 ms after expiry increased. One setup lost a power relative to rehearsal. Broad's openings are the effect of simulated practice across response levels. Freezing after Ready in the earlier mechanical screen also produced five soft openings. No online memory or physical gain established.

## What if the same ball stays on the paddle?

[Post hoc sensitivity plan](ORDER.md) · [Order audit](../../scripts/continual/first_material_order.py) · [Results](ordering.json)

Use each of the same 24 offers once in each schedule. Run the same selection code and update only on chosen outcomes. Within each setup, group together drops with the same ball. Test restarting the learner between groups and changing once in each direction. Keep the original order within each group, then test all permutations of each group, 48 orders per setup. Also try all 720 orders per setup with no grouping. The regulator still has no access to the schedule or physics. The experiment changes ordering of independent Ready starts and does not model residual motion or body learning across starts.

| Schedule | Latest, original relative order | Latest, mean across orders | Range | First estimate frozen, mean |
|---|---:|---:|---:|---:|
| Same material, reset between groups | 18 | 19 | 18–20 | 19 |
| Soft then ordinary | 18 | 19 | 18–20 | 17 |
| Ordinary then soft | 18 | 17.50 | 15–20 | 14 |
| Unrestricted | 16 | 16.17 | 13–20 | 16.17 |

Compared with 17 broad and 16 rehearsal, a single prior observation helps most when it remains valid for several drops. On stable balls freezing the first usable estimate ties subsequent updating. The unannounced change favors updating most in the softer-to-ordinary direction. These are sensitivity bounds on the same four setups. A fresh same-ball series with varied arm or camera changes would test practical transfer.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/first_material.py) · [Tests](../../tests/test_first_material.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.first_material generate 0 26
.venv/bin/python -m scripts.continual.first_material verify 0 26
.venv/bin/python -m scripts.continual.first_material_score
.venv/bin/python -m scripts.continual.first_material_order
.venv/bin/python -m pytest -q tests/test_first_material.py
```
