# CL064 · The lateral drive failed in continuous stand play

[Protocol](PROTOCOL.md) · [Live player](../../scripts/continual/live_wing.py) · [Checks](../../scripts/continual/live_wing_score.py) · [Scores and all triggered approaches](results.json) · [Tests](../../tests/test_live_wing.py)

**Stop this movement rule.** Twelve matched complete historical TT2290 starts on the fixed CL048 stand produced the same scores for the original TT2051 player and the separate high lateral drive. The scores were 1, 2, 0, 1, 2, 1, 1, 2, 4, 1, 3, 2. Median 1.5, total 20, one immediate failure. TT2260 returned 20/20 legal shots per role. Opponent and launch streams overlap and cannot count as 40 independent opportunities.

The diagnostic challenger used the secondary CL063 nearest complete movement. Excluding the entire deck left 65 practiced drives. The player used only the public optical trigger, reflected forecast and reference positions. Both variants retained TT2051 on openings. The alternative changed four strokes across the twelve games, at launch 7194 leg 1, 5441 leg 2, 5403 leg 2 and 6116 leg 1. The two players had identical command prefixes and first optical packets up to these changes. Neither returned any of those four. Original made contact once on them. The alternative made none.

| Both players | Returned / offered |
|---|---:|
| Opening | 11 / 12 |
| Earned | 9 / 20 |
| Bounce depth ≥ 1.10 m | 7 / 8 |
| Shallower | 2 / 12 |
| Public forecast above 1.04 m | 2 / 10 |
| Other earned shots | 7 / 10 |
| Multiple consecutive changes measured at the bounce | 4 / 13 |
| Repeated multiple changes | 2 / 3 |
| Spin changes | 6 / 11 |

The opponent requested twelve regular, seven depth and one arc shot. The eight special requests had preview evidence and all 20 delivered replies used selected index zero. The depth and arc reach estimates belong to the earlier clamp. They do not establish loaded stand reach. The bounce analysis includes all twenty earned balls. The older y = −1.10 m receive-line audit has fourteen missing transitions and should not be used for overall variation. The small count of physical replies cannot establish a 99% rate.

Recounted all 24 streams under TT462, including the rule preserving score through opponent misses. Each ended in arm failure. Regenerated the first up to 32 direct commands in every active window, 912 command vectors per player. Checked that the carried state matched at every start and remained unchanged. This was a frozen movement comparison, no online gain or qualification. Recorded game CPU 54.64 and 55.48 seconds, excluding setup. No hardware trials.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# For new game logs only, use a clean output directory with the protocol
# .venv/bin/python -m scripts.continual.live_wing original
# .venv/bin/python -m scripts.continual.live_wing nearest
.venv/bin/python -m scripts.continual.live_wing_score
.venv/bin/python -m pytest -q tests/test_live_wing.py
```
