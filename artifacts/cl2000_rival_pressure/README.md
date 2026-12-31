# CL2000 · Change the next opponent reply by learning a firmer wide swing

**Both medians rose on the 48 development games.** The [predeclared test](RALLY.md) also requires a positive gain on each roster after removing its largest single improvement. It failed on the earlier 24. The paddle intersected the table in seven games. Keep this as a practice result. Do not spend a fresh qualifying roster on this player.

| Complete games with learning | Median | Total | Past 2 | ≥10 | Immediate failures | Total before first overlap | Median before first overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Earlier settle](../cl1987_rival_settle/README.md) | 7 | 181 | 20 | 8 | 0 | 161 | 4 |
| Earlier pressure | 8 | 194 | 20 | 9 | 0 | 186 | 8 |
| [Next settle](../cl1993_rival_confirm/README.md) | 5 | 139 | 19 | 4 | 1 | 139 | 5 |
| Next pressure | 6.5 | 197 | 20 | 7 | 1 | 179 | 6.5 |

On earlier games, nine longer and six shorter gave +13, or −3 after removing the largest gain. On next, eight longer and six shorter gave +58, or +36 with the same exclusion. Medians conceal some difficult starts. Both first quartiles were 3.75, with no 30. The higher group medians remain intact even if each score freezes at the first overlap. The worst intersection in five earlier games was 11.79 mm and in two next games 9.74 mm. Continue the [separate clearance test](../cl1999_rival_clearance/README.md).

At the **first different command per game** all 38 changes occurred after the incoming cue. Five changes first appeared in ordinary returns after a different optical lesson had been carried from the preceding games. No change directly saved or displaced a nominal point. When the altered shot was legal in both, the very next return improved five times and never worsened on the earlier roster, and improved three times and worsened twice on the next. Both players otherwise succeeded 22 times and both failed once. There were no missing continuations in these pairs. The aggregate game difference includes all subsequent changes and cannot be attributed to these immediate effects alone. The applied movement direction is learned before the games. Both controllers share the online optical learner.

## What changed

Fit an eleven-dimensional change to joint angles, joint rates and timing using 12,096 [earlier practice variations](../cl1976_rival_lattice/README.md). Penalize directions associated with turning a win into a failure. Regress vulnerability to high, slow departures from the current optical estimate. Scale the intervention by that forecast. Use the existing controller for opening, high, ambiguous and renewed movements. The first proposal lost two of the 39 nominal earlier wins. The [second direction](AIM.md) reduced the cross-court angle after observing near-edge losses. It traded one prior award on the first panel for one new award on the next. It reduced high slow departures from 18 to 8 and 11 to 7. The number legal at nominal and both 1 mm height changes dropped from 64 to 59 across 73 opportunities. This evidence is exploratory.

The opponent replied to 193 of 194 earlier shots and all 197 later shots. Its miss did not reset the score and a replacement serve added zero. Fallbacks were one and two. Follow-up x ranged −.326 to +.430 m earlier and −.427 to +.524 m next. Speeds covered 2.29–5.42 m/s, with 158 and 154 changes in multiple shot properties. Preserve correlations with earlier actions. The largest remaining loss family was wide. Of 113 opportunities there were 109 hits and only 86 legal returns.

Measured rapid turns per second rose 4.72 to 5.03 earlier and fell 4.53 to 4.51 next. Absolute jerk was 1377 vs 1377 and 1357 vs 1341 rad/s³. Jerk per unit speed improved slightly on both. 60 Hz policy p99 including occasional rendering remained close to 60 ms. This is a native simulation with assisted local tracking and an extra public overhead RGB view of the opponent. No comparable view exists on the desk.

All 48 archived action streams, placements, 830 auxiliary images, memory transitions and awards were rechecked. The event witness used the independent stock native court, with a separate 480 Hz shadow. Saved work cost 1605.2 CPU seconds. The cloud interrupted an earlier verification after game 18 (roughly 284 s). It was rerun in full. The first ten saved next games were resumed by reissuing their public histories.

[Earlier native witness](earlier.json) · [Next native witness](next.json) · [Earlier physical checks](clearance-earlier.json) · [Next physical checks](clearance-next.json)

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_pressure.py) · [Tests](../../tests/test_rival_pressure.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_pressure_compare earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_pressure_compare next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_pressure_aim earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_pressure_aim next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_pressure_games next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_pressure_games earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_pressure_games next verify
taskset -c 0 .venv/bin/python -m scripts.continual.rival_pressure_games earlier verify
taskset -c 0 .venv/bin/python -m scripts.continual.rival_pressure_score
.venv/bin/python -m pytest -q tests/test_rival_pressure.py
```
