# Eight new starts against a rapidly changing physical partner

**Keep the incumbent.** The [TT1460 sweep](../tt1460_swept_face/README.md) reduced the median from 2 to 1. On all five activations the prior commands and public histories matched through the decision. The sweep lost the right opening in slot 1, preserved two wins and left two faults unresolved. The [earlier transfer test](../tt1461_sweep_transfer/README.md) also lost ground.

| Actual responses | Incumbent | Sweep |
|---|---:|---:|
| Complete streaks | 4, 2, 2, 2, 1, 1, 1, 2 | 4, 0, 3, 1, 1, 1, 1, 2 |
| Arm awards | 15 | 13 |
| Physical replies to legal shots | 14/15 | 13/13 |
| Opening returns | 9/9 | 7/8 |
| Arm returns on multiple changes | 6/14 | 6/13 |
| On successive multiple changes | 2/6 | 3/6 |
| On opposite wings | 1/5 | 0/3 |
| On large lateral shifts | 3/9 | 3/8 |
| On height changes | 3/7 | 4/10 |
| On pace changes | 3/7 | 4/7 |
| On angle changes | 2/8 | 2/8 |
| On depth changes | 4/9 | 4/9 |
| Median time between opponent contacts | 1.69 s | 1.66 s |
| Median bounce to arm touch | 183 ms | 225 ms |
| Verified commands | 2,556 | 2,252 |

The [TT1366 partner](../tt1366_spin_games/README.md) answered through physical contact. Every delivered reply after an opening changed at least two of lateral position by 24 cm, height by 12 cm, longitudinal speed by 0.90 m/s, angle by 15° or bounce depth by 25 cm. Categories overlap. All used the first selected sector. Eleven and nine were brush strokes respectively, the remainder ordinary, with zero brush fallbacks on delivered replies. The one opponent failure preserved the incumbent's streak and the replacement serve received no credit. All streaks ended on arm failures. Later opportunities differ once either player's action changes.

Both roles began at the TT994 prior endpoint. Ordinary learning continued independently across eight newly assigned starts. The sweep used parameter set 5 fitted on all 31 earlier TT1430 fast wings. At a fast side onset and valid inbound image eight controls later, it replaced the remaining motor commands. No lookahead, re-ranking or teacher feedback in play. The prior lost credit for the displaced finish. This is a small practice comparison. The physical reply target failed on the incumbent. Neither run meets the broad objective.

## Verification

Both original runs wrote the complete games and passed public command checks. The in-process witness then rejected a second installation of the far drive in the active worker. [TT1452](../../scripts/experimental/tt1452_sweep_audit.py) ran the original witness in a fresh interpreter, matching full commands, events, contacts, placements and scoring on the same tapes. Reproduce with the saved protocol and separate workers from the repository root.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
.venv/bin/python -m scripts.experimental.tt1472_sweep_reproduction prior 0
.venv/bin/python -m scripts.experimental.tt1472_sweep_reproduction fixed 3
.venv/bin/python -m scripts.experimental.tt1452_sweep_audit
```

[Enrollment](protocol.json) · [Results](summary.json) · [Controller](../../scripts/experimental/tt1451_sweep_games.py) · [Prior replay](replay/prior.json) · [Sweep replay](replay/fixed.json)
