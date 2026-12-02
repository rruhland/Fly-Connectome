# TT332 · Early preparation can spend the stock stroke’s reference reserve in one tick

On both the real `4083` rescue and the `11066` lost stock return, the first early command put the arm outside the **exact reference** that could still reach the original first-search reference on time. The arm had barely moved, but one stock wrist reference was already moving at its full signed slew, so even a small contrary increment could not be paid back on that branch by the original decision. It remained mechanically possible to preserve much of the first alternative movement. Removing the whole +.0303 rad wrist-flex change would leave 86% of the first residual norm on `4083` and 84% on `11066`. Those are issued reference norms, not demonstrated useful blade motion or a score. [Command projection and rejoin report](results.json)

| Previously observed case | End of first altered step | Original first search | Earliest modeled rejoin if stopping immediately | If stopping at original first search |
| --- | ---: | ---: | ---: | ---: |
| `4083`, geometry rescue | 59 | 72 | 73 | 80 |
| `11066`, lost stock return | 57 | 69 | 70 | 76 |
| `14044`, lost stock return | 57 | 64 | 60 | 69 |
| `12004`, still paid | 57 | 72 | 64 | 79 |
| `12648`, still paid | 61 | 76 | 66 | 80 |

The first `14044` correction itself fits the reference box, but after three changed controls even the joint position/rate model no longer fits the original first-search deadline. Its independently reported optical gain at the first cue was only 12 mm against 13 mm of model disagreement. By contrast, `4083` and `11066` had strong but similar projected progress. Both paid controls also eventually missed their nominal early stock rejoin time, yet still legally returned the ball. On all five cases the nominal position/rate model could still reach the actual stock contact clock if the switch back had happened at the first stock search. That means early exact rejoin is neither necessary for every legal return nor equivalent to keeping the original search branch. [First-cue observational controls](../tt328_continuous_feedback/geometry-cue-diagnostic.json)

The evidence comes from ten **unchanged action-only native prefixes**, each independently checked against the existing physical tape. Recovered actual encoders agree with the optical controller’s saved encoder packets at its changed actions. The reference limit is the installed 0.06933 rad per control tick for the five axes. The joint-state calculation intersects a signed acceleration envelope with attained velocity and terminal-velocity constraints, using the existing independent TT323 calibration. It is an optimistic, decoupled empirical model, not a hardware guarantee. Encoder velocities are frame differences, and the same model can rule out some very short stock-to-stock moves. The report keeps those control rows to prevent overinterpreting the exact modeled joints. The tightest rejoin statements at the first impulse are from the exact issued-reference box alone. The original future stock tape was available to the evaluator but would never be available to a live controller. [Exact replay prefixes](attained-prefixes.json.gz) · [Original scope and input hashes](protocol.json)

There is no useful two-case cutoff to learn. A strict requirement to retain the exact first-search stock reference would reject the original `4083` rescue along with the `11066` loss. A more useful next contrast is to take only a direction that produces positive progress on **both causal optical forecasts beyond their disagreement**, while preserving current saturated stock axes and enough unused signed slew to bound cumulative preparation debt over the next ordinary lease. This is a generic mechanical constraint, not a left/right exception or an imitation label. Eight new, ordinary matched measurements were preassigned independently to make that possible without reusing these outcomes. No new candidate controller has been implemented or physically played. [Prospective assignment and proposed criterion](prospective.json)

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.experimental.tt332_rejoin_diagnostic report
python -m scripts.experimental.tt332_reversible_plan
python -m pytest -q tests/test_tt332_rejoin_diagnostic.py
```
