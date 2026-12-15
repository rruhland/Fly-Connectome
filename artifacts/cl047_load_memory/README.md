# CL047 · Can the arm recognize a familiar racket from its own movements?

[Protocol](PROTOCOL.md) · [Implementation](../../scripts/continual/load_memory.py) · [All choices and outcomes](results.json) · [Native source](../cl046_load_response/README.md)

**Stop this method.** Carrying memory through unannounced switches yielded the same total as resetting each launch. Even supplying the actual practice-session identity to choose between learned preferences scored below the best constant in hindsight. Knowing the load would still leave the problem of choosing the right movement for each arrival.

The learner practiced five actions on 142 TT2052 approaches with each of two simulated rackets on the stand. It learned to distinguish the two sessions from quantized encoder and reference histories and chose each session's most rewarded movement. During rapid replay it updated a running estimate only after each chosen movement using the first eight joint readings and the actual legal bit. The paired score additionally requires both ±1 mm perturbations to succeed and is invisible to the learner. The 61 rapid inputs share no launch ID or prefix with practice. Each input occurs in both orders with opposite loads. This is one development panel with dependent orders.

| Policy | 115 → 85 → 115 g paired | 85 → 115 → 85 g paired | Total legal / paired |
|---|---:|---:|---:|
| Carry | 31 | 34 | 75 / 65 |
| Pooled (always later) | 30 | 35 | 75 / 65 |
| Reset each launch | 31 | 34 | 75 / 65 |
| Wins only | 30 | 35 | 75 / 65 |
| Faults only | 33 | 34 | 76 / 67 |
| Encoder only | 30 | 35 | 75 / 65 |
| Award only | 31 | 34 | 76 / 65 |
| Session supplied | 32 | 34 | 76 / 66 |
| Cold greedy and unchanged | 29 | 34 | 73 / 63 |
| Wrist +.03 | 29 | 28 | 71 / 57 |
| Wrist −.03 | 33 | 34 | 76 / 67 |
| Earlier | 30 | 30 | 72 / 60 |

The aggregate ceiling of either learned preference on each individual input is 70 paired returns, exactly the required advantage of three over 67. Carry gained two paired wins over pooled and lost one on the first order, then lost one on the second. Against constant negative wrist it gained one and lost three overall. Fault-only updates tied that constant. Pre-action carried evidence had the correct sign 29/60 and 28/60 excluding one neutral start per order. An isolated encoder reading sequence classified 32/61 and 31/61 correctly after the swing.

| Carry by block | First paired | First five paired | Remaining paired |
|---|---:|---:|---:|
| Original first | 1 | 3 | 7/12 |
| Light second | 0 | 2 | 11/24 |
| Original revisit | 1 | 2 | 6/10 |
| Light first | 1 | 3 | 5/12 |
| Original second | 1 | 3 | 14/24 |
| Light revisit | 1 | 3 | 6/10 |

Revisits totaled 17 paired versus pooled 16. Arrival difficulty varies across blocks, so raw changes within an order cannot establish retention. No new native simulations or complete rallies were used. Rescoring including input validation took 0.12 CPU seconds. Tests perturb current and future observations, unplayed actions and hidden stress scores.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.load_memory
.venv/bin/python -m pytest -q tests/test_load_memory.py
```
