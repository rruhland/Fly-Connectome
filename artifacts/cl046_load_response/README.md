# CL046 · Small stroke changes under load

[Protocol](PROTOCOL.md) · [Native trials](../../scripts/continual/load_response.py) · [Scoring](../../scripts/continual/load_score.py) · [Individual restored and displaced returns](results.json)

On the stand with an 85 g racket, subtracting .03 radians from wrist pitch restored four reliable rapid returns without displacing any. Delaying the stroke by 4.17 ms gained four and lost one. The delay had a small cost on the 115 g setup, making the stand eligible for the planned calibration screen.

These archived starts use the same public TT2051 readout as [CL045](../cl045_payload/README.md). All five actions were evaluated from the same physical onset. Each cell gives legal returns / legal through both ±1 mm shifts. The last column counts a shot once when any action succeeds, as a diagnostic upper bound. The rapid sample contains 61 approaches and TT2052 has 142. Counts across loads are dependent.

| Fixture and panel | Original movement | Wrist +.03 | Wrist −.03 | Earlier | Later | Any |
|---|---:|---:|---:|---:|---:|---:|
| Clamp 115 g rapid | 16 / 10 | 15 / 11 | 15 / 10 | 15 / 11 | 16 / 10 | 17 / 12 |
| Clamp 160 g rapid | 12 / 5 | 14 / 8 | 12 / 6 | 10 / 4 | 11 / 6 | 19 / 10 |
| Clamp 115 g TT2052 | 84 / 69 | 87 / 71 | 82 / 67 | 83 / 69 | 88 / 66 | 91 / 75 |
| Clamp 160 g TT2052 | 61 / 45 | 72 / 50 | 58 / 40 | 72 / 47 | 59 / 41 | 81 / 55 |
| Stand 115 g rapid | 38 / 35 | 37 / 31 | 38 / 35 | 37 / 31 | 38 / 34 | 39 / 36 |
| Stand 85 g rapid | 35 / 28 | 34 / 26 | 38 / 32 | 35 / 29 | 37 / 31 | 41 / 36 |
| Stand 115 g TT2052 | 84 / 67 | 81 / 60 | 84 / 68 | 78 / 59 | 88 / 66 | 98 / 80 |
| Stand 85 g TT2052 | 73 / 43 | 68 / 37 | 76 / 52 | 70 / 44 | 75 / 48 | 87 / 61 |

On heavy clamp, positive wrist gained three paired rapid returns and lost zero. It gained six on TT2052 and lost one. The change also helped at 115 g. Similarly, negative wrist on the light stand gained thirteen and lost four on TT2052 while equaling or improving paired totals at 115 g. Neither correction justified switching by load. Delaying on the light stand gained seven and lost two on TT2052 while costing one paired return on each 115 g panel. This alone met the informed rule.

## Transferring the most successful practice action

Choose on nominal TT2052 awards only, then sum both loads on rapid. On the clamp, separate preferences (later, positive) with known load scored 30 / 18 vs shared positive 29 / 19 and original 28 / 15. On the stand, separate preferences (later, negative) scored 76 / 66 vs shared later 75 / 65 and original 73 / 63. Both missed the three-paired-win advantage over both controls. [CL047](../cl047_load_memory/README.md) tests the stand without supplying the live load identity.

Reissued original nominal commands matched earlier labels and encoder samples. Original stress trials came from CL045. The additional 7,306 trials cost 201.71 CPU seconds. These are isolated simulated shots.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional regeneration of native trials
# for i in 0 1 2 3; do taskset -c "$i" .venv/bin/python -m scripts.continual.load_response "$i" & done
# wait
.venv/bin/python -m scripts.continual.load_score
.venv/bin/python -m pytest -q tests/test_load_response.py
```
