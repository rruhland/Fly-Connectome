# CL154 · Preparation and strike both matter

[Protocol](PROTOCOL.md) · [Native trials](../../scripts/continual/stroke_choices.py) · [Recount](../../scripts/continual/stroke_choices_score.py) · [Records](results.json)

Fixed CL151 is the reference. Each other column after CL151 gives the most legal returns possible with hindsight. Paired uses the same motor family throughout. Late keeps CL151 preparation and lets the evaluator pick the strike. Full allows any combination. Stable requires a single combination to win at nominal height and both ±1 mm perturbations at the early cut.

| Roster | TT2051 | CL151 | Paired | Late | Full |
|---|---:|---:|---:|---:|---:|
| Earlier, 67 | 27 | 34 | 40 | 41 | 47 |
| CL140, 36 | 13 | 15 | 20 | 17 | 26 |
| Earlier stable | 19 | 26 | 33 | 35 | 40 |
| CL140 stable | 11 | 13 | 16 | 14 | 21 |

Both rosters passed. Every additional productive combination also displaced earlier wins. Even the full set misses contact on 15/103 arrivals and misses an award on another 15. CL151 touched 67/103. The productive actions are diverse. For example, on CL140, preparing with the optical motor then striking with the arc gained four and lost thirteen compared with CL151. Use the learner to predict from the initial cue which policy to use. Keep the existing preparation and trigger rule as an available policy.

All 103 archived stock and gated preparations reproduced the prior command sequences, native approaches and all three awards, including the short history on input 11. We kept camera inputs fixed while moving the simulated body, including the arc update on control six. Each launch contributes one or more earned shots. There are 40 and 23 independent launch IDs across rosters. No game scores or estimates of learning from this screen. 89.91 CPU seconds on four workers.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Recreating the trials changes timing metadata
# .venv/bin/python -m scripts.continual.stroke_choices
.venv/bin/python -m scripts.continual.stroke_choices_score
.venv/bin/python -m pytest -q tests/test_stroke_choices.py
```
