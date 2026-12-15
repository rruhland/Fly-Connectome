# CL107 · Common recovery lost all six successful first replies in complete games

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/live_recovery.py) · [Independent replay](../../scripts/continual/recovery_trace.py) · [Command audit](../../scripts/continual/live_recovery_score.py) · [Results](results.json)

The posture that improved [CL106](../cl106_central_recovery/README.md) teacher coverage failed with the direct motor. We replayed the 16 [CL098](../cl098_live_blade/README.md) starts, four per grip twist. Both players acquired the same wrist correction from the first usable departure and used TT2051 for every strike. Two external cameras supplied optical input. A passive wrist image was logged for each start. After the first outgoing observation the intervention drove all five joints toward the CL089 practice midpoint until the next ordinary stroke or point end. No teacher clock or future ball observation was available.

| Complete starts | Original | Common pose |
|---|---:|---:|
| Opening returns | 13/16 | 13/16 |
| First earned contact | 9/13 | 6/13 |
| First earned legal | 6/13 | 0/13 |
| Subsequent legal including first earned | 10/23 | 0/13 |
| Total | 23 | 13 |
| Median and zeros | 1 and 3 | 1 and 3 |
| Totals across the four twists | 2, 7, 7, 7 | 2, 4, 4, 3 |
| Opponent legal replies | 23/23 | 13/13 |

All opening motions up to departure matched. The first affected responses had identical optical input, start time, grip correction and opponent contact. One incoming bounce differed in spin by under 8e−12 rad/s. The independent native replay of the intervention matched all event and placement hashes. We verified 973 active controls and 1,256 recovery commands against their public inputs and reconstructed the wrist writes. Every streak ended at an arm fault. All 13 earned deliveries were kept. Five of 13 lacked a complete receive-line comparison with the preceding shot, six showed a single large change and two showed multiple changes. One depth request lacked a specialist proof. The short denominator cannot establish a 99% response rate.

**Stop unconditional recovery with this player.** Five of the six lost first replies were deep and one shallow. The old and new policies saw the same camera estimate, but TT2051 also reads joint posture. [CL108](../cl108_body_key/README.md) measures what came from the lookup and what came from execution.

Game CPU was 66.88 seconds plus 47.96 for independent replay, excluding initialization. Recount from the root. Regenerate in a separate worktree with empty case folders to preserve the pinned files.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# for slot in 0 1 2 3; do
#   .venv/bin/python -m scripts.continual.live_recovery "$slot"
#   .venv/bin/python -m scripts.continual.recovery_trace "$slot"
# done
.venv/bin/python -m scripts.continual.live_recovery_score
.venv/bin/python -m pytest -q tests/test_live_recovery.py
```
