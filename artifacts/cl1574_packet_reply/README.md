# CL1574 · All three selected saves led to further returns

[Protocol](PROTOCOL.md) · [Actor and replay](../../scripts/continual/packet_reply.py) · [Scoring](../../scripts/continual/packet_reply_score.py) · [Results](results.json) · [Tests](../../tests/test_packet_reply.py)

**Four selected games rose from 11 to 33 returns.** Three extra returns occurred at the first changed action. The other 19 came later. This is a conditional test of downstream play. These are exactly the four historical CL1102 games where [CL1565](../cl1565_optical_uncertainty/README.md) selected an intervention. Three immediate saves and one retained award were already known. No fresh starts enter this result. The [fresh comparison](../cl1571_packet_gate_games/README.md) on a different motor produced no exposure.

| Launch | First changed stroke | First changed read | Original | Practice | Extra immediate | Extra later |
|---|---:|---:|---:|---:|---:|---:|
| 6285 | 2 | 146 | 1 | 3 | 1 | 1 |
| 5794 | 3 | 271 | 4 | 10 | 0 | 6 |
| 5031 | 3 | 265 | 2 | 13 | 1 | 10 |
| 4800 | 5 | 473 | 4 | 7 | 1 | 2 |

Stroke numbers count from one, game reads from zero. The first movement difference occurred four reads after each cue. Median returns rose from 3 to 8.5. All four streaks lengthened. Dropping 5031 leaves an increase of 11. The original players faced 15 approaches in these games. With practice the players faced 37. Of six short histories on the modified trajectories, the check substituted the raw observation on the four known approaches. It retained the ordinary response twice later in 5031.

Start each pair with the original CL1102 direct motor and exactly the same rolling camera gain, including its numerator, denominator and prior count. Reconstruct those statistics from earlier original games. Carry subsequent optical updates through that game. Never carry the altered game into another selected launch. Only the extra check uses CL486 prior practice. Its predictor and radius remain fixed. There is no online movement search or new teacher. Later returns depend on changed incoming balls, recovery, ordinary gain updates and the native opponent. This test does not separate their effects.

## Verification and limits

Compare to the archived original full games and their original native replay witnesses. Reissue the practice player and replay its full games in the native simulator. Match every public input through the first different action, check identical gain, and compare the issued rates and immediate awards with the CL1565 cuts. The opponent and award counter are unchanged. Selection, restored priors and an assisted direct stroke bank preclude claims of qualification, new-roster performance or improved ongoing learning.

Use the committed CL1102 roster. Rebuild in a disposable checkout without generated CL1574 games and proofs.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 1 .venv/bin/python -m scripts.continual.packet_reply 0
taskset -c 1 .venv/bin/python -m scripts.continual.packet_reply 4
taskset -c 1 .venv/bin/python -m scripts.continual.packet_reply_score
taskset -c 1 .venv/bin/python -m pytest -q tests/test_packet_reply.py
```

Neither opponent missed. Over their respective full games, command variation per 100 intervals rose from 9.01 to 9.60 and measured velocity variation from 53.28 to 57.54. Joint path rose from 4.91 to 5.55. Those summaries include different incoming shots. Policy time peaked at 5.89 ms in the practice run, while 614 of 3,891 complete camera and policy reads exceeded 16.67 ms. Host conditions differed from the original recording. No real-time claim.

Recorded CPU after import was 90.69 seconds for play, 57.70 for replay and 2.09 for scoring. Including process startup and tests these used 183.13 CPU seconds.
