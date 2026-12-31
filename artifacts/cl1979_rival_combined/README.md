# CL1979 · More legal returns without moving the median

The high-only addition passed two returns in **19 of 24** development games compared with 17 originally. Median remained **five**. Combining the two extra motions lowered median to **four**. Neither met the full advancement criterion. High is useful for further work because its gain persists after removing the largest improvement and measured rapid turns decreased. Both arms carried their own optical correction across the 24 starts. The gains here do not isolate the value of carrying.

| Same historical starts | Above 2 | At least 10 | Total | Median | Best | First failures | Opponent replies |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL1790 original | 17 | 2 | 130 | 5 | 15 | 0 | 130/130 |
| CL1970 low and wide | 18 | 2 | 123 | 4.5 | 14 | 0 | 123/123 |
| CL1974 high only | 19 | 6 | 151 | 5 | 16 | 0 | 150/151 |
| High plus CL1971 and CL1973 | 18 | 4 | 136 | 4 | 17 | 0 | 135/136 |

High lengthened ten games and shortened seven. Removing the largest gain left +10. Combined lengthened ten and shortened twelve. Removing the largest gain left −9. At the first differing command with identical recorded arrivals, high gained three awards and lost none, combined gained four and lost none. Marginal savings can lead to losses later because the next incoming shot changes. Neither new player needed a fallback placement. There were 101 and 97 multi-variable changes respectively, compared with 92 originally. The opponent's spin and lateral movement still cover much less than the [recorded mix](../cl1967_rally_span/README.md).

## Where to work next

- High scored on 5/7 forehand drives, 21/21 rear drives, 15/15 high withdrawals and 85/107 ordinary follow-ups. The other 22 endings therefore matter more than another high-only optimization. All 22 had the same sign in the earlier image prediction and eventual public lateral estimate.
- Combined scored 22/23 on high drives, 12/13 on high withdrawals, 7/10 on low drives, 17/22 on wide drives, 19/30 after withdrawing the low preparation and 34/37 on other follow-ups. Reaching for the wrong shot or withdrawing too soon can erase a gain on a different stroke.
- Measured rapid turns per second went from 3.46 to 3.2 high or 4.3 combined. Absolute jerk went from 1057 to 1102 or 1252 rad/s³. Jerk per speed went from 1012 to 994 or 965 s⁻².

[High replay](high.json) and [combined replay](joint.json) reproduced all serves, controls, native legal contacts, scores, measured positions and 581 extra optical measurements. Each player experienced one opponent miss. In combined game 15 the arm earned five, the opponent missed, a re-serve kept the counter at five and two more arm returns took the score to seven. No unsupported projection needed the CL1970 horizon rule. Both simulations finished with exit status zero. The off-screen renderer printed an EGL cleanup warning after completing the launches. These jobs use an additional simulated overhead lens and the earlier assisted tracker. No new hardware or independent qualifying series.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_combined.py) · [Tests](../../tests/test_rival_combined.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_combined_native high
taskset -c 0 .venv/bin/python -m scripts.continual.rival_combined_native joint
taskset -c 0 .venv/bin/python -m scripts.continual.rival_combined_native high replay
taskset -c 0 .venv/bin/python -m scripts.continual.rival_combined_native joint replay
taskset -c 0 .venv/bin/python -m scripts.continual.rival_combined_score
.venv/bin/python -m pytest -q tests/test_rival_combined.py
```
