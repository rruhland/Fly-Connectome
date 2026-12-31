# CL1970 · Earlier preparation loses its advantage in full games

On all 24 CL1790 development starts the [CL1966](../cl1966_rival_reach/README.md) arm passed two returns **18** times vs **17** originally, but shortened the median from 5 to 4.5. Both opened 24/24. Starting optical memory was empty in both runs. Each proceeded on its own history. There were 143 updates with the new movement and 154 on original. The prepared strokes were acquired beforehand. This does not measure a causal benefit of those updates.

| Full games | First 12 | Next 12 | Total | Median | Best | >10 | Legal / opportunities |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 71 | 59 | 130 | 5 | 15 | 1 | 130/154 |
| Earlier | 82 | 41 | 123 | 4.5 | 14 | 1 | 123/147 |

There were 11 longer, eight shorter and five unchanged scores. Removing the biggest gain leaves a deficit of 13 returns. In 20 games the first different command began a preparation. In one it came from the changed optical memory. Two first departures gained the return and three lost it among exactly matched incoming events. After that the opponent reacted to a different shot. The seven low drives all scored. The wider branch made contact 29/29 and scored only 18, with 21/26 legal after returning to ordinary control and 53/61 legal while waiting. Own-half endings rose from one to nine.

The native TT2260 opponent returned every legal shot in these games, with one alternative requested placement on the early run vs zero original. Four failed initial feeds were re-served at zero on each side. Recorded multi-variable changes were 89 vs 92. See [coverage limits](../cl1967_rally_span/README.md). Rapid measured reversals increased from 3.46 to 4.92/s. Absolute jerk increased from 1057 to 1290 rad/s³ and jerk per speed went from 1012 to 999 s⁻². Do not select this change.

[Witness](witness.json) checked all starts from issued actions, contacts, scores, delivered shots and all 260 overhead observations. A separate public reissue checked action and carried state. The extra simulated RGB view cost median 53.1 ms to render and 2.34 ms to measure, so a nominal two-read delay in simulation does not demonstrate real-time operation. [One unsupported optical measurement](PROJECTION.md) occurred in game 20. CPU sums count completed launch batches, witness and report, excluding the interrupted attempt. Reproduce with the guard in place from the start.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_games.py) · [Tests](../../tests/test_rival_games.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_games_recover
taskset -c 0 .venv/bin/python -m scripts.continual.rival_games_witness
taskset -c 0 .venv/bin/python -m scripts.continual.rival_games_score
.venv/bin/python -m pytest -q tests/test_rival_games.py
```
