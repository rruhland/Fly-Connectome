# CL1961 · Reading the correct side still left the arm moving the wrong way

All eight shorter low lateral CL909 practice observations selected the correct side on the first inward packet. **None of the eight landed legally at nominal height.** The standard arm touched two. Beginning a fast turn on sight of the inbound ball with no advance shoulder or elbow movement touched none. Reserving only .52 rad elbow and .12 rad shoulder while waiting led to six touches. No stable save, so no transfer screen or full games.

[Native pilot](practice.json.gz) · [Delivery](../../scripts/continual/rally_pursuit_native.py) · [Terminal comparison](../../scripts/continual/rally_pursuit_score.py)

Start on each prior legal award at a neutral pan. Rate-limit at .8 and compare fitting a direct learned approach to spending available travel early to join the earlier [CL1940](../cl1940_posture_reserve/README.md) terminal curve. The latter had nominal success on all eight with future direction supplied sufficiently early. Here the sign of the first inward packet's forecast selects a direction. The ordinary optical cue determines the final movement. The eight targeted cases were selected for diagnosis, so this exercise gives no estimate of collateral losses. Advance the native recovered arm from the previous learned movement and join the altered physical state to the same ball and public packet at the cue. All original joint histories and nominal awards matched. At the two shifted heights one stroke landed at both after joining and one height on the direct move. Neither survived all three.

The planned pan position three drive increments before impact appeared achievable from the sign read if the reference moved at full speed. At the rounded requested impact, median absolute differences in actual pose relative to the informed movement were 106 mrad for pan and 88 mrad for elbow. Median absolute velocity differences over the previous read were 4.79 and 4.25 rad/s. The actual arm was still catching up through contact, in some cases while the successful movement was already reversing. A new source of **earlier public information**, or a different reachable contact family, is required to justify more work here. These comparisons use an assisted tracker and isolated historical cuts, no learning claim.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/rally_pursuit.py) · [Tests](../../tests/test_rally_pursuit.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.rally_pursuit_native
.venv/bin/python -m scripts.continual.rally_pursuit_score
.venv/bin/python -m pytest -q tests/test_rally_pursuit.py
```
