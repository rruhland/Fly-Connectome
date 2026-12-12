# Six paired live starts after moving one camera

All players used the same changed SO-101 body, native TT478 physical partner, earlier [TT937 online motor](../tt937_public_player/README.md) and six historical TT905 opening assignments. Each role carried its own motor memory and learned from scoreboard events. Stop after two legal arm returns or point end. The initial serve earns zero.

| Input | Earned by start | First returns | Total |
|---|---|---:|---:|
| Left plus wrist, previous practice and continued fit | 2, 2, 0, 2, 2, 2 | 5/6 | 10 |
| Left plus wrist, learn anew each point | 2, 2, 0, 2, 2, 2 | 5/6 | 10 |
| Wrist alone with earlier calibration | 2, 2, 2, 2, 0, 1 | 5/6 | 9 |
| Two fixed cameras on the changed body | 2, 1, 0, 2, 2, 2 | 5/6 | 9 |
| Left alone | 0, 0, 0, 1, 0, 1 | 2/6 | 2 |
| Left plus wrist, old orientation frozen | 0, 0, 0, 0, 0, 0 | 0/6 | 0 |

Learning the changed angle during play made a large difference from leaving it fixed. **Carrying the earlier calibration gave no score advantage** over estimating the angle anew each point on this panel. Both used the same previously trained motor and learned optical flight model. Differences of one total return do not establish superiority. Once player commands change, the partner can send a different second ball.

The [single-camera variant](../../scripts/experimental/tt1052_wrist_live.py) calls the native wrist renderer directly and receives no external frames during play. It carries the gripper registration learned with two cameras on the [two earlier practice trajectories](../tt1051_wrist_course/README.md). It estimates depth from angular size of a known 40 mm sphere and a short history of rays from moving encoder poses using TT29. Wrist-only deployment still depends on earlier binocular calibration.

An early development check exposed an event-counter issue. The first legal return event is the opening feed. The reported runs were regenerated with that feed excluded. The [command audit](../../scripts/experimental/tt1053_wrist_verify.py) also recounts using TT462 and checks the installed camera supports against the gripper. Its nonadjacent CAD checks exclude the held blade and adjacent jaw interface. The original simulated grip has [up to 3.42 mm of overlap](../tt1054_wrist_streaks/fixture.json) at the jaws on reset. These are simulation results and do not establish a buildable grasp.

[Plan](protocol.json) · [Scores and trace digests](summary.json) · [Wrist-only tape](wrist.json.gz) · [Left plus wrist tape](online.json.gz) · [Command replay](../tt1053_wrist_verify/summary.json) · [Longer tests](../tt1054_wrist_streaks/README.md)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:src MUJOCO_GL=egl LP_NUM_THREADS=1
.venv/bin/python -m scripts.experimental.tt1052_wrist_live run --core 3
.venv/bin/python -m scripts.experimental.tt1052_wrist_live report
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1053_wrist_verify run
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1053_wrist_verify report
```
