# TT1445 · Learning from launch errors

**Keep the earlier learner.** Direct correction from optical launch errors reduced early height error versus frozen settings on seven of eight releases. Against the prior learner, error fell 10% on the firm setting and rose 49% on the soft one. All eight runs reached the cap with five verified flights each.

| Historical releases | Launch error learner | Prior online learner | Frozen |
|---|---:|---:|---:|
| Soft, four releases | 18.2 | 12.2 | 26.4 |
| Firm, four releases | 16.1 | 18.0 | 38.7 |

Each value is the mean absolute error in millimetres from a requested 120 mm rise on flights **2 through 5**. Each release has equal weight. The opening flight provides the first learning opportunity. The [protocol](protocol.json) called for at least 10% improvement over the earlier online learner on both settings and no early drops.

Looking back at the first correction alone, mean error on flight 2 fell from 18.0 to 13.8 mm on soft and 37.1 to 25.5 mm on firm. One firm release accounts for the mean improvement there. On soft, by flight 3 the new error averaged 22.3 mm versus 9.0 mm. The initial gain gives little evidence for sustained faster adaptation.

The new player observes six wrist sightings after a reversal and estimates departure speed from the fitted arc and the paddle level inferred from the earlier encoder reading. A launch faster than requested raises its effective rebound estimate, reducing the next upward stroke. The first adjustment gets the largest weight. The estimate includes the effects of tracking and drive errors. It does not measure material restitution in isolation.

The [TT1321](../tt1321_rebound_only/README.md) online comparison updates rebound alone using estimated paddle velocity. The [TT1298](../tt1298_apex_check/README.md) online comparison also adjusts gravity and aim. This difference limits comparisons between settings. All players start each release from the same TT1290 table history and zero bounce updates. Each uses the supplied task controller and wrist RGB, joint readings and reference commands. The simulator alone receives the changed physics. The earlier results were available during design, so this is an exploratory historical comparison. The 115-command cap tests early accuracy in simulation only.

The [runner](../../scripts/experimental/tt1445_launch_error.py) checks the corrected wrist assembly and reissues every new command sequence in a fresh native world. The [summary](summary.json) checks the release, contact, commands through launch and opening rise against both archived players. It links each error sequence to the corresponding receipt by hash.

Run from the repository root with the saved protocol and CPU 2 available.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1445_launch_error run 2
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1445_launch_error report
taskset -c 2 .venv/bin/python -m pytest -q tests/test_tt1445_launch_error.py
```
