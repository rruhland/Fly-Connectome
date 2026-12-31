# CL2042 · A better recovery helped some long games

**Keep CL2017 as the clean reference.** The acquired release rescued three returns at the first action difference on the earlier history. There were no direct rescues on the next. Both complete groups still had 20/24 games past two, and the second median fell. Independent native replay with 480 Hz geometry checks found no sampled intersection.

| 24 reused games each | [CL2017](../cl2017_rival_guarded/README.md) | With [CL2034](../cl2034_rival_reversal/README.md) | Longer / shorter | Max | Zero | Legal opponent replies |
|---|---:|---:|---:|---:|---:|---:|
| Earlier median and total | 7.5, 187 | 8, 217 | 4 / 2 | 24 | 0 | 216 / 217 |
| Next median and total | 6.5, 203 | 6, 205 | 3 / 2 | 27 | 1 | 205 / 205 |

The combined total rose 32, or 12 excluding the largest gain. One score rose from four to 24. Two next games rose from 22 to 27 and 18 to 26, another fell from 18 to six. Sequences diverge after an altered action. The history of optical updates can also change. No game here reached 30. Measured rapid turns increased 2.2% and 3.0% relative to the same guarded player. Jerk per speed fell slightly. The recorded p99 policy times were 62.1 and 61.5 ms on a shared CPU, beyond a 60 Hz real-time budget.

Use the same public assisted ball estimates, RGB opponent view, references and joints. This adds a fixed acquired elbow response under sufficient observed lag during a rejoin. It uses the CL2034 constant-strength version, which matched ongoing adaptation on local comparisons. Optical evidence still carries across starts in each separate roster. There is no claim that extra memory caused the higher total. There were one and four opponent fallbacks. The earlier opponent miss preserved a score of five and earned no additional point on serve. On the next roster one unplayable feed restarted at zero without charging the arm. The original court and launch fingerprints stayed fixed. These are development matches, with the same two rosters used in the local studies.

[Earlier audit](audit-earlier.json) · [Next audit](audit-next.json) · [Independent witness](../../scripts/continual/rival_guarded_witness.py) · [Assessment](../../scripts/continual/rival_release42_score.py). The panel audit also reports movement ratios relative to CL2000 pressure. Use the summary for the matched CL2017 ratios. Set a fresh HOME to force an entirely uncached witness.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_release42.py) · [Tests](../../tests/test_rival_release42.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_release42 earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_release42 next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_release42 verify earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_release42 verify next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_release42 score earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_release42 score next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_release42_score
.venv/bin/python -m pytest -q tests/test_rival_release42.py
```
