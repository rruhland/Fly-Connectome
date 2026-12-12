# TT1623 · Look early and restore the paddle angle before touch

**Returning the wrist toward its original angle cut sideways departure speed by about 88% versus holding the clearer viewing pose.** The 16 strokes repeat [TT1621](../tt1621_roll_transfer/README.md) after seeing its results. They do not constitute an independent test.

| Replayed group | Accurate stereo | Including brief forecasts | Original speed | Held roll | Return on sight |
|---|---:|---:|---:|---:|---:|
| TT1570 held feeds | 60/96 | 82/96 | 0.001 | 0.909 | 0.109 |
| Lateral feeds | 59/96 | 93/96 | 0.003 | 0.838 | 0.103 |

The counts use the new visual trigger. They measure centers within 15 mm over the last 12 frames before each contact. Speeds are mean absolute lateral ball velocity at separation in m/s. The original angle still kept the exit nearer straight ahead. The [results](summary.json) use speed order return, original, held.

Start with +0.30 rad wrist roll. When the paired RGB estimate first crosses y = −0.73 m, command five equal changes beginning on the next tick to restore the original reference. Keep the shoulder motion unchanged. This rule uses current and earlier camera readings only. The returned reference does not guarantee a fully settled wrist. All 16 table feeds triggered the change and made clean contact. Native commands reproduced the events and the support check passed at every solver step. The final pre-contact center estimate was within 15 mm in 13 of 16 strokes.

[Protocol](protocol.json) · [Runner](../../scripts/experimental/tt1623_release_roll.py) · [Tests](../../tests/test_tt1621_roll_transfer.py)

From the repository root with the existing protocols and CPU 3 available, reproduce the series with

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1620_wrist_approach 3
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1621_roll_transfer run 3
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1622_roll_review
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1623_release_roll run 3
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1623_release_roll report
taskset -c 3 .venv/bin/python -m pytest -q tests/test_tt1621_roll_transfer.py
```
