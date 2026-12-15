# CL031 · The earlier high-shot skill is specific to the fixture

[Plan](PROTOCOL.md) · [Replay](../../scripts/continual/archive_motor.py) · [Comparison](../../scripts/continual/archive_score.py) · [Exact gains and losses](results.json)

The archived controllers on their original clamp won **21 of 27 higher rapid shots**, compared with nine for the TT2051 motor tested across all heights. That strong performance did not survive moving the body. Replaying the same commands on the stand won three higher rapid shots. All three were already returned by TT2051 there.

| Panel and body | TT2051 | Recorded commands | Mixed by height | Either in hindsight |
|---|---:|---:|---:|---:|
| Rapid 61, clamp | 16 / 10 | 28 / 19 | 28 / 19 | 32 / 22 |
| Rapid 61, stand | 38 / 35 | 23 / 19 | 33 / 30 | 39 / 36 |
| TT2052 142, clamp | 84 / 69 | 83 / 61 | 91 / 68 | 106 / 87 |
| TT2052 142, stand | 84 / 67 | 48 / 38 | 58 / 45 | 100 / 83 |

Counts show legal returns followed by those also legal through both ±1 mm changes. The mixed comparison uses TT2051 for low arrivals and historical controls for higher ones on one fixed fixture. On rapid low shots alone the historical controls improve from 7/34 on the clamp to 20/34 on the stand. TT2051 reaches 30/34 there. These results expose two separate effects of moving the base. Access improves for low shots while the previous high returns depend on the original fixture. Reject the mixed rule on the stand. The stronger historical rapid clamp baseline is 28/61, so the gap to TT2051's 38/61 stand result is ten returns when both controller and body change. The 22-return improvement in CL028 holds the motor constant.

**Diagnostic replay only.** Reproduced the actual historical contact and award labels on all 203 clamp approaches. At each onset reuse 32 ticks of real recorded simulation commands, padded with zeros as in TT1430. The original actions could depend on subsequent observations. On the stand no rapid contact occurred after its original observation window, but seven TT2052 contacts did, including four wins. Three contacts fell beyond the recorded action sequence. None of these is evidence for a live policy using only the new view. No online adaptation was run. The 770 additional native simulations took 43.09 CPU seconds.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.archive_motor
.venv/bin/python -m scripts.continual.archive_score
.venv/bin/python -m pytest -q tests/test_archive_motor.py
```
