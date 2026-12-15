# CL150 · Preparing an upright drive before the usual trigger

[Plan](PROTOCOL.md) · [One shorter cut](AMENDMENT.md) · [Capture](../../scripts/continual/upright_fast.py) · [Motor](../../scripts/continual/upright.py) · [Recount](../../scripts/continual/upright_score.py) · [Results](results.json)

The central high group had 12 shots where TT2051 never scored. An independent review proposed folding the shoulder and elbow in two different ways while keeping nearly the same center, inclination and drive. Either stroke can start preparing when the incoming camera estimate first reaches y ≤ .15 m. Use the TT1730 onset forecast to decide on the strike. The early gate caught all twelve intended preparations and one additional shot in B, which retained its original award. No other actions changed. Only the final two diagnostic roles in the saved arrays use future information.

| Direct motion | Legal A / 67 | Stable A | Legal B / 36 | Stable B |
|---|---:|---:|---:|---:|
| TT2051 | 27 | 19 | 13 | 11 |
| Split at ordinary onset | 31 | 19 | 13 | 11 |
| Shoulder at ordinary onset | 27 | 19 | 13 | 11 |
| Prepared split | 33 | 22 | 14 | 11 |
| Prepared shoulder | 34 | 23 | 14 | 11 |
| Prepared split without requested rates | 27 | 19 | 13 | 11 |
| Prepared shoulder without requested rates | 27 | 19 | 13 | 11 |

**Seven out of seven nominal on A, one out of five on B.** Preparation and a moving shoulder stroke cut the median vertical gap on these respective shots from 113 and 129 mm to 44 and 92 mm. Starting the same posture without follow-through made ten of twelve contacts but earned no return. Foreknowledge of the intended branch added no wins. Neither moving stroke recovered a stable B return. Stop this fixed configuration. [CL151](../cl151_arc_family/PROTOCOL.md) examines where a coordinated change of interception depth and height can move the contact.

Public observations and direct commands only on the tested policies. These are matched reissues on earlier games, with the camera packets held fixed while the actuator state evolves. Original nominal actions, contact and legality were checked. Test heights are perturbed at the early cut. The stability counts can differ from CL149, which perturbs later. The first capture stopped on input 11 because the 14-control cut preceded opponent contact. Reissue that input at 13 instead after checking the skipped sample preceded the cue. Its stored movement has one leading zero row for alignment, skipped in native play. Capture cost 311.12 worker CPU seconds and reissues 51.16 seconds including state reads, excluding the aborted shard.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Skip completed shards and use the corrected capture entry point.
.venv/bin/python -m scripts.continual.upright_fast
.venv/bin/python -m scripts.continual.upright
.venv/bin/python -m scripts.continual.upright_score
.venv/bin/python -m pytest -q tests/test_upright.py
```
