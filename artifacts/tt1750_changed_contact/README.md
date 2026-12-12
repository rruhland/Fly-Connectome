# TT1750–51 · Does the table estimate transfer to unfamiliar mechanics?

**First-rise error fell 42%, from 41.48 to 24.24 mm.** The combined player improved on all eight new releases, although one improvement was just 0.039 mm. The median reduction was 20.30 mm. This confirms the earlier secondary result in a small simulation test with two changed settings.

**The next two flights missed the planned criterion.** Both main arms earned three consecutive flights on every release. Mean absolute error on flights two and three fell from 28.20 to 22.84 mm, a 19.0% reduction versus the planned 20%. The combined player improved on four of eight pairs. This short study gives no evidence about sustained survival or hardware performance.

The [TT1712](../tt1712_downward_response/README.md) exploratory result used two changes together. A new rebound estimate came from the displacement of the departing ball over an interval spanning paddle contact on ten [TT1710 table feeds](../tt1710_departure_view/README.md). The player also had more room to ask for a downward stroke. For this prospective trial we froze both choices before seeing the new drops.

| First-rise mean absolute error in mm | Profile A | Profile B | All releases |
|---|---:|---:|---:|
| TT1066 game prior 0.770, original floor | 49.38 | 33.59 | 41.48 |
| Game prior, wider range | 49.38 | 32.81 | 41.09 |
| TT1711 displacement prior 0.822, original floor | 46.29 | 23.92 | 35.10 |
| Displacement prior, wider range | 30.48 | 18.00 | 24.24 |

The minimum requested speed of the paddle along its normal changed from −0.04 to −0.38 m/s. All 32 first contacts earned a verified flight. Across both time windows, independent command reissue checked 64 credited flights, drive and air force digests and physical clearance. The [review](../../scripts/experimental/tt1751_changed_audit.py) also regenerated all commands from public observation packets and checked identical releases and inputs through the first differing command.

The [plan](protocol.json) called for all 32 first contacts awarded, at least six of eight paired improvements, at least 20% lower mean absolute error, and lower mean error on both profiles. Two controls isolate each change on the first flight. The original and combined players continued through 76 commands. The single-change controls stopped at 32. The secondary test required three consecutive credited flights on every main drop and at least 20% lower pooled error over the second and third flights. Each release has equal weight.

## What changed at test time

| Synthetic profile | Prior table setting | A | B |
|---|---:|---:|---:|
| Ball mass multiplier | 1 | 0.935 | 1.075 |
| Paddle stiffness multiplier | 1 | 0.905 | 1.105 |
| Damping multiplier | 1 | 1.087 | 0.915 |
| Friction multiplier | 1 | 1.125 | 0.875 |
| Motor gain multiplier | 0.95 | 1.035 | 0.905 |
| Torque multiplier | 0.94 | 0.965 | 0.915 |
| Armature multiplier | 1.07 | 0.955 | 1.135 |
| Drive polling interval in solver steps | 3 | 2 | 4 |
| Actuator time constant in ms | 8 | 6.75 | 11.25 |
| Half play in counts | 1.25 | 0.875 | 1.625 |

The evaluator preserved the TT1712 gust settings. Four distinct fresh releases ran per profile, matched across players and alternating profiles. The players received no profile or release identity. No table refit, bounce training or parameter updates. The task, ready pose, known ball diameter and 120 mm goal were supplied. Controllers shared the TT1290 table history, corrected wrist and external left cameras and TT1069 feedback. Changing the minimum requested blade speed preserves the simulated joint, reference, motor and torque limits.

[Runner](../../scripts/experimental/tt1750_changed_contact.py) · [Audit](../../scripts/experimental/tt1751_changed_audit.py) · [Results and receipt hashes](summary.json) · [Alternating tasks](../tt1752_alternating_revisit/README.md) · [Component analysis](../tt1753_first_rise_factors/README.md) · [Wrist-only recheck](../tt1754_wrist_recheck/README.md) · [Tests](../../tests/test_tt1750_changed_contact.py)

From the repository root with the saved protocols and CPU 3 available, run

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1750_changed_contact run 3
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1751_changed_audit
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1752_alternating_revisit run 3
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1752_alternating_revisit report
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1753_first_rise_factors
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1754_wrist_recheck run 3
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1754_wrist_recheck report
taskset -c 3 .venv/bin/python -m pytest -q tests/test_tt1750_changed_contact.py
```
