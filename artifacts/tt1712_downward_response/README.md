# TT1712–13 · First rises with a measured table response

**The new prior and wider speed range reduced mean absolute error by 35%, but improved only four of eight releases.** The primary comparison failed its six-win criterion. Every first contact produced a verified flight. The command audit reproduced all 40 runs from public observations and checked the original speed range against the unchanged controller.

| Table estimate | Most negative speed requested | Mean absolute rise error |
|---|---:|---:|
| TT1066 game, 0.770 | −0.04 m/s | 37.54 mm |
| Separate flights, 0.901 | −0.04 m/s | 27.78 mm |
| TT1066 game, 0.770 | −0.38 m/s | 30.02 mm |
| Contact-spanning displacement, 0.822 | −0.38 m/s | 19.17 mm |
| Separate flights, 0.901 | −0.38 m/s | 24.43 mm |

The contact-spanning estimate with the wider speed range improved seven of eight releases and had the lowest mean error in this exploratory comparison. Although the separate flight fits better matched the table's measured velocity ratios, applying that higher value with the wider range sent seven of eight rises below target. The player also changes face tilt while moving. More trials would be needed to recommend a replacement.

[TT1672](../tt1672_delay_transfer/README.md) overshot on eight releases. This prospective check changes only the prior estimate of rebound and the allowable range for the oscillator's desired normal blade speed. All torque, joint, reference and command limits stay unchanged. The five players share each new release, the TT1290 table history and the corrected wrist and fixed left cameras. No bounce data enter the fit. The named task, starting pose, ball size, feedback law and 120 mm goal are supplied.

The original player uses [TT1066](../tt1066_collision_transfer/table_tennis.json) table-game experience. The new priors come from [TT1711](../tt1711_separate_flights/README.md) with the same ten paired-camera table feeds and different departure estimators. The table and drop share the drive and nominal paddle contact. The drop adds gusts. All parameters remain fixed throughout 32 controls. Only the first rise counts. The [protocol](protocol.json) calls for at least six wins and a 20% error reduction with separately fitted flights and the wider speed range, with every first contact awarded. Other contrasts are descriptive.

[Player and runner](../../scripts/experimental/tt1712_downward_response.py) · [Command reconstruction](../../scripts/experimental/tt1713_downward_audit.py) · [Paired receipts](summary.json) · [Launch accounting](../tt1714_launch_accounting/README.md) · [Tests](../../tests/test_tt1712_downward_response.py)

From the repository root with CPU 3 available and the saved protocol, run

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1710_departure_view 3
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1711_separate_flights
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1712_downward_response run 3
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1713_downward_audit
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1714_launch_accounting
taskset -c 3 .venv/bin/python -m pytest -q tests/test_tt1712_downward_response.py
```
