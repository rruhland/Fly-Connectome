# CL1561 · The most accurate observation was not the best stroke

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/packet_calibration.py) · [Chronology](../../scripts/continual/packet_calibration_archive.py) · [Native evaluation](../../scripts/continual/packet_calibration_native.py) · [Scoring](../../scripts/continual/packet_calibration_score.py) · [Trials](trials.json.gz) · [Results](results.json) · [Tests](../../tests/test_packet_calibration.py)

**Keep the existing motor.** Calibrating the camera packet at read four independently of the initial cue more than halved the error against later optics. Updating this calibration throughout play displaced two nominal wins and three wins previously robust to height changes. Holding practice fixed did better. No complete games were authorized by the protocol.

Each row uses the same 48 approaches. A stable return earns the native award at nominal height and both ±1 mm perturbations. Gains and losses compare individual nominal returns with rolling. First counts nominal awards at the first eligible short history in each of 35 starts. Optical error averages absolute errors in x, z and time in units of 30 mm, 30 mm and 10 ms.

| Response at read four | Contacts | Nominal | Gained / lost | Stable | First | Optical error |
|---|---:|---:|---:|---:|---:|---:|
| Rolling gain | 41 | 30 | — | 28 | 21 | .734 |
| Unit gain | 41 | 31 | 3 / 2 | 29 | 22 | .487 |
| Keep initial | 38 | 12 | 0 / 18 | 12 | 11 | 2.483 |
| Raw replacement | 42 | 34 | 6 / 2 | 32 | 25 | .673 |
| Frozen practice | 42 | 33 | 4 / 1 | 32 | 25 | .310 |
| Practice and online | 41 | 32 | 4 / 2 | 29 | 24 | .326 |
| Online from empty | 42 | 35 | 5 / 0 | 28 | 26 | .360 |
| Rotated associations | 42 | 31 | 4 / 3 | 29 | 24 | .371 |
| Online excluding preceding game's final write | 41 | 32 | 4 / 2 | 29 | 24 | .320 |
| Rolling excluding that write | 41 | 29 | 0 / 1 | 27 | 21 | .733 |

All 93 practice and 539 panel arrivals had a usable read-four observation and a later optical label. Practice came from CL486. Each panel began with an independent copy. The cold learner discarded that practice. The rotated control shifted available labels by half the running history. The omission removed one write leaving all other recorded inputs intact. With ongoing calibration it cost a nominal save on 4398 and added one on 13385. The same totals mask this exchange.

- **Older motor** on CL488, CL523 and CL1558 approached 18 short histories. Rolling earned 7 nominal and 6 stable, online 8 and 6, frozen 9 and 9, raw 11 and 10. Both nominal wins lost by ongoing calibration were on CL488, launches 4099 and 6155. The cold learner's larger nominal count across both motors still lost three prior stable returns.
- **CL908 motor** on CL909 and CL914 approached 30. Online, frozen and cold all improved 23 nominal and 22 stable to 24 and 23, recovering 12364. No evidence here for adapting beyond practice.
- **5203** used [CL1559](../cl1559_crossing_cause/README.md)'s history with its late edit removed. Dropping the last prior lesson reduced rolling gain from .61120 to .59852 and left all three faults. Unit gain and every replacement recovered all three. All three short CL1558 nominal faults were rescued by raw replacement. The 2984 rescue failed at +1 mm.

Every response retrieves a direct stored stroke using its own forecast. The first four commands stay fixed. There is no online trajectory search, new teacher, outcome label or motor training. The inherited camera forecast and movement bank are assisted. Nominal command variation summed across joints averaged 3.321 rolling, 3.414 online and 3.356 raw on common prefixes. Total variation of the measured joint velocities averaged 23.26, 23.36 and 23.57 respectively. These are motion diagnostics, not safety tests.

Native cuts matched recorded rolling commands and awards, except CL1558 where the reference is CL1559's matched removal. Earlier movements and opponent replies stay fixed, including earlier CL1558 interventions. Each prediction uses only prior labels. The later optical target is from the recorded flight. Neither the per-cut response nor omission establishes the score after a changed rally or changed future training. These are previously inspected development panels. [CL1565](../cl1565_optical_uncertainty/README.md) tests a separate decision about when to substitute.

## Reproduce

Use a disposable checkout without the generated trials when rebuilding. The score and tests can use committed trials. Native evaluation recorded 73.61 CPU seconds for 1,440 cuts, scoring .18 after import.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 1 .venv/bin/python -m scripts.continual.packet_calibration_native
taskset -c 1 .venv/bin/python -m scripts.continual.packet_calibration_score
taskset -c 1 .venv/bin/python -m pytest -q tests/test_packet_calibration.py
```
