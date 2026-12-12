# A left-wing reply at incumbent pace and variation

The targeted proposal search added one actual timed left-wing reply across five matched historical prefixes. On launch 3584 leg 1 the physical ball crossed stock route 7328 at x = −0.4031 m. The straight-ahead pace at y = −1.10 m was 3.392 m/s, compared with 3.387 m/s for the ordinary reply. Both the fixed-line and all-bounce audits still measured changes in two dimensions. The original and changed opponents both physically answered all five earned shots. [Paired physical receipts](paired.json.gz) · [Summary](summary.json)

| Actual 3584 leg 1 quantity | TT1365 | TT1660 width priority | TT1720 outward proposals |
|---|---:|---:|---:|
| Timed left patch | — | x = −0.4055 m | x = −0.4031 m |
| Forward pace at y = −1.10 m | 3.387 m/s | 3.235 m/s | 3.392 m/s |
| Bounce depth change from previous shot | 0.345 m | 0.185 m | 0.344 m |
| Far strike interval | 1.815 s | 1.719 s | 1.815 s |
| Near bounce to y = −1.40 m | 307 ms | 168 ms | 306 ms |
| Spin change after bounce | 45.92 rad/s | 39.32 rad/s | 45.87 rad/s |
| Multiple changes on both audits | Yes | No | Yes |

The actual new timed crossing was at (−0.4031, −1.3445, 1.0578) m and 3.281 m/s longitudinal pace. The successive lateral change at the fixed receive line grew from 0.330 to 0.362 m. The unshifted brush list contained two signed strokes, one with both change flags and neither at acceptable pace. A 3.5 cm outward proposal guide returned two signed candidates and one satisfying all conditions. The nominal request, brush draw, actuator limits and referee were the same. [TT1660 comparison](../tt1660_left_wing/README.md)

TT1720 evaluated candidate forecasts after the original native impact, clearance and legal-bounce checks. It required the original signed TT1225 patch, at least two large differences under each audit, fixed-line pace within 0.02 m/s of the incumbent or faster, and at most 80 ms extra stroke time. The original TT1365 motion stayed available throughout. On 10825 one candidate met the wing, speed and variation checks but exceeded the stroke delay limit. The four unselected pairs retained the original physical events and reply. The changed 3584 stroke passed the same tests on the actual native flight and all solver steps passed the CAD check. [Protocol](protocol.json) · [Runner](../../scripts/experimental/tt1720_fast_left.py)

The five prefixes were selected from TT1660 after that experiment. The arm received the original signed commands through the earned bounce and held its references afterward. The depth-priority follow-up added two qualifying left flights on the four unchanged prefixes. Population answer reliability and the effect on whole-rally play remain unmeasured. Keep the installed TT1365 opponent pending a fresh play comparison. [Depth-priority follow-up](../tt1721_depth_priority/README.md)

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1720_fast_left
taskset -c 2 .venv/bin/python -m pytest -q tests/test_tt1720_fast_left.py
```
