# Physically reissuing the left-wing preference

Preferring a signed left-wing certificate among TT1365's existing brush candidates added two actual crossings at x ≤ −0.40 m. Both trials delivered seven physical replies on the eight selected requests. The two new left flights each lost the multiple-change flag on both original flight audits. Keep TT1365's original rank for rapid games. [TT1640 enrollment source](../tt1640_signed_partner/README.md) · [Paired native receipts](paired.json.gz)

| Actual outcome | TT1365 | Left-wing preference |
|---|---:|---:|
| Legal physical reply | 7/8 | 7/8 |
| Timed left-wing crossing | 0 | 2 |
| x ≤ −0.40 m at requested depth | 2 | 4 |
| x ≤ −0.40 m at y = −1.40 m | 4 | 6 |
| Multiple changes at y = −1.10 m | 7/7 | 5/7 |
| Multiple changes using actual bounce and separation | 7/7 | 5/7 |
| Median forward pace at y = −1.10 m | 3.232 m/s | 3.168 m/s |
| Median interval between far strikes | 1.671 s | 1.644 s |
| Median near bounce to y = −1.40 m | 297 ms | 218 ms |

All eight x ≤ −0.40 m requests in the five TT1640 panels were enrolled, including the ordinary miss on launch 3201. For each pair the original six signed near channels were reissued through the earned bounce. Both conditions matched the archived events, request timing, ball position, velocity, spin and carriage state through that prefix. After the award, zero increments held the near references. Native carriage impact and the referee determined whether each shot was delivered. Independent stock route timing, geometry and ingress checks ran on the actual pre-impact flight. The CAD shadow checked every solver step. These selected requests assess physical reply supply. Whole-rally performance and the population 99% rate remain untested. [Protocol](protocol.json) · [Summary](summary.json)

The planner used identical proposals, brush seeds, native impact and bounce checks, and the same limit of 52 verified trajectories per search. The experimental rank first preferred a qualified TT1225 left certificate, then used the original TT1365 loss within each group. Four verified candidates across two plans had such a certificate. Six unselected pairs, including 3201, preserved events, placements and outcomes exactly. The seven ordinary far impacts and near bounces matched their archived counterparts exactly. [TT1660 runner](../../scripts/experimental/tt1660_left_wing.py) · [TT1365 brush planner](../../scripts/experimental/tt1365_reactive_spin.py) · [TT1225 wing certification](../../scripts/experimental/tt1225_height_wings.py)

| Changed launch and leg | Actual timed x, y, z (m) | Stock route | x at y = −1.40 m | Forward pace at y = −1.10 m | Near bounce to y = −1.40 m |
|---|---|---:|---:|---:|---:|
| 3584 / 1 | −0.4055, −1.3210, 1.0438 | 7328 | −0.375 → −0.417 m | 3.387 → 3.235 m/s | 307 → 168 ms |
| 7204 / 1 | −0.4077, −1.2882, 1.0812 | 1983 | −0.377 → −0.411 m | 3.390 → 3.160 m/s | 309 → 218 ms |

On both changed shots the new bounce landed closer in depth to the preceding delivery. The 3584 depth change shrank from 0.345 m to 0.185 m and the 7204 change from 0.312 m to 0.077 m. On each case the lateral change still cleared the 0.24 m threshold. The shorter post-bounce duration measures time to a fixed depth. The slower pace and reduced shot variation leave the effect on the playing learner unresolved. A further selection trial should require the signed certificate and preserve the existing multi-dimension change flag before choosing a new candidate. [TT1185 fixed receiving line](../tt1185_switch_audit/README.md) · [TT1544 all-bounce analysis](../tt1544_bounce_pressure/README.md)

TT1661 tried the sector-targeted TT1225 generator once on the exact 12319 leg 2 prefix. The same request produced a certified left ball in an earlier TT1288 point with a different preceding flight. Here the added search found zero left-certified candidates. It retained the existing TT1365 stroke, powered reply, events and placements. [TT1661 receipt](../tt1661_left_generation/receipt.json.gz) · [TT1661 runner](../../scripts/experimental/tt1661_left_generation.py)

The eight pairs took 70.8 CPU seconds. From the repository root with one CPU and single-threaded BLAS, generate the plan before running both checks.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1660_left_wing design
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1660_left_wing run 8
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1661_left_generation
taskset -c 2 .venv/bin/python -m pytest -q tests/test_tt1660_left_wing.py
```
