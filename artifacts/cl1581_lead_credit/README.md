# CL1581 · Separating recent motion from earlier practice

[Protocol](PROTOCOL.md) · [Reissue](../../scripts/continual/lead_credit.py) · [Tests](../../tests/test_lead_credit.py) · [Results](results.json.gz) · [Controller](../cl1577_reference_lead/README.md)

**The two gains over delayed direct on CL1519 survived enforcing the tighter acceleration limit on delivery.** Removing within-drop learning preserved every powered hit count on all three panels. Supplying only the previous drop to the online learner gained two and lost two across the three panels against learning within the current drop alone. Reject general transfer.

## Matched memories and command timing

Start each of four histories per panel separately with the same table motor memory. Keep the practiced nominal requests, preparation, optics, activation and expiry fixed. Check all 56 archived command histories, measured trajectories and contacts. CL1502 and CL1508 have 12 shared seeds under alternative release designs. These 56 activations represent 44 distinct seeds. Twelve held exposures excluded. Reproduce the original CL1577 common arms before applying a second acceleration and travel limit at actual delivery. In the one-exchange condition a request sent under the opening limit of seven counts can arrive under the later limit of four. Sends are unaffected. Discard pending writes at expiry. Every subsequent observation after divergence uses the archived camera history. No hardware evidence.

The table reports powered hits at zero, one and two additional exchanges. All learners anticipate one. Keep three pitch axes synchronized. A powered streak begins at contact two and requires upward face speed above 50 mm/s with at least 45 mm rise before expiry.

| Prior and updates | CL1519 /24 | CL1502 /20 | CL1508 /12 |
|---|---:|---:|---:|
| Table, all updates | 25 / 24 / 15 | 15 / 15 / 10 | 9 / 10 / 3 |
| Empty at switch, all updates | 24 / 24 / 15 | 16 / 14 / 10 | 9 / 10 / 3 |
| Frozen table | 22 / 22 / 14 | 17 / 15 / 11 | 10 / 9 / 3 |
| Table, within drop only | 23 / 23 / 15 | 16 / 15 / 11 | 10 / 9 / 3 |
| Table, between drops only | 24 / 24 / 15 | 15 / 15 / 10 | 9 / 10 / 3 |
| Table plus previous drop, updating | 23 / 23 / 15 | 15 / 14 / 10 | 9 / 10 / 3 |
| Table plus first drop, updating | 24 / 23 / 15 | 15 / 15 / 10 | 9 / 10 / 3 |
| Previous labels shifted, updating | 24 / 20 / 13 | 16 / 16 / 9 | 9 / 9 / 3 |
| No lead | 22 / 22 / 15 | 18 / 15 / 11 | 10 / 10 / 5 |
| Half rate | 22 / 22 / 14 | 17 / 15 / 10 | 10 / 9 / 3 |
| Full rate | 24 / 21 / 14 | 17 / 14 / 10 | 10 / 9 / 3 |

The shifted control moves the last completed drop's three-axis labels cyclically by one read. The advantage of keeping the correct labels reversed on CL1502. Under a single additional exchange, previous vs within gained 151923 and 150229 (CL1508), displaced 151931 and 150222 (CL1502). With no queue, previous lost by one on CL1502 and CL1508 and tied CL1519. The carried table memory vs empty gained 150210 on CL1502 with no displacement on any panel at one exchange. Both direct and half rate also earned that hit. With no queue the table memory lost one net hit vs empty on CL1502.

## Why enforcing the limit matters

At one exchange, re-limiting affected 18 of 24 carried motion sequences on CL1519. All read indices below start at zero on activation. The first differing sent command can be absorbed by saturation at delivery.

- On 151901, carried vs frozen first diverged at send 8 and delivered read 11. Applying the cap first altered carry at read 9. The third rise changed from 46.7 to 40.4 mm and the earlier carry advantage disappeared. Both now earned one hit.
- On 151923, the difference from frozen and direct began on send 1 and delivered read 2. The second rise reached 49.0 vs 44.5 mm and upward speed 150 vs 122 mm/s. This gain survived. Learning only between attempts and using the last attempt alone both sufficed. The shifted control reached 39.7 mm.
- On 151931, send 2 and delivered read 3 changed. The carried trajectory required no new limit. It delivered 107 mm/s at contact three vs 47.6 direct. Frozen had earned the same pair before re-limiting. The new bound altered frozen at read 11 and it reached 39.7 mm/s, leaving a new carry advantage. The previous movement alone gave 47.5 mm/s.

## Motion at one exchange

Entries compare full carry with direct. Speed in °/s, jerk per speed in s⁻², travel over the 500 ms following expiry in degrees. Reported motion uses all five axes.

| Panel | First-offer hits | Ordinary contacts | ≥1 / ≥2 powered offers | Issued speed / jerk / rapid | Measured speed / jerk / rapid | Travel |
|---|---:|---:|---:|---:|---:|---:|
| CL1519 carry | 3 | 80 | 21 / 3 | 28.5 / 597 / 56 | 18.1 / 515 / 20 | 1.24 |
| CL1519 direct | 3 | 81 | 20 / 2 | 28.4 / 598 / 76 | 17.6 / 522 / 21 | 1.07 |
| CL1502 carry | 3 | 56 | 13 / 2 | 29.6 / 561 / 31 | 18.9 / 488 / 9 | 1.65 |
| CL1502 direct | 3 | 56 | 13 / 2 | 29.0 / 564 / 42 | 18.3 / 501 / 14 | 1.47 |
| CL1508 carry | 4 | 43 | 10 / 0 | 28.4 / 623 / 41 | 17.3 / 531 / 15 | .72 |
| CL1508 direct | 4 | 45 | 10 / 0 | 27.9 / 630 / 43 | 16.8 / 545 / 18 | .52 |

No triples at one exchange. Measured rapid turns fell on all three panels against direct but travel after expiry increased on all three. Against within-only learning, previous-only increased rapid turns from 21 to 22 on CL1519 and 15 to 18 on CL1508. The fixed camera histories prevent a claim of closed-loop improvement.

## Reproduce

Use the CL1577 Python and C++ environment. Output creation is exclusive. Scored CPU 26.34 s including children, about 26.90 s including interpreter shutdown. Two pytest runs used another 2.81 s. Four tests passed with the evidence present.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 1 .venv/bin/python -c 'from scripts.continual.lead_credit import main, Path; main(Path("/tmp/cl1581.json.gz"))'
taskset -c 1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_lead_credit.py
```
