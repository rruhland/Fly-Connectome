# Better camera coverage barely changed which misses the arm could recover

Choosing 24 earlier successful movements by balanced coverage put a recorded win near **14 of 44** later failures, versus 4.59 for uniform sampling. The motor comparison recovered **10 of 44** with hindsight versus 9.5 for uniform sampling. Choosing only the nearest example saved six and spoiled 44 earlier wins. Neither the coverage nor the motor criterion passed.

| Selection | Faults covered at 24 | Faults covered at 48 | Faults recoverable with four drives at 24 | Nearest saves / spoils at 24 |
|---|---:|---:|---:|---:|
| Uniform | 4.59 | 7.28 | 9.50 | 6 / 49.50 |
| Random unusual | 9.16 | 12.88 | 9.50 | 5.25 / 41.25 |
| Most extreme | 4 | 11 | 6 | 4 / 45 |
| Coverage | 14 | 15 | 9 | 6 / 51 |
| Balanced coverage | 14 | 16 | 10 | 6 / 44 |

The second and third columns count faults with at least one earlier win inside the [TT1131 radius](../tt1131_practice_recurrence/README.md). The 24-example balanced rule reached seven of 23 TT969 misses and seven of 21 TT994 misses. No fault had five nearby examples in either balanced archive. On the 512 draws of 24 uniform examples, 90% of optical counts fell between one and eight, with a maximum of eleven. The random unusual control ranged from four to fourteen. Balancing outcomes did not improve optical coverage over the simpler coverage rule at 24.

[TT1156](../tt1156_active_collection/README.md) fixed the comparisons before scoring. All 130 unusual historical targets were on launches disjoint from practice by both ID and initial shot fingerprint. Outcomes were known from earlier studies. For the four nearest demonstrations from distinct launches, use the [TT1105 referee](../tt1105_replay_physics/README.md), the current arm posture at control six and the demonstrated drive from the same control. Recompute encoder feedback. The demonstration drive receives no later camera changes. The tool scored the first four uniform and four unusual archives and all three fixed archives. Sharing repeat trials reduced 5,720 requested attempts to 4,295 distinct target and movement pairs. All 130 original awards reproduced. The motor stage took 47.34 process CPU seconds excluding subprocesses.

The union over four assumes perfect hindsight. It is a diagnostic for movement availability only. There was no new game, live use of rehearsal or online qualification. The earlier [mount issue](../tt1063_bounce_replay/README.md) applies. [TT1159](../tt1159_coached_transfer/README.md) checks the supply of actual practice repairs.

[Protocol](protocol.json) · [Optical coverage](optical.json) · [Ordered candidates](nearest.npz) · [Motor results](summary.json) · [Trial matrix](trials.json.gz) · [Source](../../scripts/experimental/tt1157_collection_transfer.py)

With `PYTHONPATH=.:src`, `MUJOCO_GL=egl` and one BLAS, OpenMP and LP thread, run `.venv/bin/python -m scripts.experimental.tt1157_collection_transfer optics motor --core 1` on an available core.
