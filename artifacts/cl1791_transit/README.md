# CL1791 · Faster travel reached better target poses on paper and lost fourteen returns

On 228 earlier [CL1609](../cl1609_split_pace/README.md) follow-ups, the ordinary cue and CL908 prediction placed 71 estimated contacts outside a 55 mm tangential radius. These included every one of 28 complete misses and 27 legal returns. Reissue from first inward sight at the original and two shifted heights. Prior grades survive the replay exactly. The 157 unflagged movements remain untouched.

[Native trials](../../scripts/continual/transit_native.py) · [Recorded states](trials.json.gz) · [Analysis](../../scripts/continual/transit_score.py)

| On flagged arrivals | Contacts | Legal nominal / −1 / +1 mm | Legal CL914 / CL1102 | Stable | Stable rescues of 28 complete misses | Rapid turns |
|---|---:|---|---|---:|---:|---:|
| Ordinary | 43 | 27 / 38 / 35 | 11 / 16 | 20 | 0 | 49 |
| Teacher at measured speeds | 45 | 30 / 38 / 34 | 13 / 17 | 21 | 0 | 60 |
| Faster travel only | 40 | 13 / 21 / 21 | 3 / 10 | 11 | 0 | 49 |
| Measured with advance knowledge | 48 | 33 / 43 / 42 | 15 / 18 | 26 | 1 | 41 |
| Faster with advance knowledge | 26 | 15 / 21 / 19 | 5 / 10 | 13 | 0 | 66 |

The offline teacher considers folded and extended postures, both faces and a wide contact window. Faster travel allows the full reference command range on the approach, preserving the empirical cap at impact. The two future controls get the later forecast early. No such information can be used in play. Stability requires all three heights. Motion uses 3,694 common intervals.

Of 26 complete misses measurable near the proposed meeting under each ordinary-cue teacher, the faster solve reduced median modeled offset from 110 to 69 mm and outgoing speed error from .58 to .20 m/s. Median actual five-joint error at the intended meeting rose from .058 to .297 rad. Position includes any effects of earlier contact. Even the accelerated hindsight teacher scored zero robust rescues of complete misses despite 16 of 27 measurable proposals meeting the approximate geometric, speed and clearance criteria. The measured-speed teacher retained prior nominal wins and gained three on touched balls but increased rapid turns. Reject distillation. Model what travel the mechanism delivers under load before widening rate limits. Recorded CPU 92.60 s. These were isolated historical arrivals.

[Protocol](PROTOCOL.md) · [Results](results.json) · [Code](../../scripts/continual/transit.py) · [Tests](../../tests/test_transit.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
taskset -c 1 .venv/bin/python -m scripts.continual.transit_native
.venv/bin/python -m scripts.continual.transit_score
.venv/bin/python -m pytest -q tests/test_transit.py
```
