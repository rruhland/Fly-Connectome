# Did the expanded search teach the six retained strokes or the surrounding experience?

After 72 actual points with expanded regulation search, the ordinary
frozen receiver scored 187 on 24 new points. After the same 72 assigned
points without expanded search, it scored 100. The strict 20 without
earlier TT124 diagnostic or pilot overlap scored 161 versus 88. The
control stages were already run and are reused unchanged by hash.
[Original full-course result](../tt130_search_transfer/transfer.json)

The expanded bank at point serial 393 contains 768 chronological
fragments. Only 27 belong to six real paid returns whose observed
inbound approach contained an issued extra-search selection. The
classification does not assume every selected move survived later
replanning or caused its reward. Each ablation removes six whole paid
groups and 27 fragments from this same bank, leaving all other values,
their order, and the final serial untouched. Nothing replaces a removed
fragment. There is no training replay or change to the frozen exam.
[Bank checksums and exact slots](protocol.json)

| Removed selected group, game:paid return | Removed ordinary group, game:paid return | Fragment count | Practice games apart |
|---|---|---:|---:|
| 358:13 | 358:33 | 6 | 0 |
| 358:29 | 358:30 | 5 | 0 |
| 369:7 | 375:6 | 4 | 6 |
| 375:12 | 375:9 | 4 | 0 |
| 381:4 | 381:5 | 4 | 0 |
| 381:10 | 381:8 | 4 | 0 |

The ordinary groups contain no issued extra search during their own
paid approach. They are matched one-to-one on exact fragment count
and rally phase, with recency measured both in practice games and
surviving bank slots. Continuous paid-turn and optical time-to-station
differences are also penalized. A four-phase draft forced one matched
group 21 games and 447 slots newer than its source. Before inspecting any
ablation outcomes, the two established-rally phases were merged. This
gave a same-game match differing by about 42 ms in its within-stroke
optical phase. The direct-deletion bank stayed byte-identical and the
original ordinary-deletion bank was never tested.
[Source-only first matching draft](initial-four-phases.json)

The two reduced banks each receive all 24 original draws once. They are
compared with the unchanged full bank and the previous ordinary-trained
bank using the same 28-candidate ordinary controller. Learning is off
throughout. This measures whether the direct groups are necessary in
this particular learned memory. It does not estimate which earlier
choices changed the whole training history or how consistently a new
teacher would shape an independent lineage.

## Completed frozen examinations

| Frozen receiver | All 24 own returns | Strict 20 own returns | All 24 median | Longest |
|---|---:|---:|---:|---:|
| Ordinary training | 100 | 88 | 3 | 24 |
| Full expanded-training bank | 187 | 161 | 6 | 19 |
| Expanded bank without any of the six marked approaches | 178 | 161 | 6 | 30 |
| Expanded bank without the six matched ordinary approaches | 254 | 242 | 6 | 39 |

Deleting all 27 directly marked fragments leaves 90% of the total
excess across all 24 points and 100% on the strict 20. The 101
identical incoming offers across the full and directly reduced banks
end in the same referee result in both. This rules out needing those
retained snippets for the major gain in this lineage. It does not rule
out that the original switches changed what the learner subsequently
practiced or that the small score changes matter in other points.
[Exact direct-deletion commands and referee events](without-direct.json.gz) · [Direct contrast and strict subset](direct-only.json)

Removing the matched ordinary groups produced 67 more returns than
the unmodified expanded bank, with nine longer points, four shorter
points and eleven ties. The three largest gains were 22, 20 and 15.
The held mean change was +2.79 returns per point, with a paired
bootstrap interval of +0.21 to +5.83. None of the 128 physically
matched incoming balls changed legality, so the improved tally came
from different later replies and longer points, not new same-ball
conversions. This one matched deletion shows that it's possible to
remove the same amount of memory and improve this bank's tally. It
does not validate ordinary-fragment pruning or explain all benefits
of expanded search across new training lineages.
[Exact matched-deletion commands and referee events](without-matched.json.gz) · [Completed four-way contrasts and matched balls](report.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt144_retained_ablation seal
nice -n 8 python -m scripts.experimental.tt144_retained_ablation run
python -m scripts.experimental.tt144_retained_ablation report --direct-only
python -m scripts.experimental.tt144_retained_ablation report
python -m pytest -q tests/test_tt144_retained_ablation.py
```
