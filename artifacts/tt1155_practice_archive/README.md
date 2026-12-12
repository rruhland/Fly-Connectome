# Independent wide practice archive

The collector had **696 actual approaches on 130 distinct measured launches** across 126 earlier assignments. Some assignments continued after opponent errors. All launches have distinct nine-component initial shot fingerprints and distinct IDs. Duplicate optical cues were absent. Rallies can contribute multiple related approaches, so [TT1156](../tt1156_active_collection/README.md) retains at most one demonstration per launch.

| Historical request schedule | Launches | Approaches | Legal | Unusual at +6 | Unusual and legal | Launches with an unusual win |
|---|---:|---:|---:|---:|---:|---:|
| Mixed | 76 | 396 | 325 | 154 | 92 | 44 |
| Left | 18 | 129 | 112 | 76 | 61 | 12 |
| Right | 24 | 105 | 81 | 45 | 22 | 8 |
| Forward low | 12 | 66 | 54 | 15 | 5 | 4 |
| All | 130 | 696 | 572 | 290 | 180 | 68 |

These were physical TT817 practice points with ordinary openings and the usual fallback. Request schedules describe the course, without implying that a flight actually reached the requested sector. The archive uses mixed TT856, TT873, TT919 combined, TT934 early and TT957, left TT859 carry first six and TT864 carry, right TT874 carry and TT894, and forward-low TT962. The other TT859 launches repeat TT962 assignments. Different historical controllers produced these responses, so the course differences cannot establish a causal advantage for any schedule.

The selector gets public camera cues, the award and point boundaries. It uses [TT988](../tt988_public_support/README.md) distance from the first 24 TT905 starts, with the original threshold 1.25157. Measured launch metadata is for checking independence. The separate motor archive contains recorded drives on wins only. Compute each drive by adding TT1005 encoder feedback to the original signed command at that control, starting at +6. Unused suffix entries and failures are zero. A command's observed movement can depend on later camera and body readings. As a demonstration, the stored drive is fixed and only the encoder feedback is recomputed.

[Public observations](observations.npz) · [Demonstration drives](drives.npy) · [Inputs and provenance](summary.json) · [Source](../../scripts/experimental/tt1155_practice_archive.py) · [Tests](../../tests/test_tt1155_practice_archive.py)

Run `.venv/bin/python -m scripts.experimental.tt1155_practice_archive` from the project root with `PYTHONPATH=.:src` and single-threaded BLAS and OpenMP.
