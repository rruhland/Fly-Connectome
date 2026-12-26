# CL1141 · Clearer images also admitted more substitutions

[Protocol](PROTOCOL.md) · [Offline challenge](../../scripts/continual/wall_challenge.py) · [Results](results.json)

On eight [CL872](../cl872_local_contrast/README.md) poses, compare the archived room to the two plain walls in [CL1140](../cl1140_desk_visibility/README.md). Grade the same original two-view decision with displacement and acceleration checks. No motor. Count timely genuine decisions before simulated initial arrival. The 80 challenges include 32 visible holds, eight hidden supports, eight near distractors and 32 displaced substitutions. Eight additional image-identical twins per condition are separate.

| Wall | Timely / 32 | Accepted genuine / 32 | Visible holds / 32 | Hidden / 8 | Near / 8 | Displaced / 32 | Twins / 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 11 | 14 | 0 | 3 | 0 | 9 | 5 |
| Light | 25 | 26 | 0 | 0 | 0 | 18 | 8 |
| Blue | 25 | 26 | 0 | 0 | 0 | 18 | 8 |

Both plain rooms removed three hidden errors and added nine substitution errors. No original timely genuine decision was lost. The displacements of 10, 30, 50 and 70 mm were applied over the first 64 ms. The plain rooms accepted 8, 7, 3 and 0 of eight in order. A single visible rapid descent does not establish identity. The identical twins have exactly the same image hashes and public records as their genuine twins. The substitution mix is an artificial stress test. These rates cannot establish physical risk or authorize release. See [CL1144](../cl1144_fall_interval/README.md).

Run `python -m scripts.continual.wall_challenge --replay` for scoring only. Omit the flag to regenerate. 402.69 Python CPU seconds for the full run.
