# CL936 · Early motion opened three more stable returns in practice

[Protocol](PROTOCOL.md) · [Search](../../scripts/continual/motion_search.py) · [Scoring](../../scripts/continual/motion_search_score.py) · [Results](results.json) · [Tests](../../tests/test_motion_search.py)

Replay 19 CL914 losses flagged by CL935 from the first inward observation. Compare holding at rest and following CL929's sustained rate until the ordinary cue. Both then use the same smooth blend and acquired joint code. For practice only, perturb all five joint displacements, terminal speeds and time. After each of six batches of 16 proposals update the search distribution from the five best codes so far. The teacher uses native outcomes, exit velocity and miss distance. The control keeps the sampling distribution unchanged with identical innovations. The first attempt in every condition is unperturbed. Retest every nominal success at ±1 mm. This check never updates the search.

| Start and search | Any contact | Any legal | Any stable | Best nominal choice stable | Stable attempts |
|---|---:|---:|---:|---:|---:|
| Wait, independent | 11 | 4 | 1 | 1 | 7 |
| Wait, feedback | 14 | 7 | 1 | 1 | 41 |
| Early, independent | 11 | 6 | 3 | 2 | 17 |
| Early, feedback | 15 | 7 | 4 | 2 | 84 |

The unperturbed early join already won two, one stable. Search with early movement found stable options on games 8, 10, 17 and 20. Only 8 also worked with waiting. Feedback added game 20 beyond independent early exploration. It concentrated successes on a few cases and failed the practice threshold. Retain early preparation as a way to expand available movements. This comparison starts on known losses, so it says nothing about preserving prior wins or predicting which movement to make live.

All four stable recoveries were among twelve low balls. On seven higher than 1.1 m the early search contacted six, returned one legally and found zero stable options. [CL937](../cl937_contact_location/README.md) investigates.

Run `python -m scripts.continual.native_batch motion_search 0 1 2 3` then `python -m scripts.continual.motion_search_score`. Recorded CPU 140.27 s.
