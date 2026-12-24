# CL826 · One release supplied 141 of the 143 additional active hits

[Protocol](PROTOCOL.md) · [Continuation](../../scripts/continual/second_ends.py) · [Mechanical replay and scoring](../../scripts/continual/second_ends_score.py) · [Results and hashes](results.json) · [Tests](../../tests/test_second_ends.py)

**Every unfinished flight ended.** On 81420 the CL818 control that rotated the learned tool coefficients by four reads sustained 43 consecutive active hits. Seventeen reached the 140–180 mm band. Its final contact was 14.52 s after release. Remove 81420 and that controller's best falls to four. No controller sustained more than seven on any other release. The median longest run across the 24 offers was one to two for every controller.

All 14 policies were still playing on that same release at two seconds. Three other open cases came from 81438, one from 81416. Of 18 extensions, four remained open at eight seconds, all on 81420. All four ended before 30 seconds. Across the 18, 17 ended off the blade and CL825 on 81416 settled. The full set had 175 edge losses and 161 settled outcomes, with zero still open. These are repeated comparisons on the same 24 simulated second offers. The 336 combinations include misses. The four separate waiting controls per policy stayed inactive in their original windows.

## Effects of the cutoff

Each active hit requires upward local paddle speed above 50 mm/s and at least 45 mm of rise. The opening was passive. Pairs require active hits two and three, and through fourth requires hits two through four. **No pair or through-fourth classification changed.** At two seconds the seventh impacts for CL814 rotated and return on 81420 lacked enough recorded rise to count. Both became active. Extending from eight seconds also completed the rise for hit 23 under CL817 update and hit 24 under CL818 table. Other additions were later hits.

| Study and role | Pairs / through fourth | Active hits at 2 s → final | In band | Median run | Best | Active / in band without 81420 | Best without 81420 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [CL814](../cl814_second_drop/README.md) reset | 10 / 5 | 35 → 45 | 15 | 1 | 15 | 30 / 5 | 5 |
| CL814 carry | 10 / 3 | 38 → 44 | 8 | 1 | 11 | 33 / 6 | 4 |
| CL814 rotated | 8 / 3 | 36 → 43 | 2 | 1 | 10 | 33 / 2 | 7 |
| CL814 return | 12 / 5 | 40 → 45 | 2 | 1.5 | 9 | 35 / 2 | 5 |
| [CL817](../cl817_tool_update/README.md) update | 11 / 3 | 40 → 57 | 25 | 1 | 22 | 35 / 5 | 4 |
| CL817 shift | 5 / 4 | 27 → 51 | 16 | 1 | 29 | 22 / 3 | 3 |
| [CL818](../cl818_departure_clock/README.md) departure | 12 / 3 | 40 → 43 | 6 | 1.5 | 8 | 35 / 5 | 4 |
| CL818 table | 10 / 3 | 38 → 62 | 23 | 1 | 29 | 33 / 5 | 4 |
| CL818 rotatedTool | 10 / 3 | 38 → 76 | 21 | 1 | 43 | 33 / 4 | 4 |
| CL818 advance | 10 / 4 | 37 → 37 | 4 | 1 | 4 | 34 / 3 | 4 |
| [CL820](../cl820_motion_tail/README.md) tail | 11 / 5 | 41 → 48 | 7 | 1 | 12 | 36 / 4 | 4 |
| CL820 fixed | 11 / 3 | 37 → 37 | 6 | 1 | 4 | 33 / 5 | 3 |
| CL820 command | 11 / 4 | 40 → 41 | 6 | 1 | 6 | 35 / 5 | 4 |
| [CL825](../cl825_target_region/README.md) region | 13 / 4 | 43 → 44 | 7 | 2 | 6 | 38 / 5 | 4 |

Across all policies, the count of active hits rose from 530 to 673 and hits in band rose from 81 to 148. Release 81420 alone accounts for 208 of the final 673, including all 67 additional hits in band. Omitting each role's own best release gives the same exclusions except for CL818 advance. Its best was on 81438, leaving 33 active hits, four in band and a best run of three. With the common omission the apparently large CL818 advantage for rotatedTool over departure reverses from 76 versus 43 to 33 versus 35. A single long run provides weak evidence for choosing a controller. The original study decisions stand.

## Continuity and verification

Check original file hashes and read each study's own roles once. Recreate the [CL807](../cl807_scene_ready/README.md) setup, first offer and separate supervised empty-space recovery via CL814 continuation. Include prior optical receipts through CL817's attachment for the later studies. Preserve the ongoing actuator, disturbance, blade, geometry and public observation rules. Regenerate the entire second offer to index 239 and, only if still open, to index 899. Compare all detections, observations, issued commands, motion and contacts against each shorter run exactly, with only unfinished rises allowed to increase. The longer run starts from the same full history. There is no new grant after expiry.

Store only additional reads and detections plus updated contacts and ending status in the compressed files here. In total 5,880 further reads include 1,709 new detections, as camera input ceases after expiry. Reassemble every extended history and reissue the public packets through a separate mechanical replay. Check recovery, the reconstructed shaft observations, limits, commands, measured motion, collisions, termination and the original scoring criteria. Held movement continues through each audit horizon, so terminal pose or motion statistics would have unequal observation windows. The study changes no controller and establishes no first-drop, native table or physical result.

Use the CL814 environment with OpenCV 4.12.0.88, the pinned public Desk 65 object and one numerical thread per worker. Two-worker generation used 195.81 Python CPU seconds and verification used 19.88, excluding Node and tests. Three file-only tests passed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.continual.second_ends
python -m scripts.continual.second_ends_score
python -m pytest -q tests/test_second_ends.py
```
