# Should the learner bring back a movement that worked twice?

Restoring old, previously successful movements **reduced** actual returns. Both learners started with identical motor memories and all 106 recorded outcomes of trying a learned movement again. Those outcomes involved 93 distinct movements. By then, 59 distinct previously successful movements had left the 768-fragment motor bank. The extended learner could supply one such movement again if the current camera/encoder context was close to its earlier successful use and its local evidence remained positive. This changed the last candidate slot and preserved the search budget. The recent-memory control continued the same original learner. [Assignment](protocol.json) · [Archived confirmed joint programs](confirmed-programs.npz)

| Next 24 full games | Arm / opponent | Median | Zero | At least 15 | Best |
|---|---:|---:|---:|---:|---:|
| Recent memory | 165 / 187 | 4.5 | 6 | 4 | 34 |
| Allow old confirmed actions | 139 / 161 | 3.5 | 8 | 4 | 18 |

Older actions entered 488 candidate lists and ten were directly issued. Eight still owned an observed outcome at the later reward boundary, all successful. That favorable count misses the effects of changing alternative movements in search, subsequent paths, and future training experiences. On the complete scheduled games, eight lengthened, nine shortened and seven tied. The paired change averaged −1.08 arm returns per game, with a bootstrap 95% interval of −4.92 to +2.04. The extended policy lost two physically identical openings on which the recent-memory control had made a legal return, and rescued none. [All 24 games and thresholds](results.json) · [Two matched physical losses](shared-rescues.json) · [Tested extended policy checkpoint](remember.npz)

Across the first three 24-game blocks the original reuse learner accumulated 151, 119 and 165 returns. Ordinary learning on the same scheduled streams produced 129, 143 and 126. The extended-memory condition was tested only on the third block. The full 96-game test continues with the original recent-memory learner. [Final 24 and held exam](../tt220_enduring_reuse/protocol.json)
