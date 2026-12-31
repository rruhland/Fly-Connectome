# CL2071 · Carried experience saves two third shots

**Median six across all 24 development starts.** With the new observer, 20 games went past two and none ended on the first shot. Its specific update helped on this sample. The effect against the preceding online policy was less robust. One previous 23 became two, best fell to 15, and three of the four short games still ended on a high ball out front. Test new starts before claiming generality. No qualification.

[TT2437 launch allocation](../tt2437_cl2063_roster/allocation.json) · [Online independent playback](carry.json) · [Comparison playback](fixed.json) · [Online clearance](clearance-carry.json) · [Memory question](ATTRIBUTION.md) · [Action comparison](attribution.json)

| Player | Median | Quartiles | Past 2 | Past 10 | Total | Best | Zero | Opponent returns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Online | 6 | 3.75 / 8.5 | 20 | 5 | 165 | 15 | 0 | 165/165 |
| Same player, new writes disabled | 5 | 3 / 10.25 | 19 | 6 | 150 | 15 | 0 | 149/150 |
| [Previous online](../cl2063_rival_stride/README.md) | 4.5 | 2.75 / 8.25 | 18 | 4 | 152 | 23 | 0 | 151/152 |

Online scores in sequence were 8, 6, 13, 4, 15, 2, 6, 3, 2, 5, 15, 8, 8, 11, 1, 3, 10, 15, 5, 8, 2, 6, 4, 5. Six unplayable initial feeds were replaced before scoring. Only a failure by the learning arm ends a streak. Any opponent miss keeps credit, replacement serves add zero and the next legal return adds one.

### What changed

Both new players continue gaining experience with [the existing two optical estimates](../cl2063_rival_stride/README.md). A third readout predicts the approaching ball from a short sequence while the arm is moving. It starts empty and corrects joint commands on the fourth subsequent read in ordinary waits and rejoins. The online player added 67 observations to that map and used it in subsequent exchanges and games. Both actions and measurements follow the [corrected CL2066 interface](../cl2066_rival_retarget/CORRECTION.md). No game label, outcome, opponent target or simulator information enters the action. The simulated optical ball measurements are assisted and this assembly uses an additional public camera viewing the opponent. No real-time or physical claim.

Against disabling the new writes, online gained 15 returns, nine in the first half and six in the second. It went longer 11 times and shorter six. Removing the largest gain left five. First commands differed in 20 of 24 games. On identical incoming shots at the first difference, two losses became legal with no losses in the opposite direction. These were both third shots, on games 2 and 16 counting from one. Extra returns on subsequent trajectories cannot all be credited as paired rescues.

In an additional public-prefix replay we kept both older optical memories from the online history but cleared the new map at each start. At the first difference that exposed each of the two direct saves, this produced the exact alternative action of the missing arm. It reproduced the fixed action at the same first difference on 12 of those 20 games in total. Withholding the new map throughout the game reproduced 13. Some first changes appear even on wide shots because the older learners have already encountered different experiences. No alternative trajectories were scored from these truncated actions.

Against the preceding online arm the new version gained 13 in total, −3 early and +16 later. Ten longer, five shorter. Dropping the strongest gain reduces the sum to zero. This is one chronological run on previously inspected launches, with best performance and central performance moving in different directions.

### Difficulty and motion

Online was legal on 8/13 high fronts, 31/40 rejoining approaches and 37/44 wide ones. Across 141 consecutive opponent replies, lateral movement exceeded 20 cm on 86, depth exceeded 25 cm on 76 and longitudinal speed changed by over 1 m/s on 91. Median time between near bounces was 1.73 s. Three opponent fallbacks vs two with the added writes disabled and one previously. These checks do not establish coverage of every reachable placement.

All 48 new complete games were independently replayed including 643 overhead images and new public command regeneration. No unsupported delivery. Of 157,355 online geometry samples the smallest clearance was 9.70 mm. In the comparison with writes disabled the paddle overlapped the table by 1.98 mm during game three. Counting only before the first intersection there gives 146 total and the same median of five. The comparison has a geometry defect.

Online measured jerk per speed was 945 vs 956 with the new writes suppressed and 933 previously. Rapid reversals/s rose to 4.72 vs 4.36 and 4.18. P99 loop time was 69.7 ms on a shared cloud instance, above one 60 Hz period. Keep investigating smoothness. Some graphics cleanup warnings occurred after game generation on exit. Every completed archive subsequently passed the independent replay.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_renew71.py) · [Tests](../../tests/test_rival_renew71.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_renew71 carry
taskset -c 0 .venv/bin/python -m scripts.continual.rival_renew71 verify carry
taskset -c 0 .venv/bin/python -m scripts.continual.rival_renew71 fixed
taskset -c 0 .venv/bin/python -m scripts.continual.rival_renew71 verify fixed
taskset -c 0 .venv/bin/python -m scripts.continual.rival_renew71_score
taskset -c 0 .venv/bin/python -m scripts.continual.rival_renew71_memory
.venv/bin/python -m pytest -q tests/test_rival_renew71.py
```
