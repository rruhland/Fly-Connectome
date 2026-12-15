# CL075 · After one failed bounce, the arm lost fewer opening shots

[Protocol](PROTOCOL.md) · [Reserved roster](../tt2400_cl075_roster/allocation.json) · [Player](../../scripts/continual/live_roll.py) · [Audit](../../scripts/continual/live_roll_score.py) · [Results](results.json)

**A correction transferred across tasks. Its precise size did not earn its keep.** The estimate from the first visible impact of a failed simulated paddle bounce eliminated five opening failures on the same 16 table starts. A simpler .12 rad correction in the measured direction did that too and scored six more returns. Both beat zero on three of the four attachments. Leave the precision question open and keep the direction control. No fitting to this roster.

| Memory | Total returns by twist | Total | Median | Best | Immediate failures | Opponent replies |
|---|---|---:|---:|---:|---:|---:|
| Zero | 8, 5, 1, 2 | 16 | 1 | 4 | 5 | 16/16 |
| Measured | 6, 7, 5, 10 | 28 | 1 | 5 | 0 | 28/28 |
| Direction | 6, 8, 8, 12 | 34 | 2 | 8 | 0 | 33/34 |

**Procedure.** The four CL072 twists were +.08, −.08, +.16 and −.16 rad with a 98 mm grip. One wrist-camera estimate per attachment from [CL073](../cl073_impulse_roll/README.md) followed it from a bouncing fixture to the stand and stayed fixed over four starts. This is a designed single-parameter update based on motion during a failed release. The task switch was explicit. Table strokes used TT2051, two external cameras and joint observations. There was no further learning at the table. The four shared memories and reactive replies limit independence.

TT1126 excluded earlier cards and reserved 16 fresh openings plus 16 continuation IDs. The referee recounted 48 complete simulated streaks ending at arm failure. The audit matched each opening through the public observation before the first stroke and reconstructed 3,522 five-joint commands. Each method encountered one unusable feed. In [the direction game with an opponent miss](case-1/sign/direct/fixed-03.json.gz), one return survived the replacement serve and the next legal stroke took the count to two. The opponent's reply rate there contributes to 97.1% across that method. The two perfect samples are small.

**Later shots.** On actual replies bouncing at least 1.10 m from the net, the arm scored 4/4, 7/7 and 7/7 respectively. On shallower ones it scored 1/12, 5/21 and 10/26. These are different incoming sequences after the opening. Direction faced lateral positions from −.254 to .247 m, depths .587 to 1.194 m, pace 2.44 to 4.25 m/s, angles −13.0° to 13.7° and rises 2.00 to 3.52 m/s. It scored 13/25 on multiple changes, 6/11 on successive multiple changes and 6/13 on the spin-change subset. Measured scored 10/20 and 4/8 on the first two. The corrected panels used the first proposed opponent target every time. With zero correction one reply used the third choice. Separately, each corrected panel had one depth-family delivery without preview proof. The stand still uses clamp target maps and has no independent breadth certification. Two measured and one direction streak ended on fixture contact. This is far short of qualification.

Recorded play cost 275.28 CPU seconds excluding launches and audit. The original allocation is part of the repository. For native regeneration, use a clean copy with the archived case folders moved aside, keeping the allocation. Run each slot 0 through 3 and each role stay, after_miss and sign with the first command below. The last two commands check the archive without replaying the physics.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.live_roll 0 after_miss
.venv/bin/python -m scripts.continual.live_roll_score
.venv/bin/python -m pytest -q tests/test_live_roll.py
```
