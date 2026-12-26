# CL1183 · Can a better initial estimate keep the first ball in play?

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/range_play.py) · [Motor](../../scripts/continual/range_play.cjs) · [Replay](../../scripts/continual/range_play_score.py) · [Results](results.json) · [Wide comparison](wide.json) · [Tests](../../tests/test_launch_play.py)

**Three of four first drops reached a second contact, up from none at the same preparation duration.** Replace only the initial ±3° reporting limit of [CL1181 align](../cl1181_ready_span/README.md) with [CL1182 extended](../cl1182_grip_range/README.md). Both use a two-second empty return, the same calibration motions and images, a maximum 18 counts per pitch axis for preparation, and the original active opening. Mean absolute tilt at release across first offers fell from 2.55° to .99°. Median absolute first departure speed along the shaft fell from 245 to 147 mm/s. These four development installations share prior table motor and bounce optical experience. None demonstrates real operation or table-only transfer.

| Same 32 drops | Second contacts | Powered first | Powered second | Second and third powered | Powered hits | Median / best run | Prep flags / 36 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Align, previous estimate | 24 | 6 | 6 | 2 | 14 | 0 / 2 | 3 |
| Range, extended | 27 | 5 | 7 | 3 | 15 | 0 / 2 | 5 |
| Anchor, extended without previous flight associations | 27 | 7 | 7 | 3 | 17 | 0 / 3 | 6 |
| Passive, extended and aiming at second | 30 | 0 | 16 | 3 | 19 | .5 / 2 | 4 |
| CL1178 wide, previous estimate and one second | 25 | 0 | 13 | 3 | 16 | 0 / 2 | 8 |

Physical contacts include passive rebounds. Credit requires paddle speed above 50 mm/s upward and at least 45 mm rise. A flag means more than 1 mm of travel or over 50 mm/s during one of the measured 100 ms preparation windows. All missed the same start on 117522 and left held descents inactive. The strongest total came from aiming the moving arm for the second bounce. That controller still updates its joints and grip. On first drops it delivered two powered hits on 117501, one each on 117510 and 117528 and none on 117519. None of its eight lowest-rebound drops earned credit.

## What did the updates contribute?

Range vs align gained +3, −1, 0 and −1 total hits. It lost powered openings on 117516 and 117528 and had two new sustained motion flags. It retained all powered seconds and pairs. With the extended estimate, adding flight associations vs anchor increased mean mount error from .63° to .92° and lost powered first contacts on 117515 and 117516. The difference came from just one installation. Anchor still updates joint response and tracks relative grip changes with the wrist camera. There is no frozen joint comparison here.

The passive vs [CL1178 wide](../cl1178_frame_age/README.md) comparison combines extended reporting and an extra second of preparation. Hits changed by +2, +1, −2 and +2. Six new powered seconds displaced three old ones, losing the pair on 117523. Four total preparation flags vs eight included a new one on 117519. Matched rapid measured turns fell from 2.05 to 1.73/s and jerk per speed from 686 to 658. The four extra first-drop hits account for the aggregate gain, with later totals 15 vs 16. Do not attribute the gain to updating or to either preparation change alone. No controller qualified.

## Replay

Run `python -m scripts.continual.native_batch range_play 0 1 2 3`, `python -m scripts.continual.range_play_score` and `python -m scripts.continual.range_compare`. The [comparison](../../scripts/continual/range_compare.py) is descriptive. The initial verification assumed CL1175 exposures. Input hashes showed the newer frame timing changed those views. Stopped that verification and recomputed every estimate from the identical CL1181 and CL1183 calibration inputs. No game regeneration. Generation 451.59, completed verification 146.80 and descriptive comparison 1.46 Python CPU seconds.
