# CL139 · Four immediate failures recovered on recorded openings

[Plan](PROTOCOL.md) · [Reissue](../../scripts/continual/wide_capture.py) · [Native alternatives](../../scripts/continual/wide_opening.py) · [Recount](../../scripts/continual/wide_opening_score.py) · [Results](results.json)

**All 48 opening attempts hit the racket.** A camera-based wrist turn recovered four of eight losses and displaced no opening wins. For wide serves the original player tended to send the ball across to the opposite sideline. The 12 wide openings were identified by a retrospective study of failures. Improvement on these games alone is insufficient to change the reference player.

| Fixed inputs | Original | Turn toward predicted side | Reverse |
|---|---:|---:|---:|
| 16 CL111 openings | 15 / 12 | 16 / 13 | 12 / 10 |
| 16 CL134 openings | 14 / 11 | 15 / 12 | 13 / 10 |
| 16 CL136 openings | 11 / 8 | 13 / 11 | 7 / 5 |
| All 48 openings | 40 / 31 | 44 / 36 | 32 / 25 |
| Wide opening subset of 12 | 8 / 6 | 12 / 11 | 0 / 0 |
| 67 earned arrivals | 27 / 20 | 28 / 22 | 24 / 17 |
| Wide earned subset of 22 | 5 / 4 | 6 / 6 | 2 / 1 |

Each cell shows nominal legal / legal at all three initial heights including ±1 mm. The first playable serve on each start counts as its opening. A separate post-miss serve on CL134 was legal in every variant. At the first normal movement tick, use TT1730's public track forecast at y = −1.53 m. For |x| above .25 m, add .06 radians times sign(x) to the TT2051 wrist-roll target. No new timing, target search or online updates. On 11598, 12320, 5366 and 5027 the altered stroke landed legally. On 11598 one height shift still failed. Reverse lost every wide opening despite hitting each ball. The wide earned shots had just nine contacts among 22 arrivals for each variant. Steering cannot help when the racket misses.

Reissued each full original game, checking event and placement hashes, then took native onset states. Verified every active TT2051 stroke at onset and original contact and legal labels on all 116 trials. Evaluated alternative tapes with the native local simulator. A zero landing vector on a miss is unavailable. Kept out of all policy inputs. Reused identical tapes away from the threshold. Capture and trial cost 192.27 CPU seconds. These are frozen alternatives at matched histories. [CL140](../cl140_wide_games/PROTOCOL.md) checks the effect on subsequent play.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.wide_capture
# Optional native generation
# .venv/bin/python -m scripts.continual.wide_opening
.venv/bin/python -m scripts.continual.wide_opening_score
.venv/bin/python -m pytest -q tests/test_wide_opening.py
```
