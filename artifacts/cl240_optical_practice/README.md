# CL240 · Better teacher actions with public forecasts

[Protocol](PROTOCOL.md) · [Teacher](../../scripts/continual/optical_practice.py) · [Verification](../../scripts/continual/optical_practice_score.py) · [Results](results.json)

The [CL239](../cl239_workspace_motor/README.md) teacher previously used future ball flight. Here continue the frozen CL225 camera forecast in both directions around the receive plane. Keep the historic preparation up to the paid cue and use the measured joints and calibrated arm model. The loaded variant requires each joint displacement divided by time until encounter to be at most 3 rad/s, chosen from the exploratory CL239 result. All 52 comparison inputs are disjoint from the 103 practice arrivals by launch and from CL239. All original comparison controls reproduced. The geometric search still uses a static clearance teacher. It is too expensive for live control.

| Proposal | Practice first of 103 | First legal A / B | First stable A / B | Any legal A / B | Any stable A / B |
|---|---:|---:|---:|---:|---:|
| Original four CL223 | — | 12 / 15 | 10 / 12 | 17 / 24 | 17 / 22 |
| Restricted | 54 | 14 / 15 | 11 / 13 | 14 / 17 | 13 / 16 |
| Wider | 30 | 9 / 4 | 7 / 4 | 11 / 8 | 11 / 7 |
| Wider with loaded travel | 67 | 15 / 20 | 12 / 18 | 20 / 26 | 17 / 22 |

A has 23 inputs and B has 29. Stable means nominal and both ±1 mm offsets. Missing slots always fail. Relative to the original first choices the travel-limited rule gained 13 and displaced five. The four proposals together covered an additional five nominal cases without losing one, while four stable cases were gained and four lost. The unchanged bank is still useful. Three of the new stable opportunities came on inputs where none of the four original actions won.

Both preregistered criteria passed. The 103 practice inputs supply 380 attempts, 269 nominal successes and 111 faults for a [direct learner test](../cl241_aim_memory/PROTOCOL.md). The camera prior used those practice inputs. No improvement in complete rallies has been established.

Run python -m scripts.continual.optical_practice for missing shards and python -m scripts.continual.optical_practice_score under CL161 settings. 2,348 branches taking about 135 worker CPU seconds.
