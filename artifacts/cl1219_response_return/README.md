# CL1219 · Does the arm learn after setup?

[Protocol](PROTOCOL.md) · [Installations](../../scripts/continual/response_return.py) · [Motor](../../scripts/continual/response_return.cjs) · [Replay](../../scripts/continual/response_return_score.py) · [Changed response](switch/results.json) · [Steady response](stable/results.json) · [Paired observations](results.json) · [Tests](../../tests/test_response_return.py)

**Three extra powered second contacts on each panel. No net gain in pairs.** The [CL1217](../cl1217_learned_opening/README.md) result of retaining earlier wins failed to repeat. All three players had one missed activation on 121916 per panel. All four held offers per player per panel stayed inactive.

Four new simulated installations with wrist and external views, distinct camera ages, mounting angles and flexible tools. The same shot sequence runs twice per installation. Rebound is .57 or .76, either fixed or switched for drops three through five. Grip and lateral bias change on drops four through six in both. A simulated operator still follows a camera angle hint and the arm runs calibration and preparation. Paired runs use the same seeds and the early drops are duplicates. These are development setups using existing physical models.

| Rebound | Joint and opening learning | Powered first | Powered second | Through third | Through fourth | Total powered | Median / best run |
|---|---|---:|---:|---:|---:|---:|---:|
| Changing | Both | 5 | 17 | 6 | 2 | 31 | 1 / 3 |
| Changing | Opening only after calibration | 5 | 14 | 6 | 3 | 29 | 0.5 / 4 |
| Changing | Joint only, guided | 0 | 16 | 6 | 4 | 27 | 0.5 / 4 |
| Steady | Both | 5 | 17 | 4 | 2 | 28 | 1 / 3 |
| Steady | Opening only after calibration | 6 | 14 | 4 | 1 | 25 | 1 / 3 |
| Steady | Joint only, guided | 0 | 17 | 4 | 2 | 23 | 1 / 3 |

Each row has 32 releases. Powered means upward surface speed above 50 mm/s and at least 45 mm rise. Through third and fourth require consecutive powered contacts starting at the second, regardless of the opening. On the first drop in each room all roles together with their own histories yielded the same aggregate per role of two powered seconds and one pair across four rooms.

- Changing response, joint updates vs startup gave −1, +1, +3, −1 hits by room. No second displaced, but a pair lost on 121929 and a triple lost on 121903. The eight drops immediately after switching or restoring had three powered seconds each. One drop later the learner had six vs four, coincident with grip changes. Matched rapid turns 2.97/s each, jerk divided by speed 766 vs 759 per second squared. Versus guided the learner had twice the powered hits on weak response, 10 vs 5, but lost two triples and increased rapid turns 2.52 to 2.91/s.
- Steady response gave +1, −1, +2, +1 vs startup. Lost a second on 121917 and a pair on 121929. All four learned pairs arose on the last installation. Rapid turns rose from 2.31 to 2.57/s, just beyond the 10 percent limit. The five extra hits over guided were all on weak balls, with five additional powered openings and no net change in later powered hits.
- On the first unannounced change, paired observation histories and issued actions matched through impact. With both memories, first visible differences followed 67–77 ms after contact and action differences 110–138 ms after contact. In the four weak branches this left 127–160 ms before the second collision. The explicit rebound estimate came later with 60–127 ms left in three cases and was absent once. This measures distinguishability in these particular pairs. It does not imply that the first changed pixel identifies a new ball in practice.

[CL1220](../cl1220_joint_exchange/README.md) separates retaining experience from using it immediately. [CL1221](../cl1221_partial_flight/README.md) checks incomplete observations. No controller promotion or physical claim.

Reproduce from the repository root with the CL1199 environment. Python CPU seconds excluding Node were 438.75 and 486.50 for generation and 154.62 and 149.70 for replay. The older contrast output pads room gains with two trailing zeros. Only indices 0–3 have offers.

```sh
python -m scripts.continual.native_batch response_return 0 1 2 3
python -m scripts.continual.native_batch response_return 4 5 6 7
python -m scripts.continual.response_return_score
```
