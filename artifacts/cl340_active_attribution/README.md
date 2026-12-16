# CL340 · Separating transient errors restored two openings in active play

[Plan](PROTOCOL.md) · [Player](../../scripts/continual/active_attribution.py) · [Verification](../../scripts/continual/active_attribution_score.py) · [Scores, timings and first differences](results.json)

Repeat the 16 ordinary outbound recovery games with only the persistent table update changed. The [CL339 rule](../cl339_separate_surprises/README.md) attributes a share of the crossing error to a change already visible before the bounce. The learner carries memory through four games at a time. The first attempt in each group matches the previous player, and every subsequent movement can use earlier observations. No forecast correction during the current stroke. The player still uses an acquired contact library, a designed readout and two external cameras.

| Player | Legal returns per group | Total | Median | Immediate failures |
|---|---|---:|---:|---:|
| Earlier outbound | 3, 5, 8, 2 | 18 | 1 | 6 |
| Outbound with separated update | 6, 5, 8, 4 | 23 | 1 | 4 |
| Earlier hold after movement | 3, 6, 8, 5 | 22 | 1 | 4 |

Passed the development gate. Compared with earlier outbound, 3499 and 9880 both regained an opening win with no other opening loss. Five starts lengthened and two shortened. The remaining twelve starts outside the motivating four gained three total. All three net extra returns there came from one game on 15328, so this is fragile evidence. Against holding the aggregate advantage is one. These launches include prior diagnosis and repeated historical practice. No independent replication or qualification.

The first game of each group reproduced the original opening. Two games diverged at the second incoming cue in that same game. An initial scoring check wrongly required identical behavior throughout the first game. The corrected check verifies agreement through the first movement, allowing the first update to affect the next cue. All actions reissued from public observations and all games independently verified in native physics. The opponent delivered 23 later offers on 23 legal arm returns, 19 with multiple changes and nine consecutive by the audit. Small sample. Each offer used the first choice. All 4,234 policy calls finished in 4.81 ms or less. Full rendered control missed 724 deadlines.

In a scratch CL161 checkout run `python -m scripts.continual.native_batch active_attribution 0 1 2 3` then replace the module name with active_attribution_replay. Run `python -m scripts.continual.active_attribution_score` for verification. Worker CPU 186.21 seconds for games and native replay.
