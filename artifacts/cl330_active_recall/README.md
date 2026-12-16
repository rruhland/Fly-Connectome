# CL330 · Motor memory without a supplied archive time

[Protocol](PROTOCOL.md) · [Actor](../../scripts/continual/active_recall.py) · [Verification](../../scripts/continual/active_recall_score.py) · [Scores](results.json)

The player now has an ordinary mapping and an adaptive one. Each movement starts with a blend based on how well the adaptive mapping explained the last movement. Six measured joint transitions after the cue, compare the errors in predicting the current motion under each map. Use the better one to continue the movement and reconstruct the accumulated local reference from the commands already sent. At twelve transitions mix the earlier and updated estimates in proportion to new evidence, including uncertainty from the difference between their means. These windows limit which observations affect the mapping. Each of 32 development starts per policy ran until an arm failure. No switch times or true delivery telemetry went into the policy.

| Method | Initial change A / B | Ordinary A / B | Change returns A / B | Total | Immediate failures |
|---|---|---|---|---:|---:|
| Recognize and reconstruct | 0 / 5 | 6 / 8 | 0 / 2 | 21 | 20 |
| Always ordinary after 100 ms | 0 / 2 | 5 / 4 | 0 / 2 | 13 | 21 |
| Recognize without reconstructing | 0 / 5 | 4 / 5 | 0 / 7 | 21 | 20 |
| CL328 cumulative | 5 / 5 | 2 / 0 | 0 / 1 | 13 | 24 |
| CL328 frozen | 0 / 2 | 5 / 4 | 0 / 2 | 13 | 21 |

**Stop this version.** The median stayed zero throughout. Recognizing and reconstructing saved one opening against frozen (9615), losing none, and saved six versus cumulative while losing two. Most additional returns came after the opening, where the subsequent shots also changed. Every ordinary opening chose the original mapping. The player kept all seven frozen opening wins there. It made no legal returns in either changed phase on A even though six of eight initial choices correctly favored the adaptive map. Reinstating the change produced zero net gain over always reverting. Reconstructing restored one ordinary opening but lost one on recurrence relative to changing the inverse alone. A useful signal can coexist with inadequate accuracy of the remembered transformation. The few starts and two synthetic changes limit interpretation.

The 96 new games and both archived CL328 baselines passed public reissue. Independent native replays covered actions, actual joints, events, placements and streak counts. The main player received 21 later offers on 21 legal returns, with 17 multi-property changes including five consecutive ones. This is a small opponent sample. The 5,808 policy calls took 2.69 ms at p99, maximum 10.60 ms. Full rendering plus control missed 1,056 deadlines. New worker CPU 601.84 seconds for games and replay, excluding compilation and scoring.

Use CL161 settings with the TT243 measured feed in a scratch checkout. Run `python -m scripts.continual.native_batch active_recall 0 1 2 3` then slots 4 and 5. Repeat with active_recall_replay. Run `python -m scripts.continual.active_recall_score`. Slots 4 and 5 reuse the first pair of cores and put the inverse-only pair under inverse/.
