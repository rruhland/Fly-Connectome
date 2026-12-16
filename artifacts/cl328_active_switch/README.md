# CL328 · Operating the changed arm improves, then the prior controls interfere

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/active_switch.py) · [Public reissue and native replay](../../scripts/continual/active_switch_replay.py) · [Scores](results.json) · [Diagnostic code](../../scripts/continual/switch_diagnosis.py) · [First differences and evidence](diagnosis.json)

Use the same 16 starts per arm from TT2416 and TT2417. Those earlier development panels exclude the 103 motor-practice and 40 CL324 test IDs. They are not fresh qualification inputs. No assisted opener. Carry CL327 memory through each panel and change command coupling twice without notification. The actor observes current camera tracks, joint readings and public receipts, estimates its local starting reference from quantized encoders, and issues five joint commands each tick. No hidden true reference. The nominal target forecast is fixed at the public incoming cue and the same map is used until the next cue. The first 12 encoder transitions supply updates. Earlier table practice still supplies goal posture, velocity and deadline.

| Games in each panel | Positive panel, online / frozen | Negative panel, online / frozen | First legal returns gained / lost across both |
|---|---|---|---|
| Initial change, 1–8 | 5 / 0 | 5 / 2 | 3 / 0 |
| Original interface, 9–12 | 2 / 5 | 0 / 4 | 0 / 5 |
| Change again, 13–16 | 0 / 0 | 1 / 2 | 0 / 1 |

**Stop this controller.** The initial improvement replicated in both panels. It did not survive active switches. Both players made 13 legal returns with median zero across 32 starts. The online player lost immediately 24 times versus 21 frozen. Best online streak three. All 45 offered balls per player triggered the controller. The online arm contacted 35 including 28 on first offers after serves. A touch still often led to a fault. Fifteen online games ended on the player's own half.

### Which signal arrived too late?

The very first game of each panel reproduced the frozen policy. Every other start diverged at its first incoming attempt with identical observations up to the first command difference. In games 9–12 the initial weight on the learned correction stayed above .82 on the positive panel and above .999 on the negative panel. On both panels each of the four opening movements actually gave new predictive evidence for the original interface. On the negative panel the accumulated log odds before game nine were +19.2. The next four opening observations contributed about −3.2, −.8, −2.6 and −.8. The correction remained active. On the positive panel the odds finally reversed just as the changed interface returned. At the first movement on that return its weight was .01. This is direct evidence of stale belief. The importance of changes to the learned map itself still needs an intervention. No claim that correcting belief would recover all the losses.

### Verification and limits

Both runs reproduced all commands from public histories. A separate native reissue verified delivered commands, joints, events, placements and streak counts. After one real opponent miss at a count of one the new serve scored zero and the arm added two more returns. One initial unplayable feed occurred for each policy. The opponent legally answered 12 of 13 online returns and all 13 frozen. Pooling the two policies repeats inputs. Ten online replies involved multiple changes, three in succession by the audit rule. This does not establish opponent coverage or the 99% target.

All 5,155 online policy calls finished in 10.25 ms or less. Under concurrent rendering 1,839 complete control loops exceeded 16.67 ms. The setup uses fixed simulated time and cannot claim a real-time camera loop. Final live runs and replays used 541.05 worker CPU seconds, excluding interrupted attempts, extra verification, compiler subprocesses and scoring. The initial wrapper assumed a reserve ID had a shot in the opening deck, which failed on a continuation. A restart was interrupted to fix an external data hash path. Final runs use TT462 measured continuation serves. Its independent witness re-derived every draw. The raw external feed SHA256 is recorded separately in each live file. No change to starting assignments or the actor.

Under CL161 settings, with the historical measured feed at the path in TT243, run `python -m scripts.continual.native_batch active_switch_trials 0 1 2 3`, then repeat with active_switch_replay, then run the modules active_switch_score and switch_diagnosis under scripts.continual. Use a scratch checkout for regeneration.
