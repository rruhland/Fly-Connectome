# CL399 · A common warm start did not establish continued improvement

[Protocol](PROTOCOL.md) · [Transfer](../../scripts/continual/intent_transfer.py) · [Audit](../../scripts/continual/intent_transfer_score.py) · [Evidence](0/results.json)

Initialize the anticipatory policy from the first two CL398 games, ten public camera-to-movement examples. Keep the same frozen direct table readout across all roles. Test the 16 CL174 development launches, disjoint from CL398 in both ID and physical release fingerprint. The roster was used for other research. CL183 was reserved for replication only if a comparison passed.

| Role | Legal returns | First / second half | Median | Best | Second shots | Low descending later |
|---|---:|---:|---:|---:|---:|---:|
| Continue across games | 59 | 20 / 39 | 4 | 12 | 13/15 | 3/9 |
| Fixed after training | 54 | 15 / 39 | 2.5 | 11 | 13/15 | 3/10 |
| Reset to warm start each game | 55 | 23 / 32 | 3 | 10 | 12/15 | 6/11 |
| Wait until ordinary cue | 58 | 20 / 38 | 4 | 7 | 14/15 | 3/8 |

All had one immediate failure, the same launch. Continuing gained five vs fixed but all five came from the first half. It gained four vs reset and one vs waiting. Removing the best paired gain leaves zero, −4 and −7, respectively. Versus waiting it lengthened two games, shortened six and tied eight. The highest total is insufficient to claim progress from past experience. None of the three preregistered comparisons passed. Stop here. No CL183 continuation.

All 15 shared second opportunities matched by projected incoming motion after the bounce. Continue saved one over Reset and displaced one vs Wait. In an exploratory ceiling check, all four succeeded on 12 and at least one on 14. The best per-shot selection among these four would only tie waiting. In CL398 the corresponding counts were 12 and 15 out of 22, where the learned policy already achieved 15. This limits the case for a more elaborate selector here. These counts cannot predict how selecting different actions would change later replies.

Continue made 44 of 59 later shots and all 59 of its legal returns received a reply. Of those replies, 48 changed multiple dimensions together and 29 had consecutive changes by the existing audit. Wait had one opponent miss and a new serve. The next arm award added one in the same streak. The small panels cannot establish a 99% opponent rate with confidence. No claim of table qualification or unassisted acquisition.

Run `python -m scripts.continual.native_batch intent_transfer 0 1 2 3`, then repeat with 4 5 6 7 and run `python -m scripts.continual.intent_transfer_score 0`. Compare the four opening prefixes, strict prior-only predictions, exact public reissue and independent native replay. The historical field `history` records the frozen optical estimator throughout. Use `lesson.n` and `updates` for the anticipation memory.

On the eight second shots lost by every role, all four variations agreed on contact and terminal reason in each case. Low descending IDs 8606, 12473 and 7795 ended at a fixture without a racket contact, and 7391 went to the floor without contact. Each role contacted the other four. IDs 5777 and 13395 ended on the arm's half, while 15374 and 2924 reached the floor. This retrospective split is a diagnostic for the next experiment.

All 64 runs passed direct reissue and independent native verification. The wait control's opponent miss preserved the count at three. Every recorded reply to Continue used the opponent's first choice. Simulation and replay consumed 1,061.20 CPU seconds, 210.37 and 147.12 s elapsed. Continue policy p99 1.03 ms with three deadline overruns in 7,954 steps. Full camera plus policy p99 37.26 ms with 999 overruns under concurrent rendering.
