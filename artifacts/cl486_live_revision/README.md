# CL486 · Reconsidering a movement during play

[Plan](PROTOCOL.md) · [Player](../../scripts/continual/live_revision.py) · [Verifier](../../scripts/continual/live_revision_score.py) · [Results](results.json) · [Tests](../../tests/test_live_revision.py) · [Fresh launches](../cl488_fresh_revision/README.md)

An independent review by motor_library found [CL424](../cl424_packet_revision/README.md) had never been tested in complete games. On the CL463 frozen history six of seven offers with at most four consecutive inward camera packets were losses. On four faults at two returns, the initial crossing forecast was about 88–158 ms late relative to a later public observation. This particular subgroup and development panel informed the decision.

Keep the trained [CL463](../cl463_reply_value/README.md) frozen direction preference. After four more 60 Hz cycles, use a velocity discrepancy to weight a second arrival estimate and retrieve a new five-axis command sequence. Reconcile the accumulated difference over the next four cycles. Only revise on the short histories. The unit comparison takes the discrepancy weight unchanged. Online scales it by a one-coefficient ridge fit from later observations of the incoming ball. Learn on long and short approaches, including eventual failures. No future observation changes an earlier command. The estimator updates before the player receives the outcome. Reset clears the fit on each new streak. The inherited optical forecast, cue, retrieval and recovery remain structured assistance.

| Matched player | Total | Median | Immediate failures | Reached three | Halves | Best |
|---|---:|---:|---:|---:|---:|---:|
| Original frozen | 60 | 2 | 4 | 9 | 39 / 21 | 11 |
| Unit correction | 72 | 3 | 3 | 13 | 45 / 27 | 11 |
| Rolling correction | 69 | 3 | 3 | 14 | 44 / 25 | 11 |
| Reset | 63 | 2 | 4 | 10 | 39 / 24 | 11 |

**Keep within-movement revision.** Online altered motion in seven games vs original, lengthened five, shortened one and saved the opening of 8395. Removing its best gain left +6 vs original and +3 vs reset. The four two-return failures each made it past two. Unit also improved both halves and retained +8 excluding its best paired gain. The extra fitted coefficient lost three returns vs unit. Reject a continuing advantage on these development data. Compare independently on CL488. All 72 new terminal games passed command reissue and independent native replay, with the original 24 drawn from CL463. An initial worker launch was interrupted before it saved games to disable CL405's unused residual reader while counting optical writes.

Online received 69 legal replies to 69 returns, with 45 multi-axis changes and 21 back-to-back changes by CL349. Policy p99 .90 ms. The full simulated camera and policy loop had 1,357 misses over 9,828 ticks. The inherited target count is based on alternating requested signs, independent of the actual direction chosen by CL463. Do not interpret it as aim accuracy.

CL463 environment, same allocation. Run `python -m scripts.continual.native_batch live_revision 0 1 2`, repeat with slots 4–6, then `python -m scripts.continual.live_revision_score`. Primary implementation and evaluation, 1,146.80 worker CPU seconds, 279.85 + 203.46 seconds elapsed.
