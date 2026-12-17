# CL405 · A direct learned motor reached median two in live simulation

[Plan](PROTOCOL.md) · [Motor and learning](../../scripts/continual/experience_attention.py) · [Audit](../../scripts/continual/experience_attention_score.py) · [Evidence](results.json) · [Tests](../../tests/test_experience_attention.py)

Use the 70 original CL404 demonstrations and a fixed optical observer. The joint readout has no access to the geometric teacher. The assisted cue, chosen direction, forecast and recovery to the starting posture remain. At the cue the readout commits to a sequence. A later public measurement is used to improve future attempts. The motor cannot yet revise the active sequence.

Subtract the motion that the original motor would have issued given the late observation from the planned sequence at the cue. Clip each difference to ±.24. Store the difference on success and its negative on failure, keyed by the late observation and direction. Recall up to eight recent or older neighbors by Gaussian similarity with unit weight on zero correction. Align their differences to the new time to arrival. The blind control always stores the positive difference. Reverse flips the sign of the outcome credit.

| 24 development games each | Total | Median | Zeros | Best | Later legal / offered | Six-game totals |
|---|---:|---:|---:|---:|---:|---|
| Signed | 47 | 2 | 3 | 4 | 26/47 | 13, 14, 10, 10 |
| Fixed | 42 | 2 | 3 | 5 | 21/42 | 15, 13, 8, 6 |
| Blind | 41 | 1 | 3 | 5 | 19/40 | 12, 12, 6, 11 |
| Reverse | 41 | 1 | 3 | 7 | 20/41 | 18, 8, 7, 8 |

**Keep the fixed motor as an acquired reference. Stop this write rule.** Signed beat fixed by five overall and three excluding the best difference. It trailed by one in the first half and led by six in the second, missing the declared test. No opening saves or losses versus fixed. It gained six over either other credit rule. It returned 4/11 low descending offers vs 1/12 fixed on different trajectories. The historical assisted CL384 frozen returned 46 total. These data neither qualify the player nor demonstrate general improvement.

The signed player observed a late measurement on all 71 offers. All 47 wins and the first 23 faults updated memory by the next attempt. The last failure remains pending until another start. Only blind had an opponent miss, with the count preserved on replacement. All 96 games and feeds had independent replay and all public actions and histories matched. The signed opponent returned all 47, including 35 multi-axis changes and 15 repeated changes. This is a small sample. With four concurrent workers signed policy p99 was .681 ms, maximum 7.544 ms. The full loop with camera had p99 42.028 ms and 1,001 of 7,707 calls late.

**Credit limitations.** An independent Sol 6.2 high reviewer motion_review flagged a risk with giving credit to the whole intended movement. The primary added an issued-prefix audit. On signed, 57/70 updates used fewer than 46 commands before recovery or termination, 45 included nonzero unissued differences and these comprised 2.98% of the absolute clipped difference. 67.75% preceded the late observation. The prediction also includes previous recalled corrections, so some writes may recycle older corrections. Future credit tests should use actual executed commands and explicit terminal feedback. The actual inter-point transitions here consist of one confirmed opponent miss and otherwise arm faults across games. No inference about other restart reasons.

Under CL161 settings run `python -m scripts.continual.native_batch experience_attention 0 1 2 3`, repeat with slots 4–7 and run `python -m scripts.continual.experience_attention_score`. 954.00 worker CPU seconds with 194.33 and 121.50 s elapsed. Model usage telemetry unavailable.
