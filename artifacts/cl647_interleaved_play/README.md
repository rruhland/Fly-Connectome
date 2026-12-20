# CL647 · Two active starts, one first drop, six active starts

[Protocol](PROTOCOL.md) · [Bridge between tasks](../../scripts/continual/interleaved_play.py) · [Replay audit](../../scripts/continual/interleaved_play_score.py) · [Results](results.json) · [Tests](../../tests/test_shared_moments.py)

Start with [CL641](../cl641_follow_games/README.md) carry. Reissue two table starts, each with two legal returns, yielding 21,715 new scalar training labels including overlapping durations. Copy the learned arm map into each of four separate [CL644](../cl644_early_pair/README.md) normal conditions, one first drop each. Start from no bounce experience. Reconstruct the post-drop statistics from camera histories, encoders and commands. Keep writing the same statistics during the next six complete table starts. Everything here is simulated. Task-specific sensing, cue readouts, timing, ready posture and the table recovery routine remain.

| Intervention | First drop without / with two extra table starts | Table returns after the switch | Total |
|---|---|---|---:|
| No bounce writes | — | 4, 1, 1, 2, 6, 2 | 16 |
| Drop 0 | 6 / 6 | 2, 4, 1, 2, 5, 1 | 15 |
| Drop 1 | 4 / 3 | 1, 3, 1, 2, 2, 2 | 11 |
| Drop 2 | 8 / 13 | 1, 6, 1, 1, 3, 1 | 13 |
| Drop 3 | 6 / 8 | 3, 3, 1, 1, 2, 1 | 11 |

The extra two starts preceded six more flights across four drops, five of them on drop 2. Both columns already have the table practice prior. This small contrast needs independent replication. Three runs ended at the rim or underside. The shared body has shown no consistent update benefit over frozen or rotated labels in [CL646](../cl646_shared_moments/README.md).

**Active retention failed.** Every continuation lost returns vs no bounce writes. Two retained only 11 of 16, below 80%. No immediate failures in these continuations. This uses six distinct starts repeated four times. The 24 outcomes cannot be treated as fresh games. The preceding matched decision loss of just one win understated the cost in active play. The return games follow different trajectories, so count changes include subsequent effects of the first changed shot.

The pooled post-drop median was two, tied with control. The opponent returned 49 of 50 legal shots. Of these replies, 35 changed multiple dimensions, 14 repeatedly. Five of 8,544 post-drop policy calls exceeded 16.67 ms, with p99 between .72 and 1.40 ms per copy. Full simulation loops exceeded that deadline 1,374 times under concurrent load. All four drops had detectable pre-contact movement but just 6.25 ms of lead. No physical timing or readiness claim.

All 32 complete games had independent native replay. All first two games matched the control's public history, outcomes and commands. Verified every handoff by reissuing the masked first-drop policy from the current memory and checking the next table label count. The first prefix-only attempt stopped because the inherited command-retrieval buffer was enabled with no tapes. Disabled it as in CL641 before any drop ran. With the same private simulation profile run `python -m scripts.continual.native_batch interleaved_play 0 1 2 3`, repeat with slots 4–7 for active games and 8–11 for replay, then `python -m scripts.continual.interleaved_play_score`. Primary implementation and verification, 392.80 CPU seconds.

## What to test next

[Heald, Lengyel and Wolpert (2021)](https://doi.org/10.1038/s41586-021-04129-3) distinguish memory acquisition from changed expression of earlier memories. The authors' [COIN implementation](https://github.com/jamesheald/COIN/blob/796a8dad3861cbc7c5702ae2d0925f2421e9b9eb/COIN.m#L608-L644) predicts context from the previous transition and current cue, then [updates responsibilities after feedback](https://github.com/jamesheald/COIN/blob/796a8dad3861cbc7c5702ae2d0925f2421e9b9eb/COIN.m#L713-L765). A [sequential multidimensional implementation](https://github.com/RichieRich2569/real_time_md_coin/blob/ca4cc4a199932f3d79775195846f168c8972a454/@RealTimeCOIN/private/updateSufficientStatisticsMD.m#L1-L28) separates context statistics and local state dynamics. Neither implementation was used for this test.

The current shared map pools measurements made under 60 Hz table control with held readings and quantized requests at a 30 Hz position bus. Test whether consecutive readings indicate the same observation and execution process. A model can retain the shared body prior and write local statistics on every observation while deciding how much of each correction to express. Use opposite changes of interface within one skill as well as the same interface across skills to separate task identity from execution context. Compare global pooling, explicit isolation, scrambled context and no updates. Require active retention and better acquisition on later movements before advancing.
