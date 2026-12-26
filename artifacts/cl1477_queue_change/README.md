# CL1477 · Recent tracking error regularly overstated command delay

[Protocol](PROTOCOL.md) · [Changing transport](../../scripts/continual/queue_change.py) · [Checks](../../scripts/continual/queue_change_score.py) · [Results](results.json) · [Tests](../../tests/test_queue_change.py)

**Reject carrying the increment fit.** On [CL909](../cl909_intercept_games/README.md) development games 7–14 the retained estimator often called for four extra intervals when the queue contained at most three. On 30 cues it overestimated 28 times, underestimated once and matched once. Four cycles later it overestimated 29 times. Resetting at each new stroke matched 24/34 by then. A match at cue for reset simply means zero extra body delay.

Keep [CL1476](../cl1476_timed_intercept/README.md) unchanged. Without informing the active player, change the two transport times in pairs of games. The optical gain continues learning throughout. Entries give complete streaks in each (camera, command) condition in 60 Hz ticks. Fixed adds two to camera age. Image uses that age alone. Both evaluate the same fit in shadow.

| Rule | (1,1) | (2,3) | (3,0) | (1,1) again | Total | Median | Contacts | Turns/s | Jerk/speed |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| Image | 4 2 | 0 2 | 3 9 | 4 2 | 26 | 2.5 | 29 | 7.64 | 1086 |
| Fixed | 4 2 | 5 1 | 1 3 | 3 4 | 23 | 3 | 28 | 8.55 | 1034 |
| Reset | 4 1 | 3 3 | 2 9 | 2 2 | 26 | 2.5 | 28 | 8.14 | 1005 |
| Carry | 4 5 | 1 2 | 3 3 | 2 2 | 22 | 2.5 | 28 | 8.32 | 1015 |

Compared with reset, carry gained five on two starts and lost nine on three starts. The net fell to −8 after dropping its strongest gain. The first games after changes scored 1, 3 and 2 for carry versus 3, 2 and 2 for reset. The image player alone had an immediate fault. All 97 legal returns drew replies. Carry faced 18 multi-attribute changes across its 22 replies. The return to (1,1) tests performance on new arrivals in an old condition. These pairs are too short to assign the decline from nine to four to forgetting.

Camera age identifies the command delay on this schedule. Neither fit is told that mapping. Motion during recovery and deceleration also enters the carried squared-error estimates. Test [directed movement at onset](../cl1478_motion_onset/README.md) and cross the delays separately to distinguish body learning from a shortcut. Retain the existing player.

Follow [CL1472](../cl1472_table_queue/README.md) with module `queue_change` and scorer `queue_change_score`, after CL1476. The scheduled history preserves original feed indices through any additional serves. Each `decisions` row records zero-based game, tick, cycles since cue, actual extra command delay, estimated delay and applied shortening beyond the camera age. The scorer uses native replay evidence, reissues the commands before the queue including the unexecuted tail and independently reconstructs estimator state. Recorded CPU 626.18 s.
