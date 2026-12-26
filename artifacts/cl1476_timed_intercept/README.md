# CL1476 · A timing correction helped despite a poor delay estimate

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/timed_intercept.py) · [Checks](../../scripts/continual/timed_intercept_score.py) · [Results](results.json) · [Tests](../../tests/test_timed_intercept.py)

With the same two queues as [CL1472](../cl1472_table_queue/README.md), an encoder-based clock increased legal returns from nine to 17 on six starts. Resetting the estimate every stroke reached 15. The two-return difference came from gaining three on 7270 and losing one on 8241. **Continue the intervention, withhold the claim for persistence.**

| Timing rule | Complete scores | Total | Median | Error in opening position / rate | Turns/s | Jerk/speed |
|---|---|---:|---:|---:|---:|---:|
| No adjustment | 3 1 1 3 0 1 | 9 | 1 | .16973 / 2.753 | 7.26 | 1190 |
| Camera age | 1 1 2 1 1 2 | 8 | 1 | .10104 / .990 | 7.25 | 1028 |
| Camera + known two | 1 3 1 2 1 2 | 10 | 1.5 | .00211 / .039 | 7.97 | 1036 |
| Reset each stroke | 4 1 2 2 2 4 | 15 | 2 | .00214 / .039 | 7.85 | 989 |
| Carry through recovery | 4 1 2 2 1 7 | 17 | 2 | .05024 / .186 | 8.11 | 1015 |

Error uses medians over six first feeds. Compare the encoder vector one read before native contact and its backward two-interval velocity against native at that instant. Units are rad and rad/s, Euclidean norms. These are grading diagnostics. Giving the exact transport time restored much of the early movement yet earned just one additional return. Small residual differences can change contact and subsequent play.

The adjustment subtracts elapsed delivery time from the movement duration, retaining the public retrieval query, movement coefficients and optical update. Camera age is public timestamp age since packet production. Fit a body delay of zero to four cycles by comparing the last five requested reference increments to joint motion rounded to 4096 counts per revolution. On moving windows multiply old squared errors by .75 and add current error. Keep the minimum. Clear differencing at a serve. The reset arm also clears costs at each cue. Reconsider duration four cycles after onset, redistributing missed displacement over the next four cycles subject to the original cap. Optical revision still follows. No execution label enters either estimate.

The carried estimate got two ticks right on **1/23 cues and 2/23 revisions**. Reset got it right on 10/21 revisions. Carried timing changed on 22/23 revisions. The optical revision flag alone misses these changes. Both learning arms gained on four starts against the unchanged clock, displaced a return on 8887 and removed the one immediate fault. Net gains remained two for carry and three for reset after each lost its strongest gain. All 50 legal shots across the four new arms drew replies. Continue with [unannounced changes](../cl1477_queue_change/README.md).

Reissue as in CL1472 with module `timed_intercept` and scorer `timed_intercept_score`, keeping the CL1472 result. The independent estimate audit regenerates the entire requested target history including pending writes dropped at point end. Reconstructing it from applied references alone omits those updates and can change the next cue's estimate. Every issued history also matches applied targets up to that tail. Recorded CPU 331.64 s. No new qualification or real-arm change.
