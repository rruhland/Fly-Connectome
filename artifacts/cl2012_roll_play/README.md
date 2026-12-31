# CL2012 · A more accurate angle cost powered returns

**Keep [CL2001 live](../cl2001_roll_return/README.md) for this simulated comparison.** Moving the side camera between every release, the new observer recognized all 24 same-wall remounts and reduced initial tilt error from 1.742° to **0.191°**. Yet the [CL1992 motor](../cl1992_edge_return/README.md) made **23 powered returns vs 32** with live. It improved no remount, shortened five and tied 19. It lost all four earlier triples. The [decision rule](PROTOCOL.md) failed on returns, openings, pairs and measured jerk per speed. No controller or physical setting changed.

[Locked schedule](HELD.md) · [How to read the data](READOUT.md) · [Results](results.csv) · [Full audit](summary.json) · [Observer](../../scripts/continual/roll_play.py) · [Reproduce](reproduce.sh)

## Direct play from a stationary start

Eight separate arm and ball setups each received six releases. Every attempt changed side location, aim, focal length, quality, exposure, roll and grip. The first three shared the same wall. A different wall appeared on offer four, the original wall returned on five and rotated five degrees on six. A simulated hand released each ball. The fixed side and moving gripper cameras supplied integrated 640 × 480 MJPG streams with irregular delivery. Each method used its own trajectory, images and receipts. No setup labels or change flags entered the player.

**Live** held its initial CL2001 reading throughout the attempt. Its exact-view matcher never recalled an earlier camera on these moving views. **Carry** applied [CL2009 registration](../cl2009_roll_desk/README.md) to the most recent compatible observation, then revised once when the current descent was confirmed. **Latest** could try only the last saved lesson. **Current** retained no earlier lens information. **Frozen** additionally disabled between-drop rate learning. Both still used within-drop evidence. **Short** used registration and waited for the interior between two visible lows to estimate current gravity, without needing stationary marks in the gravity fit. The detector and cue kept the full image history. All other methods except live used this interior fallback when needed.

The table gives consecutive powered returns at 45 / 50 mm minimum rise, beginning at physical contact two. Require upward blade speed above 50 mm/s and the full rise before expiry. Every column except the final two contains eight episodes per method. Remount combines 2, 3 and 5.

| Method | First | 2 | 3 | Different | Return | Slant | Remount /24 | All /48 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Live | 9/9 | 12/12 | 9/9 | 11/11 | 11/11 | 15/14 | 32/32 | 67/66 |
| Carry | 7/7 | 10/10 | 8/7 | 10/10 | 5/5 | 5/5 | 23/22 | 45/44 |
| Latest | 7/7 | 10/10 | 8/7 | 10/10 | 7/7 | 5/5 | 25/24 | 47/46 |
| Current | 7/7 | 12/12 | 8/8 | 10/10 | 5/4 | 15/14 | 25/24 | 57/55 |
| Frozen | 7/7 | 12/12 | 9/9 | 11/11 | 5/3 | 12/12 | 26/24 | 56/54 |
| Short | 8/8 | 10/10 | 11/9 | 7/7 | 10/10 | 8/8 | 31/29 | 54/52 |

Each method activated on the same 46 of 48 offers with median lead 37.5 ms. Neither wait was discarded. No late activation or powered first impact. All methods had median one, no run to eight and no pair on either weak setup. Live reached 38 openings, 15 pairs, eight triples and four runs to four. Carry reached 32, 11, one and one respectively, with no gains and 12 shorter runs over all 48. Even excluding the slanted wall, Carry had 40 returns vs 52 live.

## What changed within and between attempts

* **First attempt.** Carry, Latest, Current and Frozen issued identical commands, matching Live until the refinement. Mean tilt error fell from 1.345° at onset to .220°. Seven of eight refinements preceded contact two, yet just four attempts changed measured encoder positions before Live's second contact. Two openings lost, none gained.
* **Same-wall remounts.** Carry's nine-return deficit to Live comprised six and two on the two lively setups and one with delay. Removing even the largest loss left a deficit of three. No setup improved. Relative to Current, Carry lost one triple on each of two setups with no gains. Current itself lost seven powers to Live. Separately, Current gained one opening and lost one against Frozen and had one fewer power. Across all 48, Current's one extra power over Frozen depended on the final slant stage.
* **Memory after interruption.** Registration rejected every different wall, then recovered all eight earlier directions on returning. Carry had .253° initial error vs 1.787° with Latest, which had discarded the earlier wall. This recall displaced a pair and triple on one offer. The other seven tied.
* **Later revision.** All 19 Short revisions on remounts followed contact two, median 567 ms. Carry revised 23 times at median 333 ms, before all 22 second contacts that occurred in those attempts. Short gained two pairs over Live with none displaced and lost two triples. It fell behind by three powers at 50 mm. Its first estimates and histories differ from Carry, so the comparison does not isolate the effect of waiting.
* **False match.** Carry inferred the wrong tilt sign on all eight rotated walls. The initial 4.952° error fell to .173° before contact two on all eight, yet four runs shortened and none improved vs Live. Current avoided registration and tied Live at 15. Even a correct later reading can follow a consequential wrong proposal.

## Motion and loss of the ball

On remounts Carry changed the command on 20 offers vs Live, with encoder differences on 19 before Live's contact two. Median lag two reads. Among 22 shared active second contacts, Carry reduced absolute sideways departure speed on 15 and increased it on four. Median 157 vs 189 mm/s. Contact was farther from disk center on 13 and nearer on six. Its next failure was eight disk misses, eight short rises, seven slow contacts and one wait vs 11, six, six and one. This exploratory geometry comparison spans runs ending at different contacts.

| Remounts | Open / pair / triple | Speed rad/s | Jerk rad/s³ | Jerk per speed s⁻² | Reversals/s |
|---|---:|---:|---:|---:|---:|
| Live | 19 / 7 / 4 | .223 / .166 | 149 / 86 | 639 / 488 | 7.00 / 6.48 |
| Carry | 18 / 5 / 0 | .217 / .163 | 149 / 84 | 652 / 491 | 6.54 / 6.00 |
| Latest | 18 / 6 / 1 | .217 / .163 | 147 / 84 | 643 / 491 | 6.46 / 6.08 |
| Current | 18 / 5 / 2 | .217 / .162 | 149 / 84 | 654 / 495 | 6.31 / 6.29 |
| Frozen | 18 / 5 / 2 | .229 / .168 | 158 / 90 | 660 / 509 | 7.33 / 6.75 |
| Short | 19 / 9 / 2 | .222 / .165 | 150 / 85 | 647 / 487 | 6.73 / 6.23 |

Motion cells are issued / measured over two seconds. Carry accumulated 680 active reads vs Live's 703. Over the 649 reads active in both, mean measured reversals increased to 11.47 vs 11.34/s. Matching whole-arm speed within 10% on 20 offers gave 11.12 vs 11.22/s and jerk per speed 484 vs 490. Matching each pitch separately raised shoulder jerk per speed to 628 vs 591 on 19 offers. It fell on elbow to 426 vs 439 on 18 and wrist to 482 vs 494 on 21. Short vs Live at matched whole-arm speed on 19 offers reached 10.64 vs 11.47/s at .244 rad/s each. This warrants testing when to change the ongoing movement while preserving already powered runs.

All methods reached the simulated 34-count limit. Reissue verified 8 counts per read and 4 change in increment while active. Pan and roll held. Half-second blade travel after stopping across all activations averaged 9.02 mm for Carry and 10.27 mm for Live, with maxima 34.28 and 42.61 mm. Short averaged 10.33 mm and peaked at 34.97 mm, yet its worst wrist excursion beyond the endpoint range increased from 1.73 to 2.06 counts.

## Audit and scope

Run `bash artifacts/cl2012_roll_play/reproduce.sh --check` from the repository root. All 16 tests passed. The scorer reconstructs empty views, checks public updates and mechanically reissues all 288 study and 18 pilot attempts. Two pilot attempts also repeat responsive rendering. For regeneration in a separate checkout remove the CL2012 pilot, study archives, summary and CSV there, then run without `--check`. Finished installations can be reused after interruption. Times and hashes change on regeneration.

CPU 3, Python 3.12.14, NumPy 2.5.4 and OpenCV 4.12.0. Pilot 48.81, study 750.75 and scoring 7.16 CPU seconds, 806.73 total before rounding. Excludes exploration, compilation, interpreter startup and tests. Five Carry attempts had at least one decision over 33.3 ms, maximum 111.5 ms, vs six with Live, maximum 123.5 ms. Wall times include scheduling and exclude rendering. Simulated delivery did not absorb overruns.

These are eight development histories with modeled contact, timing, cameras and arm response. The optical cue has known false positives. No physical validation, authorization to move, launcher, private data, hardware access, protected evaluation, standard player changes or backpropagation.
