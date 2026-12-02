# TT339 — learn how to reach an actually attained body endpoint

The two deep-middle misses in TT336 did not change a single issued command when either earned motor archive replaced the incumbent. That gives no successful stroke to imitate. It may still be possible to reuse actual movement on other missed shots to improve the arm's local action model. This test asks about the drive model first, before trying to score another shot.

TT339 borrows the separation between a desired state and an actually reached state from goal relabeling. A missed shot is not relabeled as a good table return. Short encoder segments teach the controller which joint commands reached their actual future pose and rate. A future scoring target would have to come separately from a public optical/encoder relation around an actual paid-and-powered-answered own stroke. [Ghosh et al., Learning to Reach Goals via Iterated Supervised Learning](https://arxiv.org/abs/1912.06088)

The training input contains only original public encoder values, actually issued normalized commands, the controller's own accumulated command reference, and public legal-score messages for the paid-only comparison. The first six public encoder channels are read, and the archived appended blade geometry is discarded. The inverse itself uses pose, finite-difference rate, reference lag, preceding command, pose/rate goals and remaining horizon. It does not see estimated future flight, native contact events, exact ball/paddle coordinates, archived future commands during comparison, expert actions, or a candidate search. A small ridge system is incremented from each original release with equal release weight. The full label set and the comparator use the same dynamics inputs. Only the selection of moving 6/9/12-tick segments differs.

The first eight hash-ranked releases with sufficient achieved motion in a publicly visible inbound nine-tick window were reserved before fitting. One window per release was picked by its own hash, independent of predictions or pay. Releases and all their other windows stay entirely out of the fit. The test starts from the exact achieved original arm state, reissuing the real measured launch and all preceding controls. A separate recorded continuation proves the endpoint is physically reproducible to the original encoder/rate tolerance. The inverse, paid-only inverse, fixed encoder-error servo and issued-command persistence then get the same actual start, target and deadline on separate native trials. A branch that cannot reach its deadline is not discarded. Complete pose and rate errors are measured from the encoder, with no relation to table scoring inferred from these drills.

The preregistered gate requires better median position **and** rate error than both simple controls and the paid-only inverse, and improved combined error over both simple controls on at least five of eight states. No on-table inverse is tried without that practical authority, and no parameters are retuned on these endpoint releases.

## Outcome

Twenty-one disjoint source releases supplied 24,376 moving encoder transitions, 11,576 in publicly paid intervals. Six contributing releases had no paid interval in the fit at all. Two original sources had no admissible moving label. Six of eight held windows belonged to receives with no ensuing public own award. Every reference continuation reproduced its achieved pose and finite-difference rate, so these were physically reachable target/deadline pairs, not projected poses. The full endpoint reissues used 281.66 process CPU seconds.

| Frozen controller | Median joint endpoint RMS, rad | Median terminal rate RMS, rad/s |
| --- | ---: | ---: |
| All moving transitions inverse | .02952 | 1.22652 |
| Publicly paid interval inverse | .03506 | .96085 |
| Plain encoder-error servo | .02381 | 1.48655 |
| Last issued command persistence | .11336 | 1.42189 |

The all-transition inverse beat both simple controls on the combined score in five of eight releases, but failed the separately protected endpoint-authority gate. It did not reach pose as closely as the servo or rate as closely as the paid-only inverse. Among the six originally unpaid source sequences, its median errors were .03374 rad and 1.23311 rad/s, versus .02381 rad for the servo and 1.05573 rad/s for the paid-only inverse. The key blocker is the lack of simultaneous pose-and-rate authority, not an absence of movement labels. More transition data helped some coordinates on some releases, without establishing better interception control. No on-table target selector, scoring trial, or replay of either jointly reserved miss was opened.
