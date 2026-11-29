# Did the improvement survive on different games?

**Yes at the 24-game checkpoint.** On 24 previously reserved release IDs with newly drawn opponent streams, the learned-reuse checkpoint made 187 arm returns against 110 for the ordinary checkpoint. Both policies had trained online on the same earlier 24 scheduled starts and stayed frozen during the exam. Both halves improved, from 50 to 85 and from 60 to 102. Thirteen games lengthened, five shortened and six tied. The paired gain averaged 3.21 arm returns per game, with a release-bootstrap 95% interval of 0.04 to 6.75. [Assignment](protocol.json) · [Complete results](results.json)

| Frozen after 24 training games | Arm / opponent legal returns | Median | Zero | At least 5 | At least 15 | Best |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary motor learning | 110 / 134 | 4 | 3 | 10 | 0 | 12 |
| Motor learning plus reuse outcomes | 187 / 211 | 5.5 | 2 | 14 | 3 | 35 |

![Number of games reaching one, five, fifteen and thirty arm returns on each matched exam](retained-rally-thresholds.png)

The left panel uses the earlier equal-exposure short-practice comparison. The right panel uses the present reuse comparison. Each panel has its own set of matched games. [Short-practice experiment](../tt189_short_exposure/README.md)

The learner rescued a physically identical opening ball on release 11185. Its point grew from zero to three own legal returns with actual opponent answers. Among the remaining physically identical offers, both arms returned 25 and both missed three. The three games reaching 15 grew from 5 to 35, 4 to 18, and 9 to 23. Once the outgoing shot changes, the opponent can respond with a different physical ball despite receiving the same random aim. Original-body single-launch replays verified both sides of the changed opening and the 35-return game. [Matched opening](shared-rescues.json) · [Complete 35-return physical witness](retained-best.json) · [All learned-arm tapes](reuse.json.gz)

The reuse learner used 22.42 CPU ms per control and the ordinary learner 22.13. The difference in total CPU, 454 versus 285 seconds, largely reflects the longer games. These are CPU measurements of the 60 Hz virtual control loop.

This exam establishes retention of the complete acquired policy. Both the outcome table and the motor bank differed after their original training games diverged, so the 77-return gain cannot all be attributed to a signed memory label. In a separate 24-game continuation from the same learned state, correct and shuffled outcome associations produced identical commands. One genuine failed-reuse label did cause a later return in the original course. The 216-game test starts back at the successful checkpoint and carries it continuously onto unrestricted new game streams. [First 24 and the two original recoveries](../tt198_reused_motion_credit/README.md) · [Live continuation and shuffle](../tt204_confirmed_reuse_outcomes/README.md) · [The single failed-reuse lesson](../tt205_reuse_cause/README.md) · [216-game assignment and controls](../tt216_long_online_course/protocol.json)
