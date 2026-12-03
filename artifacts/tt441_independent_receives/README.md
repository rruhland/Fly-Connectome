# TT441 — Use prior body knowledge to spend the first two attempts well

**The correction transferred from a second practice ball to a truly new opening, but reduced total rally play.** On 16 independent new central starts, it scored 39 returns from 55 actual opponent deliveries versus 48/64 for original G5. The median was one under both. The new point-level save does not justify replacing the original controller. [Full independent comparison](results.json)

| 16 complete games per policy | Empty G5 | New direct feedback |
|---|---:|---:|
| Legal / actual far deliveries | 48/64 | 39/55 |
| Legal openings / actual far openings | 11/16 | 12/16 |
| Legal later returns / actual far later deliveries | 37/48 | 27/39 |
| Median near returns | 1 | 1 |
| No own return / at least five / at least ten | 5 / 4 / 2 | 4 / 4 / 1 |
| Longest near rally | 13 | 12 |
| Touched faults / untouched deliveries | 15 / 1 | 15 / 1 |
| Eligible far failures / no-legal-feed requests | 0 / 13 | 0 / 12 |

Two points grew, four shrank and ten tied. Mean paired change was −0.56 return per game with a release-bootstrap 95% interval of −1.94 to +0.69. All 32 points ended with a native score. Eighteen nonzero correction choices were issued across nine points. The 16 exact openings preserved all 11 original legal powered replies and added one. Later, the identical sixth ball of 10229 went from legally answered to fault. Other later transitions are not assumed to be matched once the earlier stroke differs. [Empty full points](held-empty.json.gz) · [Feedback full points](held-trained.json.gz)

**The exact transfer.** On fresh 8885 the unchanged arm touched the ball and drove it downward. The acquired yaw-and-elbow correction changed forward/upward speed from 3.09/−1.29 to 4.11/2.13 m/s, with the received ball unchanged and the physical contact centers 7.8 mm apart. It converted the same opening into a legal return with a powered answer, growing the complete point from zero to four. It used the same small coefficient that had physically rescued the second incoming ball on 2997 during training. The trained branch there changed forward/upward departure from 1.98/−1.31 to 4.26/2.02 m/s and earned a powered reply. These are two independently measured physical starts. Neither subsequent lifetime score is a count of additional exact receipts repaired.

## Did retained experience propose the action earlier?

All twelve unfiltered scout points contributed their actual starts and outcomes (25 own / 36 far). Eighteen real receivers supplied the matched branches, 11 openings and seven later. The learner physically enacted 47 alternatives, retaining misses and refusals. Both rankers' first two options contained the only new powered success, on 2997's second ball. The fresh-only ranker put it first and the retained-outcome ranker put it second. No evidence that prior outcomes speed discovery here. The old-outcome ranking's first proposed action did preserve 9/12 originally paid-and-powered practice balls, compared with 7/12 under fresh-only ranking. One new powered event does not establish a dependable acquisition cost advantage. [The prequential physical comparisons](results.json)

## Method

TT438 learned to return two different ninth balls after the same eight-return prefix. Using more archived prior weight at every live receive preserved that result but shortened later rallies. TT441 now tests whether prior can help **which physical corrective actions to try first**, without asking it to directly govern a new point. All starts here are distinct new measured full-game launches, separate from previous practice and assessment fingerprints. [Conditional findings](../tt438_ninth_ball_family/README.md) · [Frozen new assignments](protocol.json)

On twelve new practice starts, G5 first plays an intact real point. A public incoming cue saves the reached body, current issued reference, stereo state and native game. At most the first and one prospectively selected later cue can enter acquisition. Where the exact far flight never materializes, there is no fabricated negative action example. At each valid real cue, one ranker uses outcomes acquired so far on these new launches. The other also uses previous genuinely observed TT437/438 results. Both have the same randomized tie order and same four nonzero options. The union of their top two is physically issued from the exact common reached state. The target ball must still match the far strike, separation and near bounce. A probe counts as an advance only after actual legal pay and a new powered reply. Prior doesn't give extra motor choices or extra tries to either policy. [Factual inputs, snapshot clocks and signed branches](practice.json.gz)

The held learner uses the new observed action outcomes together with TT438's six actual new practice invitations. It does not apply the older TT437 outcomes as a default prior. On sixteen genuinely new full-game starts, it compares to original G5 on the entire live central opponent, with exactly the same measured start, later independent far draws, camera, actuator bounds and physics. A direct rule recalculates the requested rates from live camera/body feedback at every control. It has no native input, saved motor sequence, actor identity, teacher or near planner. [Frozen new feedback](checkpoint.json)
