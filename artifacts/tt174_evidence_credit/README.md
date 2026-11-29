# Why a selective memory started writing almost every success

On the first 24 new course games the selective and unrestricted learners sent exactly the same commands on every ball. Both returned 108. The selective learner kept 107 of those 108 rewarded movement groups. Earlier it had kept 85 of 138 in the first 24 games on a different course.

The risk estimate smooths its 16 nearest past camera-and-search observations using the learner's overall miss rate. Holding the neighbors' distances fixed, replacing every local failure label with a success would still have put **all 107 accepted movements above the cutoff** on the new course. Only 25 of the 108 paid approaches had a missed example among those 16 neighbors. The older course already showed the same effect on 80 of 85 accepted groups. This identifies a numerical reason the rule can become effectively unrestricted even while the same estimator makes informative high-risk predictions. The low memory-write cutoff and the much higher precontact-warning cutoff serve different purposes. [Observed decisions and fixed follow-up](protocol.json)

The replacement compares two ways of spending exactly one motor write per four successive successful receives. In one condition, a nearby actual failure can claim that write. If none meets the minimum evidence, the fourth success takes it. The other condition chooses one slot from each block uniformly in advance. Both see the same subsequent 24 assigned game starts from the same post-24 checkpoint. All successes and misses still update the risk estimate.


| Games 25–48 from the same acquired motor bank | Own / opponent returns | Median | Games reaching 15 | Paid movements retained |
|---|---:|---:|---:|---:|
| Original selective rule | 110 / 133 | 2.5 | 2 | 107 |
| One in four, chosen using nearby past errors | 83 / 106 | 2 | 1 | 21 |
| One in four, randomly chosen slot | 75 / 98 | 2 | 0 | 18 |

The write budget held over each controller’s own successive paid receives. All three had nine scoreless games. The arm chose 11 of its 21 writes on nearby failure evidence. Across all 24 matched game starts, the evidence rule gained eight returns over the random-slot rule and lost 27 versus the original. The paired mean intervals are −0.50 to +1.25 and −3.79 to +0.75 returns per game, respectively. Twenty of the 27 lost returns came after rally length 15. Neither restricted variant advances. [Complete results and paired scores](results.json)

On release 3849 both restricted learners made the first two returns. On the same third incoming ball the arm using local errors made a legal return and its opponent answered. The points ended at eight own and nine opponent returns versus two and three. Independent replay reproduced both natural launches, all referee events and the motor tapes, with positive clearance in 6,602 and 2,432 samples. This is one measured improvement from choosing what to retain. None of the 40 physically matched arrivals against the original rule changed legal outcome. [Both physical replays](budget-rescues.json) · [Evidence-selected weights](evidence.npz) · [Random-slot weights](blind.npz)
