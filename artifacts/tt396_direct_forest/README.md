# Learning a joint reference from a short observation history

A direct feedback policy trained on 50,284 issued physical controls from 77 games (69 distinct launch IDs) made one legal return on the original eight mixed games and two on the independent eight-game cohort. The earlier direct pupil made nine and three under the same conditions. Both forest medians were zero. We shelved this policy.

The target was the teacher's next issued joint reference relative to its measured angles. Its inputs were current and recent camera ball observations and current and recent joint angles. Each tick, 40 regression trees proposed a five-joint correction; the policy averaged the half nearest their median and issued one command through the standard actuator limits. Training gave higher weight to active movements before a legal return. The near side ran zero simulated candidates and used no stored stroke or task phase. The physical opponent was unchanged. The two fixed panels have been used for other comparisons; neither supplied fitting rows.

| Opponent panel | Legal arm returns | Far legal offers | All arm scores in order |
| --- | ---: | ---: | --- |
| Original mixed | 1 | 7 | 0, 0, 0, 0, 0, 0, 1, 0 |
| Independent mixed | 2 | 10 | 0, 0, 0, 0, 0, 1, 1, 0 |

On 14 delivered openings, the forest failed to touch nine, touched two without landing a legal return, and returned three. The original raw one-step motor field missed two, touched five without a legal return and returned seven on the same opening cohort. The broader demonstrations and different representation did not make interception reliable. This comparison changes both the data and the readout, so it cannot isolate the effect of dataset size.

[Training sources](sources.json) · [All original games](tt381.summary.json) · [All independent games](held.summary.json)
