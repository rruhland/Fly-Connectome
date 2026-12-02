# TT417 — learning to recover between two real strokes

**Recovery alone changed a real next return, but the gain did not transfer.** On 16 new central starts the practice-selected recovery returned 21 of 36 actual legal deliveries. The unchanged pupil returned 27 of 41. Both medians were one. The recovery kept all 11 paid openings but saved none of the ten exact repeated second balls and lost one previously legal second return. Keep the entrance pupil unchanged. [Official held grades and exact paired receipts](results.json)

| 16 independent full points per policy | Entrance | Practice-selected recovery |
|---|---:|---:|
| Own legal returns / actual far deliveries | 27/41 | 21/36 |
| Paid openings / actual openings | 11/16 | 11/16 |
| Paid later returns / actual later deliveries | 16/25 | 10/20 |
| Median own returns | 1 | 1 |
| None / ≥5 / ≥10 / ≥15 | 5 / 1 / 0 / 0 | 5 / 1 / 0 / 0 |
| Longest own rally | 9 | 6 |
| Near terminal touched fault / untouched | 12 / 2 | 15 / 0 |
| Eligible far failure ending a point | 2 | 1 |

One point grew, three shrank and twelve tied. All 16 actual openings matched, and the five faults in both groups were real touches. The 10 physically repeated second arrivals included five payments in both, four faults in both and one lost payment. One more paid opening received no powered answer in either role, and five earlier faults never fed a second ball. Later totals include natural changes to the flight after a near stroke and do not imply exact repeats of those trajectories.

The separately executed fixed-damping role scored the same 21/36. It reproduced the contextual role’s complete issued commands, camera and encoders, native events, placements and scores exactly on 16/16 new points. All 31 enabled windows chose damping. The comparator was registered after two entrance-only points had been saved and before either recovery role played any held starts. No card, comparison or recovery parameter was altered. [Additional comparator registration](fixed-damp-assessment.json) · [Exact parity and held grades](fixed-damp-results.json)

On practice, entrance, fixed damping and local preparation scored 20/30, 41/51 and 45/54 over the same 12 starts, respectively. Damping improved the median from 1.5 to 2.5, while local preparation's median stayed at 1.5. Both kept the same 9 exact first payments and faced the same 9 exact second balls. Damping saved one of these and lost none. Preparation changed no second-ball legal outcome. This meant the sealed local choice favored damping everywhere. It applied mechanically different body feedback but did not learn a meaningful contextual decision. [Complete practice, training contrasts and model](fit.json)

**Two exact physical contrasts.** Practice release 3209 preserved the first stroke and same actual powered second ball. At the first incoming packet after recovery the encoder separation was 0.201 rad (Euclidean over joints), and the stereo packet itself was the same. On that next ball the upward separation speed increased from 1.46 to 1.76 m/s, turning an own-half fault into a legal, opponent-answered stroke. The entire native point grew from one to thirteen returns, not twelve separate identical-ball saves. On independent held release 9161, the intervention also preserved the first stroke and second arriving ball but the body differed by 0.065 rad. It reduced second-stroke forward/upward separation from 3.88/2.24 to 3.49/2.01 m/s, causing an own-half fault and reducing the full point from three returns to one. These are evidence that body state between strokes matters, not evidence that generally damping helps. [Native trajectories, achieved encoders and signed handoffs](native-receipts.json)

## Controlled interval

The comparison starts from the final physically trained TT411 pupil. Its inbound law, sensors, motor limits, reference clock, fixed mount and stochastic central opponent are unchanged. Recovery can start only after two outward stereo packets beyond `y = −1.30 m`, following an inward approach. It ends at the first new detected inward packet, no later than 62 controls. The player observes its own achieved joints, signed reference and encoder differences. It has no native contact, far intent, frame-later target or candidate trajectory roll at deployment. The two new laws aim to differ only in inter-stroke movement. [TT411 starting point](../tt411_central_course/README.md) · [Frozen assignments and scope](protocol.json)

- Damp and hold near the attained body position after the own outward flight, rather than return immediately to the old global ready pose.
- Prepare toward a local body state associated with older genuine pupil-paid receives. These targets are attained joint states and rates from 111 real later returns on 28 TT411 practice starts, not poses computed against the incoming shot. They are conditioned on this arm's achieved body and time budget in the visible outgoing flight. During the brief interval the controller reissues one measured joint-feedback step at a time. [Attained training observations](attained.json)

Twelve new full starts run under all three policies with the same opening and all far seeds. Only a factual pair with the same first native hit and departure, then the same powered second arrival (far strike, separation and near bounce) trains the relative value of the recovery. The scalar label is the difference in actual legal return, not the subsequent point length or an absent response. A fixed local model estimates whether damping or preparation is more helpful at an attained public body state. All mismatches and no-feeds remain in the whole-point scores. In the 16 disjoint held pairs the original and new pupils play complete points unaided. A later physical path that changes after the second contact is not an identical-ball benefit.
