# Predicting a miss while there is still time for a different movement

After two consecutive weak searches, a small model trained on previous games identified **all 12 untouched misses and 5 of 10 touched faults** in the weak-search group on distinct assessment releases. It would also have interrupted 7 already-successful returns. Triggering on every such pair would have interrupted 30 successes. These are predictions about the ordinary arm's next return. Actual rescue requires a physically useful alternative movement.

| Available decision | Misses flagged | Successful returns flagged | Median time remaining on flagged balls with actual contact |
| --- | ---: | ---: | ---: |
| First weak search, learned risk | 18/22 | 59/100 | 369 ms |
| Two weak searches, learned risk | 17/22 | 7/30 | 244 ms |
| Two weak searches, always intervene | 22/22 | 30/30 | 244 ms |
| Three weak searches, always intervene | 22/22 | 8/8 | 129 ms |

The first-search and second-search models use the same historical source pools. The latter uses the camera position and its change, camera-observed bounce, and the ordinary search's own contact count, legal count, closest predicted separation and selection flag. Closed-form ridge fitting assigns each historical release equal aggregate weight. The cutoff comes from leaving out each training release in turn and requiring at least 85% detection among historical weak-search misses. One model used 76 training releases with a pair of weak searches; the first-search comparison used 77. Each training tape contributed at most one point per distinct initial release across the entire fit. The sources span multiple earned checkpoints.

The 28 assessment starts are all disjoint by measured launch ID from the historical fit and use the same frozen FIFO. The parent analysis had already established the marginal weak-search counts on this panel. The first-search variant was added after inspecting the second-search result to assess the cost of acting earlier. Across the whole panel there were 226 actual offers, 202 returns and 24 misses. Two misses were outside all the weak-search gates. Different rows in the table cover overlapping events, and the successful-return denominators differ because the triggers operate at different clocks. Contact lead can be measured only for touched balls.

Of the four TT321 physical stress openings, the two-search model singles out 7333 (untouched) and 9983 (already paid). It passes through 8751 (touched fault) and 12055 (already paid). A risk estimate alone would still be wrong in both directions. Native referee times delimit the retrospective evaluation intervals. A deployed detector must use public observations to reset across incoming flights.

[Every score, outcome, coefficient and source hash](results.json) · [Untrained timing comparison](../tt321_early_opportunities/README.md) · [Reproducible fit](../../scripts/experimental/tt322_early_risk.py)

## What the fixed checkpoint can already return

![Actual incoming locations and games reaching each rally length](actual-shot-map.png)

Across the 28 distinct unfiltered starts, the physical opponent delivered 226 balls. The arm made 202 legal returns and missed 24. Thirteen misses occurred at primary measured locations below 1.00 m, eight in the middle (within 0.25 m of center) and five on the right. No primary measured location was low-left on these starts. Each location is the verified timed paddle patch or actual paddle touch on that flight; a ball can pass through more than one location. The reach plots in TT296 and TT307 retain the detailed three-dimensional native witnesses.

The arm returned a ball in **39 of the 67** sampled lateral-height cells supported by two independent calibration sources. This is slightly more than half of the demonstrated area at this resolution. Only **13 of 67** had at least five distinct game starts and at least 90% legal returns. Fourteen of 28 games reached five returns, five reached fifteen, and one reached thirty. Three starts never produced an opening. The 43-return wider record comes from a different checkpoint. [Individual scores, reach map, and delivery exceptions](physical-map.json)

## Can the first reliable camera cue buy that time back?

We checked the earlier clock separately on the archived original stereo and encoder traces of the TT287 and TT291 live courses. Two consistent measured inbound frames in the middle of the table identified exactly one cue for each of 186 actual offers, with zero unmatched cues. The median cue preceded the first stock search by 233 ms. A ridge fit on position, velocity, relative body position, encoders and recent encoder motion left each source launch out in turn. At the same historical target recall it flagged 24 of 27 misses **and 151 of 159 paid shots**. This early trigger gave too little protection to ordinary play to justify the cost of a new live course. An exploratory five-nearest-distinct-release vote flagged every offer at the target recall, with either camera-only or combined inputs. These early-camera data came from 27 different source releases, with changes in the learner during play, so they do not establish that early preparation is intrinsically impossible. [Public early-clock scores](early-camera.json)
