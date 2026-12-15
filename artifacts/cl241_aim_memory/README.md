# CL241 · A direct motor recovers the teacher's aggregate result

[Protocol](PROTOCOL.md) · [Direct readout](../../scripts/continual/pose_recall.py) · [Practice export and trials](../../scripts/continual/pose_recall_trials.py) · [Scorer](../../scripts/continual/pose_recall_score.py) · [Results](results.json)

Store 380 practice movements from CL240 including 269 successes. All practice command traces reconstructed from the compact representation within 1e−12. Store an inverse linear map from desired location and direction changes to five joint shifts and encounter timing, based on the learned rotary body map at each example. At a public cue retrieve one demonstrated movement, adjust it once and issue bounded increments toward a moving reference. The full distance uses local sensitivity to motion, forecast differences, required travel, timing and practice outcomes. It excludes failed examples and favors stable ones. The blind variant ignores outcomes. Only NumPy is needed for the readout. No native simulation, teacher planning or comparison outcomes enter the learner. The comparison used the same frozen camera prior on 52 earlier development arrivals separate from practice by launch.

| Motor | A legal / stable of 23 | B legal / stable of 29 | Saved / displaced vs original |
|---|---:|---:|---:|
| Original CL223 | 12 / 10 | 15 / 12 | 0 / 0 |
| Timing alone | 15 / 14 | 16 / 15 | 9 / 5 |
| Adjust with simple distance | 15 / 13 | 22 / 19 | 12 / 2 |
| Local sensitivity | 15 / 13 | 20 / 17 | 9 / 1 |
| Ignore practice outcomes | 15 / 13 | 17 / 13 | 9 / 4 |
| First 8 inputs | 10 / 7 | 11 / 7 | 8 / 14 |
| First 32 inputs | 17 / 16 | 18 / 14 | 11 / 3 |

The prespecified sensitivity rule passed. Its advantage over original survived removing the best launch in A and B at +2 and +3. It made 3 and 4 of the first five. The simpler distance scored two more on B. The smaller 32-input memory tied the full score. No clear advantage to the sensitivity metric itself. The total matches the teacher's 35, without a requirement that individual wins agree. The [live comparison](../cl242_recall_games/PROTOCOL.md) retains the prespecified rule. There is no evidence yet of learning during deployment from this experiment.

Reconstruct and time via python -m scripts.continual.pose_recall_score under CL161 settings. Generate missing records with python -m scripts.continual.pose_recall_trials. 580 branches and 52 worker CPU seconds on the recorded run. Median decision time including the command sequence was about .48 ms, excluding camera processing.
