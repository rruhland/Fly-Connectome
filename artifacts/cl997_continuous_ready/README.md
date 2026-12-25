# CL997 · Applying a failed flight lesson from the previous stopping position

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/continuous_ready.cjs) · [Continuous simulation](../../scripts/continual/continuous_ready.py) · [Verification](../../scripts/continual/continuous_ready_score.py) · [Results](results.json)

**Seven of twelve next drops reached active contacts two and three using one correction from the failed drop. Keeping the previous alignment produced one success. Returning to the standard position produced three.** No pair displaced against either control. The benefit survived deleting the best group. These are the same 12 failed initial attempts studied in [CL995](../cl995_failure_repeat/README.md) with fresh follow-ups, so they are development evidence.

Every first attempt on a changed setup was eligible if the arm had stopped and the ball had exited by two seconds. The four still open were excluded. Replay every command including the first preparation on the same actuator. Continue its dynamics, residual disturbance, base pose and compliant blade through a separate simulated Ready request in empty space, one second of encoder-aware return, and the next drop on that rig. No neutral reset or new images from an assumed neutral pose. Preserve the last five control intervals for exposure integration. Change the ball response and initial conditions. All branches inherit the identical stopping history. The paired activation and placement rules are unchanged.

| Next offer | Correct from flight | Keep last reference | Nominal level |
|---|---:|---:|---:|
| Active pairs / through fourth | 7 / 4 | 1 / 0 | 3 / 1 |
| Total active hits | 26 | 8 | 12 |
| Pairs after zero active hits (4) | 3 | 0 | 1 |
| Pairs after one active hit (8) | 4 | 1 | 2 |
| Pairs on .74 (5) / .83 (7) | 2 / 5 | 0 / 1 | 1 / 2 |
| Missed activation | 0 | 1 | 0 |
| Mean absolute tilt after return | .66° | 3.34° | 2.28° |

Estimate the previous flight's residual tilt from public side detections and subtract the previous issued alignment. Use the existing equal pitch distribution and [CL813](../cl813_return_ready/README.md) coordinated return law. Start fresh within-offer estimators at the attained reference, with the CL985 roll rule and CL956 steering. Only the new pose request uses the failed flight. No simulator geometry, contacts or success labels enter that update. The parent study supplied the initial reference. The return still needs a supervised empty-space command and the opening hit is passive.

Median measured return travel was 3.21° with feedback vs 2.36° keeping and 2.58° leveling. Maximum blade travel in the following 100 ms was .49 mm with feedback and maximum speed .014 m/s. During 9.03 matched seconds of play vs nominal level, 12.95 vs 13.28 reversals/s, 1.33 vs 1.11 rapid reversals/s, median jerk/speed 600 vs 680 and speed 16.10 vs 15.05°/s. Against keeping over 7.93 seconds the corresponding turns were 12.48 vs 13.11 and rapid turns 1.01 vs 1.51. Median joint travel in the half-second after common stops .98° vs 1.42° keeping and 1.43° leveling. No early or held activation in this panel. No claim of safe autonomous rearming.

With CL995 dependencies run `python -m scripts.continual.native_batch continuous_ready 0 1 2 3` and `python -m scripts.continual.continuous_ready_score`. Check all previous joint readings, inherited commands, return steps, contact histories, continuous blade paths and trajectories. 191.54 Python CPU seconds excluding Node.
