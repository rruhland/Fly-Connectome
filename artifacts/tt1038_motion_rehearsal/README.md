# Correcting a motor forecast with the failed stroke

The teacher recovered **10 of 17** prior TT957 failures in the isolated referee. Eight paid on the first try, two on the second and none in the remaining 14 attempts. Three of five misses became legal returns. Nine of ten successful movements passed at least six of eight perturbations, with 75 of 80 paid. Stop below the 12 repairs and 10 stable repairs required.

For each control of the measured stroke, correct the learned motor model to track the actual encoder trace. Apply that same local error to neighboring movements. Anchor the predicted contact and exit with the teacher’s physical measurements. Four rounds of 96 smooth random proposals plus retained movements supply one candidate per attempt. This is a training planner. The observed failures, later camera history, physical feedback and simulations are unavailable during play.

With the same initial random draws but omitting the encoder correction, the first attempt earned six instead of eight. The correction gained three and lost one. All cases used historical failures. One replay of each original, 17 uncorrected comparisons, 40 attempts and 80 perturbations cost 154 practice trials. The internal model evaluated 21,888 random draws plus retained proposals. The earlier TT990 teacher had saved nine of the same failures at +6. Seven overlap, leaving 12 in the retrospective union. The two teachers began at different times.

[Protocol](protocol.json) · [Results](summary.json) · [Movements](practice.json.gz) · [Script](../../scripts/experimental/tt1038_motion_rehearsal.py)
