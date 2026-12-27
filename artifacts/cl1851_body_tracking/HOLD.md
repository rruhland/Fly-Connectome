# Boundary correction before scoring

The unshaped replay assertion failed at read 16 on the first affected reference. The earlier request generators append zero increments immediately after the 16th active request even when the last increment is larger than four counts. That is a desired reference, not always a feasible command. The unshaped controller already enforced the rate, acceleration and movement limits. Check it against a separate bounded replay of the requested increments, retain the original tracking target for all, and check actual encoder feedback per candidate against standalone simulation as planned. No change to any executed policy, setup or trials. Save the requested stream to count discrepancies. No scores had been printed.

## Timing review

During the first successful full run, review caught a metric implementation problem. Discarding quiet samples before measuring the time between sign changes would make widely separated reversals look close together. Compute time differences on the original clock including all quiet intervals. Repeat the fixed comparison and check the original actions, responses and scores. Only the rapid-turn measures and recordkeeping can change.
