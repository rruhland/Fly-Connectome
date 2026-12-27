# Reading blade motion across releases

Follow-up locked after the 40 ms, raw and sensitivity results. A first rise residual separated all matched branches, but 12 reactions went undetected on a single history and the assumed image age was critical. Can previous movement provide a better delay estimate?

After a completed release only, regress face movement after activation on encoder-based flexible motion with a constant intercept. Linearize around 40 ms using the derivative from ±5 ms. Start with 40 ms, constrain implied lag to 10–70 ms and regularize with 0.2 m/s of observation slope. Keep two scalar sums across a history, per arm and physics independently. Test the next image sequence with the resulting delay. Also test copying the last estimate, reversing the learned lag correction, the original 40 ms and exact simulation exposure midpoints as a separate evaluator-only sensitivity. Do not read future images, simulated timing or contact data into memory.

Require fewer combined false flags and missed reactions than fixed, reverse and latest, on later available drops and after omitting the most favorable history. Keep the prior 1 mm threshold. Report first use separately and report disagreement with exact-clock estimates. Do not treat a subsequent timing diagnosis as independent replication. No changes to the motor.
