# CL003 · Matched motor changes

[CL002](../cl002_transfer_confidence/README.md) accelerated adaptation at the cost of 141% higher rapid table error. Test the specific explanation that changing movement size alone alters the joint response enough to cause interference. Isolate posture, servo gain, delay and load with a full factorial design.

## Assay before fitting

Simulate TT1060 with the compact TT20 board and corrected TT1064 paddle. Use the ordinary joint interface and 480 Hz physics. Start the ball far above the work area so the motor is isolated for 60 commands. These are synthetic excitation inputs, never physical instructions or legal games. Hold the gripper fixed. At each of eight seeds 3141200 through 3141207 draw 15 independent five-axis directions with equiprobable signs. Each direction drives two ticks forward, then two opposite. Start with two neutral ticks. Share the exact sign sequence across all 32 cells.

- Common rate magnitude 0.08 or 0.65 of public unscaled full rate.
- Pose TT1060 bounce READY or TT20 table EDGE_READY.
- Position and velocity gains 1 or 0.70 times nominal.
- Added actuator delay 0 or 4 substeps (8.33 ms).
- Racket mass and inertia 1 or 1.4 times nominal.

Reject the whole matched comparison on early termination, clipping of a requested target, pose mismatch, or disagreement between integrated commands and measured references. Save the encoder and reference arrays for repeatable analysis. Pass only the previous and current joint readings and requested target to the estimate. Do not supply the factors, contact, torques, or simulator observations to the learner.

## Effects and decision

Start each sequence independently at CL002's table coefficients with reduced certainty. Compare with frozen table and equally adaptive cold. Predict each of 60 increments before learning its outcome. Report first five and last 55 errors and test the resulting single model without updating on CL002's 19 rapid table contrasts. Primary outcome is table revisit error in mrad. For each factor measure second minus first level in matched cells, averaged per seed, plus the interaction between rate and each other factor. Report a fully nominal slice at each pose. Inspect control-rate prediction errors relative to frozen separately from absolute scale.

Prioritize the factor with largest absolute mean paired table effect if >10% of initial table error, same sign on at least seven seeds and still dominant after removing each seed. If rate is dominant and changing only rate also shifts nominal error at both poses in the same direction, next test public movement-conditioned updates on separate movements. If a drive change dominates, test timing or response inference instead. If mixed, identify the strongest reproducible interaction. This diagnostic cannot establish the cause of all prior errors on real trajectories or qualify a controller.

Setup note before scoring. A trial with a stationary ball at z=10 m was rejected on tick zero by the court's z>3.8 m rule. Use an upward toss at z=2.2 m, vz=5 m/s, x=y=0 instead so it stays above and clear during the assay. Compare the compiled substep to 1/480 with relative tolerance 1e-10 for decimal XML precision.
