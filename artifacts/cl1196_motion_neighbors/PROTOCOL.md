# CL1196 · Recognize a familiar movement from the other joints

A reversal may recur at a similar point in the whole movement despite different commands. Predict the next signed joint increment from the three closest completed examples using the last four measured changes of all three axes and the last four target changes through the pending command. Weight neighbors by inverse squared distance with a one-count floor. No charge for unknown earlier moves at activation start, represented as zeros. No clock or setup identity. Learn on every completed receipt. Clear only the transient movement history between disconnected activations.

Test on the same 41–50 to 51–58 split and six known turns as CL1195, plus the full CL1186 measured and CL1188 lower simulated chronologies. Compare same-axis retrieval, commands alone, time index within the activation or offer alone, freezing after practice, starting fresh, and CL1194's linear model on exactly the same receipts. Also compare a residual variant adding the current linear prediction to retrieved errors from their original prediction times. Grade all active play intervals by selecting all receipts within play with a preceding receipt in the same play, including quiet intervals. Evaluate first five, held and changed commands and rapid reversals. The clock control receives an explicit reset per offer.

Require lower mean error overall and on holds than linear, frozen, fresh, single axis, command-only and clock on recorded data, catch more reversals than linear without more false calls, and improve over linear on the simulated streams before pursuing control. Report mismatches separately. Small development check. No new human or device data.

## Additional controls after the first analysis

The residual comparison improved mean recorded error, with one additional false call and a very small change on simulated play. Hold the updating linear model fixed across policies and apply the same single, command, clock, frozen and fresh controls to the residual lookup. Also invert the correction. Compare per-activation results and leave the strongest recording out of scoring. Do not change eligibility or the predictor.
