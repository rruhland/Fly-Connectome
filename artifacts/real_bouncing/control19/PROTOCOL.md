# Control 19 · Align learned corrections to acknowledged motion

The internal CL694 command generator uses privately integrated references
twice per public joint exchange. The competitive fit uses a public measured
state once per exchange. Three existing development replays (RANGE, PAN,
SENSE_LAST) showed maximum discrepancies below 0.25 raw ticks on the
learned contribution to the five targets. Test again after reopening a
motor checkpoint. Scoring has no input to the learner.

For each query isolate the contribution of the updated even-horizon
coefficient to the interpolated CL646 command. Leave the acquired table
term alone. Compare ordinary fresh PAN and full carry with two changes
to full carry. Send suppresses updates to internal intermediate steps.
Aligned also computes the correction on send steps using acknowledged
references, measured tracking error, measured velocity, an intervening
hold and the previous acknowledged increment, as in fitting. Both use
the same goals and horizons as the table command. Include frozen PAN.

Require exact development reproduction of Control 17 mixed fresh and
carry and at least as many rises aligned as full carry to proceed.
For replication use 15601–15604 nominal, 15701–15704 load, 15801–15806
switch in the Control 17 ordering. Require gains over fresh, send, carry
and frozen surviving removal of the largest improvement, with no target
band loss against fresh or carry. Count changes on each exchange and
displaced wins. No live changes on these development results.
