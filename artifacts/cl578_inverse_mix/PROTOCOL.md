# CL578 · What part of a table inverse still explains recent actions?

CL576 learned one action unit but the simpler fixed normal effort scored more. Keep fixed .1 m/s as a comparator without height, landing or speed maintenance. Retain steering, matched initial posture and roll survey, optical clock, limits and first-contact mask. Use the CL573 four combined changes including the two stronger damping cases. First simulated drop per learner. Compare six players. All receive only public inputs.

* Table body prior updating at original strength
* Frozen table inverse
* Empty inverse updating normally
* Rapid inverse with CL462 diagonal initialization from the table coefficients
* A mix of frozen and rapid that learns how much to use from the error in recovering previous actions at each body horizon
* Complementary weighting of those same experts

For each new encoder reading evaluate both experts before updating. Pool across joints separately by horizon. Estimate the least squares mixture predicting the issued rate, with one unit of normalized uncertainty toward the frozen expert. Normalize each label batch by energy in the actual rates and the two predictions, then clamp weights between zero and one. This trains on unrewarded outcomes. Failed actions teach too. Check whether the mixture explains later measured actions on its own trajectory. A lower error on this proxy is insufficient because the controller also generates the data. Report how early a command changed and how often a physical flight changed. Reuse CL573 aligned stationary and table speed maintenance for comparison.

Require more flights than stationary on each release and positive net over all other fixed-effort methods on each rig and after removing the largest paired gain. Require at least 80 percent of the table speed maintenance total. Stop before expanding if any fail. Report separately whether practice helped with fixed effort and whether original inverse updating beat frozen by the same paired criteria. No target tuning. No physical use.
