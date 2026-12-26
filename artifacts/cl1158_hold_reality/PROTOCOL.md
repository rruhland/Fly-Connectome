# CL1158 · Does the current simulator cover observed post-command motion?

Replay every recorded R8 pitch command on the six combinations of actuator ordering and recurring disturbance used as simulation controls or stresses. Use unmodified commands logged in degrees, one exchange per read and initial rest. Compare peak excursions in the same three-exchange windows as CL1156. Round both sets of feedback to encoder counts. Compare the maximum across joints and largest signed excursion per joint, without matching a setting to each case for prediction. Report coverage by the entire stress envelope, both with and without one count tolerance, and flag any large observed movements missed by all simulations.

Separate activation 56, source of the recurring disturbance, from the primary comparison. These previous observations and command timings are incomplete descriptions of the physical hardware. This is an offline simulation audit with no policy actions.
