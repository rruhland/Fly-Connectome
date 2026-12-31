# CL2016 · When the lift itself looks like actuator lag

The frozen soft movement left one overlap in CL2000 next game 5
drive 7, −0.43 mm on the 264th physics step after the cue. This came
after the awarded contact at step 210. The nominal blade remained
about 21 mm below the estimated surface for the last five commands.
The arm had already been lifted by more than that. The controller
treated that separation as evidence to reduce the lift.

Keep the response to initial lag. Once the internal lift reaches
the same 24 mm used to detect lag, stop applying the lag penalty
for the remainder of the drive. Retain the initial warning, rate
limits and weighted smoothing. Use the existing lead response from
that point on. This is one explicit follow-up tested on all four
revealed archives with the same criteria. No further selection on
these archives. Require the pressure controller to reissue it.
