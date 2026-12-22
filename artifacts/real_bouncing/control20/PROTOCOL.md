# Control 20 · Recheck a motor memory before using it

Keep a fully persistent inverse and a fresh table-seeded inverse. Both
update on the very same acknowledged movements and measured endpoints.
Snapshot the competitive coefficients of both when each target is
acknowledged, before its consequence arrives. On reaching a horizon,
predict that initial joint increment from the achieved displacement,
end velocity and initial state using the two saved coefficients. Only
completed, valid joint pairs contribute. Measure squared errors in
nominal encoder counts.

At each even horizon use the cumulative difference of squared errors
(fresh minus carried), divided by the cumulative squared difference of
predictions plus five (one squared encoder count per joint). Clip to
[0,1]. This blends the carried inverse into the fresh inverse only after
measured advantage, and starts each drop at zero. Odd horizons retain
the table term. Update both memories continuously and export the full
persistent fit. Do not export any pending comparisons or timing.

Screen on Control 17 mixed development releases 14001–14004. Require
exact reproduction of fresh and carry commands' first differences and
heights, identical first drop for warm learners, actual changed commands
from recall on later drops, and at least as many rises with recall as
carry. Test displacement by shifting only the transfer weights half
the horizon bank at readout. Measure each candidate's prediction error
on its own issued movements, including the actual blend chosen at the
start of each interval. No supervisor or simulator labels enter a fit.

If development passes, test nominal 17201–17204, loaded 17301–17304
and switch 17401–17406 (two nominal, two mixed, two loaded). Use the
Control 17 protocol, PAN, independent persistent histories, a rotating
table camera, alternating wrist delay, frozen PAN, cold recall and
original CL694. Report paired gains and losses, early count, target
band, first divergence and the effect of removing the largest gain.
Require gains over fresh, carry, displaced and frozen that survive this
removal, and no band loss vs fresh or carry, before considering a
second independent test. Keep the live controller unchanged here.

## Diagnostic after the held scores

Recall reconstructed its own acknowledged movements better than a
fresh inverse on every resumed drop, even when it lost nine rises.
Repeat the same scenes with frozen PAN choosing every action. Feed only
the frozen controller's measured trajectories to two shadow inverses,
one with persistent memory and one with just the table prior. Require
exact reproduction of the frozen scores and heights. Report squared
joint errors at all horizons, at 33–233 ms and on movements versus
zero increments. This diagnostic reuses seeds and makes no new claim
of transfer to other conditions.
