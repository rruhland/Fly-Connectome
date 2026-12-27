# CL1746 · Can identical encoder histories imply different useful movements?

In the [CL1741 histories](../cl1741_timing_margin/README.md), pitch response has
constant velocity until the 32 ms knot of a 33⅓ ms step. The next command can
begin to act at 7 ms. How much does the apparent advantage of preparation plus
timing depend on the path through this unsampled interval? The recorded arm's
[public extracts](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65)
cannot identify that path. This is a simulation challenge, with no new fit.

Use all CL1741 histories and actors. Reproduce every baseline contact and both
grades at all 13 release offsets within ±10 ms. Keep issued targets, recorded
eligibility, camera choices, expiry, compliance, friction and gravity. Compare
four paths for shoulder, elbow and wrist flex before adding the same measured
settling disturbance. Leave base and roll unchanged. Require agreement of all
five joint positions at every read to within 1e−9 degrees, including through
500 ms after any actual expiry. No future command is available to the response.

- Keep the existing piecewise linear interpolation as reference.
- On the first 32 ms let x denote progress from 0 to 1. Compare x ± x²(1−x)².
  These preserve direction, the original endpoint velocities and response
  onset. They shift position by at most 1/16 of one segment. Peak speed changes
  by less than 20 percent of the segment's constant speed.
- Independently replace 7 to 32 ms with the cubic Hermite curve joining the same
  positions with the adjacent slopes. This minimizes integrated squared
  acceleration with those boundary values. It permits overshoot and earlier
  onset after the write. Check whether the two monotone variants suffice.

Use the native settling polarity for primary results and repeat with zero and
reversed polarity. Compare consecutive powered contacts from the second physical
contact at 45 and 50 mm before expiry, lost and gained powers, first offers,
reaching one through four and eight, median, and minima over both timing and
path. Report both rosters separately, per setup and omitting the best setup.
Include failed releases. Test if the nominal combined advantage and each gained
power survive every monotone path at the same release. A displaced power with
identical sampled motion suffices to require an interpolation challenge before
interpreting a small gain as robust. These are paired sensitivities on examined
simulations. Reusing the camera decisions leaves changed optical feedback open.

At native polarity also compare issued and sampled movement and uniform 600 Hz
motion of all joints over the same active window per tape. Include speed,
normalized jerk, turns and joint excursion. Track 500 ms of travel and overshoot
after actual expiry at fixed target, extending holds as needed and reporting the
count. Record blade motion including compliance. Never add an expiry to a run
that stayed active or never activated. No device, deployment or release changes.

For practical interpretation, compare latent blade position at the read
instants as well as continuously. Test whether two unchanged quantized readings
during a hold can coincide with a blade excursion above 1 mm or speed above
50 mm/s in the following 100 ms, as in CL813. Use the first such pair fully
inside the 500 ms hold. Report coverage and disagreement between models.
These are diagnostic scales only. They confer no permission to move or reset.
