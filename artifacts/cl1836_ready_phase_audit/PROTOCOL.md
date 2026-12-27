# CL1836 · A local review of phase interruptions on existing Ready v3 logs

Design before scoring. Earlier [CL1685](../cl1685_desk_rise/README.md) counted
favorable Desk 65 gaps. [CL1835](../cl1835_descent_span/README.md) restored
commands in a simulation that removed two flight packets. Preserve the main
flight observations here. Investigate whether two fresh ordinary exposures
show separation after apparent size clears the separate phase history.

Use the public real-bouncing object aa3cc1bef6b0 to pin the logger, phase,
relay, recovery and timestamp semantics. Keep local numeric inspection
read-only and offline. No launch, pixel request, private records or changes
to acquisition, motion, limits or stops. Expose relative times and coverage.
Separate point presence from uninterrupted direct table evidence, completed
polls, fallback, holds and logged phase actions. Missing evidence stays unknown.
Identity, contact, current motion and permission are never certified.

Study consecutive side oversizes starting within 150 ms of activation, including
singletons. Infer the held radius from the recorded vertical coordinate model,
using only earlier available direct points. Require agreement before applying
the strict .65 to 1.45 test. Compare the long descent slope against registered
adjacent motion around the first ordinary point and independently timestamped
wrist evidence. Show both anchor ages, at the previous control poll and now.
A 120 ms comparison describes the CL1835 hazard only. A direct flight point
is recent for less than 70 ms on the pinned Reactive 8 arm.

For a first possible rise use precisely the first two observations after the
run. Require normal side marks with face, a near-face first observation
below 3.8 held radii, a side rise above .40 radii, separation increasing by
more than .35 to above 2.2 radii, and ordinary timing and horizontal
continuity. Require two distinct fresh wrist observations, each aligned to
within 35 ms and processed by its own read, with an apparent rise faster
than 10 radii/s. Check previous wrist reuse, age and geometry. Show sensitivity
to demanding a prior visible approach. Report failure reasons for every event.
Never fill a gap, wait for later evidence to revise an earlier measurement,
infer clearance of a hand, or treat a rise as recognition of the same ball.

1. Check timing opportunities only on the previously inspected public Desk 65
   CSVs. No fabricated wrist locations, absolute coordinates or simulated replay.
2. Export the numeric subset from the 68 ordinary CL1813 and CL1824 offers
   and hold controls. Use simulated centers and synthesize the pinned height
   mapping and numeric receipt fields explicitly. Test an additional second
   enlarged radius immediately after the early large mark. Preserve centers,
   original read times and completed polls. Record missing marks and coverage.
3. Repeat at those same double-loss locations with a repeated or absent wrist,
   a slower side cadence and a fixed 8 degree image rotation. Test alternate
   apparent centers by replacing each of the two post-loss side marks by one
   held radius on either axis in either direction with consistent height.
   Include paired replacements. Challenge with holds or interrupted receipts.
   These are numeric sensitivity checks, without new pixels or ball trajectories.
4. Verify the historical CL1835 sign and age hazard on its archived 16 event
   endpoints, checking whether the last two distinct wrist marks would have
   flagged upward motion. Contact labels are retrospective grading only.
5. Ship a standard-library reader with synthetic examples, tests and a
   reproducible archive. Flag any accepted alternative position. No threshold
   search or promotion of an observer for control.
