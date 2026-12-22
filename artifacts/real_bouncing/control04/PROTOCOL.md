# Control 04 · Can action history correct the strike clock?

Replay TT1060 stereo RGB, measured joints and the original CL694 command
and expiry clocks as in Control 01. Use CL651 public q and actual reference
changes to learn a shared impulse response. Compare predicted joint movement
under delays of zero through three 30 Hz command periods with feedback as
it arrives. Reweight delay hypotheses from past errors and shorten the
table inverse's remaining horizon by the estimated lag. Do not change the
detected physical flight time. Keep the table inverse frozen in paired
timing roles, retain Goal's optical height and steering updates.

Evaluate 6 s drops or earlier termination. First use development seeds
435–438 with 16 solver steps (33 ms) of additional command delay. Compare
CL694, cold, goal with frozen inverse, the history correction, constant
one-period correction, wrong joint pairing. If testing the held panel,
freeze the candidate and report gains and losses on 4 seeds each starting
at 8101 (nominal), 8201 (16 steps), 8301 (32 steps with Control 01 load
multipliers). Primary comparison is total qualified bounces against no
correction and constant correction on the delayed panels. Retain each
per-seed count, early counts, rise error, expiry and ending lag estimate.
A simulation screen requires a gain on both delayed panels against both
controls with no more than a 10% nominal loss vs no correction.

A pure transport delay is a stress test. The historical step logs and
retargets motivate this test but cannot establish the actual streaming
transfer function. Never pass delay, contact, exact ball state, future
commands, score or any internal motor state to the policy.

## Development amendment before opening the held panel

The table-only fit estimated near-zero lag under injected delay. Its
adaptive total was 34 vs 46 uncorrected and 45 wrong. The revised fit
uses CL651 as a ridge prior and updates it once on public CL694 reset
0 and 1. Round to whole command periods and taper the advance to zero
over the last two ticks. This changes the constant comparator to taper
as well. The delay estimate moved in the expected direction but the
revised total fell to 21 on development. Report the revised variant
on the held panel as a diagnostic, with no further selection from it.
