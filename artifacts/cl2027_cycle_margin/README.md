# CL2027 · Can the arm keep lifting a ball after the drop runs out of energy?

**In this simulator, yes under particular conditions.** With original Desk response timing, 26 of 126 favorable initializations sustained eight powered returns after contact one. With a constant effective restitution of .62, the same releases on the same arm motions gave **0 of 126**. The successful contact law also gives .62 at 2 m/s, but rebounds more strongly at lower speeds. This distinction matters even more than the modeled improvement in motor timing.

This is a mechanical diagnostic. The arm already cycles before one precisely located ball enters. An offline search supplies the motion and the starting conditions. There is no vision, trigger, entry with a ball from stationary Ready, active steering, learning result or evidence of safe physical operation here. **Keep the controller and settings unchanged.** Measure rebound as a function of speed, directional response after reversing, and lateral drift during powered rebounds before assuming the real arm lacks speed.

[Initial protocol](PROTOCOL.md) · [Native replay](REPLAY.md) · [Vertical flights](FLIGHT.md) · [Continuous phase](PHASE.md) · [Free disk](DISK.md) · [Static pitch](TRIM.md) · [Summary](summary.json)

## How much speed does the blade have to supply?

For one equal-height vertical collision every N reads at 30 Hz, the ball's departure and return speed is v = 9.81 N / 60. The ascending surface speed u satisfies (v + u)(1 + e(v + u)) = 2v where e is effective normal restitution at the relative closing speed. Require upward surface speed above 50 mm/s. Contact height repeats. At 45 mm rise the departure speed must be at least .940 m/s and six reads is the shortest allowed integer period. For sustained clearance above the moving face a given rise alone may be insufficient.

| Reads | Rise mm | Best Desk speed upper bound mm/s | Over ±10 ms | Required at constant .62 | Required nonlinear | Effective e at nonlinear close |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 49.1 | 132.7 | 112.0 | 230.1 | 151.8 | .732 |
| 7 | 66.8 | 213.8 | 190.7 | 268.5 | 200.8 | .701 |
| 8 | 87.2 | 273.2 | 250.0 | 306.8 | 256.4 | .672 |

All numbers are for a centered, projected vertical model. The other periods 9–12 are in [summary.json](summary.json). Six reads misses even with nonlinear contact. At eight reads any fixed phase needs effective e of at least .6545 on the most favorable Desk combination. For one motion to supply enough speed anywhere in the timing window the necessary floor rises to .6791. A single initial timing error with later passive recovery is an easier test.

| Source of motion | Constant .55 | Constant .62 | Nonlinear .62 at 2 m/s | Constant .78 |
|---|---:|---:|---:|---:|
| Desk | .719 / .658 | .890 / .815 | 1.065 / .975 | 1.690 / 1.546 |
| Same response curves 1.25× faster | .764 / .713 | .945 / .882 | 1.221 / 1.056 | 1.794 / 1.675 |
| Assume negative response in both directions | .836 / .805 | 1.035 / .997 | 1.276 / 1.193 | 1.965 / 1.892 |
| Desk without flex | .556 / .556 | .689 / .689 | .762 / .762 | 1.307 / 1.307 |

Cells are upper bounds on the maximum ratio of available speed to required speed, across periods and bodies, first at a point then throughout ±10 ms. A value below one rules out that supply in the stated model. A value above one leaves the question open. The directional model reverses the optimistic conclusion of the single-direction point screen at constant .62. Faster timing only compresses the simulated response curves. It neither increases joint limits nor estimates a particular real motor.

## What the bound covers

[CL1997](../cl1997_weak_room/README.md) tested finite drops. [CL1798](../cl1798_cycle_reserve/README.md) and [CL1706](../cl1706_unequal_flights/README.md) used earlier response assumptions. Here four [CL1939](../cl1939_directional_response/README.md) fits across four tool models give 16 paired cases. Three fits differ only on initial increases preceding a decrease. Every moving periodic axis has a decrease, leaving two distinct steady responses per tool. These eight sensitivity cells share source data. Hold pan and roll fixed, use the Ready tangent, periodic damped flex, no extra settling wave and a level normal.

For each pitch the resulting speed is linear in integer target increments and their positive parts. A [dynamic program](../../scripts/continual/cycle_margin.cpp) retains first rate, last rate and cumulative sum. Equal states have identical remaining choices. Require sum zero, ±8 per read and at most 4 change including wrap. Every allowed excursion fits in ±34 after centering since total positive travel is at most 8 N / 2. Thus independently maximizing the three contributions at one phase covers every admissible periodic reference in this model. The [native screen](../../scripts/continual/cycle_margin_screen.py) uses 22 sampling endpoints.

The [continuous extension](../../scripts/continual/cycle_margin_phase.py) considers 64 subdivisions between successive base-speed jumps, including both one-sided limits. Cyclic rate rotation covers the other reads. For any fixed path the error of interpolated speed is at most M h² / 8 for spacing h and upper bound M on absolute jerk from the damped modes. Take the maximum endpoint speed plus this error, at most .061 mm/s added. For each candidate window center round to the nearest grid point and shrink its half-width by half a grid step. The smallest independent grid maximum inside is an upper bound on any common motion's minimum over the original window. Computation uses double precision without interval rounding. These bounds do not cover arbitrary nonperiodic or unequal flights, nonlinear geometry, lateral contacts, settling waves or active adaptation.

[Nonlinear arm reissue](../../scripts/continual/cycle_margin_replay.py) starts with 18 bounded steps then at least six seconds of cycling and measures eight cycles and a 500 ms hold. Under faster timing, two eight-read examples supplied 100.5% and 104.6% of nonlinear demand across native timing samples at zero disturbance. With the less favorable settling sign those minima were 87.6% and 93.8%. The measured rapid direction changes totaled 22.5/s across pitches, with up to 41.3 and 42.5 mm of subsequent center travel on hold. This is vigorous motion at the limits.

## Actual returns and where they fail

[Continuous flight](flight.json.gz) checks exact closing speed, first subsequent crossing sampled at 0.5 ms with root refinement, rise and maximum gap. Stability is local to the vertical map in CL1798. Of eight original body cells, two closed under the nonlinear law. Both used the tool with a 27 rad/s primary bending mode. Neither selected example was stable, although both powered the third hit for all seven initial offsets. At .78, five of eight reached nine hits with 45 mm rise and moving gap at every offset.

The [secondary finite search](slope.json.gz) also rewarded an upward stroke that was slowing at impact. It found no stable nonlinear example with original timing. With faster timing two selected examples, seven and eight reads, gave vertical spectral radii .826 and .627. Both powered nine consecutive hits with at least 45 mm rise and clearance at each initial timing displacement of −10, −5, −2, 0, 2, 5, 10 ms.

For the [full 3D reissue](disk.json.gz) introduce one free, initially spinless ball about half a flight before the requested impact at a location aligned to the nominal center. Use actual disk motion, tilt, friction, recoil where applicable, spin, gravity and loss conditions. No later adjustment to ball or arm. Stop after twelve periods beyond nominal impact. Count consecutive powers from contact two with **both** 45 mm rise and 45 mm peak normal separation before the next impact or loss. Each motion sees all seven timing offsets and three signs of a shoulder disturbance. Conditional on the selected motions, counts are as follows.

| Selected motion | Trials | Powered initial | ≥2 after first | ≥8 after first | Edge losses |
|---|---:|---:|---:|---:|---:|
| Desk nonlinear | 42 | 42 | 36 | 0 | 7 |
| Desk .78 | 147 | 147 | 47 | 0 | 132 |
| Faster nonlinear | 63 | 53 | 43 | 0 | 23 |
| Faster .78 | 147 | 147 | 20 | 0 | 143 |
| Extra slope search, faster | 42 | 42 | 42 | 0 | 41 |
| Same two motions on Desk | 42 | 42 | 38 | 0 | 13 |

### Holding the wrist at a different mean pitch

The [final sensitivity](trim.json.gz) retained those last two motions at both speeds. Select one constant wrist pitch shift from 49 bounded offsets by nominal 3D performance. Add ±10 mm sideways initial position in addition to centered releases. Copy those initial states unchanged across contact laws. These are closely related, deliberately favorable cases including selection trials. No controls use the outputs.

| Model | Cases | ≥2 after first | ≥8 | ≥8 at 50 mm | Median | Best |
|---|---:|---:|---:|---:|---:|---:|
| Desk, constant .62 | 126 | 14 | 0 | 0 | 1 | 3 |
| Desk, nonlinear .60 | 126 | 94 | 9 | 9 | 2 | 11 |
| Desk, nonlinear .62 | 126 | 119 | 26 | 22 | 4 | 11 |
| Desk, nonlinear .64 | 126 | 125 | 48 | 47 | 6.5 | 11 |
| Faster, constant .62 | 126 | 63 | 0 | 0 | 1 | 4 |
| Faster, nonlinear .60 | 126 | 126 | 14 | 14 | 5 | 11 |
| Faster, nonlinear .62 | 126 | 126 | 78 | 73 | 8 | 11 |
| Faster, nonlinear .64 | 126 | 126 | 102 | 99 | 11 | 11 |

With centered releases alone, the nonlinear .62 comparison at eight powers changed from 0/42 to 6/42 Desk and 0/42 to 33/42 faster. The arm kept the same rates with a different mean pitch and the initial release followed the changed nominal center. On Desk the two nominal adjusted motions had measured RMS speeds .187 and .240 rad/s, jerk per speed 706 and 760 s⁻² and rapid turns 24.6 and 22.5/s, measured over eight active cycles. A finite string of powered hits here cannot establish indefinite repeatability. A practical next test is learning to offset the residual lateral impulse after earlier hits using optical observations while preserving response timing, motion quality and braking margin.

## Reproduce

From the repository root, run `bash artifacts/cl2027_cycle_margin/reproduce.sh --check` for the [manifest](files.sha256) and [tests](../../tests/test_cycle_margin.py). For regeneration use a separate checkout with this study's JSON and compressed archives absent, retaining the protocols and prior artifacts. Run the same script without arguments. The archived computations used 38.94 CPU seconds on CPU 3 excluding inspection, compilers, reporting and tests. Runtime fields and compressed hashes may vary. There are no changes to a live launcher, hardware, motor settings, ordinary player or protected evaluation.
