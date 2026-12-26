# CL1429 · How much energy can the arm replace every flight?

[Protocol](PROTOCOL.md) · [Primary results](results.json) · [Follow-up decisions](FOLLOWUP.md) · [Longer periods](sensitivity.json) · [Practical comparison](desk.json) · [Tests](../../tests/test_cycle_speed.py)

**Having enough speed for one hit overstated the capacity for repeated hits.** For a .680 rebound, all eight simulated starts could supply a single required speed given 24 exchanges of recovery. Two could repeat it with a 6–12 exchange flight. Extending the flight to 24 exchanges raised that to four. With stricter smoothness, timing and level constraints together, zero cleared .680.

The counts below are configurations whose maximum modeled center speed reached the idealized requirement. There are four groups on each of two historical panels, with related actuator and blade models. No ball was played. A higher coefficient returns more of the incoming energy.

| Speed test, of eight | .565 | .680 | .760 | .840 |
|---|---:|---:|---:|---:|
| Long recovery for a single 6–12 exchange demand | 8 | 8 | 8 | 8 |
| Repeated every 6–12 exchanges | 0 | 2 | 8 | 8 |
| Same, cap change of step at four counts | 0 | 2 | 4 | 8 |
| Same, require speed one exchange early and late | 0 | 2 | 4 | 8 |
| Extended to 6–24 exchanges | 0 | 4 | 8 | 8 |
| Extended, level within 1° along the handle, fixed phase | 0 | 4 | 8 | 8 |
| Extended, smooth, timing tolerant and level, fixed phase | 0 | 0 | 5 | 8 |
| At 11 exchanges, 16.49 cm rise | 0 | 2 | 4 | 6 |
| Same height, smooth, timing tolerant and level | 0 | 0 | 0 | 4 |

**The result depends strongly on flex and flight duration.** Four optima hit the original twelve-exchange boundary. The extended .680 screen found the four positive margins at 13 exchanges, corresponding to 23 cm of rise. Removing the flex response reduced .680 passes to zero at fixed phase. Interchanging shoulder and elbow responses yielded five. These alternatives change the simulated apparatus. The favorable energy transfer from flex may fail to occur in an actual gripped tool or with irregular arrivals. The 96% phase, chosen after the initial screen, was the most favorable of 22 substeps there. Eleven-exchange comparisons scan all substeps.

**How close is Desk 65?** The [first apparent ratio](../cl1326_apparent_bounce/README.md) had median .587, the [second](../cl1370_repeat_loss/README.md) .617 at 40 ms assumed latency. Both fall below the .624–.714 range of minimum coefficients in the extended idealized calculation. At those illustrative medians, the median shortfall was 118 and 79 mm/s. At 16.49 cm the corresponding deficits were 260 and 217 mm/s. However, six of eight first and later estimates differed by over .10 and five first estimates crossed .65 under timing and scale sensitivity. The recordings cannot identify actual restitution at sustained impact speeds. There is no basis for declaring this hardware unable to bounce or requiring a setup change.

**Interpretation.** Keep low-rebound development conditions and measure initial energy separately from repeated lift. For a demanding positive control, test full contacts with the same learner at higher rebound while holding grip, latency and motor limits fixed. A positive speed margin leaves open whether the arm can catch and center the ball. A useful next diagnostic is whether a weak first rebound can transition to a stronger later response at lower impact speeds, as suggested by [CL1370](../cl1370_repeat_loss/README.md).

## Calculation and checks

At equal collision heights, integrate the discrete gravity impulses for one flight to get outgoing speed U and incoming magnitude D. The upward face speed needed at coefficient e is (U − eD)/(1 + e), subject to the powered speed floor. Fold the linearized response of each pitch joint over the period and maximize the resulting speed over cyclic commands, with local and absolute 34-count limits, step and step-change limits of eight including the wrap. Smoother variants cap changes at four. Timing tests maximize the minimum across three discrete arrival times.

The unmodified independent solver matched all 745 contacts on 186 branches to within 3×10⁻¹³ in SI units. The separate no-ball calculation first runs from rest into each selected cycle within the same command bounds. On the original repeating screen nonlinear center speed without reversal disturbance differed from the linear optimum by 2.1 mm/s on average. Integer realization with either sign of the disturbance moved speed by up to 48 mm/s from the unperturbed integer solution. Mean per-joint RMS changes in step fell from 5.16 to 3.34 counts issued and 2.59 to 1.85 in simulated motion with the smoother limit. At the .680 choices in the level-only extension, all eight nonlinear center angles along the handle stayed within 1°. The largest error in predicted minimum speed under the combined constraints was 2.8 mm/s. Base and roll stayed fixed. These are pitch-only comparisons at different speeds.

The solver sees the physical model for diagnosis. It omits horizontal motion of the ball, off-center impacts, actual interception and expiry. Rise is measured from impact, with no drag and no intervening contact. Unequal heights, changing periods and aperiodic feedback remain open. The calculations give no command policy, learning gain, safety result or hardware authorization.

Run the following single-threaded modules in order with the repository environment.

```sh
python -m scripts.continual.cycle_speed
python -m scripts.continual.cycle_speed_check
python -m scripts.continual.cycle_speed_desk
python -m pytest -q tests/test_cycle_speed.py
```

The three final reports required 37.71 CPU seconds in total, including the compiled probes. Development runs and repeated validation brought the experiment to about 119 CPU seconds excluding tests. Seven focused tests passed.
