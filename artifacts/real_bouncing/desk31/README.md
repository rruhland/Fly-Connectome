# Desk 31 · When does motor learning change a lift?

Ready now shows **Lift proposals changed** after an attempt with a
lift comparison. The controller and checkpoint format are unchanged.
The delayed learning rule stays offline. No hardware was opened.
Repeated physical bounces remain unverified.

## What the counter means

[Contrast](../../../scripts/continual/bounce_clearance.py) already
evaluates the acquired table inverse and the online inverse at the same
state and goal. Ready picks the increment favoring lift on each pitch
joint. The new diagnostic counts completed exchanges with a comparison
where at least one selected pitch increment differed from the table
by 360/4095 degrees or more, before scaling, clipping or rounding.
Multiple reads in an exchange count once. An interrupted proposal
without a logged exchange is excluded.

The first time is relative to activation. The saved
`summary.motion.lift_proposals` includes the peak absolute difference
in degrees. Replay checks this summary when present. A zero count is
compatible with thousands of motor updates. The inverse may still defer
to the table, the difference can be small or the comparison may favor
the table. The body response and camera timing can also adapt separately.
Compare the [fixed-stream replay](../../../scripts/bouncing/influence.py)
for differences in **bounded requests** conditioned on recorded inputs.
Only encoder readings supply evidence of physical joint travel.

## Delayed endpoints

In the [older arm trace](../desk29/README.md), wrist movement resolved
at 133 ms. [CL694](../../cl694_encounter_repeat/README.md) showed
its first transfer gains after contact. Could a motor fit that waits
longer for consequences improve the next bounce?

The [experiment](../../../scripts/continual/bounce_horizon.py) uses a
queue of actual acknowledged commands. At feedback index j, horizon 2h
in table ticks learns from the start at j − h − d, treating d extra
30 Hz intervals as dead time. The observed displacement relative to
that starting reference is divided by 2h strides. The label remains
the action at that start. Both the confidence comparison and the fit
see the delayed endpoint. The player still reads and acts on its
normal clock. No action crosses a discontinuity or an attempt boundary.
Each controller carries its own completed moments across drive changes.

The recent control waits for the same warmup but pairs the most recent
starts with each endpoint. The labels control uses the delayed starting
state with the more recent action. Both controls use d = 2. Fresh clears
the inverse and the window prior between attempts, retaining the usual
pitch response adjustment. Frozen keeps the acquired inverse with the
desk timing and response adaptations. Cold, passive hold and reset CL694
are the established panel baselines. All alternatives in each draw use
the same seed, initial state and camera schedule.

## Matched reconstruction

The [audit](../../../scripts/bouncing/horizon_audit.py) measures how
well a full pooled inverse reconstructs past acknowledged actions given
the starting state and measured endpoint. Each independent fit is scored
before updating. The longest delay determines the common set of starts.
Pooled statistics reset by file for panels and by directory for the
four local historical arm attempts. The audit uses raw joint readings
and excludes unpaired terminal feedback. This retrospective metric
does not test movement prediction or the confidence gate.

Mean absolute error in degrees, shortest table horizon, pitch increments
over 0.13° in magnitude. Counts refer to joint samples, correlated within
attempts.

| Source | Samples | d = 0 | 1 | 2 | 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archived arm | 29 | .595 | .592 | .588 | .582 |
| Simulated numeric marks | 2471 | .604 | .581 | .552 | .549 |
| Same simulations, first five exchanges | 856 | .659 | .634 | .609 | .606 |

At d = 2 on numeric marks, table alone scored .774°, fresh .653°,
rotated labels .627° and pooled .552°. On the tiny arm sample these
were .593°, .589°, .590° and .588°. The cold fit did better on the
same small arm sample at .548° yet scored zero rendered repeats.
Those recordings cannot establish a useful physical delay. With
small actions included, the numeric
error was lowest at d = 2 (.311° across 5580 samples).

## Closed loop

A repeat requires two or more actively controlled contacts, each
moving up faster than 10 mm/s with at least 45 mm rise, plus a settled
return. The early column counts repeats on the first two attempts per
drive group. Changed includes the 48 attempts in the transfer profiles.
Gains and losses compare the same draws against the current learner.

Numeric marks, 96 simulated drops. All arms of this comparison
activated 92 times, rose at first contact 60 times and settled 90 times.

| Rule | Repeat | Early | Changed | Gains / losses | Drops with changed lift | Before first contact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 43 | 17 | 21 | — | 59 | 18 |
| One extra | 42 | 17 | 20 | 1 / 2 | 36 | 17 |
| Two extra | 42 | 18 | 21 | 2 / 3 | 16 | 2 |
| Three extra | 40 | 17 | 21 | 1 / 4 | 5 | 0 |
| Recent | 43 | 17 | 21 | 0 / 0 | 57 | 17 |
| Later labels | 43 | 18 | 20 | 2 / 2 | 25 | 8 |
| Frozen | 40 | 17 | 21 | 1 / 4 | — | — |

On the current learner, 459 of 1197 compared exchanges cleared the
proposal threshold. With two extra intervals only 98 of 1201 did.
All pre-existing row fields matched across 672 simulations before and
after instrumentation. First-contact timing uses rounded simulated
milliseconds. Proposal counts measure the same-state comparison above.
Independent runs can diverge in other axes or through smaller increments.

Rendered cameras, 96 new drops with a saved room background, orange
ball, reversed drive order and recorded camera timing. All acquired
the blade on 90 attempts and activated on 76.

| Rule | Up first | Settled | Repeat | Early | Changed | Gains / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 50 | 74 | 19 | 8 | 7 | — |
| Two extra | 50 | 74 | 20 | 9 | 9 | 2 / 1 |
| Recent | 50 | 74 | 19 | 8 | 7 | 0 / 0 |
| Later labels | 50 | 74 | 20 | 8 | 8 | 1 / 0 |
| Fresh, two extra | 50 | 74 | 19 | 7 | 7 | 1 / 1 |
| Frozen | 50 | 74 | 20 | 8 | 8 | 1 / 0 |
| Cold | 0 | 74 | 0 | 0 | 0 | 0 / 19 |
| Passive hold | 0 | 74 | 0 | 0 | 0 | 0 / 19 |
| Reset CL694 | 2 | 46 | 0 | 0 | 0 | 0 / 19 |

Two extra intervals gained one repeat and displaced one versus frozen.
The gain over current disappears after removing its best drive group.
On the current learner, six attempts missed the blade, 14 missed
release, and in 15 more the first exchange plus modeled actuation delay
was too late for the first contact. Seven had a timely request exceeding
dead travel but insufficient upward speed, and four lacked such a
request. Changing action attribution alone has little leverage on
these first-contact misses. Prioritize the time between a reliable
two-view release observation and actual motion.

## Reproduction

Use the repository environment. The historical feedback, photo and
camera clocks remain local. With no camera archives, add `--synthetic`
and omit the background. This changes the experiment. The pilot
uses seeds 155000 and 155100 with transfer on the latter. The rendered
check starts at 155400 for 20 Hz. Add 100 for transfer, 200 for 30 Hz
or 300 for both. Use a distinct output file per invocation.

```powershell
python -m scripts.bouncing.horizon_score pilot --first 155000 --count 4 --out runs/desk/horizonpilot155000.json
python -m scripts.bouncing.horizon_score pilot --first 155100 --count 4 --transfer --out runs/desk/horizonpilot155100.json
python -m scripts.bouncing.horizon_audit runs/desk/horizonpilot155000.json runs/desk/horizonpilot155100.json
python -m scripts.bouncing.horizon_audit runs/ready/drops
$photo = @(Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[9].FullName
python -m scripts.bouncing.horizon_score check --first 155400 --count 4 --fps 20 --reverse --background $photo --out runs/desk/horizoncheck155400.json
python -m scripts.bouncing.label_audit --paired relative prior (Get-ChildItem runs/desk/horizoncheck155*.json).FullName
```
