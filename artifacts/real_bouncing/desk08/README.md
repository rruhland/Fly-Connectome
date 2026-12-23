# Desk 08 · Lift travel and the loaded pose

**Ready decision.** Learn the stationary offset during the ordinary wait
for release. Use it only to shorten a joint's downward backswing if the
paddle is already sagging there. Keep measured angles and issued references
unchanged in the motor model. The benefit is principally recovery under
load. Gains on repeated rises are small and mixed.

## Evidence from the four archived physical drops

The old desk simulation initially placed the measured arm exactly at
the commanded pose with roughly 171° of shoulder travel to its lower
limit in the fake profile. The last two physical records had only 11
encoder counts (0.97°) of travel in that direction. In the earlier two,
223 counts (19.6°) remained. All four captures predate this controller.
No devices were accessed during the study.

| Recorded exchanges | Held offsets in degrees, shoulder / elbow / wrist | Modeled vertical difference |
|---:|---:|---:|
| 40 | 0.35 / 0.70 / 0.26 | −7.1 mm |
| 136 | 0.79 / 1.32 / 0.79 | −15.1 mm |
| 24 | 0.79 / 0.62 / 0.70 | −10.0 mm |
| 51 | 1.23 / 0.70 / 0.26 | −10.5 mm |

The offsets are measured minus commanded angles during hold. The vertical
estimate compares forward kinematics at the two poses. The camera already
measures relative to the visible blade, so these numbers do not establish
an equal camera error. Static error may include friction, support, tracking
and load. No separate payload identification is implied.

In the 24-exchange trace, estimated contributions during the fastest
two-interval lift were 44.2 mm/s from wrist flex and 2.1 mm/s from roll.
Shoulder and elbow contributed zero. The elbow had ample angular range
but did not respond to a 7.03° lift request. A pose change alone cannot
be assumed to fix that. Enlarging shoulder room in simulation at the
same pose gave 22 vs 21 repeats with return for previous Ready on 96 drops.

The window now reports short lift travel and the estimated contributions
of the three pitch axes. The model changes one angle at a time between
the endpoints of the same peak interval and averages forward and reverse
orders. The five contributions sum to the interval speed before rounding.
The manually requested lift test takes up to 1.75° per joint, clipping
each to available travel. Previously the shoulder limit would have
prevented the entire test in the latest pose.

## What was evaluated

The [held estimate](../../../scripts/continual/bounce_equilibrium.py)
takes a per-axis median of up to seven held exchanges. Offsets below
0.15° or above 1.5° contribute zero. The estimate freezes at release.
For each pitch axis the allowed downswing past the commanded home angle
is 1.25° minus its signed offset, clipped to [0°, 0.6°]. The margin of
0.25° against the existing return tolerance is experimental. There is no
added movement or wait. The estimate resets at the next attempt. Raw
measurements, checkpoints and the [Desk 07](../desk07/README.md) return
routine are unchanged. Replay reconstructs the estimate from the samples
and checks it against the saved record.

The [bench](../../../scripts/bouncing/equilibrium_score.py) puts the
blade at the loaded pose. The drive tracks each command plus a static
offset, including on return. The controller sees only the regular
measurements and legal joint ranges. The first panel cycles through the
rounded offsets and shoulder room above. The transfer panel perturbs
them, changes the mount and drives and varies shoulder room independently.
These are sensitivity tests. Command bounds are not mechanical stops.
Noise, lag and contact physics are simulated and perception starts at
delayed marks. The model cannot establish how a real arm's deflection
changes as it accelerates.

Use the sibling Sandbox fake bus with the project Python environment.
Run both 96-drop development panels and the two 48-drop confirmation panels.

```powershell
python -m scripts.bouncing.equilibrium_score --trim --first 96800 --out runs/desk/trim_new96800.json
python -m scripts.bouncing.equilibrium_score --trim --first 96900 --transfer --out runs/desk/trim_new96900.json
python -m scripts.bouncing.equilibrium_score --trim-only --count 4 --first 97000 --out runs/desk/confirm_new97000.json
python -m scripts.bouncing.equilibrium_score --trim-only --count 4 --first 97100 --transfer --out runs/desk/confirm_new97100.json
```

With `--trim`, relative subtracts the estimate from encoder inputs to
both the inverse and the player, and adjusts the backswing. Reverse adds
the offset instead. Translate changes encoder inputs alone. Trim changes
only the backswing. With `--trim-only`, relative and its matched controls
use the selected backswing-only rule. Ready is always Desk 07. The
private checkpoint runs use a copy of the earlier 2,635-update state
for the carried roles. No result or evaluation label enters training.

## Results

An assisted rise requires a live controller, upward surface speed above
10 mm/s and a rise of at least 45 mm. A repeat requires two such hits
in a drop, not necessarily consecutive. Returned requires Ready's
five-sample confirmation and a simulation check 300 ms later. Band counts
assisted rises between 120 and 200 mm. Up counts upward first contacts.

| Table start, 192 development drops | Up | Band | Returned | Repeat and return |
|---|---:|---:|---:|---:|
| Previous Ready | 100 | 83 | 181 | 41 |
| Translate and trim | 125 | 92 | 185 | 43 |
| Reverse and trim | 85 | 62 | 185 | 39 |
| Translate only | 125 | 90 | 179 | 42 |
| Trim only | 100 | 82 | 185 | 44 |

With the private checkpoint and 384 drops (96600, 96700, 96800 and
96900 starts, alternating base and transfer), translating and trimming
gave 243 vs 206 upward first contacts but 80 vs 89 repeats with return.
Trim alone gave 372 vs 364 returns from 377 detections and 87 vs 89
repeats with return. There were 14 gains and 16 losses on that combined
criterion. This led to separate confirmation of trim alone.

| Confirmation, 96 drops per row | Up | Band | Returned | Repeat and return |
|---|---:|---:|---:|---:|
| Hold | 0 | 0 | 92 | 0 |
| CL694 reset | 3 | 1 | 63 | 0 |
| Previous Ready | 49 | 39 | 92 | 18 |
| Trim, carried motor | 50 | 36 | 92 | 19 |
| Trim, fresh motor | 43 | 28 | 92 | 18 |
| Trim, frozen table motor | 43 | 28 | 92 | 20 |
| Trim, cold motor | 1 | 0 | 93 | 0 |
| Previous Ready, private start | 48 | 39 | 92 | 17 |
| Trim, private start | 50 | 35 | 92 | 18 |

All detected 95/96 releases. Trim gained six repeat-and-return trials
and displaced five against previous Ready. From the private start it
gained seven and displaced six. The first two attempts after each drive
switch dropped from nine successes to seven for both starts. Total
returns tied. Neither sustained bouncing nor a clear online motor
advantage has been established. The most useful next comparison is
whether a joint can accelerate upward early enough under a changing
load. Increasing every lift increment in development lost repeat hits.
