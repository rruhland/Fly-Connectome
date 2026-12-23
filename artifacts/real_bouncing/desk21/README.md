# Desk 21 · Which part of the motor memory helps?

The table-trained controller kept more repeats than frozen CL694 on
two new sets of 192 simulations. The association between a joint and
its own command clearly helped recover the command from measured
motion. Its contribution to bouncing was harder to isolate. An improved
forward model predicted early joint travel more accurately but changing
the downward stroke lost two repeats in the confirmation set.
**Ready stays unchanged.** All new experiments ran offline.

## What was scrambled?

The rotated control in [Desk 20](../desk20/README.md) shifted each
command label by one axis in both the inverse fit and the confidence
score. Three neighboring joints often act together. A shifted label
can also change how often the learner uses the table prior.

[The comparison](../../../scripts/bouncing/label_score.py) keeps the
Desk 20 relay, release detector, lift comparison for online PAN, clips,
pitch adaptation and return procedure. Each role acts on its own history.
The additional rotated-fit control shifts the learning targets only,
after scoring predictions against the actual acknowledged increments.
The label experiment splits the projected normal equations at each
even horizon into table moments G₀, b₀ and new moments G, b.

* Full online readout solves (G₀ + G)c = b₀ + b.
* Exposure only solves (G₀ + G)c = b₀. This changes the scale and
  direction of the readout as endpoint examples accumulate.
* Signal only adds (G₀ + G)⁻¹b to the table coefficient. Reverse signal
  subtracts the same term from exposure only.

These last three interventions change the proposal alone. They still
train and gate with the correct full inverse on each run. Even exposure
only uses labels through confidence, command history and movement.
None is a label-free policy.

## Do predictions improve before updating?

[The audit](../../../scripts/bouncing/label_audit.py) reconstructs the
same three-exchange horizon for every model on the current controller's
logged trajectories. It starts each panel with the public table bank,
checks continuity, resets temporary history between attempts and
updates the projected system only after scoring. The target is always
the acknowledged command increment, including when training on rotated
labels. This inverse reads both endpoints. It measures reconstruction,
not a forecast from release. It compares coefficients before confidence
blending, lift selection, timing interpolation or clipping. The raw
encoder replay includes only rows with an acknowledged reference and
does not reconstruct optional feedback filtering or a final read without
a write.

Mean absolute errors below are degrees over the three pitch axes on the
first five eligible intervals per attempt. All axes and windows have
equal weight. The overlapping windows are correlated. Active means an
absolute command above 0.13°.

| Inverse on common history | Numeric / 2,814 axes | Active / 1,913 | Small / 901 | Render / 1,245 | Saved arm / 36 |
|---|---:|---:|---:|---:|---:|
| Table | .668 | .954 | .063 | .711 | .302 |
| Online | .491 | .638 | .178 | .510 | .305 |
| Rotated fit | .581 | .810 | .096 | .599 | .302 |
| Exposure only | .694 | 1.002 | .039 | .734 | .301 |
| Signal only | .487 | .613 | .220 | .502 | .307 |
| Fresh per attempt | .606 | .858 | .071 | .644 | .306 |
| Cold | .476 | .599 | .216 | .478 | .375 |

Cold reconstructs large commands well on another policy's trajectory.
It almost never lifts into the first hit under its own control. The
inverse score alone is a poor basis for choosing a controller.

## Closed-loop outcomes

A repeat with recovery requires two active contacts with upward surface
speed over 10 mm/s and ball rise of at least 45 mm, followed by a
settled return. The initial 144 draws gave 63 repeats for current, 64
exposure only, 58 signal only, 66 reverse signal, 62 rotated, 61 rotated
fit and 58 frozen. The next comparison used fresh seeds, reversed drive
order and eight draws per drive. There were 189 releases in 192 trials.

| Numeric comparison | Up first | Returned | Repeats | Regular / transfer | First two after switches |
|---|---:|---:|---:|---:|---:|
| Current | 134 | 186 | 79 | 38 / 41 | 17 |
| Exposure only | 134 | 185 | 78 | 36 / 42 | 15 |
| Rotated fit | 134 | 185 | 76 | 36 / 40 | 16 |
| Rotated fit and score | 134 | 184 | 73 | 37 / 36 | 15 |
| Fresh | 131 | 184 | 62 | 29 / 33 | 14 |
| Frozen | 131 | 184 | 62 | 29 / 33 | 14 |
| Cold | 4 | 184 | 0 | 0 / 0 | 0 |
| Reset | 17 | 128 | 4 | 3 / 1 | 1 |
| Hold | 0 | 185 | 0 | 0 / 0 | 0 |

Against frozen, current won 18 and lost one. The net advantage was
14 after leaving out the strongest drive group. On 101 trials targets
first differed before the first impact, including 14 wins and the loss.
Four wins diverged later. This differs from the six late gains in
[CL694](../../cl694_encounter_repeat/README.md). On the first draw of
each drive the count was eight vs seven. Exposure only gained four and
lost five against current. The learned signal matters for command
reconstruction but these flips show little repeat advantage over
retaining just the exposure term at readout.

On 120 rendered attempts with archived camera clocks and a saved room
background, current acquired 107 blades and detected 91 releases.
At 20 FPS it lifted into 16 first hits and achieved four repeats in
45 trials. At 30 FPS it lifted into 48 and achieved 26 in 75. The
drives and drop heights also differ across rates. Exposure only got 31
combined repeats, rotated 29 and frozen 27. Current gained three and
lost none against frozen. These are simulated balls, paddles, drives and
contacts, including the shots rendered on a real background.

## Forecasts available at command time

[Retained](../../../scripts/continual/bounce_retain.py) carries per-axis
preferences from the [Desk 12](../desk12/README.md) response bank across
attempts. At the start of each attempt the largest prior penalty is
five log odds. It halves every four new intervals. No position, pending
command or velocity crosses the boundary. The adaptive variant mixes
the retained and fresh predictions, discounting old preferences as
their excess current loss increases. It receives no switch events.

Forecasts start at acknowledgement. The response models assume the
last target is held. The ridge comparison predicts displacement per
axis from reference error, measured increment, current and previous
issued increments in degrees with unit ridge. All predictions are
scored against future encoders even when the policy makes intervening
writes. Forecasts therefore describe this policy's trajectories. No
gradient or simulator state enters either learner.

| Opening 3-exchange error in degrees | Fresh bank | Retained | Swap prior axes | Adaptive | Velocity | Still |
|---|---:|---:|---:|---:|---:|---:|
| Numeric | .380 | .253 | .366 | .253 | .552 | .553 |
| Render | .400 | .312 | .393 | .308 | .594 | .588 |
| Saved arm | .156 | .076 | .196 | .076 | .059 | .081 |

The four older physical logs contain 50 active exchanges, 38 eligible
windows and only 12 opening windows. All-window error fell from .064°
to .039°, tying velocity to three decimals. A retained weighted median
scored .029° on the archive but increased all-window numeric error
from .214° to .220°. The physical logs mostly show tiny movements.
There is no new physical bounce evidence.

The first attempt after a drive change exposes a cost. On rendered
openings, fresh scored .553°, retained .624° and adaptive .598°.
On a further 96 trials with jittered synthetic clocks the first attempt
scored .358°, .387° and .375° respectively. Across the first two after
switches that improved to .348°, .305° and .299°. Across all openings
the errors were .330°, .257° and .255°. Retention helps in aggregate
and remains vulnerable to abrupt changes.

## Should forecasts alter the stroke?

We applied the retained mean to the current target before the next write.
If predicted position after three intervals still lagged the raised target
by 0.3° to 1.1°, we linearly reduced positive pitch increments up to
complete suppression. Upward increments stayed intact. The 120 pilot
trials yielded 52 repeats vs 48 current, 50 suppressing during predicted
rise, 48 during descent and 51 combining present gap with predicted rise.

On 192 fresh reversed-order trials the gap rule got **79 vs 81 current**
with two gains and four losses. Three losses first diverged at or after
contact. Fresh response weights scored 79, fully swapped weights 79,
the instantaneous gap alone 78 and frozen CL694 66. Both current and
retained returned 182 times. This result keeps the forecast offline.
A better diagnostic for the next control experiment is whether a
different command can reach the paddle before contact.

## Reproduction

Use the project environment and single-threaded BLAS. Local camera
timestamps, background and physical records remain private. The
synthetic option requires no recordings. Every row runs twice, with
100 added to the first seed and `--transfer` on the second invocation.
Counts are per drive. The render runs use the tenth sorted held frame
under `runs/visibility/held` via `--background`.

| Study | First | Count | Options |
|---|---:|---:|---|
| pilot | 123000 | 6 | |
| check | 123200 | 8 | --reverse |
| render | 123400 | 5 | --fps 20 |
| render | 123600 | 5 | --fps 30 |
| response | 124000 | 5 | |
| verify | 124200 | 8 | --reverse |
| pair | 124400 | 4 | --synthetic |

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m pytest -q tests/test_bounce_label.py
python -m scripts.bouncing.label_score check --first 123200 --count 8 --reverse --out runs/desk/label123200.json
python -m scripts.bouncing.label_score check --first 123300 --count 8 --reverse --transfer --out runs/desk/label123300.json
python -m scripts.bouncing.label_audit runs/desk/label123200.json runs/desk/label123300.json
python -m scripts.bouncing.label_audit --paired prior frozen runs/desk/label123200.json runs/desk/label123300.json
python -m scripts.bouncing.label_audit runs/ready/drops
```

In the label studies `prior` is current Ready and `relative` is exposure
only. In response and verify, `relative` is the forecast gap rule.
The forward and inverse audits always share the `prior` histories.
