# CL1820 · Experience bought a faster first lift at the expense of the next

**Keep the [landing player](../cl1813_repeat_land/README.md) as the reference.**
On 48 earlier simulated drops, remembering the observed rebound reduced rapid
measured turns from 47 to 26. It earned 75 powered lifts against 77 forgetting.
Two previous pairs became singles. The initial collision, the intended target of
the new feedback, stayed unchanged on every weak release.

[Paired changes in speed and rise](encounters.svg) · [Main protocol](PROTOCOL.md) ·
[Chronological results](results.json.gz) · [Matched motion](motion.json.gz)

## What the earlier attempt contributed

The learner fits a corner between two gravity-corrected optical tracks at
the first low. It measures the blade’s apparent vertical speed on the nearby
frames, subtracts that speed from the ball’s, then stores the ratio of outgoing
to incoming speed magnitudes. The first five consecutive held ball and face
detections set pixel scale from a 20 mm ball radius. The lesson is available
only **after** the drop. Missing evidence adds no estimate.

At Ready the [memory](../../scripts/continual/context_reuse.py) uses the most
recent readable lesson for which three pitch positions and three response
estimates each match within 5 counts and 0.10 respectively in root mean square.
A ratio below .69 selects the [learned feedback](../../scripts/continual/context_reuse_play.cjs).
Otherwise use the landing player. No setup or material label enters that choice.
The estimate describes optical motion. It does not identify a physical coefficient.

Unlike a small additive change to the existing return forecast, this is a
replacement rate readout referenced to the **initial descent**. It uses the
incoming speed and time estimate, starting positions, lateral camera projection,
learned joint response and the current commanded displacement and rate.
The same body estimator updates throughout movement. Both players retain the
activation rules, rate and position limits, braking and independent expiry.

[Practice](../../scripts/continual/context_reuse_fit.py) used the older 160
CL1814 films. The simulator selected 80 weak-material examples, 79 active.
After 36 rounds of paired perturbations using contact rewards, timing, movement
costs and stale images, the aggregate objective rose slightly but the count
through three fell 78 → 77. Training used bounce experience and a table-based
initial response model.

## Matched play on the CL1813 offers

Each of eight histories consisted of A,A,A,B,B,A with distinct releases and
identical preparation on a repeated setup. The 46 readable ratios all separated
the two simulated material ranges. Both failed offers, 181311 and 181336, had
no usable estimate. First offers earned 14 powers under either reset or memory.
On second offers both earned 14, with measured rapid turns 10 → 1. At B both
earned 13 and on restoration both earned 12. Across the 24 repeated offers,
38 → 36. Memory lost the second power on 181323 and 181347. There were no gains
or displaced openings. Removing the best history left a loss of two.

| 48 drops | Powers | At 50 mm | Rises | Timing floors 45 / 50 | Reached 1 / 2 / 3 | Rapid measured / issued |
|---|---:|---:|---:|---|---|---|
| Forget | 77 | 74 | 78 | 71 / 68 | 46 / 23 / 8 | 47 / 55 |
| Remember | 75 | 75 | 76 | 70 / 70 | 46 / 21 / 8 | 26 / 35 |
| Most recent readable | 67 | 66 | 68 | 62 / 62 | 46 / 15 / 6 | 25 / 32 |
| Reverse the choice | 59 | 56 | 63 | 57 / 54 | 46 / 11 / 2 | 46 / 52 |
| Always use new feedback | 46 | 46 | 51 | 46 / 46 | 46 / 0 / 0 | 7 / 12 |

Across the two physical paths the issued tapes differed on 47 of 48 offers.
The first differing write was before the initial collision on 13.
All medians were one. No run reached four or eight. Even choosing the better
of these two movements in hindsight on every drop gives 77. All four held
controls stayed inactive. The initial collision is excluded. Powers require
consecutive subsequent rises of ≥45 mm at upward paddle speed >50 mm/s before
expiry. Timing floors sum individual minima over 13 mechanical offsets across
±10 ms with unchanged commands. Rises omit the speed gate.

### Where the travel went

[Matched analysis](MOTION.md) on the 16 selections covered 13.43 seconds of
shared active reads, from the read before activation to the earlier expiry.
Over all five axes rapid turns fell **22 → 1 measured and 22 → 2 issued**.
Mean measured RMS speed was 19.68 → 19.77°/s and jerk per speed 459 → 452.
Corresponding issued values were 25.92 → 25.22°/s and 499 → 471. Measured
path increased from 172 to 200°. Fewer turns did not imply less travel.

In 15 selections both subsequent contacts preceded both expiries. The first
eligible encounter arrived earlier and paddle speed rose in **all 15**,
averaging 187 → 251 mm/s. The next rise fell in **all 15**, averaging
31.9 → 17.2 mm. The initial collision had identical speeds and heights on
all 16 selections.

| Common eligible contacts | Forget | Remember |
|---|---:|---:|
| Mean first time, ms | 469 | 458 |
| Mean first rise, mm | 63.9 | 67.7 |
| Median nearest pitch limit at first, counts | 13 | 0 |
| At a pitch limit at first | 1 | 8 |
| Mean second upward speed, mm/s | 198 | 86 |

Use the last command strictly before collision. Remaining range is the smallest
across three pitch axes of 34 minus the larger absolute displacement from zero
or from the Ready origin, in counts. It decreased in 14 of 15. On 181327 both
were already at zero. The two lost pairs had margins 14 → 0 and 21 → 1.
This association suggests training to retain travel at the first lift while
rewarding speed on the following encounter. Changing the entire feedback does
not isolate reserve as the cause.

## Changed preparation and unannounced material

Six new four-drop histories used A,A,B,A with changes in angle on every
attempt. Two histories each changed the material, arm response or both on B.
The release and camera timing were drawn from the established simulation
family. The first history had three distinct Ready preparations despite
four angles. Each other history had four. The observed ratios separated the
two ranges on 21 readable offers. The two inactive offers 182014 and 182023
and a triple on 182021 supplied no readable lesson.

| 24 new drops | Powers | At 50 mm | Rises | Timing floors 45 / 50 | Reached 1 / 2 / 3 | Rapid measured / issued |
|---|---:|---:|---:|---|---|---|
| Forget | 34 | 33 | 37 | 32 / 32 | 21 / 10 / 3 | 12 / 20 |
| Remember | 34 | 33 | 35 | 32 / 32 | 22 / 9 / 3 | 11 / 19 |
| Most recent readable | 32 | 31 | 33 | 30 / 30 | 22 / 8 / 2 | 11 / 17 |
| Reverse the choice | 29 | 29 | 32 | 28 / 28 | 21 / 5 / 3 | 12 / 17 |
| Always use new feedback | 22 | 22 | 23 | 22 / 22 | 22 / 0 / 0 | 6 / 9 |

Every median remained one. No four or eight. First offers earned nine powers,
second offers eight, under either reset or memory. On B memory lost one
(10 → 9) and on restoration gained one (7 → 8). Omitting the best history left
a loss of one. Both decisions relied on an earlier weak-material lesson
despite the current livelier material. On 182003 the second eligible speed
went from +78 to −251 mm/s. On 182008 the first went from 36 to 233 mm/s,
recovering a failed opening, then no further contact was observed before
expiry under the new feedback.

The same motion tradeoff recurred. All seven selected movements increased
first eligible paddle speed (mean 198 → 269 mm/s) and reduced the closest
pitch position margin (median 8 → 0 counts). All six observable following
rises shrank (mean 31.8 → 13.3 mm). Across 6.43 matched seconds, measured
rapid turns fell 1 → 0 and issued 3 → 2. The seven selections include two
wrong material associations. The 21/21 measured reductions in second rise
across both panels are conditional on both contacts being observed.

## Does reaching a limit explain the smaller second rise?

[Post hoc direction check](../../scripts/continual/context_reuse_direction.py) ·
[Per-drop data](direction.json). Consider the 21 matched pairs with two eligible
encounters before expiry. At the first encounter, remaining travel toward the
wrist’s lower command limit fell on all 21, averaging 22.4 → 2.0 counts.
For a command u and Ready origin o the remaining range in this direction is
34 + min(u, u − o). A nearest-limit measure picks the opposite side on five
of the original player’s 21 motions.

Between the writes immediately preceding the two eligible contacts, inclusive,
the wrist reached that lower limit on 15/21 original movements and 21/21 with
memory. **On all six comparable new offers both players reached it.** On these
six, measured from activation, the median first occurrence went from 125 ms
after the first eligible contact to 19 ms before it. The mean upward surface
speed at the second went from +121 to −94 mm/s.

On the last write strictly before the second eligible contact the wrist
command increment was positive on 1/21 original movements and 20/21 with
memory. Mean changes were −2.0 and +4.9 counts. The corresponding simulated
joint position increment was positive on 1/21 and 12/21. A command reversal
can precede mechanical reversal. Compare timing of recovery while holding
minimum command reserve fixed. The observed association does not determine
whether a later reversal would restore a lift.

## Two follow-ups on fixed CL1813 camera films

- [First three writes](AUTHORITY.md). Across 512 independent pitch saturation
  choices per film, 61 of 12,288 weak changes increased powered count, spanning
  six offers. Optimizing the worst timing over −10, 0 and +10 ms with nominal
  score as tie breaker gave 33 powers vs 27. Selecting for maximum worst-case
  *opening rise* instead increased average nominal opening rise from 76.7 to
  81.7 mm while leaving only three powers. Among 24 lively offers, the scores
  were 52 optimizing power and eight optimizing opening rise vs 50 unchanged.
  These diagnostic choices use hindsight and can trade away later travel.
- [One smaller write](IMPULSE.md) · [Results](impulse.json.gz). Multiply the
  achievable first pitch increment by .75 before rounding on the 16 matched weak
  lessons. Each lesson here comes from the earlier ordinary film. Across all 24
  weak offers opening speed rose 2.01 mm/s and height 0.30 mm on average, both
  positive after omitting the best history. Eleven improved in nominal height,
  none declined, six improved at every offset. All 77 nominal powers survived,
  against 74 reversing the choice and 73 applying it everywhere. Timing floors
  fell 71 / 68 → 69 / 65. Rapid turns in the pitch-only diagnostic window changed
  42 → 43 measured and 36 → 35 issued. These windows differ from active play.

## Reproduction

[Generation](../../scripts/continual/context_reuse_play.py) ·
[Independent reissue and grading](../../scripts/continual/context_reuse_score.py) ·
[History replay](../../scripts/continual/context_reuse_results.py) ·
[Motion](../../scripts/continual/context_reuse_motion.py) ·
[First increment](../../scripts/continual/context_reuse_impulse.py) ·
[Tests](../../tests/test_context_reuse.py) · [Checksums](files.sha256)

The two possible actions share a verified pre-action prefix. Each is generated
with its own changing camera images and encoder estimates. History replay uses
only the earlier action actually selected by that role to supply the next
lesson. The simulated preparation restarts for each offer. No mechanical
state crosses attempts. Shared CL1813 comparisons reuse its pinned recordings.
All newly generated trajectories are checked against independent rate reissue,
commands, measured motion and contacts. Earlier films are development data.
No standard player, launcher, hardware or safety setting changed.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate
copy, retaining earlier studies and the four protocol files in this directory.
Remove generated outputs only in that copy. The final receipts total 959.77 CPU seconds
including fitting, both simulations, independent checks, the first-write
comparison, matched motion and direction check. This excludes historical generation, preliminary
checks and tests. Timing receipts vary between reproductions.

```sh
.venv/bin/python -m scripts.continual.context_reuse_fit
.venv/bin/python -m scripts.continual.context_reuse_play original 0 52
.venv/bin/python -m scripts.continual.context_reuse_score original 0 9
.venv/bin/python -m scripts.continual.context_reuse_play varied 0 24
.venv/bin/python -m scripts.continual.context_reuse_score varied 0 6
.venv/bin/python -m scripts.continual.context_reuse_results
.venv/bin/python -m scripts.continual.context_reuse_impulse
.venv/bin/python -m scripts.continual.context_reuse_motion
.venv/bin/python -m scripts.continual.context_reuse_direction
.venv/bin/python -m pytest -q tests/test_context_reuse.py
```
