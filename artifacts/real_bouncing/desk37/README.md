# Desk 37 · Save lift travel for later hits

**Offline evidence only.** In the initial 600 evaluation drops the
new controller scored 52 attempts with at least three assisted contacts
and a settled return, up from 40. Two-hit returns went from 216 to 220.
The benefit was concentrated on drives with substantial upward motion.
The change cannot solve an unresponsive arm.

## Why look beyond the first stroke?

In [Desk 36](../desk36/README.md)'s 72 synthetic-clock controls, 35
online runs changed an issued command relative to the frozen inverse.
Only two changed the number of assisted hits, each losing one. In the
wrist case, all three online pitch targets reached
their local limits around the second contact. In the room case the
paddle was moving down at 3 mm/s at second contact, compared with
18 mm/s upward with the frozen motor. These are examples of lost hits.
They cannot establish which change caused the loss.

[CL694](../../cl694_encounter_repeat/README.md) found gains after first
contact in its original setup. The desk has discrete exchanges, lagged
joints, local travel limits and approximate camera timing. A useful
response to one arrival can leave little travel for the next one.

## Control

[Rebound](../../../scripts/continual/bounce_rebound.py) keeps the
[existing first stroke recovery](../desk35/README.md) and estimates the
available lift from this attempt. It computes vertical displacement
using the three measured pitch changes from the loaded pose and the
local vertical Jacobian. A speed sample requires two consecutive upward
intervals, each 16–55 ms. Keep the fastest average over such pairs.
The additional recovery fraction is zero up to 100 mm/s, increases
linearly and reaches 85% at 180 mm/s. Each new attempt starts at zero.

From 100 ms after activation, look for an optical rise and then a
descending pair. Estimate when the ball would reach the starting plane
with a constant 9.81 m/s² acceleration, subtract the age and 1.25 camera
periods capped at 62.5 ms. Accept estimates between 80 ms in the past
and 140 ms ahead, starting no earlier than the current exchange. For
90 ms, pull only proposed pitch targets on the raised side toward their
initial references by the measured fraction. Require a new visible rise
to schedule another interval. A correction can reverse an increment.
The same command, backswing and travel limits still apply.

This is a feedback rule around CL694. The inverse continues fitting
acknowledged commands and measured outcomes. No simulator events, hidden
body parameters, backpropagation or extra calibration are used. The
trajectory estimate is approximate. A camera gap, a spurious rise,
noisy encoders, mount flex and changing gravity can invalidate it.
The controller cannot infer contact just from a predicted crossing.

Ready saves the `rebound1` profile and eligible exchange times relative
to activation in `summary.rebound_ms`. Replay recomputes the schedule
and compares commands. The older profiles retain their original
behavior. The practice window now shows the signed estimated speed at
the **first** predicted crossing and the sensitivity to camera lag,
alongside the peak speed. The peak in this post-drop diagnostic uses
the full kinematic model and can include terminal readback. The live
recovery uses only pitch measurements available before the command.

## Selection and controls

* On 96 development drops, continuously trimming predicted pitch over
  three exchanges reduced median third-contact tilt from 3.19° to 3.00°
  but cost three repeats. Trimming from measured tilt alone also cost
  three. A short recovery around later descents improved some triples.
* On 120 additional development attempts, applying a 90 ms recovery
  regardless of response lost four repeats. Requiring a positive pitch
  weight from an earlier attempt gained two. That gate then lost three
  on 168 new numeric attempts and one on 120 rendered attempts.
* Using the current attempt's measured upward speed lets a changed
  load affect the decision immediately. On 120 numeric development
  attempts the 100 mm/s threshold gave 54 repeats and 13 triples
  versus 53 and 9. On 72 rendered development attempts it tied the
  prior at 32 and 7. A lower threshold of 50 mm/s gave 51 and 13,
  then 33 and 9. We selected the higher threshold to preserve lift
  travel on slower drives. These draws are excluded below.

## Held-out evaluation

Every attempted drop counts. Each assisted contact requires an active
controller, upward surface speed above 10 mm/s and a subsequent rise
of at least 45 mm. Repeats and triples require at least two or three
assisted hits **and** a settled return. The scores allow intervening
passive contacts. They are not a count of uninterrupted rallies.

| Panel | Attempts | Repeats, prior → new | Triples, prior → new | Assisted hits |
|---|---:|---:|---:|---:|
| Numeric observations, synthetic clocks | 144 | 61 → 63 | 11 → 12 | 178 → 189 |
| Rendered, recorded clocks | 120 | 53 → 52 | 10 → 15 | 155 → 159 |
| Varied gravity, restitution, contact friction and height | 144 | 56 → 58 | 8 → 12 | 163 → 170 |
| Rendered, height and camera latency variation | 96 | 21 → 21 | 9 → 10 | 80 → 81 |
| Rendered camera turn over a cluttered room image | 96 | 25 → 26 | 2 → 3 | 90 → 92 |

Both triggered on 516 of 600. The rule was eligible on 301 attempts.
It gained nine repeats and displaced five. It gained 16 triples and
displaced four. Removing the best drive group left a net 11 additional
triples. The net gain was five triples on the first two attempts per
condition and ten on changed plants. First upward contacts fell from
348 to 346, and settled returns fell from 506 to 505. State persists
across attempts within each run. Commands can therefore differ before
the first hit even though none of the new recovery intervals began
before that hit in these draws.

Across the 312 rendered attempts both scored 99 repeats. Triples went
from 21 to 28. The original four asymmetric drives lost two repeats
and two triples in 100 attempts. The four changed asymmetric drives
gained two and five in another 100. Across both wrist-only profiles each
controller scored five repeats in 50 trials. No
additional recovery was scheduled in those 50 attempts.

The four earlier physical drops still replayed at 40, 136, 24 and
51 verified exchanges. Estimated upward peaks from the motion report
were 0, 5, 46 and 0 mm/s. On the largest one the elbow target moved
7.03° with no resolved elbow travel over 301 ms. The wrist target
changed 4.84° with 2.29° measured span including terminal readback.
These short records cannot identify a torque ceiling, verify the new
recovery or establish the actual speed at contact.

## Further rendered check and learning comparison

An additional 72 matched rendered drops with local frame timing scored
30 → 29 repeats, 5 → 4 triples and 89 → 87 assisted hits. Including
these brings the total to **672 attempts, 246 → 249 repeats, 45 → 56
triples, 755 → 778 assisted hits and 570 → 569 settled returns**. The
new controller gained 16 triples while displacing five. It gained ten
repeats while displacing seven. Both triggered 582 times. The seven
matched roles below cover these last 72 attempts and the 144 numeric
synthetic-clock attempts already counted above.

| Role | Repeats | Triples | First two per drive, repeats | Changed plants, repeats |
|---|---:|---:|---:|---:|
| Previous online controller | 91 | 16 | 38 | 47 |
| New online controller | 92 | 16 | 37 | 48 |
| New with frozen inverse | 92 | 18 | 37 | 47 |
| New with fresh table fit per attempt | 91 | 18 | 37 | 46 |
| Cold | 0 | 0 | 0 | 0 |
| Original table reset | 3 | 0 | 3 | 2 |
| Hold | 0 | 0 | 0 | 0 |

The frozen inverse retains the same response timing and recovery.
Fresh resets the pooled inverse and response bank while retaining the
pitch scalar. Versus frozen, new online gained one repeat and lost one.
It lost two triples, both with the first changed target before first
contact. This supports keeping the table initialization. It does not
demonstrate that accumulating motor updates improves this task.

## Reproduction

Run from the project directory in the project Python environment.
[Scoring](../../../scripts/bouncing/trim_score.py) uses the fake bus
only. Each role has its own state. The offline scorer alone sees
physical contact labels. Numeric observations retain camera losses,
delays and joint constraints. The varied physics panel changes gravity
from 7 to 13 m/s², restitution from 0.55 to 0.90, friction from 0.05
to 0.40 and height from 135 to 292 mm. The camera-turn background
contains another paddle and ball, as in [Desk 36](../desk36/README.md).

```powershell
python -m scripts.bouncing.trim_score confirm --first 179200 --count 6 --reverse --synthetic --out runs/desk/trimconfirm179200.json
python -m scripts.bouncing.trim_score confirm --first 179300 --count 6 --reverse --synthetic --transfer --out runs/desk/trimconfirm179300.json
python -m scripts.bouncing.unwind_audit runs/desk/trimconfirm179200.json runs/desk/trimconfirm179300.json
```

For numeric panels repeat each start with 100 added and `--transfer`.
For rendered panels use offsets 0, 100, 200, 300 with `--fps` 20, 20,
30, 30, respectively. Add `--transfer` at offsets 100 and 300.
For pooled counts pass all the relevant files to `unwind_audit`.
Use the common roles `prior` and `relative` for the two online policies.

| Mode | Start | Count | Observations | Other options |
|---|---:|---:|---|---|
| pilot | 177000 | 4 | numeric | default |
| timing | 177300 | 5 | numeric | default |
| check | 178000 | 7 | numeric | `--reverse` |
| test | 178200 | 5 | rendered | `--reverse` |
| current | 178600 | 5 | numeric | default |
| current | 178800 | 3 | rendered | default |
| confirm | 179200 | 6 | numeric | `--reverse --synthetic` |
| repeat | 179400 | 5 | rendered | `--reverse` |
| varied | 179800 | 4 | rendered | `--synthetic` |
| physics | 180200 | 6 | numeric | default |
| turn | 180400 | 4 | rendered | `--reverse --background` with eighth sorted held image |
| confirm | 180800 | 3 | rendered | default |

Default clocks use local timing logs. Without these files use
`--synthetic` and omit the private background for independent trials.
[Aggregate results](scores.csv) contain no camera pixels or motor logs.
