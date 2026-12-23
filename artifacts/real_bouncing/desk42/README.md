# Desk 42 · Does the paddle have enough speed at the second hit?

**Offline only. Ready stays at [Desk 41](../desk41/README.md).**
The experimental second lift gained 15 repeat returns and displaced
4 in 452 simulated attempts. Nine of the eleven net gains came from
faster modeled drives with a low-rebound ball. The 88 attempts modeled
on an old wrist trace produced identical commands with and without
this change. Three-hit returns fell from 22 to 20 overall. We have
no new physical measurements and no evidence of repeated real bounces.

## Repairing the camera comparison

The low-rebound and variable-physics fixtures restored a saved camera
function after setting up the first frame. This bypassed newer layers
including registration, wrist rendering, hand context, color processing
and their processing costs. [World setup](../../../scripts/bouncing/relay_score.py)
now runs once inside the placement step and preserves later wrappers.
The [regression test](../../../tests/test_bounce_energy.py) checks
both streams beyond the first frame. We reran the six affected rendered
blocks in Desk 41 with their original seeds. Its updated repeat scores
are 178 to 183 in 480 and 100 to 100 in the last 240. Numeric studies
do not use these rendering layers.

## Separate speed from timing

The [impact audit](../../../scripts/bouncing/energy_score.py) replays
the contact impulse at 300 Hz, using the incoming velocity and spin,
local surface velocity, contact offset, tilt, friction and restitution.
It checks the outgoing velocity against the simulator to 1e-9 m/s.
Holding the incoming ball and blade pose fixed, it also evaluates a
stationary surface and the 32 sign combinations of the five joint speed
limits over one step. For asymmetric drives this uses the faster limit
in both directions. It integrates the outgoing ball to an unobstructed
apex with drag. The best value includes the original and stationary
surface. It ignores the time, acceleration, slack and travel needed
to get there. It is a sampled diagnostic, neither a bound on possible
controllers nor a speed measurement of the real arm. None of this
information enters the policy.

The audit reproduced hits and joint targets on all 96 rendered Desk 41
wrist trials. The four [wrist fits](../desk38/README.md) have 10.5–11°/s
wrist flex and immobile shoulder lift and elbow. On low rebound
(0.45–0.60 restitution), the median modeled second rise was 14.4 mm
and the maximum was 29.2 mm. Even the best sampled speeds produced
at most **33.3 mm**, short of 45 mm in all 48 cases. On ordinary
rebound (0.61–0.86) 35 of 48 second hits cleared 45 mm and the
best combinations cleared it in 39. These two groups also differ
in grip and drop conditions.

We then ran the same 64 low-rebound draws eight ways with numeric
camera marks, synthetic timing and changed grip. Each run had its
own evolving history. Interventions only change the fake drive.
The short flight and contact point can change with the preceding stroke.

| Simulated pitch response | Second contacts | Reached 45 mm | Best sampled ≥45 mm | Repeat returns |
|---|---:|---:|---:|---:|
| Fitted wrist | 64 | 0 | 0 | 0 |
| Fitted wrist, prompt | 64 | 0 | 0 | 0 |
| Wrist at 35°/s | 63 | 0 | 2 | 0 |
| Add elbow at 35°/s | 64 | 0 | 27 | 0 |
| Add shoulder at 35°/s | 64 | 0 | 7 | 0 |
| All three at 35°/s | 64 | 3 | 61 | 3 |
| All three at 70°/s | 64 | 5 | 64 | 4 |
| All three at 70°/s, prompt | 59 | 11 | 59 | 9 |

Prompt removes the additional lag and sets acceleration to 1,400°/s².
The 10 ms exchange remains. A rise alone can occur on a passive blade.
A repeat return requires at least two active hits with upward surface speed
over 10 mm/s and measured rise at least 45 mm, plus a settled return to
the drop pose. The hits need not be consecutive. All attempts count,
including missed releases. [Capacity results](capacity.csv) distinguish
the isolated apex (peak) from actual assisted returns (repeat).

## Predict a short flight from public observations

The [candidate](../../../scripts/continual/bounce_reserve.py) supplements
the acquired CL694 controller between 130 and 460 ms after activation.
It requires encoder evidence of an upward paddle response of at least
120 mm/s over two successive intervals. It looks for more than 12 mm
of rise from a recent low point near the starting plane. It estimates
vertical velocity from recent camera heights using 9.81 m/s² and a
median over valid intervals. The estimated remaining flight subtracts
observation age and 1.25 camera periods, with the period capped at
50 ms. It schedules one lift if the predicted apex is at most 140 mm
and remaining time is above 5 and at most 120 ms. The estimate assumes
a stationary return plane. A false rise or a moving blade can break it.

During that interval the proposal uses up to twice each pitch axis's
strongest acknowledged upward opening increment. The usual 1.75°
per-step maximum, local excursion, clearance and return rules still
apply. Backpropagation, hardware settings and the operator controls
are unchanged. This rule adapts within one attempt using observed
motion. The carried inverse and response history remain separate.

In development, the same 64 seeds run across the three faster
low-rebound models gave 16 repeats for Ready and 32 for this proposal.
Half, single and double opening increments gave 20, 27 and 32.
A separate 96 mixed-drive comparison gave 47 and 48. Across 216
further numeric attempts with recorded timing, Ready scored 64 versus
70 for double increments. Estimating a restitution proxy from held
height and first apex to scale or gate the lift gave 67 and 65.

## Confirmation on fresh draws

| Conditions | Attempts | Ready repeats | Candidate repeats | Ready three-hit | Candidate three-hit |
|---|---:|---:|---:|---:|---:|
| Mixed drives including camera turns and varied physics | 204 | 86 | 88 | 17 | 15 |
| Faster drives, low rebound | 160 | 14 | 23 | 2 | 2 |
| Wrist fits, ordinary rebound | 40 | 15 | 15 | 3 | 3 |
| Wrist fits, low rebound | 48 | 0 | 0 | 0 | 0 |
| All | 452 | 115 | 126 | 22 | 20 |

Across both controllers, 448 acquired the ball, 412 triggered and 410
settled. Second contacts with upward speed over 10 mm/s went from
250 to 274. All 142 attempts with an extra proposal began that lift
after the first contact according to the simulator. Separate histories
changed some later openings. One of the 15 repeat gains first diverged
before contact. Removing the single best drive group leaves nine net
gains. First-two-per-drive repeats rose from 58 to 62 out of 192,
and changed-condition repeats from 84 to 93 out of 316.

On 284 rendered drops, repeats rose from 67 to 72 and three-hit returns
from 13 to 15. At 20 FPS repeats were 13 versus 14 in 124 and at 30 FPS
54 versus 58 in 160. Conditions differ between rates. The camera-turn
subset lost one repeat, from 15 to 14. On the 168 numeric attempts,
repeats rose from 48 to 54 but three-hit returns fell from nine to five.

**Attribution.** The same timing rule with the frozen table inverse
got 124 repeats and 22 three-hit returns. Resetting inverse and
response history each attempt while retaining pitch adaptation gave
123 and 21. On the 228 attempts with all controls, the candidate had
76 repeats, frozen 75, rotated labels 75, fresh 74, cold 0, original
table reset 2 and passive 0. This is little evidence for an advantage
from learning the correct inverse labels. The timing rule accounts
for most of the gain. Seeds are reused across modeled drives and
successive drops share history, so totals are descriptive.

**Next problem.** With the candidate, 85 of the 106 settled attempts
with exactly two assisted hits ended in a miss beyond the 76 mm blade
radius. Weak returns fell from 255 to 238 across all attempts, while
edge misses increased from 197 to 213. Compare lateral motion, blade
tilt and the next landing before adding more upward speed. Which lift
joints respond under the actual paddle load remains unmeasured beyond
the short earlier recordings.

## Reproduction

[Scores](scores.csv) use the [reserve evaluator](../../../scripts/bouncing/reserve_score.py).
[Capacity](capacity.csv) uses the impact evaluator. Run each unique
study and first seed with the listed per-drive count. Supply
`--transfer` and `--reverse` when marked. The wrist grid always uses
fixed order. Pass `--synthetic` for recorded=False. Otherwise clocks
come from local saved traces. For rows with FPS use `--fps` and
`--background` with the tenth sorted held room still. The rendered
ball, paddle and fingers are simulated. Raw room images and hardware
logs remain local.

```powershell
python -m scripts.bouncing.energy_score all --first 200000 --count 8 --transfer --synthetic --out runs/desk/all.json
python -m scripts.bouncing.reserve_score heavy --first 200400 --count 6 --transfer --reverse --synthetic --out runs/desk/heavy.json
python -m scripts.bouncing.energy_audit runs/desk/heavy.json --out runs/desk/heavy.csv
```

In scores, prior is Desk 41. At first seed 200000, strong is the
candidate and relative uses one opening increment. Early and late
use one increment with 160 and 80 ms lead. From 200200 onward
relative is the double-increment candidate. Confirmation starts
at 200400. The evaluator maps study names to drives in `DRIVES`.
Won and lost compare repeats with prior. Without best excludes the
largest drive-group net change in that block. Boost and premature
count attempts with extra proposals and those starting before a hit
or without a hit. Still, peak and best describe second impacts only.
